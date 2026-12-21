"""Bounded, deterministic, API-free proof reduction with kernel-gated promotion.

Candidates are syntactic proposals, not trusted transformations. Callers supply
an objective (higher is better); compatibility must be tested on every supplied
repository. No imports, statements, source files, or external ledgers are edited.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from .backend import atomic_json
from .lean import extract_body, declaration

@dataclass(frozen=True)
class Edit:
    label: str
    body: str


def candidates(body: str):
    """Conservative proposal enumeration; the Lean kernel decides validity."""
    seen = {body}
    # An empty simp list can remain after argument deletion in a tactic chain.
    # Removing this stage is still only a proposal (simp may do definitional work).
    for match in re.finditer(r'(?m)^[ \t]*simp(?:\s+only)?\s*\[\s*\]\s*<;>[ \t]*\n', body):
        proposed = body[:match.start()] + body[match.end():]
        if proposed not in seen:
            seen.add(proposed); yield Edit('drop empty simp stage', proposed)
    # Only simple identifier arguments: never split nested terms on commas.
    pattern = re.compile(r'\b(?:simp|simp_all|simpa)(?:\s+only)?\s*\[([^\[\]\n]*)\]')
    for match in pattern.finditer(body):
        args = [a.strip() for a in match[1].split(',')]
        if not all(re.fullmatch(r'-?\s*[\w.\'!?]+', a) for a in args):
            continue
        for i, arg in enumerate(args):
            replacement = ', '.join(args[:i] + args[i+1:])
            proposed = body[:match.start(1)] + replacement + body[match.end(1):]
            if proposed not in seen:
                seen.add(proposed); yield Edit(f'drop simp argument {arg}', proposed)
    lines = body.splitlines(keepends=True)
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Avoid deleting branch delimiters, declarations or multiline tactic heads.
        if not re.match(r'^(?:classical|simp(?:_all)?|simp_rw|dsimp|rw|unfold|clear|try|exact|assumption|rfl|trivial|omega|aesop)\b', stripped):
            continue
        if stripped.endswith(('=>', 'by', '<;>', ',', ':=', 'try')):
            continue
        if any(stripped.count(a) != stripped.count(b) for a,b in [('(',')'),('[',']'),('{','}')]):
            continue
        proposed = ''.join(lines[:i] + lines[i+1:])
        if proposed not in seen:
            seen.add(proposed); yield Edit(f'drop line {i+1}: {stripped[:80]}', proposed)


# `simp`-family calls that have a `?` form printing the minimal `simp only [...]` that closes the
# goal. Not already followed by `?`, `_`, `a` or a word character (so `simp_all`/`simpa` are matched
# whole and `simp?` is left alone).
_SIMP_CALL = re.compile(r'(?<![\w.])(simp_all|simpa|simp)(?![\w?])')
_TRY_THIS = re.compile(r'Try this:\s*(?:\[apply\]\s*)?(.*)', re.S)


def _tactic_span(line: str, start: int) -> int:
    """End index of the tactic call beginning at `start`: up to a top-level `;`, ` <;>`, or end of line,
    with brackets balanced (so `simp [f (a, b)] at h` is one call)."""
    depth, i = 0, start
    while i < len(line):
        ch = line[i]
        if ch in '([{': depth += 1
        elif ch in ')]}':
            if depth == 0: break
            depth -= 1
        elif depth == 0 and (ch == ';' or line.startswith('<;>', i)): break
        i += 1
    return i


def suggestion_candidates(verifier, entry, body: str, out: Path | None = None):
    """Lean-native squeezing: replace every `simp`/`simp_all`/`simpa` call by its `?` form, compile ONCE
    with `lean --json`, parse each `Try this:` suggestion at its position and splice it back in place of
    the original call -- one candidate per suggestion plus one with all of them. `simp only [...]` with
    the exact lemma set is where the large heartbeat savings on heavy-simp rows come from; the kernel
    still decides. Skipped silently when the verifier has no `messages` channel."""
    lines = body.splitlines(keepends=True)
    probes, probe_lines = [], []
    for i, line in enumerate(lines):
        code = line.split('--', 1)[0]
        for m in _SIMP_CALL.finditer(code):
            probes.append((i, m.start(), m.end()))
    if not probes:
        return
    for i, line in enumerate(lines):
        offsets = [(a, b) for j, a, b in probes if j == i]
        for a, b in sorted(offsets, reverse=True):
            line = line[:b] + '?' + line[b:]
        probe_lines.append(line)
    probe = ''.join(probe_lines)
    try:
        measured = verifier.verify(entry, probe, measure=False, messages=True)
    except (TypeError, ValueError):
        return
    if out is not None:
        try:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out)/'simp-probe.lean').write_text(declaration(entry, probe))
            (Path(out)/'simp-probe.log').write_text(measured.log)
        except OSError:
            pass
    if not measured.valid:
        return
    decl = declaration(entry, probe)
    offset = decl[:decl.index(probe.strip())].count('\n')      # declaration line -> body line
    edits = {}
    for msg in measured.messages:
        if msg.get('severity') != 'information':
            continue
        found = _TRY_THIS.search(msg.get('text', ''))
        if not found:
            continue
        suggestion = ' '.join(found.group(1).split())
        idx = int(msg.get('rel_line', 0)) - 1 - offset
        if not 0 <= idx < len(lines) or not suggestion:
            continue
        original = lines[idx]
        # the call this suggestion replaces: the `simp`-family keyword at/after the reported column
        col = int(msg.get('col', 0))
        starts = [a for j, a, b in probes if j == idx]
        if not starts:
            continue
        start = min(starts, key=lambda a: abs(a - col))
        end = _tactic_span(original, start)
        replaced = original[:start] + suggestion + original[end:].rstrip('\n')
        if replaced.strip() == original.strip():
            continue
        edits.setdefault(idx, replaced + ('\n' if original.endswith('\n') else ''))
    for idx, replaced in sorted(edits.items()):
        yield Edit(f'simp? suggestion at line {idx+1}: {replaced.strip()[:80]}',
                   ''.join(lines[:idx] + [replaced] + lines[idx+1:]))
    if len(edits) > 1:
        yield Edit('all simp? suggestions', ''.join(edits.get(i, l) for i, l in enumerate(lines)))


class LocalSearch:
    def __init__(self, verifier, objective, *, max_attempts=30, jobs=1):
        if max_attempts < 0:
            raise ValueError('max_attempts must be nonnegative')
        self.verifier, self.objective, self.max_attempts = verifier, objective, max_attempts
        # Candidate compiles and cross-version checks run on a pool of this many Lean processes.
        self.jobs = max(1, int(jobs))

    def _parallel(self, fn, items):
        items = list(items)
        if len(items) <= 1 or self.jobs <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=min(self.jobs, len(items))) as pool:
            return list(pool.map(fn, items))

    def run(self, entry, body: str, out: Path, *, baseline=None, extra=None):
        """New run only. Saves every attempted body and measurement, even failures.

        Greedy restart after promotion can expose further deletions. The global
        attempt cap bounds search, and the verifier bounds each compiler call.
        An independent pass must match the exact proof digest before promotion.
        `baseline` is the caller's measured compile of `body` (saves one measured
        compile per round); `extra` yields further Edit proposals tried FIRST
        (e.g. `simp?` suggestions), before the blind deletions.
        """
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        if (out/'result.json').exists():
            raise ValueError('Use a new output directory; existing run is retained')
        body = extract_body(body)
        expected_base = hashlib.sha256(declaration(entry, body).encode()).hexdigest()
        if (baseline is not None and getattr(baseline, 'valid', False) and baseline.heartbeats is not None
                and getattr(baseline, 'proof_sha256', None) == expected_base):
            best = baseline
        else:
            best = self.verifier.verify(entry, body)
        if not best.valid or best.heartbeats is None:
            raise ValueError('Baseline lacks valid measured compilation')
        initial = best; attempts = []; seen = {body}; bestbody = body
        versions = len(self.verifier.repos[entry['source']])
        def checkpoint():
            result = {'name':entry['name'], 'proof':declaration(entry,bestbody),
                      'baseline':initial.summary(), 'measurement':best.summary(),
                      'attempts':attempts, 'improved':bestbody!=body, 'api_calls':0,
                      'configured_versions':versions, 'objective_gain':self.objective(best)-self.objective(initial)}
            atomic_json(out/'result.json', result)
            (out/'best.lean').write_text(result['proof'])
            return result
        checkpoint()

        extra_cache = {}   # body digest -> its extra edits: the `simp?` probe is one full compile per proof

        def proposals(current):
            if extra is not None:
                key = hashlib.sha256(current.encode()).hexdigest()
                if key not in extra_cache:
                    extra_cache[key] = list(extra(current))
                yield from extra_cache[key]
            yield from candidates(current)

        def compile_one(item):
            tag, edit, row = item
            try:
                candidate = extract_body(edit.body)
                measured = self.verifier.verify(entry, candidate)
                atomic_json(out/f'{tag}.measurement.json', measured.summary())
                (out/f'{tag}.log').write_text(measured.log)
                row['status'] = 'invalid'
                if measured.valid and measured.heartbeats is not None:
                    row['gain'] = self.objective(measured)-self.objective(best)
                    row['status'] = 'not_better'
                return candidate, measured
            except ValueError as exc:
                row.update(status='rejected', error=str(exc)); return None, None

        def versions_pass(tag, candidate):
            expected = hashlib.sha256(declaration(entry,candidate).encode()).hexdigest()
            def check(version):
                m = self.verifier.verify(entry, candidate, measure=False, version=version)
                atomic_json(out/f'{tag}.v{version}.json', m.summary())
                (out/f'{tag}.v{version}.log').write_text(m.log)
                return m.valid and m.proof_sha256 == expected
            return all(self._parallel(check, range(versions)))

        while len(attempts) < self.max_attempts:
            promoted = False
            pending = []
            for edit in proposals(bestbody):
                if edit.body in seen: continue
                if len(attempts) + len(pending) >= self.max_attempts: break
                seen.add(edit.body); tag = f'{len(attempts)+len(pending)+1:04d}'
                (out/f'{tag}.lean').write_text(declaration(entry, edit.body))
                row = {'tag':tag,'edit':edit.label,'status':'checking'}
                pending.append((tag, edit, row))
                if len(pending) >= self.jobs:
                    break
            if not pending: break
            attempts.extend(row for _, _, row in pending); checkpoint()
            # One wave of candidates compiles in parallel; the best measured gain is gated first,
            # then the greedy restart re-enumerates proposals against the promoted proof.
            measured = self._parallel(compile_one, pending)
            ranked = sorted(((row['gain'], tag, cand, m) for (tag, _, row), (cand, m) in zip(pending, measured)
                             if m is not None and 'gain' in row and row['gain'] > 1e-9), key=lambda x: -x[0])
            for gain, tag, cand, m in ranked:
                row = next(r for t, _, r in pending if t == tag)
                row['status'] = 'independent_or_version_failed'
                if versions_pass(tag, cand):
                    bestbody, best = cand, m
                    row['status'] = 'promoted'; promoted = True
                    break
            checkpoint()
            # A short wave means the proposal list is exhausted for this proof; a full wave without a
            # promotion goes on to the next batch of proposals (already-seen ones are skipped).
            if not promoted and len(pending) < self.jobs: break
        return checkpoint()
