"""`rma reduce --mode golf`: per-problem golf agents that work a proof with the Lean harness as their tools.

This is the process that took the closed track from 84 to 90 by hand, made a pipeline unit so the run is
reproducible, metered and attributable to `rma reduce`:

    read the score -> profile where the heartbeats go -> search the library and the upstream history for
    a lemma that states the goal -> try other proof shapes (term mode, other eliminators, fun_induction)
    -> compile many variants -> keep notes -> check every listed Lean version -> keep only improvements
    the kernel verified.

An AGENT is a sequence of TURNS. One turn is one model call. The call is stateless: its prompt is
rebuilt from a fixed brief (rules, tools, playbook), the problem, the agent's persistent notes, the
current best proof and this session's tool transcript. It returns a JSON list of tool actions, which
this module executes with the real compiler (`LeanVerifier`) and the real sources; the observations
go into the next turn's prompt. The model never runs anything itself, so every compile, every search
and every dollar goes through this code and the run's ledger.

Several agents work one problem concurrently with different focuses (local golf, a different route,
heartbeat profiling) and share the problem's best proof: whatever any agent measures that scores higher
is gated (all locally available listed versions must compile) and promoted at once, so the next turn of
every agent starts from it. A SESSION ends when the agent says `done`, runs out of turns, or the
problem's budget is spent; the next session of that agent starts with a fresh transcript but keeps the
notes, so it does not repeat dead ends.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from rma.budget import count_tokens
from rma.models import ModelRequestError
from .cli_backend import UsageLimitReached
from .backend import atomic_json, BudgetExceeded
from .core import CorePipeline, accepts
from .lean import Measurement, annotate, declaration, proof_body
from .pipeline import digest
from .score import arena_tokens, listed_versions, parse_official, problem_score

UNIT = 'reduce.golf'

# The fixed part of every prompt, sent as the system prompt. With the problem text it is identical for every
# turn of every agent of a problem, so the transport's prompt cache serves it (0.1x input on the price list).
BRIEF = """You are a Lean 4 proof golfer working for `rma reduce`. Goal: a proof body (the text after
`:=`) of the given theorem that scores HIGHER under the public Lean Refactor Arena rule than the current
best. You cannot run anything yourself: each reply asks the harness to run tools, and you see their
results next turn. Work like an expert: measure, profile, search, try several variants per turn,
and write down what you learned with `note`.

RULES (a candidate breaking one is rejected before compiling):
- Only the body after `:=` changes; the statement is fixed byte for byte. Tactic (`by ...`) and term
  bodies (`fun h => ...`, `⟨_, rfl⟩`, `h ▸ e`) are both allowed.
- No sorry/admit/axiom/native_decide/unsafe/set_option/macros/new declarations/`#` commands/IO, and no
  search tactics (`exact?`, `simp?`, `hint`, ...) in a candidate. Probes may use `sorry` and search tactics.
- Only declarations BEFORE the target in its file, or in its imports, exist.
- Axioms allowed: propext, Classical.choice, Quot.sound.

TOOLS. Reply with a short plan, then ONE ```json block {"actions": [...]} with 1-6 actions, then any
```lean blocks the actions reference as "@1", "@2", ... (1-based, in order). "body": "best" means the
current best proof.
- {"tool":"measure","body":"@1"}: official-harness compile (#count_heartbeats, axiom audit) on the
  measurement toolchain. Returns ok, tokens L, heartbeats H, score and the change vs best, errors with the
  failing lines marked, linter warnings. A measured candidate that scores higher is checked on the
  other listed versions and PROMOTED automatically.
- {"tool":"probe","body":"@1","heartbeats":false}: unmeasured compile that may contain `sorry` and
  search tactics. Returns errors, goals and `Try this:` suggestions (`exact?`, `apply?`, `rw?`,
  `simp?`, `hint`, `aesop?`). With "heartbeats": true it also reports the heartbeats of what
  elaborated: cut the proof with `sorry` at different points to see where the heartbeats go.
- {"tool":"versions","body":"@1"}: compile on every other locally available listed Lean version.
- {"tool":"grep","pattern":"<regex>","path":"<dir or file, optional>"}: grep -E over the .lean sources
  of the measurement tree (dependencies are under .lake/packages/<name>/). At most 60 hits.
- {"tool":"read","file":"<path>","start":1,"end":120,"rev":"<git rev, optional>"}: lines of a source file
  (at most 200 lines), optionally at a git revision.
- {"tool":"history","pattern":"<text>","path":"<file, optional>","repo":"<.lake/packages/x, optional>"}:
  `git log -S` of the tree, i.e. the commits that added or removed that text (upstream rewrites,
  golf commits, sibling proofs).
- {"tool":"fill","body":"@1"}: SUB-AGENTS close the holes of a skeleton. The body may contain up to 4
  tactic `sorry`s (write `by sorry` in term position). The harness reads the goal at each hole, gives
  each goal to a helper agent that proposes several short closers, keeps the shortest closer that
  compiles in place, then measures the filled proof (promoted if it scores higher). Returns each
  hole's goal and outcome and the filled body. Use it for a new proof shape whose pieces you have
  not written yet; every helper call is paid from this problem's budget.
- {"tool":"note","text":"..."}: append to your persistent notes (kept across sessions; record ideas
  tried, their numbers, why they failed).
- {"tool":"done","summary":"..."}: end this session.
Compiles cost wall-clock time: batch independent variants into one turn (they compile in parallel),
and do not re-measure a body you already measured.

{playbook}
ROUTES to a genuinely different proof when local golf is at its floor:
1. Upstream: grep/history for the theorem and its siblings in this and other files; maintainers'
   rewrites and sibling proofs are ready-made alternative shapes.
2. Library search: probe `exact?`/`apply?`/`rw?` at the goal and subgoals; grep the head symbols.
3. Other induction shapes: fun_induction, `induction ... using <eliminator>`, `.rec`/`casesOn` terms,
   term-mode `match`.
4. Strengthen or weaken: `suffices` a more general statement one library lemma closes.
5. Definitional shortcuts: `show`/`change` to the unfolded form, then `rfl`/`id`/`Iff.rfl`.
"""

# Lessons distilled from this benchmark's earlier hand and pipeline runs. Each names the problems it was
# learned on; a problem never sees the lessons learned on itself (leave-one-out), so a run measures
# transfer of technique, not a replay of that problem's answer.
LESSONS = (
    ('Heartbeats go to search: grind/aesop/simp_all/omega/nlinarith/tauto and big `simp` sets. Replace them '
     'by the lemma or constructor that proves that exact goal, `simp only [...]`, or a narrow closer.',
     ('Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress', 'putnam_1964_b2')),
    ('Every failing alternative inside `first | ...`, `try`, `<;> first` still pays heartbeats for Lean\'s '
     'error message. Close goals in their known order with exactly the right tactic.',
     ('Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress',)),
    ('`‹_›`/`assumption` failures are cheap; a typed mismatch is expensive.', ('Cslib.SKI.parallelReduction_diamond',)),
    ('A specialised lemma beats a generic one (`LinearMap.map_smul` instead of `map_smul` saved 1700 hb once).',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('Side conditions: `simp (disch := simp only [h1, h2]) only [...]` beats `simp [*]` as discharger.',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('`$` is one token, a pair of parentheses two. `_` lets Lean infer terms. Inline single-use `have`s.', ()),
    ('A library lemma that states the goal (or a generalisation, used through `▸`, `.mp`, `.imp`, `.trans`, '
     '`Exists.imp`, `And.imp`) beat everything else: search for it with probe `exact?`/`apply?` at the goal '
     'and at every subgoal, and with grep on the head constant.',
     ('putnam_1964_b2', 'Cslib.CCS.bisimilarity_congr_choice', 'CallElimCorrect.extractedOldExprInVars')),
    ('`fun_induction f` on the function in the goal splits into its defining cases with `f` already unfolded: '
     'it can replace `induction x` + `unfold f` + `split`.', ('CallElimCorrect.substOldPostSubset',)),
    ('`h ▸ e` can replace `cases h` / `subst`; term-mode `⟨_, rfl, ...⟩` lets unification find witnesses.',
     ('Core.InitsUpdatesComm',)),
    ('`congr! -closePost N` can replace a chain of `Finsupp.sum_congr`/`congrArg`.',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('Merge symmetric branches: `refine ⟨?_, ?_⟩ <;> ...`, one shared line for several `cases` arms.',
     ('Cslib.CCS.bisimilarity_congr_choice', 'Binius.BinaryBasefold.fold_advances_evaluation_poly')),
    ('Self-recursion (the theorem calling itself) needs variable indices and costs compile time; usually worse.',
     ('Cslib.SKI.parallelReduction_diamond', 'Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress')),
    ('Several lemma or tactic names differ between listed versions: check a winner with `versions`.', ()),
    ('Ablate lemma lists one entry at a time; Lean\'s unused-simp-argument linter warnings are free deletions.', ()),
)


def playbook_for(name: str, stored=(), *, loo=True) -> str:
    """The PLAYBOOK section for theorem `name`: the built-in LESSONS plus the memory's stored lessons
    (`stored`, rows of lessons.jsonl). With `loo` the lessons learned on `name` itself are withheld."""
    rows = list(LESSONS) + [(r['text'], tuple(r.get('sources', ()))) for r in stored]
    kept = [text for text, sources in rows if not (loo and name in sources)]
    return ('PLAYBOOK (what paid on this benchmark; price every idea with the exchange rate first):\n'
            + '\n'.join('- ' + t for t in kept))


FOCI = ('Focus: golf the CURRENT best proof locally: ablate steps and lemma lists, narrow simp sets and '
        'dischargers, cheaper closers, `$`/`_`/inlining, merge branches.',
        'Focus: find a DIFFERENT proof route (ROUTES 1-5): upstream and sibling proofs, library lemmas that '
        'state the goal, other induction shapes, then golf the new route.',
        'Focus: PROFILE first (probe with "heartbeats": true, cutting the proof with sorry) to find which '
        'steps cost the heartbeats, then attack the most expensive step with cheaper alternatives.',
        'Focus: LENGTH is where the points are: restructure for fewer tokens (term mode, one library lemma '
        'instead of a block, merged branches, `<;>`, anonymous constructors, dropped type ascriptions), '
        'accepting heartbeats when the exchange rate says the trade pays.',
        'Focus: REWRITE from scratch for length. Do not edit the current best line by line: design the '
        'shortest plausible proof SKELETON (the key library lemmas, the induction/cases shape, term mode where '
        'possible) with each subgoal you cannot close at once left as a tactic `sorry`, check the skeleton with '
        'probe, then send it to `fill` so helper agents close every hole, and measure. Aim for L <= {target} '
        'tokens; a skeleton that cannot get there is not worth filling.',
        'Focus: HEARTBEATS of the current best without giving back its length. Profile it (probe with '
        '"heartbeats": true), then cut each expensive automation call (`grind`, `simp_all`, `aesop`, a wide '
        '`simp`, a `<;>` fan-out) out as a tactic `sorry` hole and send the body to `fill`: the helpers close '
        'each hole and fill keeps the closer with the best SCORE (tokens and heartbeats), so a cheap explicit '
        'closer replaces the expensive one.')
FOCUS_NAMES = {'local': 0, 'route': 1, 'profile': 2, 'length': 3, 'rewrite': 4, 'speed': 5}


def foci_for(agents: int, len_left: float, hb_left: float) -> list[str]:
    """One focus per agent, chosen by where the remaining points are: `len_left`/`hb_left` are the points
    still available on each axis (100/3 x L/R and 100/3 x H/RH). A third agent profiles heartbeats only when
    that axis holds at least half as many points as length; otherwise it works on length too."""
    third = FOCI[2] if hb_left >= 0.5*len_left else FOCI[3]
    order = [FOCI[0], FOCI[1], third, FOCI[3] if third is FOCI[2] else FOCI[2]]
    return [order[k % len(order)] for k in range(agents)]

JSON_BLOCK = re.compile(r'```json\s*\n(.*?)```', re.S)
LEAN_BLOCK = re.compile(r'```(?:lean4?|Lean)\s*\n(.*?)```', re.S)


def parse_reply(text: str) -> tuple[list[dict], list[str]]:
    """(actions, lean blocks) of one agent reply. The LAST json block holds the actions."""
    blocks = JSON_BLOCK.findall(text)
    if not blocks:
        raise ValueError('no ```json block with {"actions": [...]} found')
    data = json.loads(blocks[-1])
    actions = data.get('actions') if isinstance(data, dict) else data
    if not isinstance(actions, list) or not all(isinstance(a, dict) and 'tool' in a for a in actions):
        raise ValueError('"actions" must be a list of {"tool": ...} objects')
    return actions[:6], [b.rstrip() + '\n' for b in LEAN_BLOCK.findall(text)]


def clip(text: str, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n] + f' …[{len(text)-n} chars cut]'


class GolfPipeline(CorePipeline):
    """`rma reduce --mode golf`; shares state.json, scoring and export with `--mode rma`."""

    def __init__(self, root: Path, verifier, backend, *, model, agents=3, sessions=2, turns=16,
                 context_tokens=40000, compile_jobs=4, timeout_factor=3.0, timeout_floor=300,
                 knowledge=None, playbook=None, memory=None, loo=False, stagger=600, foci=None, fill_n=3, limit_wait=6*3600):
        super().__init__(root, verifier, backend, model=model, context_budget=context_tokens, rounds=1,
                         compile_jobs=compile_jobs, timeout_factor=timeout_factor, timeout_floor=timeout_floor,
                         knowledge=knowledge, playbook=playbook)
        self.agents, self.sessions, self.turns = max(1, agents), max(1, sessions), max(1, turns)
        self.context_tokens = int(context_tokens)
        # memory: a GolfMemory (rma/reduction/memory.py) read at the start of every problem and written by every
        # measure, note and promotion; loo: leave-one-out replay (no own-theorem memory or lessons).
        self.memory, self.loo = memory, loo
        self.stagger = float(stagger or 0)
        # foci: explicit focus names per agent (FOCUS_NAMES), cycled; None chooses them by remaining points.
        # fill_n: alternatives each `fill` helper proposes for its hole.
        unknown = [f for f in (foci or ()) if f not in FOCUS_NAMES]
        if unknown:
            raise ValueError(f'unknown golf focus {unknown}; choose from {sorted(FOCUS_NAMES)}')
        self.foci, self.fill_n = list(foci or ()), max(1, int(fill_n))
        self.limit_wait = float(limit_wait)       # seconds one call may wait out a subscription limit
        self.limit_poll = 300

    # ------------------------------------------------------------------ the per-problem run
    def problem(self, pid: str, entry: dict, initial: str, *, official=None, resume=False, max_rounds=None,
                deadline=None):
        folder = self.root/'problems'/pid; (folder/'golf').mkdir(parents=True, exist_ok=True)
        statefile = folder/'state.json'
        backend = self.dispatch(pid)
        lock = threading.RLock()

        # Versions: the measurement toolchain (pin) and the other local listed ones (checkable).
        versions, local = listed_versions(entry), self.local_versions(entry)
        if not versions:
            versions = [local[0] if local and local[0] else 'local']; local = [versions[0]] + local[1:]
        want = getattr(self, 'measure_versions', {}).get(pid)
        if want is None:
            pin = 0
        elif want in local and want in versions:
            pin = local.index(want)
        else:
            raise ValueError(f'{pid}: --measure-version {want} is not a configured, listed toolchain')
        checkable = [i for i, v in enumerate(local) if i != pin and v in versions]
        unverified = [v for v in versions if v not in local]
        timing = {'baseline_seconds': None}

        def limit():
            base = timing['baseline_seconds']
            if not base:
                return None
            cap = getattr(self.verifier, 'timeout', None)
            derived = max(self.timeout_floor, self.timeout_factor*float(base))
            return min(float(cap), derived) if cap else derived

        def compile(body, **kw):
            kw.setdefault('version', pin)
            if limit() and accepts(self.verifier, 'timeout'):
                kw.setdefault('timeout', limit())
            if not accepts(self.verifier, 'messages'):
                kw.pop('messages', None)
            if not accepts(self.verifier, 'probe'):
                kw.pop('probe', None)
            m = self.verifier.verify(entry, body, **kw)
            if not m.tokens_arena:
                m.tokens_arena = arena_tokens(body)
            return m

        # Baseline or resume: the same state.json fields as --mode rma, so export and resume interoperate.
        initial_body = proof_body(entry['statement'], initial)
        if statefile.exists():
            if not resume:
                raise ValueError(f'{pid} exists; use --resume')
            state = json.loads(statefile.read_text())
            if state['initial_hash'] != digest(initial_body):
                raise ValueError('Resume baseline changed')
            baseline, best = Measurement(**state['baseline']), Measurement(**state['best'])
            bestbody = state['best_body']
            check = compile(bestbody, measure=False)
            if not check.valid or check.proof_sha256 != best.proof_sha256:
                raise ValueError('Saved best proof failed resume integrity verification')
            timing['baseline_seconds'] = state.get('baseline_seconds') or baseline.seconds or None
            state['stop_reason'] = None
        else:
            baseline = compile(initial_body)
            atomic_json(folder/'baseline.measurement.json', baseline.summary())
            (folder/'baseline.log').write_text(baseline.log)
            if not baseline.valid:
                raise ValueError(f'Baseline does not compile for {pid}; see log')
            timing['baseline_seconds'] = baseline.seconds or None
            bestbody, best = initial_body, baseline
            state = {'mode': 'golf', 'initial_hash': digest(initial_body), 'baseline': asdict(baseline),
                     'best_body': bestbody, 'best': asdict(best), 'round': 0, 'seen': [digest(bestbody)],
                     'history': [], 'attempts': [], 'stop_reason': None, 'pool': [],
                     'baseline_seconds': timing['baseline_seconds']}
        if 'baseline_versions' not in state:
            state['baseline_versions'] = [local[pin]] + [local[i] for i in checkable
                                                         if compile(initial_body, measure=False, version=i).valid]
        ref_tokens = int(entry.get('proof_length') or 0) or baseline.tokens_arena
        if official:
            ref_hb, basis = parse_official(official)['ref_heartbeats'], 'official reference row'
        else:
            if 'reference_heartbeats' not in state:
                try:
                    original = compile(proof_body(entry['statement'], entry['src']))
                    state['reference_heartbeats'] = original.heartbeats if original.valid else None
                except ValueError:
                    state['reference_heartbeats'] = None
            ref_hb, basis = state['reference_heartbeats'], 'original proof measured locally'
        if not ref_hb:
            raise ValueError(f'No reference heartbeat count for {pid}: the problem score is undefined')
        golf = state.setdefault('golf', {'notes': [], 'sessions': {}, 'measured': {}})
        cur = {'body': bestbody, 'm': best}

        def axes(m, passed=None):
            return problem_score(tokens=m.tokens_arena, heartbeats=m.heartbeats, ref_tokens=ref_tokens,
                                 ref_heartbeats=ref_hb, listed=len(versions),
                                 passed=len(versions)-len(unverified) if passed is None else passed)

        def scores():
            improved = digest(cur['body']) != state['initial_hash']
            ok_base = len([v for v in versions if v in state['baseline_versions']])
            ok_best = len([v for v in versions if v in local]) if improved else ok_base
            bounds = lambda m, ok: {'lower': axes(m, ok).as_dict(), 'upper': axes(m, ok+len(unverified)).as_dict()}
            return {'baseline': bounds(baseline, ok_base), 'best': bounds(cur['m'], ok_best),
                    'listed_versions': versions, 'verified_versions': [v for v in versions if v in local],
                    'unverified_versions': unverified, 'ref_tokens': ref_tokens, 'ref_heartbeats': ref_hb,
                    'reference_basis': basis}

        def checkpoint():
            with lock:
                state.update(best_body=cur['body'], best=asdict(cur['m']), score=scores())
                atomic_json(statefile, state)

        # What the agents compare is the score with every listed version passing: a promoted proof passed
        # every local one (the gate) and versions without a local tree are the same unknown for every
        # candidate, so counting them as failed would only shift all numbers (08 read 69.3 vs 77.7 served).
        def golf_score(m):
            return axes(m, len(versions)).score

        def best_score():
            return golf_score(cur['m'])

        checkpoint()
        rate_tok, rate_hb = 100/(3*ref_tokens), 10000/(3*ref_hb)
        foci = ([FOCI[FOCUS_NAMES[self.foci[k % len(self.foci)]]] for k in range(self.agents)] if self.foci else
                foci_for(self.agents, 100/3*best.tokens_arena/ref_tokens, 100/3*best.heartbeats/ref_hb))
        foci = [f.replace('{target}', str(int(0.75*best.tokens_arena))) for f in foci]
        mem, name, source = self.memory, entry['name'], f'{self.root.name}/{pid}'

        def score_of(L, H):
            return problem_score(tokens=L, heartbeats=H, ref_tokens=ref_tokens, ref_heartbeats=ref_hb,
                                 listed=len(versions), passed=len(versions)).score
        problem_text = (
            f'PROBLEM {pid}: `{entry["name"]}` in {entry.get("file_path") or "(PutnamBench row)"} '
            f'(corpus {entry["source"]}).\n'
            f'Listed Lean versions: {", ".join(versions)}; measured on {local[pin]}; other local trees: '
            f'{[local[i] for i in checkable] or "none"}; no local tree (unchecked): {unverified or "none"}.\n'
            f'Score = (100*(1-L/{ref_tokens}) + 100*(1-H/{ref_hb}) + zero-shot%)/3. Exchange rate: 1 token = '
            f'{rate_tok:.4f} points, 100 heartbeats = {rate_hb:.4f} points; losing one listed version costs '
            f'{100/(3*len(versions)):.2f} points.\n'
            f'Statement (fixed):\n```lean\n{entry["statement"]}\n```\n'
            f'Original proof ({ref_tokens} tokens, {ref_hb} heartbeats), for reference:\n```lean\n'
            f'{clip(proof_body(entry["statement"], entry["src"]), 6000)}```\n')
        if mem:
            # Frozen for the whole problem so the system prompt stays byte-identical (cached) across turns.
            problem_text += '\n' + mem.render(name, cur['body'], score_of, loo=self.loo) + '\n'
        if self.knowledge:
            from .knowledge import render as render_knowledge
            problem_text += '\nWorked examples from OTHER problems:\n' + render_knowledge(self.knowledge, entry,
                                                                                         current=cur['body'])

        def best_text():
            m = cur['m']
            return (f'CURRENT BEST (promoted; L={m.tokens_arena}, H={m.heartbeats}, score {best_score():.3f}):\n'
                    f'```lean\n{cur["body"].rstrip()}\n```\n')

        stop = {'reason': None}
        measured = golf['measured']          # digest -> short result, shared by all agents of the problem
        if mem and not self.loo:
            # Earlier runs' results answer a repeated measure for free -- except a valid body that beats the
            # current best, which must be measured (and gated) again to be promoted.
            for key, line in mem.seed(name, score_of).items():
                t = None if key in measured else line
                if t and not (t.startswith('ok') and float(t.split('score ')[1].split()[0]) > best_score() + 1e-9):
                    measured[key] = t

        # ------------------------------------------------------------------ tools
        def resolve(ref, blocks):
            if ref in (None, 'best', 'current'):
                return cur['body']
            ref = str(ref)
            if re.fullmatch(r'@\d+', ref):
                k = int(ref[1:])
                if not 1 <= k <= len(blocks):
                    raise ValueError(f'{ref} does not name one of the {len(blocks)} lean blocks')
                return blocks[k-1]
            return ref

        def promote(body, m, agent, plan=''):
            """Gate (every other local listed version compiles) then make `body` the problem's best."""
            fails = []
            jobs = [(i, body) for i in checkable]
            if jobs:
                with ThreadPoolExecutor(max_workers=min(self.compile_jobs, len(jobs))) as pool:
                    checks = list(pool.map(lambda j: (j[0], compile(j[1], measure=False, version=j[0])), jobs))
                fails = [local[i] for i, c in checks if not c.valid]
            if fails:
                return f'NOT promoted: fails on {fails}'
            with lock:
                if golf_score(m) <= best_score() + 1e-9:
                    return 'NOT promoted: another agent promoted a better proof meanwhile'
                before = best_score()
                old = {'body': cur['body'], 'LH': [cur['m'].tokens_arena, cur['m'].heartbeats]}
                cur['body'], cur['m'] = body, m
                state['seen'].append(digest(body))
                state['attempts'].append({'tag': f'golf-{agent}-{len(state["attempts"])}', 'unit': UNIT,
                                          'status': 'promoted', 'score': golf_score(m), 'from': before,
                                          'tokens': m.tokens_arena, 'heartbeats': m.heartbeats,
                                          'at': time.time()})
                checkpoint()
            if mem:
                mem.add_win(name, old['body'], body, before_LH=old['LH'], after_LH=[m.tokens_arena, m.heartbeats],
                            gain=golf_score(m) - before, plan=plan, source=f'{source}/agent {agent}')
            return f'PROMOTED (score {before:.3f} -> {golf_score(m):.3f}; all {len(checkable)+1} local versions ok)'

        def measure_tool(body, agent, plan=''):
            key = digest(body)
            if key in measured:
                return 'already measured: ' + measured[key]
            m = compile(body, messages=True)
            if not m.valid:
                errs = annotate(declaration(entry, body), m.errors) if m.errors else clip(m.log[-1500:], 1500)
                out = f'FAILED ({"timeout" if m.timed_out else "does not compile"}):\n{clip(errs, 2400)}'
            else:
                s, b = golf_score(m), best_score()
                lines = len(declaration(entry, body).splitlines())   # rel_line counts from the statement
                own = [w['message'] for w in m.warnings if 1 <= w.get('rel_line', 0) <= lines]   # this body's only
                out = (f'ok L={m.tokens_arena} H={m.heartbeats} score {s:.3f} ({s-b:+.3f} vs best)'
                       + (f'; warnings: {clip("; ".join(own[:5]), 800)}' if own else ''))
                if s > b + 1e-9:
                    out += '\n' + promote(body, m, agent, plan)
            with lock:
                measured[key] = clip(out.splitlines()[0], 300)
            if mem and not m.timed_out:          # a timeout says nothing about the body; do not store it
                mem.add_tried(name, body, ok=m.valid, heartbeats=m.heartbeats if m.valid else None,
                              error=None if m.valid else (out.splitlines()[1:2] or [''])[0], source=f'{source}/agent {agent}')
            return out

        def probe_tool(body, heartbeats):
            m = compile(body, measure=bool(heartbeats), messages=True, probe=True)
            lines = len(declaration(entry, body).splitlines())   # rel_line counts from the statement
            infos = [f'line {x["rel_line"]}: {x["text"]}' for x in m.messages if x['severity'] == 'information'
                     and 1 <= x['rel_line'] <= lines and not x['text'].startswith('Used ')]
            errs = [f'line {x["rel_line"]}: {x["text"]}' for x in m.messages if x['severity'] == 'error'
                    and 1 <= x['rel_line'] <= lines]
            head = (f'heartbeats {m.heartbeats}; ' if heartbeats else '') + ('timeout; ' if m.timed_out else '')
            return clip(head + 'errors:\n' + ('\n'.join(errs) or 'none') + '\ninfo:\n' + ('\n'.join(infos) or 'none'),
                        5000)

        def versions_tool(body):
            if not checkable:
                return 'no other local listed version'
            with ThreadPoolExecutor(max_workers=min(self.compile_jobs, len(checkable))) as pool:
                checks = list(pool.map(lambda i: (i, compile(body, measure=False, version=i)), checkable))
            return '\n'.join(f'{local[i]}: ' + ('ok' if c.valid else 'FAIL ' + clip(
                '; '.join(e['message'] for e in c.errors[:2]) or c.log[-400:], 700)) for i, c in checks)

        repo = self.verifier.repos[entry['source']][pin]

        def inside(path):
            p = (repo/(path or '.')).resolve()
            if not (p == repo or p.is_relative_to(repo)):
                raise ValueError('path escapes the source tree')
            return p

        def grep_tool(pattern, path):
            target = inside(path)
            argv = ['grep', '-rnE', '--include=*.lean', '--exclude-dir=build', '--exclude-dir=.git', '-m', '20',
                    pattern, str(target)]
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired:
                return 'grep timed out (narrow the path)'
            lines = [clip(l.replace(str(repo)+'/', ''), 240) for l in p.stdout.splitlines()]
            return '\n'.join(lines[:60]) + (f'\n… {len(lines)-60} more hits' if len(lines) > 60 else '') or 'no hits'

        def read_tool(path, start, end, rev):
            start = max(1, int(start or 1)); end = min(int(end or start+120), start+199)
            if rev:
                p = subprocess.run(['git', '-C', str(repo), 'show', f'{rev}:{path}'], capture_output=True,
                                   text=True, timeout=60)
                if p.returncode:
                    return clip(p.stderr, 400)
                text = p.stdout
            else:
                text = inside(path).read_text(errors='replace')
            lines = text.splitlines()
            return '\n'.join(f'{i:>5}| {lines[i-1]}' for i in range(start, min(end, len(lines))+1)) or 'empty range'

        def history_tool(pattern, path, sub):
            where = inside(sub) if sub else repo
            argv = ['git', '-C', str(where), 'log', '--oneline', '-n', '20', '-S', pattern] + (['--', path] if path else [])
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                return 'git log timed out (give a path)'
            return clip(p.stdout or p.stderr or 'no commits', 3000)

        HOLE = re.compile(r'\bsorry\b')
        HELPER = ('You are a helper of a Lean 4 proof golfer. You close ONE goal of a proof skeleton for the best '
                  f'score: 1 token costs {rate_tok:.4f} points and 100 heartbeats cost {rate_hb:.4f} points, so prefer '
                  'short closers that elaborate cheaply (a named lemma or term over `grind`/`aesop`/`simp_all` when '
                  'the trade pays). Reply with up to {n} alternative tactic scripts, shortest first, each in its own '
                  '```lean block and nothing else of substance. A script replaces the hole exactly where it stands '
                  '(it may span several lines; do not indent the first line). No sorry/admit/native_decide/search '
                  'tactics (exact?, simp?, ...). Only the theorem\'s file context and imports exist.\n\n')

        def fill_tool(body, agent, plan=''):
            body = body.strip()
            spots = [m.start() for m in HOLE.finditer(body)]
            if not spots:
                return 'rejected: no tactic `sorry` hole in the body'
            if len(spots) > 4:
                return f'rejected: {len(spots)} holes; at most 4'
            # Goal of hole k: compile with hole k as `done` (the others stay `sorry`); its "unsolved goals"
            # error lists every goal open at that point, and the FIRST one is what `sorry` there would close.
            # One compile per hole: after a failed `done` Lean admits all open goals, so later holes see none.
            head = len(declaration(entry, body)) - len(body) - 1
            text = declaration(entry, body)
            lines_at = [text[:head + pos].count('\n') + 1 for pos in spots]
            def goal_of(k):
                b = body[:spots[k]] + 'done' + body[spots[k]+5:]
                m = compile(b, measure=False, messages=True, probe=True)
                errs = [x for x in m.messages if x['severity'] == 'error' and x['rel_line'] <= lines_at[k]]
                if m.timed_out:
                    return k, None, ['timeout']
                here = [x for x in errs if x['rel_line'] == lines_at[k] and 'unsolved goals' in x['text']]
                stray = [f'line {x["rel_line"]}: {clip(x["text"], 400)}' for x in errs if x not in here]
                g = here[0]['text'].split('unsolved goals', 1)[1].strip() if here else None
                return k, (re.split(r'\n\n(?=case |\S+ ?:|⊢)', g)[0] if g else None), stray
            with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(spots)))) as pool:
                found = list(pool.map(goal_of, range(len(spots))))
            goals = {k: g for k, g, _ in found if g}
            stray = sorted({e for _, _, es in found for e in es})
            if stray:
                return 'skeleton does not elaborate outside its holes:\n' + '\n'.join(stray[:6])
            def marked(k):
                out, last = [], 0
                for j, pos in enumerate(spots):
                    out.append(body[last:pos] + (f'«HOLE {j+1}»' if j == k else 'sorry')); last = pos + 5
                return ''.join(out) + body[last:]
            def place(text, pos, closer):
                """`text` with the `sorry` at `pos` replaced by `closer`, later lines indented to the hole's column."""
                col = pos - (text.rfind('\n', 0, pos) + 1)
                lines = closer.strip('\n').splitlines() or ['done']
                return text[:pos] + lines[0] + ''.join('\n' + ' '*col + l for l in lines[1:]) + text[pos+5:]
            def helper(k):
                if k not in goals:
                    return k, []              # the hole has no goal left: `sorry` there is dead code
                prompt = (f'SKELETON (your hole is «HOLE {k+1}»; other holes stay sorry):\n```lean\n{marked(k)}\n```\n'
                          f'GOAL at «HOLE {k+1}»:\n```\n{clip(goals[k], 4000)}\n```\n')
                reply = call(HELPER.replace('{n}', str(self.fill_n)) + problem_text, prompt)
                return k, [b.strip() for b in LEAN_BLOCK.findall(reply or '') if b.strip()][:self.fill_n]
            with ThreadPoolExecutor(max_workers=len(spots)) as pool:
                proposals = dict(pool.map(helper, range(len(spots))))
            # Each hole on its own: a candidate passes when the skeleton (other holes still sorry) has no error.
            chosen, report = {}, []
            for k in range(len(spots)):
                if k not in goals:                   # `done` succeeded there: nothing left to prove
                    chosen[k] = 'skip'; report.append(f'hole {k+1}: no goal there (filled with skip)'); continue
                cands = sorted(set(proposals.get(k, [])), key=arena_tokens)
                # Each candidate is measured in place (the other holes still sorry, the same for every candidate
                # of this hole), so the heartbeats compare closers of this hole on one footing.
                def ok(c):
                    try:
                        r = compile(place(body, spots[k], c), measure=True, messages=True, probe=True)
                    except ValueError as exc:
                        return c, str(exc), None
                    e = [x['text'] for x in r.messages if x['severity'] == 'error']
                    return c, (clip(e[0], 200) if e else ('timeout' if r.timed_out else None)), r.heartbeats
                with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(cands) or 1))) as pool:
                    tried = list(pool.map(ok, cands))
                good = [(c, h) for c, e, h in tried if e is None]
                # Best score, not fewest tokens: a closer 3 tokens longer that saves 600 heartbeats wins on 01.
                pick = max(good, key=lambda ch: score_of(arena_tokens(place(body, spots[k], ch[0])), ch[1] or 0)
                           if ch[1] else -arena_tokens(ch[0]), default=None)
                chosen[k] = pick[0] if pick else None
                report.append(f'hole {k+1}: goal {clip(goals[k], 300)!r}; ' + ('; '.join(
                    f'{"OK" if e is None else "fail"} {clip(c, 120)!r}' + (f' (H={h})' if e is None and h else '')
                    + ('' if e is None else f' ({e})') for c, e, h in tried) or 'helper proposed nothing'))
            filled = body
            for k in sorted(chosen, reverse=True):     # right to left keeps the earlier offsets valid
                if chosen[k] is not None:
                    filled = place(filled, spots[k], chosen[k])
            left = sum(1 for k in chosen if chosen[k] is None)
            tail = (f'{left} hole(s) still open; filled body so far:' if left else
                    'all holes filled; measure: ' + measure_tool(filled, agent, plan) + '\nfilled body:')
            return clip('\n'.join(report), 5000) + '\n' + tail + f'\n```lean\n{filled}\n```'

        def run_action(a, blocks, agent, plan=''):
            tool = a.get('tool')
            try:
                if tool == 'measure':
                    return measure_tool(resolve(a.get('body'), blocks), agent, plan)
                if tool == 'fill':
                    return fill_tool(resolve(a.get('body'), blocks), agent, plan)
                if tool == 'probe':
                    return probe_tool(resolve(a.get('body'), blocks), a.get('heartbeats'))
                if tool == 'versions':
                    return versions_tool(resolve(a.get('body'), blocks))
                if tool == 'grep':
                    return grep_tool(str(a['pattern']), a.get('path'))
                if tool == 'read':
                    return read_tool(str(a['file']), a.get('start'), a.get('end'), a.get('rev'))
                if tool == 'history':
                    return history_tool(str(a['pattern']), a.get('path'), a.get('repo'))
                if tool == 'note':
                    with lock:
                        golf['notes'].append(f'[agent {agent}] ' + clip(a.get('text', ''), 1500))
                    checkpoint()
                    if mem:
                        mem.add_note(name, clip(a.get('text', ''), 1500), source=f'{source}/agent {agent}')
                    return 'noted'
                if tool == 'done':
                    return 'session ended'
                return f'unknown tool {tool!r}'
            except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                return f'rejected: {clip(exc, 600)}'

        # ------------------------------------------------------------------ the agent loop
        playbook = playbook_for(name, mem.lessons() if mem else (), loo=self.loo)

        def prompt_for(agent, session, turn, transcript):
            notes = '\n'.join(golf['notes'][-40:]) or '(none yet)'
            system = BRIEF.replace('{playbook}', playbook) + '\n' + problem_text   # cached
            head = (f'{foci[agent]}\n'
                    f'\nNOTES (all agents, all sessions):\n{clip(notes, 12000)}\n\n' + best_text())
            tail = (f'\nThis is agent {agent}, session {session+1}/{self.sessions}, turn {turn+1}/{self.turns}. '
                    'Reply with a short plan, the ```json actions block, then the ```lean blocks.')
            room = self.context_tokens - count_tokens(system + head + tail)
            shown = []
            for k, t in enumerate(reversed(transcript)):
                full = f'--- turn {t["turn"]+1}: you asked\n{clip(t["reply"], 4000)}\n--- results\n{t["results"]}\n'
                short = f'--- turn {t["turn"]+1}: ' + '; '.join(clip(r, 160) for r in t['results'].split('\n[')[:6]) + '\n'
                piece = full if k < 3 else short
                need = count_tokens(piece)
                if need > room:
                    break
                shown.append(piece); room -= need
            return system, head + '\nTHIS SESSION SO FAR:\n' + (''.join(reversed(shown)) or '(first turn)\n') + tail

        try:
            takes_system = 'system' in inspect.signature(backend.__call__).parameters
        except (TypeError, ValueError):
            takes_system = False

        inflight = {'n': 0}
        # Staggered start: agent 0's first call writes the cached system prompt; the others wait for it (at
        # most `stagger` seconds) so they read that cache instead of each writing it again.
        warm = threading.Event()
        if not self.stagger or self.agents == 1:
            warm.set()

        def call(system, prompt):
            """One model call. A reservation the problem's cap refuses while OTHER agents' calls are in flight
            is retried once they settle (their holds are released down to the metered cost); the problem stops
            only when nothing is in flight and the cap still refuses."""
            attempt = waited = 0
            while attempt < 30:                  # at most ~10 minutes of waiting for other calls to settle
                with lock:
                    inflight['n'] += 1
                try:
                    return (backend(UNIT, prompt, system=system) if takes_system
                            else backend(UNIT, system + '\n' + prompt))
                except BudgetExceeded:
                    with lock:
                        others = inflight['n'] - 1
                    if not others or stop['reason']:
                        stop['reason'] = 'budget_exhausted'
                        return None
                except UsageLimitReached:
                    # The subscription is paused, not the problem: wait for the reset and send the SAME call
                    # again, so no turn is spent on an empty reply (run 4 lost 81 calls this way).
                    if waited >= self.limit_wait:
                        stop['reason'] = 'usage_limit'
                        return None
                    time.sleep(self.limit_poll); waited += max(self.limit_poll, 1)
                    continue
                except ModelRequestError as exc:
                    return f'(model call failed: {clip(exc, 300)})'
                finally:
                    with lock:
                        inflight['n'] -= 1
                attempt += 1
                time.sleep(20)
            stop['reason'] = 'budget_exhausted'
            return None

        def agent_run(agent):
            for session in range(self.sessions):
                key = f'a{agent}s{session}'
                info = golf['sessions'].setdefault(key, {'turns': 0, 'status': 'running'})
                if info['status'] == 'finished':
                    continue
                info['status'] = 'running'           # an interrupted or budget-stopped session resumes here
                path = folder/'golf'/f'{key}.jsonl'
                transcript = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
                for turn in range(len(transcript), self.turns):
                    if stop['reason'] or (deadline and time.time() > deadline):
                        info['status'] = 'interrupted' if not stop['reason'] else stop['reason']
                        checkpoint(); return
                    system, prompt = prompt_for(agent, session, turn, transcript)
                    if agent:
                        warm.wait(self.stagger)
                    reply = call(system, prompt)
                    warm.set()
                    if reply is None:                # the problem's budget cannot pay for another call
                        info['status'] = 'budget_exhausted'; checkpoint(); return
                    try:
                        actions, blocks = parse_reply(reply)
                        plan = reply.split('```json')[0].strip()
                        compiles = [a for a in actions if a.get('tool') in ('measure', 'probe', 'versions', 'fill')]
                        others = [a for a in actions if a not in compiles]
                        with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(compiles) or 1))) as pool:
                            outs = dict(zip(map(id, compiles), pool.map(lambda a: run_action(a, blocks, agent, plan), compiles)))
                        outs.update({id(a): run_action(a, blocks, agent, plan) for a in others})
                        results = '\n'.join(f'[{k+1}] {a.get("tool")}: {outs[id(a)]}' for k, a in enumerate(actions))
                        finished = any(a.get('tool') == 'done' for a in actions)
                    except (ValueError, json.JSONDecodeError) as exc:
                        results, finished = f'[1] could not read your reply: {clip(exc, 300)}', False
                    row = {'turn': turn, 'reply': reply, 'results': results, 'at': time.time(),
                           'best_score': best_score()}
                    transcript.append(row)
                    with path.open('a') as f:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    info['turns'] = turn + 1
                    checkpoint()
                    if finished:
                        break
                info['status'] = 'finished'; checkpoint()

        with ThreadPoolExecutor(max_workers=self.agents) as pool:
            def run(agent):
                try:
                    agent_run(agent)
                finally:
                    warm.set()                       # an agent 0 with nothing to do never blocks the others
            list(pool.map(run, range(self.agents)))
        state['stop_reason'] = stop['reason'] or ('deadline' if deadline and time.time() > deadline else 'sessions_done')
        state['round'] = state.get('round', 0) + 1
        checkpoint()
        if mem:
            turns = sum(v.get('turns', 0) for v in golf['sessions'].values())
            mem.add_report(name, f'Run {source}: {turns} turns, stop {state["stop_reason"]}; score '
                                 f'{golf_score(baseline):.3f} -> {best_score():.3f} (L/H {baseline.tokens_arena}/'
                                 f'{baseline.heartbeats} -> {cur["m"].tokens_arena}/{cur["m"].heartbeats}). Notes of the run:\n'
                                 + '\n'.join(golf['notes'][-12:]), source=f'{source} summary')
        return self.result(pid, entry, state, folder)
