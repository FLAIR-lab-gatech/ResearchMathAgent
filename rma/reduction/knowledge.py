"""Cross-track knowledge pack: what the closed-source track learned, made usable by another model.

`build()` distils three closed-track sources into one JSON pack:
  * worked examples: for every benchmark row, the original proof vs the closed track's best proof, reduced to
    a few before/after hunks plus the measured length/heartbeat effect;
  * lessons: the closed runs' playbook rows (kernel-verified moves and recurring failures), keyed by THEOREM
    NAME rather than run-local ids;
  * the strategy bank (strategies.BANK), its examples tagged with the row they come from.

`render(pack, name)` is what a reduction of row `name` is shown. It is CROSS-ROW ONLY: every example, lesson
and strategy example that comes from `name` itself is withheld, so another track never sees this row's own
closed-track solution -- only how other rows were reduced. That is the line between reusing knowledge and
copying an answer.
"""
from __future__ import annotations
import difflib
import json
import re
from pathlib import Path
from .lean import strip_comments
from .playbook import vocabulary
from .score import arena_tokens

# The strategy bank and the literature doc number rows by benchmark order (01..15).
_ROW_REF = re.compile(r'^\s*(\d{2})\b')


def proof_part(declaration: str) -> str:
    """The proof body after the statement's `:=` (the Arena length counts only this)."""
    at = declaration.find(':= by')
    return declaration[at+3:] if at >= 0 else declaration.split(':=', 1)[-1]


def hunks(before: str, after: str, *, limit=4, width=14) -> list[dict]:
    """The largest changed regions, each at most `width` lines a side, comments stripped."""
    a = [l for l in strip_comments(before).splitlines() if l.strip()]
    b = [l for l in strip_comments(after).splitlines() if l.strip()]
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != 'equal']
    ops.sort(key=lambda op: -((op[2]-op[1]) + (op[4]-op[3])))
    out = []
    for _, i1, i2, j1, j2 in ops[:limit]:
        out.append({'before': '\n'.join(a[i1:i1+width]) + ('\n  …' if i2-i1 > width else ''),
                    'after': '\n'.join(b[j1:j1+width]) + ('\n  …' if j2-j1 > width else '')})
    return out


def official_rows(poll_text: str) -> dict:
    """Per-row official counts from a results poll: name prefix -> (len, ref_len, hb, ref_hb)."""
    rows = {}
    pat = re.compile(r'^\s+(\S.{0,58}?)\s+score=.*?len=.*?\(([\d,]+)\s*of\s*([\d,]+)\).*?hb=.*?\(([\d,]+)\s*of\s*([\d,]+)\)')
    for line in poll_text.splitlines():
        m = pat.match(line)
        if m:
            n = lambda s: int(s.replace(',', ''))
            rows[m.group(1).strip()] = (n(m.group(2)), n(m.group(3)), n(m.group(4)), n(m.group(5)))
    return rows


def literature_ids(text: str, entries: list[dict]) -> dict:
    """The literature doc / strategy bank number rows by THEIR OWN manifest, not benchmark order: map each
    `| 03 | strata | 222 → 84 …` table row to the benchmark entry with that corpus and reference length."""
    out = {}
    for m in re.finditer(r'(?m)^\|\s*(\d{2})\s*\|\s*(\w+)\s*\|\s*(\d+)\s*→', text):
        rid, corpus, length = m.group(1), m.group(2), int(m.group(3))
        same = [e for e in entries if e['source'] == corpus]
        hits = [e for e in same if int(e.get('proof_length') or 0) == length] or \
               [e for e in same if abs(int(e.get('proof_length') or 0) - length) <= 2]
        if len(hits) == 1:
            out[rid] = hits[0]['name']
    return out


def example_row(example: str, ids: dict, entries: list[dict]) -> str | None:
    """Which benchmark row a strategy example comes from: a name fragment in the text, else its row number."""
    for e in entries:
        tail = e['name'].split('.')
        for k in (3, 2):
            frag = '.'.join(tail[-k:]) if len(tail) >= k else None
            if frag and frag in example:
                return e['name']
        if e['name'] in example:
            return e['name']
    m = _ROW_REF.match(example)
    return ids.get(m.group(1)) if m else None


def build(benchmark: Path, closed_best: Path, *, playbooks=(), poll: Path | None = None, literature: Path | None = None,
          source='closed-source track'):
    from .strategies import BANK
    entries = [json.loads(l) for l in Path(benchmark).read_text().splitlines() if l.strip()]
    order = {f'{i:02}': e['name'] for i, e in enumerate(entries, 1)}
    best = {r['name']: r['proof'] for r in map(json.loads, Path(closed_best).read_text().splitlines()) if r}
    official = official_rows(Path(poll).read_text()) if poll else {}
    examples = []
    for e in entries:
        if e['name'] not in best:
            continue
        before, after = proof_part(e['src']), proof_part(best[e['name']])
        counts = next((v for k, v in official.items() if e['name'].startswith(k) or k.startswith(e['name'][:40])), None)
        dropped = vocabulary(before) - vocabulary(after); introduced = vocabulary(after) - vocabulary(before)
        examples.append({'name': e['name'], 'corpus': e['source'],
                         'length': [arena_tokens(before), arena_tokens(after)],
                         'heartbeats': [counts[3], counts[2]] if counts else None,
                         'dropped': [w for w, _ in dropped.most_common(8)],
                         'introduced': [w for w, _ in introduced.most_common(8)],
                         'hunks': hunks(before, after)})
    lessons = []
    for path in playbooks:
        for line in Path(path).read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            row['name'] = order.get(str(row.get('id')), str(row.get('id')))
            lessons.append(row)
    ids = literature_ids(Path(literature).read_text(), entries) if literature else {}
    strategies = [dict(s, example_row=example_row(s['example'], ids, entries)) for s in BANK]
    return {'source': source, 'closed_best': str(closed_best), 'examples': examples, 'lessons': lessons,
            'strategies': strategies}


def strategy_for(pack: dict | None, strategy: dict, name: str) -> dict:
    """A strategy as row `name` may see it: an example taken from `name` itself is withheld."""
    tagged = next((s for s in (pack or {}).get('strategies', []) if s['id'] == strategy['id']), None)
    row = tagged.get('example_row') if tagged else None
    if row == name:
        return dict(strategy, example='(example withheld: it comes from this very problem)')
    return strategy


def render(pack: dict, entry: dict, *, current: str = '', examples=3, lessons=8, max_chars=7000) -> str:
    """Cross-row knowledge for one row: worked examples from OTHER rows (same corpus first, then the most
    similar tactic vocabulary), then other rows' playbook lessons. Never this row's own solution."""
    name = entry['name']
    others = [x for x in pack.get('examples', []) if x['name'] != name]
    have = vocabulary(current or proof_part(entry.get('src', '')))

    def rank(x):
        overlap = sum(min(have[w], 1) for w in x['dropped'])
        gain = 1 - x['length'][1]/max(1, x['length'][0])
        return (x['corpus'] == entry.get('source'), overlap, gain)
    lines = [f"Knowledge from the {pack.get('source', 'other track')} on OTHER benchmark problems "
             '(how their reference proofs were reduced; patterns only -- never copy, adapt only where sound here):']
    for x in sorted(others, key=rank, reverse=True)[:examples]:
        hb = (f", heartbeats {x['heartbeats'][0]:,} -> {x['heartbeats'][1]:,}" if x.get('heartbeats') else '')
        lines.append(f"\n## {x['name']} ({x['corpus']}): length {x['length'][0]} -> {x['length'][1]}{hb}")
        lines.append(f"dropped: {', '.join(x['dropped']) or 'none'} | introduced: {', '.join(x['introduced']) or 'none'}")
        for h in x['hunks'][:2]:
            lines.append('before:\n' + h['before'] + '\nafter:\n' + h['after'])
    rows = [r for r in pack.get('lessons', []) if r.get('name') != name]
    wins = sorted((r for r in rows if r.get('outcome') == 'promoted'), key=lambda r: -(r.get('points') or 0))
    fails = [r for r in rows if r.get('outcome') and r.get('outcome') != 'promoted' and r.get('reason')]
    if wins or fails:
        lines.append('\nMoves verified or refuted on other problems:')
        for r in wins[:lessons]:
            lines.append(f"- PROMOTED {r.get('kind')} on {r['name'][:40]}: dropped {', '.join(r.get('dropped') or []) or '-'}; "
                         f"introduced {', '.join(r.get('introduced') or []) or '-'}")
        for r in fails[:max(1, lessons//2)]:
            lines.append(f"- FAILED {r.get('kind')} on {r['name'][:40]}: {r['reason'][:140]}")
    text = '\n'.join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + '\n…'


def load(path: Path | None) -> dict | None:
    return json.loads(Path(path).read_text()) if path else None
