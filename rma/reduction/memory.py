"""Golf memory: what every earlier run learned about a theorem, stored once and shown to every later run.

A golf run is stateless across runs unless something carries its knowledge forward. This store does, per
THEOREM NAME (so it survives new run directories, new start proofs and new models):

  * tried    -- every body ever measured, keyed by `digest(body)`: ok or not, tokens, heartbeats, the first
                error line, where it came from. A later run seeds its measure cache with it, so no agent pays
                a compile (or a turn) to rediscover a known result, and the best valid alternatives are shown.
  * notes    -- the agents' `note` texts (profiles, dead ends, ideas with numbers), deduplicated.
  * reports  -- longer write-ups: the final reports of earlier hand-golf agents and run summaries.
  * wins     -- every promotion: before/after body and the measured change, plus the plan text of the reply
                that produced it. Wins of OTHER theorems are what the playbook's worked examples are made of.

Files: <root>/problems/<slug>.json (one per theorem, written atomically under a per-theorem lock) and
<root>/lessons.jsonl (cross-theorem lessons, append-only). The store holds proof text, so it lives next to
the run data, never in the public repository.

`render(name, best)` is the part of a golf prompt built from the store: it goes in the CACHED system prompt
(frozen for the problem when it starts), so a large memory costs 0.1x input per turn.
"""
from __future__ import annotations
import difflib
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from .backend import atomic_json
from .knowledge import hunks
from .pipeline import digest
from .score import arena_tokens

_LOCKS: dict[str, threading.RLock] = {}
_GUARD = threading.Lock()


def slug(name: str) -> str:
    """A file name for theorem `name`: readable prefix + hash (names contain `'`, unicode, dots)."""
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', name)[:60]
    return f'{safe}-{hashlib.sha256(name.encode()).hexdigest()[:8]}'


def _clip(text, n):
    text = str(text)
    return text if len(text) <= n else text[:n] + ' …'


class GolfMemory:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root/'problems').mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ storage
    def path(self, name):
        return self.root/'problems'/f'{slug(name)}.json'

    def lock(self, name):
        with _GUARD:
            return _LOCKS.setdefault(str(self.path(name)), threading.RLock())

    def load(self, name) -> dict:
        p = self.path(name)
        if p.exists():
            return json.loads(p.read_text())
        return {'name': name, 'tried': {}, 'notes': [], 'reports': [], 'wins': []}

    def update(self, name, fn):
        """Read-modify-write one theorem's record under its lock."""
        with self.lock(name):
            rec = self.load(name)
            fn(rec)
            atomic_json(self.path(name), rec)
            return rec

    # ------------------------------------------------------------------ writers
    def add_tried(self, name, body, *, ok, heartbeats=None, error=None, source=''):
        key = digest(body)

        def put(rec):
            old = rec['tried'].get(key)
            row = {'body': body.strip(), 'ok': bool(ok), 'L': arena_tokens(body),
                   'H': heartbeats, 'error': _clip(error, 300) if error else None, 'source': source,
                   'at': time.time()}
            # A valid measurement beats a failure (a timeout or a missing tree may have failed it once).
            if old is None or (row['ok'] and not old['ok']) or (row['ok'] == old['ok'] and (row['H'] or 0) < (old['H'] or 1e18)):
                rec['tried'][key] = row
        return self.update(name, put)

    def add_tried_many(self, name, rows):
        """rows: dicts with body, ok, heartbeats, error, source -- one write for the whole batch. Lengths are
        always recounted with the Arena lexer, so rows from other tools are on one scale."""
        def put(rec):
            for r in rows:
                key = digest(r['body'])
                old = rec['tried'].get(key)
                row = {'body': r['body'].strip(), 'ok': bool(r['ok']), 'L': arena_tokens(r['body']),
                       'H': r.get('heartbeats'), 'error': _clip(r['error'], 300) if r.get('error') else None,
                       'source': r.get('source', ''), 'at': r.get('at') or time.time()}
                if old is None or (row['ok'] and not old['ok']) or (
                        row['ok'] == old['ok'] and (row['H'] or 0) < (old['H'] or 1e18)):
                    rec['tried'][key] = row
        return self.update(name, put)

    def add_note(self, name, text, source=''):
        text = str(text).strip()

        def put(rec):
            if text and all(n['text'] != text for n in rec['notes']):
                rec['notes'].append({'text': text, 'source': source, 'at': time.time()})
        return self.update(name, put)

    def add_report(self, name, text, source=''):
        def put(rec):
            if all(r['source'] != source for r in rec['reports']):
                rec['reports'].append({'text': str(text).strip(), 'source': source, 'at': time.time()})
        return self.update(name, put)

    def add_win(self, name, before, after, *, before_LH, after_LH, gain, plan='', source=''):
        def put(rec):
            if all(digest(w['after']) != digest(after) for w in rec['wins']):
                rec['wins'].append({'before': before.strip(), 'after': after.strip(), 'before_LH': before_LH,
                                    'after_LH': after_LH, 'gain': round(float(gain), 4),
                                    'plan': _clip(plan, 1500), 'source': source, 'at': time.time()})
        return self.update(name, put)

    def add_lesson(self, text, sources, evidence=''):
        p = self.root/'lessons.jsonl'
        have = {json.loads(l)['text'] for l in p.read_text().splitlines()} if p.exists() else set()
        if text not in have:
            with p.open('a') as f:
                f.write(json.dumps({'text': text, 'sources': list(sources), 'evidence': evidence,
                                    'at': time.time()}, ensure_ascii=False) + '\n')

    # ------------------------------------------------------------------ readers
    def lessons(self):
        p = self.root/'lessons.jsonl'
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

    def all_records(self):
        return [json.loads(p.read_text()) for p in sorted((self.root/'problems').glob('*.json'))]

    def seed(self, name, score_of):
        """The measure-cache lines for theorem `name` from earlier runs: digest -> one result line.
        `score_of(L, H)` is the current run's golf score, so old results read on today's scale."""
        out = {}
        for key, t in self.load(name)['tried'].items():
            if t['ok'] and t['H']:
                out[key] = (f'ok L={t["L"]} H={t["H"]} score {score_of(t["L"], t["H"]):.3f} '
                            f'(measured in an earlier run: {t["source"]})')
            elif not t['ok']:
                out[key] = f'FAILED in an earlier run ({t["source"]}): {t["error"] or "does not compile"}'
        return out

    def render(self, name, best_body, score_of, *, alternatives=6, notes=40, reports=6, report_chars=2500,
               examples=8, loo=False) -> str:
        """The MEMORY section of theorem `name`'s golf prompt."""
        rec = self.load(name)
        best_key = digest(best_body)
        parts = []
        if not loo:
            ok = [(score_of(t['L'], t['H']), t) for k, t in rec['tried'].items()
                  if t['ok'] and t['H'] and k != best_key]
            ok.sort(key=lambda x: -x[0])
            shapes = []
            for s, t in ok:                     # distinct proof SHAPES: skip near-duplicates of a shown body
                if any(difflib.SequenceMatcher(None, t['body'], u['body'], autojunk=False).ratio() > 0.9
                       for _, u in shapes):
                    continue
                shapes.append((s, t))
                if len(shapes) >= alternatives:
                    break
            n_ok = sum(1 for t in rec['tried'].values() if t['ok'])
            n_fail = len(rec['tried']) - n_ok
            parts.append(f'MEMORY of this theorem from earlier runs: {len(rec["tried"])} bodies already measured '
                         f'({n_ok} compiled, {n_fail} failed); measuring one of them again returns the stored '
                         'result without compiling. Do not spend turns rediscovering them.')
            if shapes:
                parts.append('Best measured ALTERNATIVES to the current best (score on this run\'s scale):')
                for s, t in shapes:
                    parts.append(f'- score {s:.3f}, L={t["L"]} H={t["H"]} ({t["source"]}):\n```lean\n'
                                 f'{_clip(t["body"], 2500)}\n```')
            if rec['wins']:
                parts.append('Earlier promotions on this theorem (what moved it):')
                for w in rec['wins'][-6:]:
                    parts.append(f'- {w["source"]}: L/H {w["before_LH"]} -> {w["after_LH"]} ({w["gain"]:+.3f}). '
                                 + (f'Plan: {_clip(w["plan"], 400)}' if w['plan'] else ''))
            if rec['notes']:
                parts.append('Notes from earlier runs (profiles, dead ends, ideas with numbers):')
                parts += ['- ' + _clip(n['text'], 600) for n in rec['notes'][-notes:]]
            for r in rec['reports'][-reports:]:
                parts.append(f'Report of an earlier agent ({r["source"]}):\n{_clip(r["text"], report_chars)}')
        # Worked examples: the biggest wins on OTHER theorems, as before/after hunks.
        wins = [(w['gain'], other['name'], w) for other in self.all_records() if other['name'] != name
                for w in other['wins'] if w['gain'] > 0.05]
        wins.sort(key=lambda x: -x[0])
        if wins:
            parts.append('Worked examples from OTHER theorems (biggest measured wins):')
            for g, other, w in wins[:examples]:
                hs = hunks(w['before'], w['after'], limit=2, width=8)
                txt = '\n'.join(f'before:\n{h["before"]}\nafter:\n{h["after"]}' for h in hs)
                parts.append(f'- `{other}` {g:+.2f} points, L/H {w["before_LH"]} -> {w["after_LH"]}:\n```\n{txt}\n```')
        return '\n'.join(parts)
