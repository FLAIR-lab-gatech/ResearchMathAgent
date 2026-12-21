"""`rma reduce --mode golf`: tool-using golf agents driven by the harness."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from rma.reduction.backend import BudgetExceeded
from rma.reduction.cli_backend import billable_usage
from rma.reduction.golf import FOCI, GolfPipeline, foci_for, parse_reply, playbook_for
from rma.reduction.lean import Measurement, declaration, extract_body
from rma.reduction.score import arena_tokens

ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
         'src': 'theorem demo : True := by\n  have h : True := True.intro\n  exact h\n',
         'version_info': [['v4.32.0', 'v4.31.0']]}
START = 'by\n  have h : True := True.intro\n  exact h\n'


class Verifier:
    """Two local trees (v4.32.0 measured, v4.31.0 checked). `fail` never compiles; `new` fails on v4.31.0;
    a probe reports a `Try this:` suggestion; heartbeats are 10 per token."""
    def __init__(self, root):
        self.repos = {'demo': [root/'a', root/'b']}
        for d, v in zip(self.repos['demo'], ('v4.32.0', 'v4.31.0')):
            d.mkdir(); (d/'lean-toolchain').write_text(f'leanprover/lean4:{v}\n')
        self.calls = []

    def verify(self, entry, body, measure=True, version=0, timeout=None, messages=False, probe=False):
        body = extract_body(body, probe=probe)
        self.calls.append((body, measure, version, probe))
        code = declaration(entry, body)
        ok = 'fail' not in body and not probe and not ('new' in body and version == 1)
        tokens = arena_tokens(body)
        msgs = [{'rel_line': 1, 'line': 1, 'col': 0, 'severity': 'information', 'kind': '',
                 'text': 'Try this: exact trivial'}] if probe else []
        return Measurement(ok, 10*tokens if measure else None, tokens, 0 if ok else 1, [], 'log', 'test',
                           hashlib.sha256(code.encode()).hexdigest(), measure,
                           [] if ok else [{'rel_line': 1, 'col': 0, 'severity': 'error', 'message': 'boom'}],
                           0, tokens, [], True, 0.1, False, msgs)


class Script:
    """A scripted agent: one reply per turn, recording the prompts it was shown."""
    model, max_output, scope = 'claude-cli:opus', 1000, None

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, unit, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else '```json\n{"actions":[{"tool":"done","summary":"x"}]}\n```'


def reply(actions, *bodies):
    return ('plan\n```json\n' + json.dumps({'actions': actions}) + '\n```\n'
            + ''.join(f'```lean\n{b}\n```\n' for b in bodies))


class GolfTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_golf(self, script, **kw):
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 4)
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus', **kw)
        return pipe, pipe.problem('01', ENTRY, declaration(ENTRY, START))

    def test_parse_reply_reads_actions_and_lean_blocks(self):
        actions, blocks = parse_reply(reply([{'tool': 'measure', 'body': '@1'}], 'by trivial'))
        self.assertEqual(actions, [{'tool': 'measure', 'body': '@1'}]); self.assertEqual(blocks, ['by trivial\n'])
        with self.assertRaises(ValueError):
            parse_reply('no json here')

    def test_measured_improvement_is_gated_and_promoted(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'}],
                               'by fail', 'by trivial'),
                         reply([{'tool': 'done', 'summary': 'ok'}])])
        _, result = self.run_golf(script)
        self.assertTrue(result['improved'])
        self.assertEqual(result['proof'], declaration(ENTRY, 'by trivial\n'))
        self.assertIn('PROMOTED', script.prompts[1])      # the agent sees the promotion in its next turn
        self.assertIn('FAILED', script.prompts[1])
        self.assertIn('by trivial', script.prompts[1].split('CURRENT BEST')[1])

    def test_a_candidate_failing_another_listed_version_is_not_promoted(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}], 'by new_trivial')])
        _, result = self.run_golf(script, turns=2)
        self.assertFalse(result['improved'])
        self.assertIn("NOT promoted: fails on ['v4.31.0']", script.prompts[1])

    def test_probe_admits_search_tactics_and_returns_suggestions(self):
        script = Script([reply([{'tool': 'probe', 'body': '@1'}], 'by exact?')])
        self.run_golf(script, turns=2)
        self.assertIn('Try this: exact trivial', script.prompts[1])
        with self.assertRaises(ValueError):
            extract_body('by exact?')                        # never in a candidate

    def test_term_mode_body_is_admitted(self):
        self.assertEqual(extract_body('True.intro'), 'True.intro\n')

    def test_notes_survive_into_the_next_session(self):
        script = Script([reply([{'tool': 'note', 'text': 'grind is too slow here'}, {'tool': 'done', 'summary': ''}]),
                         reply([{'tool': 'done', 'summary': ''}])])
        self.run_golf(script, sessions=2)
        self.assertIn('grind is too slow here', script.prompts[1])
        self.assertIn('session 2/2', script.prompts[1])

    def test_resume_skips_finished_sessions(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'done', 'summary': ''}], 'by trivial')])
        self.run_golf(script)
        again = Script([]); (self.root/'x').mkdir()
        pipe = GolfPipeline(self.root/'run', Verifier(self.root/'x'), again, model='claude-cli:opus',
                            agents=1, sessions=1, turns=4)
        result = pipe.problem('01', ENTRY, declaration(ENTRY, START), resume=True)
        self.assertEqual(again.prompts, [])
        self.assertTrue(result['improved'])

    def test_lessons_are_leave_one_out(self):
        self.assertNotIn('fun_induction', playbook_for('CallElimCorrect.substOldPostSubset'))
        self.assertIn('fun_induction', playbook_for('Core.InitsUpdatesComm'))

    def test_foci_follow_the_remaining_points(self):
        self.assertEqual(foci_for(3, 10.0, 8.0), list(FOCI[:3]))           # heartbeats worth profiling
        self.assertEqual(foci_for(3, 11.0, 1.9), [FOCI[0], FOCI[1], FOCI[3]])  # length holds the points
        self.assertEqual(len(set(foci_for(4, 10.0, 8.0))), 4)

    def test_staggered_agents_wait_for_the_first_call(self):
        import threading
        class Ordered(Script):
            def __call__(self, unit, prompt):
                self.order = getattr(self, 'order', []) + [threading.current_thread().name]
                return super().__call__(unit, prompt)
        script = Ordered([])
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus',
                            agents=3, sessions=1, turns=1, stagger=30)
        import time; t = time.time()
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        self.assertEqual(len(script.prompts), 3); self.assertLess(time.time() - t, 20)
        self.assertIn('agent 0,', script.prompts[0])

    def test_fill_hands_each_hole_to_a_helper_and_measures_the_filled_proof(self):
        class Holes(Verifier):
            def verify(self, entry, body, **kw):
                m = super().verify(entry, body, **kw)
                if kw.get('probe'):
                    text = extract_body(body, probe=True)
                    m.messages = ([{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unsolved goals\n⊢ True'}] if 'done' in text else
                                  [{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unknown tactic'}] if 'bad' in text else [])
                return m
        script = Script([reply([{'tool': 'fill', 'body': '@1'}], 'by\n  sorry'),
                         '```lean\nbad\n```\n```lean\ntrivial\n```'])
        pipe = GolfPipeline(self.root/'run', Holes(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2, foci=['rewrite'])
        result = pipe.problem('01', ENTRY, declaration(ENTRY, START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        self.assertEqual(state['best_body'].strip(), 'by\n  trivial')
        self.assertIn('GOAL at «HOLE 1»', script.prompts[1]); self.assertIn('⊢ True', script.prompts[1])
        self.assertIn('REWRITE', script.prompts[0])
        self.assertIn('PROMOTED', script.prompts[2])

    def test_fill_keeps_the_closer_with_the_best_score_not_the_shortest(self):
        class Holes(Verifier):
            def verify(self, entry, body, **kw):
                m = super().verify(entry, body, **kw)
                text = extract_body(body, probe=bool(kw.get('probe')))
                if m.heartbeats and 'grind' in text:
                    m.heartbeats = 100000             # short but expensive
                if kw.get('probe'):
                    m.messages = ([{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unsolved goals\n⊢ True'}] if 'done' in text else [])
                return m
        script = Script([reply([{'tool': 'fill', 'body': '@1'}], 'by\n  sorry'),
                         '```lean\ngrind\n```\n```lean\nexact True.intro\n```'])
        pipe = GolfPipeline(self.root/'run', Holes(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2, foci=['speed'])
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        self.assertEqual(state['best_body'].strip(), 'by\n  exact True.intro')
        self.assertIn('HEARTBEATS of the current best', script.prompts[0])
        self.assertIn('(H=100000)', script.prompts[2])

    def test_a_subscription_limit_is_waited_out_without_spending_a_turn(self):
        from rma.reduction.cli_backend import UsageLimitReached
        class Limited(Script):
            def __call__(self, unit, prompt):
                self.n = getattr(self, 'n', 0) + 1
                if self.n <= 2:
                    raise UsageLimitReached("You've hit your session limit")
                return super().__call__(unit, prompt)
        script = Limited([reply([{'tool': 'measure', 'body': '@1'}], 'by\n  trivial')])
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2)
        pipe.limit_poll = 0
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        self.assertEqual(state['best_body'].strip(), 'by\n  trivial')     # the first real turn still happened
        rows = (self.root/'run/problems/01/golf/a0s0.jsonl').read_text().splitlines()
        self.assertNotIn('model call failed', rows[0])

    def test_a_limit_refusal_releases_its_hold_and_raises(self):
        import os
        from rma.reduction.backend import Ledger
        from rma.reduction.cli_backend import ClaudeCLIBackend, UsageLimitReached
        fake = self.root/'claude'
        fake.write_text('#!/bin/sh\ncat >/dev/null\necho \'{"is_error": true, "subtype": "success", "result": '
                        '"You\\u0027ve hit your session limit \\u00b7 resets 10:50pm", "usage": {"input_tokens": 0, '
                        '"output_tokens": 0}, "total_cost_usd": 0}\'\n')
        os.chmod(fake, 0o755)
        ledger = Ledger(self.root/'usage.jsonl', 5, input_rate=5, output_rate=25)
        backend = ClaudeCLIBackend(model='claude-cli:opus', ledger=ledger, artifacts=self.root/'api',
                                   executable=str(fake))
        with self.assertRaises(UsageLimitReached):
            backend('reduce.golf', 'hello')
        self.assertEqual(ledger.summary()['held_usd'], 0)
        self.assertEqual(ledger.summary()['calls'], 1)
        # An old ledger that kept such a call held is repaired by release_limit_refusals.
        from rma.reduction.cli_backend import release_limit_refusals
        old = Ledger(self.root/'old.jsonl', 5, input_rate=5, output_rate=25)
        rec = old.reserve('hello', 1000, model='claude-cli:opus', unit='reduce.golf')
        old.finish(rec['id'], status='success')
        (self.root/'api'/rec['id']).mkdir(parents=True)
        (self.root/'api'/rec['id']/'response.json').write_text(json.dumps(
            {'is_error': True, 'text': "You've hit your session limit", 'usage': {'input_tokens': 0}}))
        self.assertGreater(old.summary()['held_usd'], 0)
        self.assertEqual(release_limit_refusals(old, self.root/'api'), 1)
        self.assertEqual(old.summary()['held_usd'], 0)

    def test_unknown_focus_is_rejected(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Script([]), model='claude-cli:opus', foci=['nope'])

    def test_stable_prefix_goes_to_the_system_prompt_when_the_backend_takes_one(self):
        class WithSystem(Script):
            def __call__(self, unit, prompt, system=None):
                self.systems = getattr(self, 'systems', []) + [system]
                return super().__call__(unit, prompt)
        script = WithSystem([reply([{'tool': 'done', 'summary': ''}])])
        self.run_golf(script)
        self.assertIn('TOOLS', script.systems[0]); self.assertNotIn('TOOLS', script.prompts[0])
        self.assertIn('CURRENT BEST', script.prompts[0])

    def test_budget_refusal_with_nothing_in_flight_stops_the_problem(self):
        class Broke(Script):
            def __call__(self, unit, prompt):
                raise BudgetExceeded('cap')
        _, result = self.run_golf(Broke([]), agents=2, sessions=2)
        self.assertEqual(result['stop_reason'], 'budget_exhausted')

    def test_cache_reads_are_billed_at_a_tenth(self):
        usage = billable_usage({'input_tokens': 1000, 'cache_creation_input_tokens': 800,
                                'cache_read_input_tokens': 50000, 'output_tokens': 300})
        self.assertEqual(usage['input_tokens'], 1000 + 1000 + 5000)
        self.assertEqual(usage['output_tokens'], 300)


if __name__ == '__main__':
    unittest.main()


class GolfMemoryTests(unittest.TestCase):
    """rma/reduction/memory.py: what one run learns is stored per theorem and reused by the next."""
    setUp, tearDown = GolfTests.setUp, GolfTests.tearDown

    def run_with(self, script, memory, run='run', **kw):
        from rma.reduction.memory import GolfMemory
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 3)
        verifier = Verifier(self.root/run); (self.root/run/'out').mkdir(parents=True, exist_ok=True)
        pipe = GolfPipeline(self.root/run/'out', verifier, script, model='claude-cli:opus',
                            memory=GolfMemory(memory), **kw)
        return verifier, pipe.problem('01', ENTRY, declaration(ENTRY, START))

    def first_run(self, memory):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'},
                                {'tool': 'note', 'text': 'grind costs 900 hb here'}], 'by fail', 'by trivial'),
                         reply([{'tool': 'done', 'summary': ''}])])
        (self.root/'r1').mkdir()
        return self.run_with(script, memory, run='r1')

    def test_a_run_stores_measures_notes_wins_and_a_summary(self):
        from rma.reduction.memory import GolfMemory
        self.first_run(self.root/'mem')
        rec = GolfMemory(self.root/'mem').load('demo')
        self.assertEqual(sorted(t['ok'] for t in rec['tried'].values()), [False, True])
        self.assertEqual([n['text'] for n in rec['notes']], ['grind costs 900 hb here'])
        self.assertEqual(len(rec['wins']), 1); self.assertEqual(rec['wins'][0]['after'], 'by trivial')
        self.assertEqual(rec['wins'][0]['plan'], 'plan')
        self.assertIn('summary', rec['reports'][0]['source'])

    def test_the_next_run_sees_the_memory_and_does_not_recompile_known_failures(self):
        self.first_run(self.root/'mem')
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'}],
                               'by fail', 'by trivial')])
        (self.root/'r2').mkdir()
        verifier, result = self.run_with(script, self.root/'mem', run='r2', turns=2)
        first = script.prompts[0]
        self.assertIn('MEMORY of this theorem', first); self.assertIn('grind costs 900 hb here', first)
        self.assertIn('FAILED in an earlier run', script.prompts[1])
        self.assertNotIn('by fail\n', [c[0] for c in verifier.calls])        # answered from memory, no compile
        self.assertTrue(result['improved'])            # a stored winner is re-measured, gated and promoted again

    def test_leave_one_out_hides_the_theorems_own_memory(self):
        self.first_run(self.root/'mem')
        script = Script([]); (self.root/'r3').mkdir()
        self.run_with(script, self.root/'mem', run='r3', turns=1, loo=True)
        self.assertNotIn('grind costs 900 hb here', script.prompts[0])
        self.assertNotIn('MEMORY of this theorem', script.prompts[0])

    def test_wins_on_other_theorems_become_worked_examples(self):
        from rma.reduction.memory import GolfMemory
        mem = GolfMemory(self.root/'mem')
        mem.add_win('other', 'by\n  grind', 'by\n  exact foo', before_LH=[5, 900], after_LH=[4, 30], gain=1.5)
        mem.add_lesson('Try `exact foo` before grind.', ['other'])
        text = mem.render('demo', 'by trivial', lambda L, H: 0.0)
        self.assertIn('`other` +1.50 points', text); self.assertIn('exact foo', text)
        self.assertIn('Try `exact foo` before grind.', playbook_for('demo', mem.lessons()))
        self.assertNotIn('Try `exact foo`', playbook_for('other', mem.lessons(), loo=True))
