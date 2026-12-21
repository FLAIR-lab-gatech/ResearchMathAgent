"""Safety and orchestration regressions for the Lean reduction workflow."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from rma.reduction.backend import Ledger, BudgetExceeded, ResponsesBackend
from rma.reduction.lean import extract_body, proof_body, Measurement, declaration
from rma.reduction.pipeline import ReductionPipeline, ReductionStore
from rma.models import ModelRequestError


ENTRY={'name':'demo','source':'demo','statement':'theorem demo : True',
       'src':'theorem demo : True := by trivial\n'}
INITIAL=declaration(ENTRY,'by\n  have h : True := True.intro\n  exact h\n')


class FakeVerifier:
    repos={'demo':[Path('.')]}
    def __init__(self):self.calls=[]
    def verify(self,entry,body,measure=True,version=0):
        import hashlib
        self.calls.append((body,measure))
        good='fail' not in body
        short='exact True.intro' in body
        return Measurement(good,50 if short else 1000,3 if short else 20,
            0 if good else 1,[],'compiler error' if not good else 'audited','test',
            hashlib.sha256(declaration(entry,body).encode()).hexdigest(),measure)


class ReduceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_nested_comments_do_not_hide_admissions(self):
        with self.assertRaises(ValueError):extract_body('by /- x /- nested -/ -/ sorry')
        self.assertEqual(extract_body('```lean\nby exact True.intro\n```'),'by exact True.intro\n')

    def test_statement_and_metaprogramming_gate(self):
        for code in ['by run_tac unsafeCast ()','by native_decide','by\n  exact True.intro\nend X',
                     'by\n  exact True.intro\naxiom bad : False']:
            with self.subTest(code=code),self.assertRaises(ValueError):extract_body(code)
        with self.assertRaises(ValueError):proof_body(ENTRY['statement'],'theorem demo : False := by trivial')

    def test_budget_import_and_concurrency(self):
        path=self.root/'ledger.jsonl';path.write_text('{"reserved_usd":0.4}\n')
        ledger=Ledger(path,1,input_rate=1e6,output_rate=1e6)
        errors=[]
        def reserve():
            try:ledger.reserve('',1)
            except BudgetExceeded:errors.append(True)
        workers=[threading.Thread(target=reserve) for _ in range(5)]
        for w in workers:w.start()
        for w in workers:w.join()
        self.assertEqual(len(errors),5);self.assertEqual(ledger.reserved(),.4)
        # Exactly one reservation fits across competing threads.
        ledger=Ledger(self.root/'second.jsonl',1,input_rate=1e6,output_rate=1e6)
        successes=[]
        def one():
            try:successes.append(ledger.reserve('',1))
            except BudgetExceeded:pass
        workers=[threading.Thread(target=one) for _ in range(5)]
        for w in workers:w.start()
        for w in workers:w.join()
        self.assertEqual(len(successes),1)

    def test_corrupt_ledger_fails_closed(self):
        p=self.root/'broken';p.write_text('{bad')
        with self.assertRaises(json.JSONDecodeError):Ledger(p,100).reserve('x',1)

    def test_responses_secret_not_in_argv_or_artifacts(self):
        secret='secret-for-test';ledger=Ledger(self.root/'usage',10)
        backend=ResponsesBackend(endpoint='https://example.services.ai.azure.com/api/projects/a',
            key=secret,model='gpt-6-astra',ledger=ledger,artifacts=self.root/'api',max_output=100)
        response={'status':'completed','model':'gpt-6-astra','usage':{'input_tokens':1,'output_tokens':2},
                  'output':[{'content':[{'type':'output_text','text':'by trivial'}]}]}
        def request(argv,**kw):
            self.assertNotIn(secret,' '.join(argv));self.assertIn(secret,kw['input'])
            self.assertIn('gpt-6-astra',kw['input'])
            from subprocess import CompletedProcess
            return CompletedProcess(argv,0,json.dumps(response)+'\n200','')
        with patch('rma.reduction.backend.subprocess.run',side_effect=request):
            self.assertEqual(backend('solver','proof'),'by trivial')
        for p in self.root.rglob('*'):
            if p.is_file():self.assertNotIn(secret,p.read_text())
        self.assertEqual(ledger.entries()[0]['status'],'completed')

    def test_uncertain_network_keeps_reservation(self):
        ledger=Ledger(self.root/'usage',10)
        backend=ResponsesBackend(endpoint='https://api.openai.com/v1',key='k',model='gpt-6-astra',
            ledger=ledger,artifacts=self.root/'api',max_output=100)
        with patch('rma.reduction.backend.subprocess.run',side_effect=OSError('network')):
            with self.assertRaises(ModelRequestError):backend('solver','x')
        self.assertGreater(ledger.reserved(),0);self.assertEqual(ledger.entries()[0]['status'],'unknown')

    def test_verified_short_proof_is_not_rejected_by_latex_heuristic(self):
        store=ReductionStore.open(self.root,'01','lean_reduce')
        store.add_proof_revision('by\n'+('  -- padding\n'*100)+'  trivial',produced_by='baseline',meta={'lean_verified':True})
        store.add_proof_revision('by trivial',produced_by='reduce',meta={'lean_verified':True})
        store.add('H','candidate','by sorry')
        self.assertEqual(store.current_proof().body,'by trivial')

    def test_repair_promotion_memory_and_resume_no_replay(self):
        replies=iter(['by fail','by exact True.intro'])
        calls=[]
        def backend(unit,text):calls.append((unit,text));return next(replies)
        verifier=FakeVerifier()
        pipeline=ReductionPipeline(self.root,verifier,backend,model='gpt-6-astra',rounds=1,strategies=1,repairs=1)
        result=pipeline.problem('01',ENTRY,INITIAL)
        self.assertTrue(result['improved']);self.assertIn('compiler error',calls[1][1])
        store=ReductionStore.open(self.root/'problems/01/research','01','lean_reduce')
        self.assertEqual(len(store.proofs),2)
        self.assertGreater(len(store.evaluations),0)
        before=len(calls);result=pipeline.problem('01',ENTRY,INITIAL,resume=True)
        self.assertEqual(len(calls),before);self.assertTrue(result['improved'])
        self.assertTrue(any(not measure for _,measure in verifier.calls))

    def test_invalid_candidate_never_promoted(self):
        pipeline=ReductionPipeline(self.root,FakeVerifier(),lambda u,o:'by fail',
            model='gpt-6-astra',rounds=1,strategies=1,repairs=0)
        result=pipeline.problem('01',ENTRY,INITIAL)
        self.assertFalse(result['improved']);self.assertEqual(result['proof'],INITIAL)

    def test_budget_stop_still_exports_best(self):
        def exhausted(u,o):raise BudgetExceeded('full')
        result=ReductionPipeline(self.root,FakeVerifier(),exhausted,model='gpt-6-astra').problem('01',ENTRY,INITIAL)
        self.assertEqual(result['stop_reason'],'budget_exhausted');self.assertEqual(result['proof'],INITIAL)


class MoreReduceTests(unittest.TestCase):
    def test_nonfinite_budget_is_rejected(self):
        for value in [float('nan'),float('inf'),-1]:
            with self.assertRaises(ValueError):Ledger(Path('/tmp/unused'),value)
            with self.assertRaises(ValueError):Ledger(Path('/tmp/unused'),100,output_rate=value)

    def test_library_cannot_retrieve_later_target(self):
        from rma.reduction.library import retrieve
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            entry=dict(ENTRY,file_path='Main.lean')
            (root/'Main.lean').write_text('lemma before : True := by trivial\n'+ENTRY['src']+
                                        'lemma after : True := by trivial\n')
            facts=retrieve(entry,'by exact before; exact after',root)
            self.assertIn('lemma before',facts);self.assertNotIn('lemma after',facts)

    def test_mandatory_context_overflow_makes_no_model_call(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def backend(u,o):calls.append(o);return 'by trivial'
            pipeline=ReductionPipeline(Path(d),FakeVerifier(),backend,model='gpt-6-astra',
                                       context_budget=1,rounds=1,strategies=1,repairs=0)
            result=pipeline.problem('01',ENTRY,INITIAL)
            self.assertFalse(result['improved']);self.assertEqual(calls,[])


class SizeVerifier:
    """Stands in for lake+lean: anything without 'fail' compiles, shorter is better."""
    repos={'demo':[Path('.')]}
    def __init__(self):self.calls=[]
    def verify(self,entry,body,measure=True,version=0):
        import hashlib
        from rma.reduction.lean import proxy_tokens
        self.calls.append((body,measure))
        tokens=proxy_tokens(body);ok='fail' not in body
        return Measurement(ok,10*tokens,tokens,0 if ok else 1,[],
            'compiler error' if not ok else 'audited','test',
            hashlib.sha256(declaration(entry,body).encode()).hexdigest(),measure)


class LedgerSettlementTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def ledger(self,name,**kw):
        return Ledger(self.root/name,10,input_rate=1e6,output_rate=1e6,**kw)

    def test_completed_call_settles_hold_down_to_metered_usage(self):
        ledger=self.ledger('a',settle_input_rate=1,settle_output_rate=1)
        rec=ledger.reserve('',1)
        self.assertAlmostEqual(ledger.reserved(),1.0)
        ledger.finish(rec['id'],status='completed',settle_usage={'input_tokens':10,'output_tokens':20})
        entry=ledger.entries()[0]
        self.assertTrue(entry['settled']);self.assertAlmostEqual(entry['estimate_usd'],1.0)
        self.assertAlmostEqual(ledger.reserved(),30/1e6)
        self.assertEqual(ledger.summary()['unsettled_calls'],0)

    def test_unknown_or_implausible_usage_keeps_the_upper_bound(self):
        ledger=self.ledger('b',settle_input_rate=1,settle_output_rate=1)
        lost=ledger.reserve('',1);ledger.finish(lost['id'],status='unknown')
        absurd=ledger.reserve('',1)
        ledger.finish(absurd['id'],status='completed',settle_usage={'output_tokens':10**9,'input_tokens':0})
        partial=ledger.reserve('',1)
        ledger.finish(partial['id'],status='completed',settle_usage={'output_tokens':'many'})
        self.assertAlmostEqual(ledger.reserved(),3.0)
        self.assertEqual(ledger.summary()['unsettled_calls'],3)

    def test_per_problem_scope_cannot_drain_the_shared_budget(self):
        ledger=self.ledger('c',scope_limit=1.5)
        ledger.reserve('',1,scope='01')
        with self.assertRaises(BudgetExceeded):ledger.reserve('',1,scope='01')
        ledger.reserve('',1,scope='02')          # a different problem still has its share
        self.assertAlmostEqual(ledger.reserved(),2.0)
        with self.assertRaises(ValueError):self.ledger('d',scope_limit=0)

    def test_probe_is_a_small_call_and_leaves_the_run_budget_intact(self):
        ledger=Ledger(self.root/'probe',10)
        backend=ResponsesBackend(endpoint='https://example.services.ai.azure.com/api/projects/p',
            key='k',model='gpt-6-astra',ledger=ledger,artifacts=self.root/'api',max_output=12000)
        sent={}
        def request(argv,**kw):
            from subprocess import CompletedProcess
            sent['body']=json.loads(kw['input'].split('data = ',1)[1].strip().strip('"')
                                    .encode().decode('unicode_escape'))
            payload={'status':'completed','usage':{'input_tokens':11,'output_tokens':5},
                     'output':[{'content':[{'type':'output_text','text':'OK'}]}]}
            return CompletedProcess(argv,0,json.dumps(payload)+'\n200','')
        with patch('rma.reduction.backend.subprocess.run',side_effect=request):
            report=backend.probe()
        self.assertEqual(report['reply'],'OK')
        self.assertEqual(sent['body']['max_output_tokens'],2000)
        self.assertEqual(sent['body']['reasoning']['effort'],'low')
        self.assertEqual(backend.max_output,12000)     # the probe never mutates the run backend
        self.assertLess(ledger.reserved(),0.01)


class DiagnosticsTests(unittest.TestCase):
    LOG=('/repo/RMAReduce1.lean:12:4: error: unknown identifier "foo"\n  context line\n'
         '/repo/RMAReduce1.lean:20:0: warning: unused variable\n'
         '/repo/RMAReduce1.lean:13:2: error: unsolved goals\n')

    def test_errors_are_anchored_to_the_submitted_declaration(self):
        from rma.reduction.lean import diagnostics
        found=diagnostics(self.LOG,base_line=10)
        self.assertEqual([d['rel_line'] for d in found],[2,3])
        self.assertIn('unknown identifier',found[0]['message'])
        self.assertTrue(all(d['severity']=='error' for d in found))

    def test_feedback_points_at_the_failing_line_and_falls_back_to_the_log(self):
        from rma.reduction.lean import diagnostics
        code='theorem t : True :=\nby\n  exact foo\n'
        located=Measurement(False,None,3,1,[],self.LOG,'t','sha',True,diagnostics(self.LOG,10))
        text=located.feedback(code)
        self.assertIn('>>>',text);self.assertIn('exact foo',text);self.assertIn('unknown identifier',text)
        silent=Measurement(False,None,3,1,[],'deterministic timeout','t','sha',True,[])
        self.assertIn('deterministic timeout',silent.feedback(code))


class SearchPolicyTests(unittest.TestCase):
    def test_bandit_explores_untried_then_exploits_measured_gain(self):
        from rma.reduction.pipeline import select_strategies
        self.assertEqual(select_strategies({'0':{'n':1,'gain':-5.}},2),[1,2])
        stats={'0':{'n':3,'gain':30.},'1':{'n':3,'gain':-9.},'2':{'n':3,'gain':0.}}
        self.assertEqual(select_strategies(stats,1),[0])
        self.assertNotIn(1,select_strategies(stats,2))
        # The ablation restores the fixed portfolio order.
        self.assertEqual(select_strategies(stats,2,bandit=False),[0,1])


class BeamAndPlaybookTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def script(self,replies):
        calls=[]
        answers=iter(replies)
        def backend(unit,observation):calls.append(observation);return next(answers)
        return backend,calls

    def test_second_slot_explores_an_alternate_verified_parent(self):
        backend,calls=self.script(['by\n  exact True.intro\n','by\n  apply True.intro\n',
                                   'by\n  exact trivial\n','by\n  exact id True.intro\n'])
        pipeline=ReductionPipeline(self.root,SizeVerifier(),backend,model='gpt-6-astra',
                                   rounds=2,strategies=2,repairs=0,beam=2)
        result=pipeline.problem('01',ENTRY,INITIAL)
        self.assertTrue(result['improved']);self.assertEqual(result['pool_size'],2)
        second_round=calls[3]
        self.assertIn('apply True.intro',second_round)
        self.assertIn('alternative verified proof',second_round)
        self.assertNotIn('alternative verified proof',calls[2])

    def test_greedy_ablation_always_reduces_the_current_best(self):
        backend,calls=self.script(['by\n  exact True.intro\n','by\n  apply True.intro\n',
                                   'by\n  exact trivial\n','by\n  exact id True.intro\n'])
        pipeline=ReductionPipeline(self.root,SizeVerifier(),backend,model='gpt-6-astra',
                                   rounds=2,strategies=2,repairs=0,beam=2,ablate={'beam'})
        pipeline.problem('01',ENTRY,INITIAL)
        self.assertTrue(all('alternative verified proof' not in c for c in calls))

    def test_unknown_ablation_is_rejected(self):
        with self.assertRaises(ValueError):
            ReductionPipeline(self.root,SizeVerifier(),lambda u,o:'by trivial',
                              model='gpt-6-astra',ablate={'telepathy'})

    def test_promoted_moves_reach_the_next_problem_unless_ablated(self):
        from rma.reduction.playbook import Playbook
        book=Playbook(self.root/'playbook.jsonl')
        backend,calls=self.script(['by\n  exact True.intro\n','by\n  exact trivial\n'])
        pipeline=ReductionPipeline(self.root,SizeVerifier(),backend,model='gpt-6-astra',
                                   rounds=1,strategies=1,repairs=0,playbook=book)
        pipeline.problem('01',ENTRY,INITIAL)
        pipeline.problem('02',ENTRY,INITIAL)
        self.assertIn('Verified reduction moves',calls[1])
        self.assertIn('exact',calls[1])
        self.assertNotIn('exact True.intro\n\nProof body',calls[1])  # vocabulary, not the proof
        lessons=book.entries()
        self.assertEqual([r['id'] for r in lessons],['01','02'])
        self.assertTrue(all(r['tokens_gain']<0 for r in lessons))
        self.assertIn('01',book.lessons(exclude='02'));self.assertNotIn('02',book.lessons(exclude='02'))
        silent,quiet=self.script(['by\n  exact trivial\n'])
        ReductionPipeline(self.root,SizeVerifier(),silent,model='gpt-6-astra',rounds=1,
                          strategies=1,repairs=0,playbook=book,ablate={'playbook'}).problem('03',ENTRY,INITIAL)
        self.assertNotIn('Verified reduction moves',quiet[0])

    def test_localized_compiler_feedback_reaches_the_repair_turn(self):
        log='/repo/RMAReduce1.lean:2:2: error: unknown identifier "fail"\n'
        class Failing(SizeVerifier):
            def verify(self,entry,body,measure=True,version=0):
                m=super().verify(entry,body,measure,version)
                if not m.valid:
                    from rma.reduction.lean import diagnostics
                    m.log=log;m.errors=diagnostics(log,0)
                return m
        backend,calls=self.script(['by\n  exact fail\n','by\n  exact True.intro\n'])
        result=ReductionPipeline(self.root,Failing(),backend,model='gpt-6-astra',rounds=1,
                                 strategies=1,repairs=1).problem('01',ENTRY,INITIAL)
        self.assertTrue(result['improved'])
        self.assertIn('Compiler errors located',calls[1]);self.assertIn('>>>',calls[1])


class ReportTests(unittest.TestCase):
    def run_dir(self, root, name, *, ablate, tokens, held=0.):
        folder=root/name;folder.mkdir(parents=True)
        (folder/'results.json').write_text(json.dumps({
            'plan':{'beam':2,'ablate':ablate},
            'ledger':{'reserved_usd':1.25,'held_usd':held,'unsettled_calls':1 if held else 0},
            'errors':[{'name':'broken','error':'baseline does not compile'}],
            'results':[{'id':'01','improved':tokens<20,'attempts':3,'promoted':1,
                        'stop_reason':'stalled','baseline':{'tokens_proxy':20,'heartbeats':100},
                        'measurement':{'tokens_proxy':tokens,'heartbeats':80}}]}))
        return folder

    def test_report_compares_runs_without_inventing_scores(self):
        from rma.reduction.report import load, render
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            full=self.run_dir(root,'full',ablate=[],tokens=10,held=0.5)
            ablated=self.run_dir(root,'no-beam',ablate=['beam'],tokens=20)
            text=render(load(full),[load(ablated)])
            self.assertIn('| full | none | beam 2 | 1/1 | -50.0% | -20.0% | 1.2500 | 0.5000 |',text)
            self.assertIn('| no-beam | beam | beam 2 | 0/1 |',text)
            self.assertIn('baseline does not compile',text)
            self.assertIn('public Arena rule on local measurements',text)
            self.assertNotIn('official_score',text)

    def test_missing_measurements_do_not_fabricate_a_change(self):
        from rma.reduction.report import gains
        rows=gains({'results':[{'id':'01','baseline':{'tokens_proxy':0,'heartbeats':None},
                                'measurement':{'tokens_proxy':5,'heartbeats':None}}]})
        self.assertIsNone(rows[0]['tokens']);self.assertIsNone(rows[0]['heartbeats'])


class ResumeAfterBudgetStopTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_refused_repair_is_retried_with_its_compiler_context(self):
        def first(unit,obs):
            if 'Failed candidate' in obs:raise BudgetExceeded('scope full')
            return 'by\n  exact fail\n'
        pipe=ReductionPipeline(self.root,SizeVerifier(),first,model='gpt-6-astra',
                               rounds=1,strategies=1,repairs=1)
        self.assertEqual(pipe.problem('01',ENTRY,INITIAL)['stop_reason'],'budget_exhausted')
        calls=[]
        def second(unit,obs):calls.append(obs);return 'by\n  exact True.intro\n'
        pipe.backend=second
        result=pipe.problem('01',ENTRY,INITIAL,resume=True)
        self.assertEqual(len(calls),1)
        self.assertIn('Failed candidate',calls[0]);self.assertIn('exact fail',calls[0])
        self.assertIn('compiler error',calls[0])
        self.assertTrue(result['improved']);self.assertEqual(result['stop_reason'],'round_limit')

    def test_finished_slots_are_not_reopened_after_a_budget_stop(self):
        replies=iter(['by\n  exact True.intro\n'])
        def first(unit,obs):
            try:return next(replies)
            except StopIteration:raise BudgetExceeded('full')
        pipe=ReductionPipeline(self.root,SizeVerifier(),first,model='gpt-6-astra',
                               rounds=1,strategies=2,repairs=1)
        pipe.problem('01',ENTRY,INITIAL)
        calls=[]
        def second(unit,obs):calls.append(obs);return 'by\n  trivial\n'
        pipe.backend=second
        pipe.problem('01',ENTRY,INITIAL,resume=True)
        self.assertEqual(len(calls),1)          # only the refused second slot runs


class SubsetResumeCliTests(unittest.TestCase):
    """A run resumed on a different subset keeps every earlier promotion in its export."""
    def test_subset_resume_exports_all_promotions(self):
        import os
        from rma.cli import build_parser
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo=root/'repo';repo.mkdir()
            srcs=[f'theorem t{i} (a b : Nat) : a + b = b + a := by\n  rw [Nat.add_comm]\n' for i in (1,2)]
            (repo/'Demo.lean').write_text('import Mathlib\n\n'+'\n'.join(srcs))
            (repo/'lean-toolchain').write_text('leanprover/lean4:v4.26.0\n')
            lake=root/'lake';lake.write_text('#!/bin/sh\necho "Used 100 heartbeats"\n'
                                             'echo "does not depend on any axioms"\n')
            os.chmod(lake,0o755)
            entries=[{'name':f't{i}','source':'demo','file_path':'Demo.lean','statement':s.split(' :=')[0],
                      'src':s} for i,s in zip((1,2),srcs)]
            (root/'bench.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in entries))
            (root/'base.jsonl').write_text(''.join(json.dumps({'name':e['name'],'proof':e['src']})+'\n' for e in entries))
            class Fake:
                def __call__(self,unit,obs):return 'by\n  omega\n'
                def scoped(self,pid):return self
                def probe(self):return {'model':'gpt-6-astra','url':'test'}
            def run(ids,resume):
                # This exercises the CLI's subset-resume export, which is mode-independent; pin the
                # flat pipeline it was written for (the rma path is covered by tests/test_reduce_core.py).
                argv=['reduce','--mode','flat','--benchmark',str(root/'bench.jsonl'),'--baseline',str(root/'base.jsonl'),
                      '--repo',f'demo={repo}','--lake',str(lake),'--credentials-file',str(root/'unused'),
                      '--rounds','1','--strategies','1','--repairs','0','--out',str(root/'run'),'--ids',*ids]
                args=build_parser().parse_args(argv+(['--resume'] if resume else []))
                with patch('rma.reduction.cli.make_backend',return_value=Fake()):
                    return args.func(args)
            self.assertEqual(run(['01'],False),0)
            self.assertEqual(run(['02'],True),0)
            rows=[json.loads(l) for l in (root/'run/submission.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['proof'].rstrip().endswith('omega') for r in rows))
            results=json.loads((root/'run/results.json').read_text())
            self.assertEqual(sorted(r['id'] for r in results['results']),['01','02'])
            self.assertEqual(results['improved'],2)


class QuickPassCliTests(unittest.TestCase):
    """--quick-passes: easy problems get several fast passes; a slow one is deferred, then run normally."""

    def test_slow_problem_is_deferred_and_finished_by_the_normal_run(self):
        import os
        from rma.cli import build_parser
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo=root/'repo';repo.mkdir()
            srcs=[f'theorem t{i} (a b : Nat) : a + b = b + a := by\n  rw [Nat.add_comm]\n' for i in (1,2)]
            for i,src in zip((1,2),srcs):(repo/f'Demo{i}.lean').write_text('import Mathlib\n\n'+src)
            (repo/'lean-toolchain').write_text('leanprover/lean4:v4.26.0\n')
            # Compiling anything that still contains t2's ORIGINAL proof takes 3 s: slower than --quick-timeout 1.
            lake=root/'lake';lake.write_text('#!/bin/sh\nf=$(eval echo \\${$#})\n'
                                             'grep -q "theorem t2" "$f" && grep -q "rw \\[Nat.add_comm\\]" "$f" && sleep 3\n'
                                             'echo "Used 100 heartbeats"\necho "does not depend on any axioms"\n')
            os.chmod(lake,0o755)
            entries=[{'name':f't{i}','source':'demo','file_path':f'Demo{i}.lean','statement':s.split(' :=')[0],
                      'src':s} for i,s in zip((1,2),srcs)]
            (root/'bench.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in entries))
            (root/'base.jsonl').write_text(''.join(json.dumps({'name':e['name'],'proof':e['src']})+'\n' for e in entries))
            class Fake:
                def __call__(self,unit,obs):return '```lean\nby\n  omega\n```'
                def scoped(self,pid):return self
                def probe(self):return {'model':'gpt-6-astra','url':'test'}
            argv=['reduce','--benchmark',str(root/'bench.jsonl'),'--baseline',str(root/'base.jsonl'),
                  '--repo',f'demo={repo}','--lake',str(lake),'--credentials-file',str(root/'unused'),
                  '--rounds','1','--out',str(root/'run'),'--rma-ablate','critic.lm','--rma-ablate','meeting',
                  '--local-search-attempts','0','--timeout','30','--quick-passes','2','--quick-timeout','1']
            args=build_parser().parse_args(argv)
            with patch('rma.reduction.cli.make_backend',return_value=Fake()):
                self.assertEqual(args.func(args),0)
            deferred=json.loads((root/'run/quick_deferred.json').read_text())
            self.assertEqual(list(deferred),['t2'])
            state1=json.loads((root/'run/problems/01/state.json').read_text())
            self.assertEqual(state1['round'],3)            # 2 quick passes + 1 normal round
            rows=[json.loads(l) for l in (root/'run/submission.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['proof'].rstrip().endswith('omega') for r in rows))


class LocateDeclarationTests(unittest.TestCase):
    """Another listed version may prove the same statement differently."""
    STMT='theorem t (n : Nat) : n + 0 = n'
    ENTRY={'name':'t','statement':STMT,'src':STMT+' := by\n  simp\n'}

    def test_pinned_text_is_used_when_present(self):
        from rma.reduction.lean import locate_declaration
        self.assertEqual(locate_declaration('import X\n'+self.ENTRY['src']+'theorem u : True := trivial\n',
                                            self.ENTRY),self.ENTRY['src'])

    def test_older_proof_is_found_by_statement_and_ends_at_next_command(self):
        from rma.reduction.lean import locate_declaration
        older=(self.STMT+' := by\n  induction n with\n  | zero => rfl\n  | succ k ih => rfl\n'
               'termination_by n\n\n/-- next -/\ntheorem u : True := trivial\n')
        found=locate_declaration('import X\n'+older,self.ENTRY)
        self.assertTrue(found.startswith(self.STMT+' := by'))
        self.assertIn('termination_by n',found);self.assertNotIn('theorem u',found);self.assertNotIn('next',found)
        at_end=locate_declaration('import X\n'+self.STMT+' := by\n  omega',self.ENTRY)
        self.assertTrue(at_end.endswith('omega'))

    def test_changed_or_duplicated_statement_is_refused(self):
        from rma.reduction.lean import locate_declaration
        with self.assertRaises(ValueError):
            locate_declaration('theorem t (m : Nat) : m + 0 = m := by simp\n',self.ENTRY)
        with self.assertRaises(ValueError):
            locate_declaration(self.STMT+' := by simp\n'+self.STMT+' := by omega\n',self.ENTRY)


class AttemptReportTests(unittest.TestCase):
    def test_report_lists_every_attempt_failure_cost_and_net_gain(self):
        from rma.reduction.report import load, render
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'arm';(run/'problems/02').mkdir(parents=True)
            (run/'results.json').write_text(json.dumps({'plan':{'beam':2,'ablate':[]},'ledger':{'reserved_usd':3.5},
                'results':[],'estimated_score':{'run_lower':79.2,'run_upper':79.2,'baseline_run_lower':79.06,
                'baseline_run_upper':79.06,'net_gain_lower':0.14,'net_gain_upper':0.14}}))
            (run/'problems/02/state.json').write_text(json.dumps({'attempts':[
                {'tag':'r1-s1-a0','strategy':0,'status':'promoted','score':{'score':70.1},
                 'measurement':{'tokens_arena':190,'heartbeats':600}},
                {'tag':'r1-s2-a0','strategy':1,'status':'measured','measurement':{'tokens_arena':180,'heartbeats':None}},
                {'tag':'r2-s1-a0','strategy':2,'status':'rejected','error':'Disallowed Lean construct in proof body'}]}))
            (run/'usage.jsonl').write_text(json.dumps({'scope':'02','reserved_usd':2.25})+'\n'+
                                          json.dumps({'scope':None,'reserved_usd':0.01})+'\n')
            text=render(load(run),[])
            self.assertIn('| 02 | r1-s1-a0 | 0 | promoted | 190 | 600 | 70.10 |',text)
            self.assertIn('| 02 | r2-s1-a0 | 2 | rejected | - | - | - | Disallowed Lean construct',text)
            self.assertIn('02 2.2500',text)
            self.assertIn('net change against its starting proofs +0.14 to +0.14 points',text)


class ModuleHeaderAuditTests(unittest.TestCase):
    """`#print axioms` is illegal inside a `module`; that must not read as a proof failure."""
    SRC = 'theorem t : True := by trivial\n'
    ENTRY = {'name': 't', 'source': 'demo', 'file_path': 'M.lean',
             'statement': 'theorem t : True', 'src': SRC}

    def build(self, root, stub_output):
        import os
        repo = root/'repo'; repo.mkdir()
        (repo/'M.lean').write_text('module\n\n' + self.SRC)
        (repo/'lean-toolchain').write_text('leanprover/lean4:v4.29.1\n')
        lake = root/'lake'; lake.write_text('#!/bin/sh\n' + stub_output + '\nexit 0\n'); os.chmod(lake, 0o755)
        from rma.reduction.lean import LeanVerifier
        return LeanVerifier({'demo': [repo, repo]}, lake)

    def test_cross_version_check_compiles_without_the_axiom_audit(self):
        with tempfile.TemporaryDirectory() as d:
            verifier = self.build(Path(d), 'true')            # compiler prints nothing at all
            checked = verifier.verify(self.ENTRY, 'by trivial', measure=False, version=1)
            self.assertTrue(checked.valid)                    # compiled unchanged = what zero-shot measures
            self.assertFalse(checked.audited)

    def test_pinned_version_still_requires_the_audit(self):
        with tempfile.TemporaryDirectory() as d:
            verifier = self.build(Path(d), 'true')
            pinned = verifier.verify(self.ENTRY, 'by trivial', measure=False, version=0)
            self.assertFalse(pinned.valid)                    # no audit line emitted ⇒ not promotable
            self.assertTrue(pinned.audited)

    def test_audit_still_gates_forbidden_axioms(self):
        with tempfile.TemporaryDirectory() as d:
            verifier = self.build(Path(d), "echo \"'t' depends on axioms: [sorryAx]\"")
            pinned = verifier.verify(self.ENTRY, 'by trivial', measure=False, version=0)
            self.assertFalse(pinned.valid); self.assertEqual(pinned.axioms, ['sorryAx'])


class AdmissionHashTests(unittest.TestCase):
    """`#` is Finset/Multiset cardinality notation in Mathlib; only `#commands` are forbidden.
    Arena row 12 (`interleaved_affine_gaps_imply_tensor_gaps`) uses `#(filter …)` in its ORIGINAL
    proof and used to be rejected as "unreducible" by a bare-`#` rule."""

    def test_cardinality_notation_is_admitted(self):
        for body in ['by\n  have : #s = 2 := h\n  exact this\n',
                     'by\n  exact (#(filter (fun r => p r) s)).le\n',
                     'by\n  simp [#s, Finset.card_univ]\n',
                     'by\n  exact le_of_lt (b := #(univ.filter p)) hlt\n',
                     'by\n  exact #[1, 2].size_pos\n']:
            with self.subTest(body=body):
                self.assertEqual(extract_body(body), body)

    def test_hash_commands_are_still_rejected(self):
        for body in ['by trivial\n#eval IO.println 1', 'by\n  #check foo', 'by trivial\n#exit',
                     'by trivial\n#reduce_count in\nexample : True := trivial',
                     'by\n  exact foo\n#print axioms demo', 'by trivial\n  #guard_msgs in\n#eval 1',
                     'by\n  #unknown_cmd x', 'by\n  simp\n#s']:
            with self.subTest(body=body), self.assertRaises(ValueError):
                extract_body(body)

    def test_row12_shaped_original_proof_is_reducible(self):
        statement = 'theorem gaps (s : Finset ℕ) (p : ℕ → Prop) [DecidablePred p] (h : 0 < #(s.filter p)) : True'
        src = statement + ' := by\n    classical\n    have hb := (b := (#(filter (fun r => p r) s))) h\n    trivial\n'
        self.assertTrue(proof_body(statement, src).startswith('by'))


class RealisticHoldTests(unittest.TestCase):
    """Holds are planned at list price and units are scheduled on their mean SETTLED cost; a cap that
    cannot hold the full completion shrinks it instead of skipping the unit, and a cap that cannot pay
    for one small call fails loudly (rma_reduce_budget45 made zero API calls without a word)."""
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}
    START = 'by\n  have h : True := True.intro\n  exact h\n'

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    class Metered:
        """Reserves and settles on the ledger exactly like the real backends."""
        def __init__(self, ledger, max_output=10000, model='gpt-6-astra', reply='[]'):
            self.ledger, self.max_output, self.model, self.scope, self.reply = ledger, max_output, model, None, reply
            self.caps = []
        def scoped(self, scope):
            import copy; c = copy.copy(self); c.scope = scope; return c
        def __call__(self, unit, obs):
            rec = self.ledger.reserve(obs, self.max_output, scope=self.scope, model=self.model, unit=unit)
            self.caps.append((unit, self.max_output))
            self.ledger.finish(rec['id'], status='completed', settle_usage={'input_tokens': 1000, 'output_tokens': 500})
            return self.reply

    def core(self, backend, **kw):
        from rma.reduction.core import CorePipeline
        return CorePipeline(self.root, SizeVerifier(), backend, model='gpt-6-astra', rounds=1,
                            ablations={'critic.structural', 'meeting'}, **kw)

    def test_list_price_rates_are_the_cli_default(self):
        from rma.cli import build_parser
        from rma.reduction.cli import make_ledger, planning_rates
        args = build_parser().parse_args(['reduce', '--out', str(self.root)])
        self.assertEqual(planning_rates(args), (10., 50.))
        ledger = make_ledger(args, self.root)
        self.assertEqual((ledger.input_rate, ledger.output_rate), (10., 50.))
        self.assertEqual((ledger.settle_input_rate, ledger.settle_output_rate), (10., 50.))
        claude = build_parser().parse_args(['reduce', '--out', str(self.root), '--model', 'claude-opus-5'])
        self.assertEqual(planning_rates(claude), (5., 25.))
        explicit = build_parser().parse_args(['reduce', '--out', str(self.root), '--input-rate', '100', '--output-rate', '500'])
        self.assertEqual(planning_rates(explicit), (100., 500.))

    def test_unit_is_scheduled_on_its_mean_settled_cost_and_shrinks_its_cap_to_fit(self):
        ledger = Ledger(self.root/'usage.jsonl', 0.5, 10., 50.)
        seed = ledger.reserve('x'*100, 2000, model='gpt-6-astra', unit='reduce.critic')      # a past critic call
        ledger.finish(seed['id'], status='completed', settle_usage={'input_tokens': 1000, 'output_tokens': 800})
        self.assertAlmostEqual(ledger.mean_settled(unit='reduce.critic'), 0.05)
        backend = self.Metered(ledger)                       # full hold 0.2 + 0.5 = 0.7 > room 0.45
        self.core(backend).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        units = [u for u, _ in backend.caps]
        self.assertIn('reduce.critic', units)                # bought: mean settled 0.05, min hold 0.3 <= room
        cap = dict(backend.caps)['reduce.critic']
        self.assertLess(cap, 10000); self.assertGreaterEqual(cap, 2000)
        state = json.loads((self.root/'problems/01/state.json').read_text())
        self.assertTrue(any('completion cap shrunk' in n for n in state.get('budget_notes', [])))

    def test_unaffordable_unit_is_recorded_as_skipped(self):
        ledger = Ledger(self.root/'usage.jsonl', 0.25, 10., 50.)   # below the 0.3 USD minimum hold
        backend = self.Metered(ledger)
        self.core(backend).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertEqual(backend.caps, [])
        state = json.loads((self.root/'problems/01/state.json').read_text())
        skipped = [a for a in state['attempts'] if a['status'] == 'skipped_budget']
        self.assertTrue(skipped); self.assertEqual(skipped[0]['unit'], 'reduce.critic')
        self.assertGreater(skipped[0]['need_usd'], skipped[0]['room_usd'])

    def test_per_problem_cap_below_one_call_fails_loudly(self):
        ledger = Ledger(self.root/'usage.jsonl', 10, 10., 50., scope_limit=0.1)
        with self.assertRaises(ValueError) as caught:
            self.core(self.Metered(ledger)).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertIn('--per-problem-usd', str(caught.exception))
        from rma.cli import build_parser
        from rma.reduction.cli import check_budget_shape
        args = build_parser().parse_args(['reduce', '--out', str(self.root), '--per-problem-usd', '0.1'])
        with self.assertRaises(ValueError): check_budget_shape(args)
        fine = build_parser().parse_args(['reduce', '--out', str(self.root), '--per-problem-usd', '3'])
        summary = check_budget_shape(fine)
        self.assertEqual(summary['planning_rates_usd_per_m'], {'gpt-6-astra': [10., 50.]})
        self.assertAlmostEqual(summary['hold_per_call_usd']['gpt-6-astra'], 0.8)   # 20k in + 12k out at list price


class ParallelVerificationTests(unittest.TestCase):
    """Gate compiles run on a pool, candidate timeouts derive from the baseline compile, and the blind
    local search is skipped on rows whose baseline alone takes longer than the configured limit."""
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}
    START = 'by\n  have h : True := True.intro\n  exact h\n'
    PATCH = json.dumps({'replaced_text': 'have h : True := True.intro\n  exact h', 'replacement': 'exact True.intro'})
    CRITIC = json.dumps([{'kind': 'redundant_step', 'excerpt': 'have h : True := True.intro\n  exact h',
                          'proposal': 'close directly', 'tokens_saved': 6, 'heartbeats_saved': 60}])

    class TimedVerifier(SizeVerifier):
        """Three configured versions; records per-call kwargs and the peak number of concurrent compiles."""
        repos = {'demo': [Path('v0'), Path('v1'), Path('v2')]}
        timeout = 1800
        def __init__(self, baseline_seconds=0.0, sleep=0.0):
            super().__init__(); self.kwargs = []; self.active = 0; self.peak = 0
            self.baseline_seconds, self.sleep = baseline_seconds, sleep
            self.lock = threading.Lock()
        def verify(self, entry, body, measure=True, version=0, options=(), timeout=None, messages=False):
            import time
            with self.lock:
                self.active += 1; self.peak = max(self.peak, self.active)
            try:
                if self.sleep: time.sleep(self.sleep)
                m = super().verify(entry, body, measure, version)
                m.seconds = self.baseline_seconds if body == ParallelVerificationTests.START else 1.0
                self.kwargs.append({'measure': measure, 'version': version, 'timeout': timeout, 'body': body})
                return m
            finally:
                with self.lock: self.active -= 1

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def backend(self):
        replies = {'reduce.critic': self.CRITIC, 'reduce.solver': self.PATCH}
        return lambda unit, obs: replies[unit]

    def core(self, verifier, **kw):
        from rma.reduction.core import CorePipeline
        repos = []
        for v in ('v4.25.0', 'v4.26.0', 'v4.27.0'):
            repo = self.root/v; repo.mkdir(exist_ok=True); (repo/'lean-toolchain').write_text(f'leanprover/lean4:{v}\n')
            repos.append(repo)
        verifier.repos = {'demo': repos}
        entry = dict(self.ENTRY, version_info=[{'v4.25.0': 'a'}, {'v4.26.0': 'b'}, {'v4.27.0': 'c'}])
        return CorePipeline(self.root/'run', verifier, self.backend(), model='gpt-6-astra', rounds=1, issues_per_round=1,
                            ablations={'critic.structural', 'meeting'}, **kw), entry

    def test_independent_and_cross_version_compiles_overlap(self):
        verifier = self.TimedVerifier(sleep=0.3)
        pipeline, entry = self.core(verifier, compile_jobs=4)
        result = pipeline.problem('01', entry, declaration(self.ENTRY, self.START))
        self.assertTrue(result['improved'])
        gate = [k for k in verifier.kwargs if not k['measure'] and k['body'] != self.START]
        self.assertEqual(sorted(k['version'] for k in gate), [0, 1, 2])       # independent + two listed versions
        self.assertGreaterEqual(verifier.peak, 3)
        self.assertTrue((self.root/'run/problems/01/r1-solver-1-v1.measurement.json').exists())

    def test_candidate_timeouts_derive_from_the_baseline_compile(self):
        for base, expected in ((10, 300), (200, 600), (1000, 1800)):
            with self.subTest(base=base):
                verifier = self.TimedVerifier(baseline_seconds=base)
                pipeline, entry = self.core(verifier, compile_jobs=1, timeout_factor=3, timeout_floor=300,
                                            local_search_attempts=0)
                pipeline.problem('01', entry, declaration(self.ENTRY, self.START))
                baseline_call = next(k for k in verifier.kwargs if k['body'] == self.START and k['measure'])
                self.assertIsNone(baseline_call['timeout'])                      # the baseline runs under the full cap
                candidate = [k for k in verifier.kwargs if k['body'] != self.START]
                self.assertTrue(candidate and all(k['timeout'] == expected for k in candidate))
                state = json.loads((self.root/'run/problems/01/state.json').read_text())
                self.assertEqual(state['baseline_seconds'], base); self.assertEqual(state['compile_timeout'], expected)
                self.tearDown(); self.setUp()

    def test_local_search_is_skipped_when_the_baseline_is_slow_and_reuses_the_baseline_otherwise(self):
        slow = self.TimedVerifier(baseline_seconds=400)
        pipeline, entry = self.core(slow, local_search_attempts=5, local_search_max_baseline_seconds=300)
        pipeline.problem('01', entry, declaration(self.ENTRY, self.START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        search = next(a for a in state['attempts'] if a['unit'] == 'local_search')
        self.assertEqual(search['status'], 'skipped_slow_baseline')
        self.tearDown(); self.setUp()
        quick = self.TimedVerifier(baseline_seconds=30)
        pipeline, entry = self.core(quick, local_search_attempts=5)
        pipeline.problem('01', entry, declaration(self.ENTRY, self.START))
        # The round's best was measured by the pipeline already; local search must not measure it again.
        best_measured = [k for k in quick.kwargs if k['measure'] and k['body'] == 'by\n  exact True.intro\n']
        self.assertEqual(len(best_measured), 1)


class LeanJsonAndTimeoutTests(unittest.TestCase):
    def build(self, root, script):
        import os
        repo = root/'repo'; repo.mkdir()
        (repo/'M.lean').write_text('theorem t : True := by trivial\n')
        (repo/'lean-toolchain').write_text('leanprover/lean4:v4.27.0\n')
        lake = root/'lake'; lake.write_text('#!/bin/sh\n' + script + '\n'); os.chmod(lake, 0o755)
        from rma.reduction.lean import LeanVerifier
        return LeanVerifier({'demo': [repo]}, lake, timeout=30)

    ENTRY = {'name': 't', 'source': 'demo', 'file_path': 'M.lean', 'statement': 'theorem t : True',
             'src': 'theorem t : True := by trivial\n'}

    def test_json_mode_recovers_information_messages_and_keeps_the_audit(self):
        script = ('case "$*" in *--json*) ;; *) echo "plain mode requested"; exit 3;; esac\n'
                  'echo \'{"severity":"information","pos":{"line":5,"column":2},"endPos":{"line":5,"column":13},'
                  '"data":"⊢ True","kind":"trace","fileName":"x.lean"}\'\n'
                  'echo \'{"severity":"information","pos":{"line":6,"column":0},"data":"\\u0027t\\u0027 does not depend on any axioms",'
                  '"kind":"[anonymous]","fileName":"x.lean"}\'\n'
                  'echo \'{"severity":"warning","pos":{"line":5,"column":4},"data":"unused variable","kind":"","fileName":"x.lean"}\'\n'
                  'echo not-json-noise\nexit 0')
        with tempfile.TemporaryDirectory() as d:
            m = self.build(Path(d), script).verify(self.ENTRY, 'by\n  trace_state\n  trivial', measure=False, messages=True)
        self.assertTrue(m.valid)                                              # the audit line was recovered from JSON
        self.assertEqual([x['severity'] for x in m.messages], ['information', 'information', 'warning'])
        self.assertEqual(m.infos()[0]['text'], '⊢ True')
        self.assertIn('x.lean:5:2: information: ⊢ True', m.log); self.assertIn('not-json-noise', m.log)
        self.assertEqual(m.summary()['messages'], 3)
        self.assertTrue(m.warnings[0]['message'].startswith('unused variable'))   # diagnostics parse the synthesized log

    def test_per_call_timeout_kills_the_compile_and_is_capped_by_the_verifier(self):
        import time
        with tempfile.TemporaryDirectory() as d:
            verifier = self.build(Path(d), 'sleep 20')
            started = time.monotonic()
            m = verifier.verify(self.ENTRY, 'by trivial', measure=False, timeout=1)
            self.assertLess(time.monotonic()-started, 10)
        self.assertFalse(m.valid); self.assertTrue(m.timed_out); self.assertIn('timeout', m.log)
        self.assertGreater(m.seconds, 0.5)


class ConcurrentSolverTests(unittest.TestCase):
    """Top-k critic issues are patched at once: k solver calls overlap, k candidates compile on the pool,
    the best is promoted and the others are recorded as failed moves the next round can read."""
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}
    START = 'by\n  classical\n  have h : True := True.intro\n  simp only [and_self]\n  exact h\n'
    ISSUES = [{'kind': 'redundant_step', 'excerpt': 'classical\n', 'proposal': 'drop classical',
               'tokens_saved': 1, 'heartbeats_saved': 0},
              {'kind': 'redundant_step', 'excerpt': 'have h : True := True.intro\n  simp only [and_self]\n  exact h',
               'proposal': 'close directly', 'tokens_saved': 12, 'heartbeats_saved': 100},
              {'kind': 'unused_tactic', 'excerpt': 'simp only [and_self]\n', 'proposal': 'delete the simp',
               'tokens_saved': 4, 'heartbeats_saved': 10, 'line': 99}]           # line 99: no deterministic fix possible
    PATCHES = {'drop classical': {'replaced_text': 'classical\n  ', 'replacement': ''},
               'close directly': {'replaced_text': 'have h : True := True.intro\n  simp only [and_self]\n  exact h',
                                  'replacement': 'exact True.intro'},
               'delete the simp': {'replaced_text': 'simp only [and_self]', 'replacement': 'exact fail'}}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def test_three_issues_are_patched_concurrently_and_the_best_wins(self):
        import time
        lock, live = threading.Lock(), {'active': 0, 'peak': 0}
        calls = []
        def backend(unit, obs):
            with lock:
                live['active'] += 1; live['peak'] = max(live['peak'], live['active'])
            try:
                time.sleep(0.2); calls.append(unit)
                if unit == 'reduce.critic': return json.dumps(self.ISSUES)
                asked = obs[obs.index('Issue to repair'):][:300]            # the one issue this call is about
                return json.dumps(self.PATCHES[next(k for k in self.PATCHES if k in asked)])
            finally:
                with lock: live['active'] -= 1
        from rma.reduction.core import CorePipeline
        pipeline = CorePipeline(self.root, SizeVerifier(), backend, model='gpt-6-astra', rounds=1, issues_per_round=3,
                                ablations={'critic.structural', 'meeting'}, compile_jobs=3, repair_threshold=float('inf'))
        result = pipeline.problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertEqual(calls.count('reduce.solver'), 3)
        self.assertGreaterEqual(live['peak'], 2)                              # solver calls overlapped
        # drop-classical also beat the wave's starting proof: it is re-applied to the promoted one, as serial gating would.
        self.assertEqual(result['proof'], declaration(self.ENTRY, 'by\n  exact True.intro\n'))
        state = json.loads((self.root/'problems/01/state.json').read_text())
        outcomes = {a['tag']: a['status'] for a in state['attempts'] if a['unit'] == 'reduce.solver'}
        # The queue is ranked by expected gain: close-directly (193 pts), delete-the-simp, drop-classical.
        self.assertEqual(outcomes['r1-solver-1'], 'promoted')                  # the largest measured gain
        self.assertEqual(outcomes['r1-solver-2'], 'measured')                 # did not compile
        self.assertEqual(outcomes['r1-solver-3'], 'superseded')               # lost to the promoted one in its wave
        self.assertEqual(outcomes['r1-solver-3-rebased'], 'promoted')         # ... and won once rebased onto it
        self.assertNotIn('wontfix', [r.meta.get('status') for r in
                                     ReductionStore.open(self.root/'problems/01/research', '01', 'lean_reduce').issues
                                     if r.meta.get('proposal') == 'drop classical'])
        store = ReductionStore.open(self.root/'problems/01/research', '01', 'lean_reduce')
        failed = [r.body for r in store.concepts if r.kind == 'failed_move']
        self.assertEqual(len(failed), 1)                                      # only the patch that did not compile
        self.assertFalse(any('did not raise the problem score' in f for f in failed))

    def test_budget_stop_mid_wave_still_evaluates_paid_candidates(self):
        def backend(unit, obs):
            if unit == 'reduce.critic': return json.dumps(self.ISSUES)
            asked = obs[obs.index('Issue to repair'):][:300]
            if 'drop classical' in asked: raise BudgetExceeded('full')
            return json.dumps(self.PATCHES[next(k for k in self.PATCHES if k in asked)])
        from rma.reduction.core import CorePipeline
        result = CorePipeline(self.root, SizeVerifier(), backend, model='gpt-6-astra', rounds=1, issues_per_round=3,
                              ablations={'critic.structural', 'meeting'}, compile_jobs=3,
                              repair_threshold=float('inf')).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertEqual(result['proof'], declaration(self.ENTRY, 'by\n  classical\n  exact True.intro\n'))
        state = json.loads((self.root/'problems/01/state.json').read_text())
        outcomes = {a['tag']: a['status'] for a in state['attempts'] if a['unit'] == 'reduce.solver'}
        self.assertEqual(outcomes, {'r1-solver-1': 'promoted', 'r1-solver-2': 'measured',
                                    'r1-solver-3': 'budget_exhausted'})

    def test_solver_wave_stops_cleanly_on_budget(self):
        def backend(unit, obs):
            if unit == 'reduce.critic': return json.dumps(self.ISSUES)
            raise BudgetExceeded('full')
        from rma.reduction.core import CorePipeline
        result = CorePipeline(self.root, SizeVerifier(), backend, model='gpt-6-astra', rounds=1, issues_per_round=3,
                              ablations={'critic.structural', 'meeting'}).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertEqual(result['stop_reason'], 'budget_exhausted'); self.assertFalse(result['improved'])


class ChainOfStatesJsonTests(unittest.TestCase):
    """Proof states come through the `lean --json` channel; the legacy text-log parse stays as fallback."""
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}

    def test_states_are_read_from_structured_messages(self):
        from rma.reduction.core import chain_of_states
        class JsonVerifier(SizeVerifier):
            def verify(self, entry, body, measure=True, version=0, options=(), timeout=None, messages=False):
                m = super().verify(entry, body, measure, version)
                if messages and 'trace_state' in body:
                    decl = declaration(entry, body); offset = decl[:decl.index(body.strip())].count('\n')
                    # the second inserted trace_state (before original line 3) sits on probe line 4
                    m.messages = [{'line': 4+offset, 'col': 2, 'rel_line': 4+offset, 'severity': 'information', 'kind': 'trace',
                                   'text': 'h : True\n⊢ True'},
                                  {'line': 9, 'col': 0, 'rel_line': 8, 'severity': 'information', 'kind': '',
                                   'text': "'demo' does not depend on any axioms"}]
                return m
        text = chain_of_states(JsonVerifier(), self.ENTRY, 'by\n  intro h\n  exact h\n')
        self.assertIn('state before line 3', text); self.assertIn('⊢ True', text)
        self.assertNotIn('axioms', text)                          # non-goal information messages are not states


class ReviseDedupTests(unittest.TestCase):
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}
    START = 'by\n  have h : True := True.intro\n  exact h\n'
    MEETING = json.dumps({'record': 'r', 'action_plan': {'summary': 'shorten', 'steps': ['close it']}, 'insights': []})

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def test_duplicate_revise_gets_one_informed_retry_and_prompts_list_evaluated_candidates(self):
        calls = []
        revises = iter(['```lean\n' + self.START + '```',                   # the current best, resubmitted
                        '```lean\nby\n  trivial\n```'])
        def backend(unit, obs):
            calls.append((unit, obs))
            if unit == 'reduce.critic':
                return json.dumps([{'kind': 'redundant_step', 'excerpt': 'have h : True := True.intro\n  exact h',
                                    'proposal': 'close directly', 'tokens_saved': 6, 'heartbeats_saved': 0}])
            if unit == 'reduce.solver':
                return json.dumps({'replaced_text': 'have h : True := True.intro\n  exact h', 'replacement': 'exact fail'})
            if unit == 'reduce.meeting': return self.MEETING
            return next(revises)
        from rma.reduction.core import CorePipeline
        CorePipeline(self.root, SizeVerifier(), backend, model='gpt-6-astra', rounds=1, issues_per_round=1,
                     ablations={'critic.structural'}, repair_threshold=float('inf')).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        revise_calls = [obs for unit, obs in calls if unit == 'reduce.revise']
        self.assertEqual(len(revise_calls), 2)
        self.assertIn('Already evaluated on this problem', revise_calls[0])
        self.assertIn('r1-solver-1 (measured): ', revise_calls[0]); self.assertIn('+  exact fail', revise_calls[0])
        self.assertIn('identical (modulo comments) to an already-evaluated candidate', revise_calls[1])
        self.assertIn('the current best proof', revise_calls[1])
        state = json.loads((self.root/'problems/01/state.json').read_text())
        tags = {a['tag']: a['status'] for a in state['attempts']}
        self.assertEqual(tags['r1-revise'], 'duplicate'); self.assertIn(tags['r1-revise-retry'], ('promoted', 'not_better'))


class PlaybookMoveTests(unittest.TestCase):
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
             'src': 'theorem demo : True := by trivial\n'}
    START = 'by\n  have h : True := True.intro\n  exact h\n'
    CRITIC = json.dumps([{'kind': 'redundant_step', 'excerpt': 'have h : True := True.intro\n  exact h',
                          'proposal': 'close directly', 'tokens_saved': 6, 'heartbeats_saved': 0}])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def test_moves_are_recorded_per_row_and_lessons_reach_the_next_rows_solver(self):
        from rma.reduction.core import CorePipeline
        from rma.reduction.playbook import Playbook
        book = Playbook(self.root/'playbook.jsonl')
        calls = []
        def good(unit, obs):
            calls.append((unit, obs))
            return self.CRITIC if unit == 'reduce.critic' else json.dumps(
                {'replaced_text': 'have h : True := True.intro\n  exact h', 'replacement': 'exact True.intro'})
        def bad(unit, obs):
            calls.append((unit, obs))
            return self.CRITIC if unit == 'reduce.critic' else json.dumps(
                {'replaced_text': 'exact h', 'replacement': 'exact fail'})
        common = dict(model='gpt-6-astra', rounds=1, issues_per_round=1, ablations={'critic.structural', 'meeting'},
                      playbook=book, repair_threshold=float('inf'))
        CorePipeline(self.root/'run', SizeVerifier(), bad, **common).problem('01', self.ENTRY, declaration(self.ENTRY, self.START))
        CorePipeline(self.root/'run', SizeVerifier(), good, **common).problem('02', self.ENTRY, declaration(self.ENTRY, self.START))
        rows = book.entries()
        self.assertEqual([(r['id'], r['outcome']) for r in rows], [('01', 'failed'), ('02', 'promoted')])
        self.assertEqual(rows[1]['unit'], 'reduce.solver'); self.assertIn('h', rows[1]['dropped'])
        self.assertGreater(rows[1]['points'], 0)
        second_solver = next(obs for unit, obs in calls[2:] if unit == 'reduce.solver')
        self.assertIn('Verified reduction moves from other problems', second_solver)
        self.assertIn('reduce.solver redundant_step FAILED on 1 move', second_solver)
        self.assertNotIn('exact True.intro\n\nProof', second_solver)     # vocabulary and excerpts only, never proofs
        lessons = book.lessons(exclude='01')
        self.assertIn('[02] reduce.solver redundant_step PROMOTED', lessons); self.assertNotIn('[01]', lessons.split('FAILED')[0])
        quiet = []
        CorePipeline(self.root/'run', SizeVerifier(), lambda u, o: quiet.append(o) or good(u, o),
                     **dict(common, ablations={'critic.structural', 'meeting', 'insights'})).problem('03', self.ENTRY, declaration(self.ENTRY, self.START))
        self.assertFalse(any('Verified reduction moves' in o for o in quiet))


class RoutingTests(unittest.TestCase):
    """--critic-model / --solver-model route units to different backends on ONE ledger, each priced at its own rate."""
    class Fake:
        def __init__(self, model, ledger, max_output=12000):
            self.model, self.ledger, self.max_output, self.scope, self.calls = model, ledger, max_output, None, []
        def scoped(self, scope):
            import copy; c = copy.copy(self); c.scope = scope; c.calls = self.calls; return c
        def probe(self): return {'model': self.model, 'url': 'test', 'reply': 'OK', 'usage': {}, 'reserved_usd': 0.0}
        def __call__(self, unit, obs):
            rec = self.ledger.reserve(obs, self.max_output, scope=self.scope, model=self.model, unit=unit)
            self.ledger.finish(rec['id'], status='completed', settle_usage={'input_tokens': 1000, 'output_tokens': 1000})
            self.calls.append(unit); return '[]'

    def test_routed_backend_dispatches_per_unit_and_settles_at_each_models_price(self):
        from rma.reduction.backend import RoutedBackend
        with tempfile.TemporaryDirectory() as d:
            ledger = Ledger(Path(d)/'usage.jsonl', 100, 10., 50., model_rates={'claude-opus-5': (5., 25.)})
            gpt, claude = self.Fake('gpt-6-astra', ledger), self.Fake('claude-opus-5', ledger)
            routed = RoutedBackend(gpt, {'reduce.critic': claude}).scoped('07')
            routed('reduce.critic', 'x'); routed('reduce.solver', 'y'); routed('preflight', 'z')
            self.assertEqual(claude.calls, ['reduce.critic']); self.assertEqual(gpt.calls, ['reduce.solver', 'preflight'])
            by_unit = {e['unit']: e for e in ledger.entries()}
            self.assertAlmostEqual(by_unit['reduce.critic']['reserved_usd'], (1000*5 + 1000*25)/1e6)
            self.assertAlmostEqual(by_unit['reduce.solver']['reserved_usd'], (1000*10 + 1000*50)/1e6)
            self.assertEqual(by_unit['reduce.critic']['scope'], '07')
            self.assertEqual(routed.for_unit('reduce.critic').model, 'claude-opus-5'); self.assertEqual(routed.model, 'gpt-6-astra')
            self.assertEqual(routed.probe()['routes']['reduce.critic']['model'], 'claude-opus-5')

    def test_cli_builds_routes_and_prices_them_on_one_ledger(self):
        from rma.cli import build_parser
        from rma.reduction import cli as reduce_cli
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = build_parser().parse_args(['reduce', '--out', str(root), '--credentials-file', str(root/'creds'),
                                              '--critic-model', 'claude-opus-5', '--solver-model', 'gpt-6-astra'])
            self.assertEqual(reduce_cli.unit_models(args), {'reduce.critic': 'claude-opus-5'})
            ledger = reduce_cli.make_ledger(args, root)
            self.assertEqual(ledger.rates_for('claude-opus-5'), (5., 25.)); self.assertEqual(ledger.rates_for('gpt-6-astra'), (10., 50.))
            built = []
            def fake_one(a, out, ledger, model):
                built.append(model); return self.Fake(model, ledger)
            with patch.object(reduce_cli, '_one_backend', side_effect=fake_one):
                backend = reduce_cli.make_backend(args, root, ledger)
            self.assertEqual(sorted(built), ['claude-opus-5', 'gpt-6-astra'])
            self.assertEqual(backend.for_unit('reduce.critic').model, 'claude-opus-5')
            self.assertEqual(backend.for_unit('reduce.revise').model, 'gpt-6-astra')
            plain = build_parser().parse_args(['reduce', '--out', str(root), '--credentials-file', str(root/'creds')])
            with patch.object(reduce_cli, '_one_backend', side_effect=fake_one):
                self.assertIsInstance(reduce_cli.make_backend(plain, root, ledger), self.Fake)   # no routing: the bare backend
            summary = reduce_cli.check_budget_shape(args)
            self.assertEqual(summary['unit_models'], {'reduce.critic': 'claude-opus-5'})
            self.assertAlmostEqual(summary['hold_per_call_usd']['claude-opus-5'], (20000*5 + 12000*25)/1e6)


class SimpSuggestionTests(unittest.TestCase):
    ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo (h : b = 0) : a + b = a',
             'src': 'theorem demo (h : b = 0) : a + b = a := by simp [h]\n'}
    BODY = 'by\n  subst h\n  simp [Nat.add_zero, foo] at *\n  simp_all\n'

    class JsonVerifier(SizeVerifier):
        """Answers the `simp?` probe with two `Try this:` messages shaped like Lean 4.27's `--json` output."""
        def __init__(self): super().__init__(); self.probes = []
        def verify(self, entry, body, measure=True, version=0, options=(), timeout=None, messages=False):
            m = super().verify(entry, body, measure, version)
            if messages:
                self.probes.append(body)
                decl = declaration(entry, body); offset = decl[:decl.index(body.strip())].count('\n')
                m.messages = [{'line': 3+offset, 'col': 2, 'rel_line': 3+offset, 'severity': 'information', 'kind': '',
                               'text': 'Try this:\n  [apply] simp only [Nat.add_zero] at *'},
                              {'line': 4+offset, 'col': 2, 'rel_line': 4+offset, 'severity': 'information', 'kind': '',
                               'text': 'Try this: simp_all only'}]
            return m

    def test_one_probe_yields_spliced_candidates(self):
        from rma.reduction.local_search import suggestion_candidates
        verifier = self.JsonVerifier()
        edits = list(suggestion_candidates(verifier, self.ENTRY, self.BODY))
        self.assertEqual(len(verifier.probes), 1)
        self.assertIn('simp? [Nat.add_zero, foo] at *', verifier.probes[0]); self.assertIn('simp_all?', verifier.probes[0])
        bodies = [e.body for e in edits]
        self.assertIn('by\n  subst h\n  simp only [Nat.add_zero] at *\n  simp_all\n', bodies)
        self.assertIn('by\n  subst h\n  simp [Nat.add_zero, foo] at *\n  simp_all only\n', bodies)
        self.assertIn('by\n  subst h\n  simp only [Nat.add_zero] at *\n  simp_all only\n', bodies)   # all suggestions
        self.assertTrue(all('?' not in b for b in bodies))

    def test_tactic_span_and_keyword_matching(self):
        from rma.reduction.local_search import _tactic_span, _SIMP_CALL
        line = '  simp [f (a, b), c] at h <;> simp_all'
        start = line.index('simp')
        self.assertEqual(line[start:_tactic_span(line, start)].strip(), 'simp [f (a, b), c] at h')
        self.assertEqual([m.group(1) for m in _SIMP_CALL.finditer('simp? [x]; simpa using h; simp_all; Foo.simp')],
                         ['simpa', 'simp_all'])

    def test_local_search_tries_suggestions_before_deletions(self):
        from rma.reduction.local_search import LocalSearch, suggestion_candidates
        verifier = self.JsonVerifier()
        with tempfile.TemporaryDirectory() as d:
            result = LocalSearch(verifier, lambda m: -m.tokens_proxy, max_attempts=1, jobs=1).run(
                self.ENTRY, self.BODY, Path(d), extra=lambda cur: suggestion_candidates(verifier, self.ENTRY, cur, Path(d)))
            self.assertTrue((Path(d)/'simp-probe.lean').exists())
        self.assertTrue(result['attempts'][0]['edit'].startswith('simp? suggestion'))
        self.assertTrue(result['improved']); self.assertIn('simp only [Nat.add_zero] at *', result['proof'])
