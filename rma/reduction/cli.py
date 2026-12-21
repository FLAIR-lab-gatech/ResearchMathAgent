"""CLI entry point; outputs are isolated from historical research solutions."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
import sys
from pathlib import Path
import zipfile
from .backend import (CONSERVATIVE_RATES, Ledger, MIN_OUTPUT_TOKENS, PLANNED_INPUT_TOKENS, ResponsesBackend,
                      RoutedBackend, UNITS, atomic_json, list_rates)
from rma.models import ModelConfigurationError
from .lean import LeanVerifier, declaration, proof_body
from .pipeline import ABLATIONS, ReductionPipeline
from .playbook import Playbook
from .score import listed_versions, parse_official, run_score
from rma.storage.locks import file_lock


def register(subparsers):
    p=subparsers.add_parser('reduce',help='Reduce Lean proofs with RMA state, GPT Responses, and kernel feedback.')
    p.add_argument('--benchmark',type=Path,help='Arena benchmark JSONL, including exact source declarations.')
    p.add_argument('--baseline',type=Path,help='Explicit user-provided best submission JSONL.')
    p.add_argument('--baseline-results',type=Path,help='Official results JSON for calibrated local selection.')
    p.add_argument('--manifest',type=Path,help='Map stable problem ids to names; defaults to baseline sibling manifest.json.')
    p.add_argument('--repo',action='append',default=[],metavar='CORPUS=PATH',help='Pinned source repo; repeat a corpus for cross-version checks.')
    p.add_argument('--measure-version',action='append',default=[],metavar='ID=VERSION',
                   help='Count heartbeats for this problem on the given toolchain, i.e. the version the Arena '
                        'measures it on. Default: the corpus\'s first --repo, which is an arbitrary choice and can '
                        'differ from the graded version by tens of heartbeats.')
    p.add_argument('--lake',type=Path,help='lake executable of the pinned toolchain.')
    p.add_argument('--elan-home',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',nargs='+',help='Manifest ids or exact theorem names; default all.')
    p.add_argument('--credentials-file',type=Path,help='External endpoint/key file; never copied into artifacts.')
    p.add_argument('--model',default='gpt-6-astra',help='Exact deployment name; never silently substituted.')
    for unit in ('critic','solver','meeting','revise'):
        p.add_argument(f'--{unit}-model',help=f'Deployment for the {unit} unit (default: --model). A claude-* name uses the '
                       'Foundry Claude backend, anything else the Responses backend; all units share one ledger.')
    p.add_argument('--effort',choices=['low','medium','high','xhigh','max'],default='high')
    v=p.add_argument_group('self-hosted open weights (--model vllm:<served-name>)')
    v.add_argument('--endpoint',help='OpenAI-compatible base URL of the local server, e.g. http://gh026:1242/v1.')
    v.add_argument('--endpoint-file',type=Path,help='JSON with {"url": ...} written by the serving job (read at start).')
    v.add_argument('--temperature',type=float,help='Sampling temperature for vllm:* models (server default if unset).')
    v.add_argument('--top-p',type=float,help='Nucleus sampling for vllm:* models.')
    v.add_argument('--chat-template-kwargs',type=json.loads,default=None,
                   help='JSON passed as chat_template_kwargs to vllm:* models, e.g. \'{"thinking": true, '
                        '"reasoning_effort": "high"}\'.')
    p.add_argument('--ledger',type=Path,help='Shared reservation JSONL; reuse to continue an existing budget.')
    p.add_argument('--budget-usd',type=float,default=100)
    p.add_argument('--per-problem-usd',type=float,help='Cap one problem so it cannot drain the shared budget.')
    p.add_argument('--input-rate',type=float,help='USD per million input tokens used to HOLD a call before dispatch '
                   '(default: the list price of --model, e.g. 10 for gpt-6-astra, 5 for claude-opus-5; 100 if unlisted).')
    p.add_argument('--output-rate',type=float,help='USD per million output tokens used to hold a call (default: list '
                   'price, e.g. 50 for gpt-6-astra, 25 for claude-opus-5; 500 if unlisted).')
    p.add_argument('--settle-input-rate',type=float,help='USD per million ACTUAL input tokens used to settle a completed call.')
    p.add_argument('--settle-output-rate',type=float,help='USD per million ACTUAL output tokens used to settle a completed call.')
    p.add_argument('--max-output-tokens',type=int,default=12000)
    p.add_argument('--context-budget',type=int,default=24000)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--strategies',type=int,choices=[1,2,3],default=2)
    p.add_argument('--repairs',type=int,default=1)
    p.add_argument('--beam',type=int,default=2,help='Kernel-verified parents kept per problem; 1 is greedy hill-climbing.')
    p.add_argument('--ablate',action='append',default=[],choices=list(ABLATIONS),
                   help='Disable one reduction mechanism for a controlled comparison; repeatable.')
    p.add_argument('--mode',choices=['flat','rma','golf'],default='rma',
                   help='rma (default): Algorithm 1 — a strategy-driven rewrite each round, critic issues from Lean '
                        'lints/proof states/an LM critic, localized patches with one compiler-feedback repair, grounded '
                        'library lookup, meeting, revise, concepts, and API-free local search. flat: the older '
                        'portfolio of full rewrites with beam/bandit/playbook. golf: per-problem tool-using golf '
                        'agents (rma/reduction/golf.py) that measure, profile, search the library and upstream '
                        'history, and compile variants through this harness; improvements are gated and promoted.')
    g=p.add_argument_group('golf agents (--mode golf)')
    g.add_argument('--golf-agents',type=int,default=3,help='Concurrent agents per problem, each with its own focus '
                   '(local golf / different route / heartbeat profiling); they share the problem\'s best proof.')
    g.add_argument('--golf-sessions',type=int,default=2,help='Sessions per agent; a new session starts a fresh '
                   'transcript but keeps the notes and the best proof.')
    g.add_argument('--golf-turns',type=int,default=16,help='Turns (model calls) per session.')
    g.add_argument('--golf-context',type=int,default=40000,help='Prompt size cap (tokens) of one golf turn.')
    g.add_argument('--golf-memory',type=Path,help='Persistent golf memory (rma/reduction/memory.py): every measured '
                   'body, note and promotion of every earlier run, per theorem. Read at each problem\'s start (cached '
                   'system prompt + free re-measures) and written as the run goes. Keep it outside the public repo.')
    g.add_argument('--golf-stagger',type=float,default=600,help='Seconds the other agents of a problem wait for '
                   'agent 0\'s first call, so they read its cached system prompt instead of writing it again (0: no wait).')
    g.add_argument('--golf-foci',type=lambda t:[x.strip() for x in t.split(',') if x.strip()],default=None,
                   help='Comma-separated focus per agent, cycled: local, route, profile, length, rewrite, speed (default: '
                        'chosen by the remaining points on each axis). rewrite = new skeleton + `fill` sub-agents; '
                        'speed = cut the expensive automation of the best proof into holes that `fill` closes by score.')
    g.add_argument('--golf-fill-n',type=int,default=3,help='Alternatives each `fill` helper agent proposes per hole.')
    g.add_argument('--golf-limit-wait',type=float,default=6*3600,help='Seconds a golf call waits out a subscription '
                   'usage limit (polling every 5 minutes) before the problem stops with usage_limit.')
    g.add_argument('--golf-loo',action='store_true',help='Leave-one-out replay: hide each theorem\'s own memory and '
                   'lessons, to measure transfer instead of continuing earlier work.')
    p.add_argument('--max-lean',type=int,help='At most this many Lean processes at once across the whole run '
                   '(problems x agents x gate checks); bounds memory on a shared login node.')
    p.add_argument('--olean-cache',type=Path,help='Directory for local-disk olean caches: compiles then run the '
                   'toolchain\'s lean with LEAN_PATH instead of `lake env lean` (same file, same heartbeats, '
                   'minutes faster on a network file system). Built on first use per repository.')
    p.add_argument('--issues-per-round',type=int,default=3,help='rma mode: top-k critic issues patched CONCURRENTLY per '
                   'round (their candidates compile in parallel; the best is promoted, the rest become failed-move memory).')
    p.add_argument('--compile-jobs',type=int,default=4,help='Parallel Lean compiles per problem for the independent + '
                   'cross-version gate, candidate batches and local search.')
    p.add_argument('--timeout-factor',type=float,default=3.0,help='Per-corpus compile timeout = max(--timeout-floor, '
                   'factor x baseline compile seconds), never above --timeout.')
    p.add_argument('--timeout-floor',type=int,default=300,help='Floor (seconds) of the derived per-corpus compile timeout.')
    p.add_argument('--local-search-max-baseline-seconds',type=float,default=300,
                   help='rma mode: skip the blind deletion local search when the baseline compile took longer than this.')
    p.add_argument('--rma-ablate',action='append',default=[],
                   choices=['critic.lm','critic.structural','literature','meeting','concepts','insights','evaluator-feedback'],
                   help='rma mode: switch one RMA unit off for a controlled comparison; repeatable.')
    p.add_argument('--no-rewrite-first',action='store_true',help='rma mode: skip the strategy-driven opening rewrite.')
    p.add_argument('--local-search-attempts',type=int,default=8,
                   help='rma mode: API-free local-search compiles on each round\'s best (0 disables).')
    p.add_argument('--playbook',type=Path,help='Shared cross-problem lesson file; defaults to OUT/playbook.jsonl.')
    p.add_argument('--knowledge',type=Path,help='rma mode: cross-track knowledge pack (rma.reduction.knowledge.build); '
                   'each row sees other rows\' worked examples and lessons, never its own.')
    p.add_argument('--jobs',type=int,default=1,help='Concurrent problem workers; each has an isolated store and Lean file.')
    p.add_argument('--timeout',type=int,default=90,help='Lean process-group timeout in seconds.')
    p.add_argument('--api-timeout',type=int,default=900)
    p.add_argument('--hints',type=Path,help='Explicit JSON map id -> scoped library facts allowed in model context.')
    p.add_argument('--local-context',action='store_true',help='Retrieve only referenced declarations preceding the target in its own source file.')
    p.add_argument('--resume',action='store_true')
    q=p.add_argument_group('quick passes (easy problems first, several times, before the slow ones)')
    q.add_argument('--quick-passes',type=int,default=0,help='rma mode: run this many fast passes over the EASY problems '
                   'before the normal run; every pass gives each easy problem --quick-rounds more rounds.')
    q.add_argument('--quick-rounds',type=int,default=1,help='Rounds each easy problem gets per quick pass.')
    q.add_argument('--quick-timeout',type=int,default=600,help='Lean cap (s) inside quick passes. A problem whose starting '
                   'proof compiles slower than this is HARD: deferred to the normal run, never blocks a quick pass.')
    q.add_argument('--quick-problem-seconds',type=int,default=2400,help='Wall clock (s) one problem may use per quick pass; '
                   'no new round starts after it (state kept, resumed next pass).')
    q.add_argument('--quick-only',action='store_true',help='Stop after the quick passes (skip the slow normal run).')
    p.add_argument('--dry-run',action='store_true',help='Validate inputs and emit a plan without compiling or calling API.')
    p.add_argument('--probe',action='store_true',help='Make one minimal live call to check endpoint, key and deployment, then exit.')
    p.add_argument('--report',action='store_true',help='Render OUT/report.md from finished runs; no API call, no Lean.')
    p.add_argument('--compare',action='append',default=[],type=Path,help='Further finished run directories for the summary table; repeatable.')
    p.add_argument('--no-preflight',action='store_true',help='Skip the automatic pre-run endpoint probe.')
    p.set_defaults(func=run_reduce)


def load_rows(path):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len({x['name'] for x in rows})!=len(rows): raise ValueError(f'Duplicate theorem in {path}')
    return rows


def run_reduce(args):
    try:
        if args.report: return _report(args)
        return _probe(args) if args.probe else _run(args)
    except (ValueError, OSError, KeyError, ModelConfigurationError) as exc:
        print(f'rma reduce: {exc}')
        return 1


def unit_models(args) -> dict:
    """unit name -> deployment, for the units routed away from --model."""
    chosen={'reduce.critic':getattr(args,'critic_model',None),'reduce.solver':getattr(args,'solver_model',None),
            'reduce.meeting':getattr(args,'meeting_model',None),
            'reduce.revise':getattr(args,'revise_model',None) or getattr(args,'solver_model',None)}
    return {u:m for u,m in chosen.items() if m and m!=args.model}


def planning_rates(args) -> tuple:
    """(input, output) USD per million used to hold the primary model's calls."""
    listed=list_rates(args.model) or CONSERVATIVE_RATES
    return (args.input_rate if args.input_rate is not None else listed[0],
            args.output_rate if args.output_rate is not None else listed[1])


def make_ledger(args, out: Path) -> Ledger:
    rin,rout=planning_rates(args)
    # Every routed deployment is planned and settled at its own list price on the shared ledger.
    routed=set(unit_models(args).values())
    model_rates={m:list_rates(m) or CONSERVATIVE_RATES for m in routed}
    # An unlisted routed deployment is held conservatively but settled like the primary model: at
    # --settle-*-rate when given, never silently at the 10x conservative hold rate alone.
    settle={m:(args.settle_input_rate or CONSERVATIVE_RATES[0],args.settle_output_rate or CONSERVATIVE_RATES[1])
            for m in routed if list_rates(m) is None
            and (args.settle_input_rate is not None or args.settle_output_rate is not None)}
    return Ledger(args.ledger or out/'usage.jsonl',args.budget_usd,rin,rout,
                  settle_input_rate=args.settle_input_rate,settle_output_rate=args.settle_output_rate,
                  scope_limit=args.per_problem_usd,model_rates=model_rates,settle_model_rates=settle)


def _one_backend(args, out: Path, ledger: Ledger, model: str):
    if model.startswith('vllm:'):
        # Open-source track: a self-hosted open-weights model behind vLLM's /v1/chat/completions.
        from .local_backend import ChatCompletionsBackend, resolve_endpoint
        return ChatCompletionsBackend(model=model,ledger=ledger,artifacts=out/'api',
            endpoint=resolve_endpoint(getattr(args,'endpoint',None),getattr(args,'endpoint_file',None)),
            max_output=args.max_output_tokens,timeout=args.api_timeout,temperature=getattr(args,'temperature',None),
            top_p=getattr(args,'top_p',None),chat_template_kwargs=getattr(args,'chat_template_kwargs',None))
    if model.startswith('claude-cli'):
        # Claude Code CLI on this machine's subscription login: no key, no max_tokens truncation.
        from .cli_backend import ClaudeCLIBackend
        from .cli_backend import release_limit_refusals
        released=release_limit_refusals(ledger,out/'api')
        if released:
            print(f'released {released} subscription-refused call(s) held in the ledger',file=sys.stderr)
        return ClaudeCLIBackend(model=model,ledger=ledger,artifacts=out/'api',effort=args.effort,
            max_output=args.max_output_tokens,timeout=args.api_timeout)
    if model.startswith('claude'):
        # Claude deployments on Microsoft Foundry: key from ~/.config/claude/foundry.env or env.
        from .claude_backend import ClaudeBackend
        return ClaudeBackend(model=model,ledger=ledger,artifacts=out/'api',effort=args.effort,
            max_output=args.max_output_tokens,timeout=args.api_timeout)
    if not args.credentials_file: raise ValueError('--credentials-file required for paid runs')
    return ResponsesBackend.from_file(args.credentials_file,model=model,ledger=ledger,
        artifacts=out/'api',effort=args.effort,max_output=args.max_output_tokens,timeout=args.api_timeout)


def make_backend(args, out: Path, ledger: Ledger):
    default=_one_backend(args,out,ledger,args.model)
    routed=unit_models(args)
    if not routed: return default
    built={}
    for unit,model in routed.items():
        built.setdefault(model,_one_backend(args,out,ledger,model))
    return RoutedBackend(default,{u:built[m] for u,m in routed.items()})


def check_budget_shape(args):
    """Fail at plan time when a cap cannot pay for a single call, instead of a run that silently
    degrades to local-search-only (rma_reduce_budget45: --per-problem-usd 3 under an 8 USD hold made
    zero API calls). Returns the plan's budget summary."""
    rin,rout=planning_rates(args)
    rates={args.model:(rin,rout)}
    rates.update({m:list_rates(m) or CONSERVATIVE_RATES for m in unit_models(args).values()})
    smallest=min((PLANNED_INPUT_TOKENS*i+MIN_OUTPUT_TOKENS*o)/1e6 for i,o in rates.values())
    full={m:(PLANNED_INPUT_TOKENS*i+args.max_output_tokens*o)/1e6 for m,(i,o) in rates.items()}
    for name,cap in (('--budget-usd',args.budget_usd),('--per-problem-usd',args.per_problem_usd)):
        if cap is not None and cap<smallest:
            raise ValueError(f'{name} {cap} cannot pay for even one {MIN_OUTPUT_TOKENS}-token call '
                             f'(smallest hold {smallest:.3f} USD at {min(rates.values())} USD per M); raise the cap or lower the rates')
    summary={'planning_rates_usd_per_m':{m:list(r) for m,r in rates.items()},'hold_per_call_usd':full,
             'unit_models':unit_models(args)}
    cap=args.per_problem_usd
    if cap is not None and any(h>cap for h in full.values()):
        summary['note']=(f'--per-problem-usd {cap} is below the full {args.max_output_tokens}-token hold; calls shrink '
                         f'their completion cap to fit (never below {MIN_OUTPUT_TOKENS} tokens)')
    return summary


def _probe(args):
    """One metered live call; the cheapest way to find out the deployment is wrong."""
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    ledger=make_ledger(args,out)
    result=make_backend(args,out,ledger).probe()
    atomic_json(out/'preflight.json',dict(result,ledger=ledger.summary()))
    print(json.dumps(dict(result,ledger=ledger.summary()),indent=2))
    return 0


def _report(args):
    from .report import load, render
    out=args.out.resolve()
    text=render(load(out),[load(path) for path in args.compare])
    (out/'report.md').write_text(text);print(text)
    return 0


def _run(args):
    if min(args.rounds,args.jobs,args.max_output_tokens,args.context_budget,args.timeout,args.api_timeout,args.beam,
           args.compile_jobs,args.timeout_floor)<1 or args.repairs<0 or args.timeout_factor<=0:
        raise ValueError('Round, job, beam, token, compile-job and timeout limits must be positive; repairs nonnegative')
    for flag in ('benchmark','baseline','lake'):
        if getattr(args,flag) is None: raise ValueError(f'--{flag} is required for a reduction run')
    if args.quick_passes and args.mode!='rma': raise ValueError('--quick-passes needs --mode rma')
    if args.quick_passes<0 or min(args.quick_rounds,args.quick_timeout,args.quick_problem_seconds)<1:
        raise ValueError('Quick-pass limits must be positive')
    entries=load_rows(args.benchmark);baseline=load_rows(args.baseline)
    byname={x['name']:x for x in entries};base={x['name']:x['proof'] for x in baseline}
    if set(base)!=set(byname): raise ValueError('Baseline must contain exactly the benchmark theorem set')
    for name,proof in base.items():proof_body(byname[name]['statement'],proof)
    manifest_path=args.manifest or args.baseline.parent/'manifest.json'
    if manifest_path.exists(): ids={x['name']:str(x['id']) for x in json.loads(manifest_path.read_text())}
    else: ids={x['name']:f'{i:02}' for i,x in enumerate(entries,1)}
    if set(ids)!=set(byname) or len(set(ids.values()))!=len(ids):raise ValueError('Manifest does not match benchmark')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',i) for i in ids.values()):raise ValueError('Unsafe problem id')
    selected=[e for e in entries if not args.ids or e['name'] in args.ids or ids[e['name']] in args.ids]
    if args.ids and set(args.ids)-{v for e in selected for v in [e['name'],ids[e['name']]]}:
        raise ValueError('Unknown requested problem id/name')
    repos={}
    for spec in args.repo:
        name,path=spec.split('=',1);repos.setdefault(name,[]).append(Path(path).resolve())
    if any(e['source'] not in repos for e in selected):raise ValueError('Missing --repo for selected corpus')
    # Per-problem measurement toolchain (see ReductionPipeline.problem). Parsed and validated before the
    # run starts -- and before --dry-run prints the plan -- so a typo fails fast instead of silently
    # measuring on whichever --repo happened to come first.
    # An explicit pin that cannot be honoured must NOT fall back to index 0: that is precisely the
    # accidental measurement version the flag exists to remove. Both checks run here, before the plan
    # is written, so --dry-run fails on a bad pin too.
    pins={};byid={ids[e['name']]:e for e in entries}
    for spec in args.measure_version:
        i,ver=spec.split('=',1)
        if i not in byid:raise ValueError(f'--measure-version for unknown problem id {i}')
        entry=byid[i];listed=listed_versions(entry)
        if listed and ver not in listed:
            raise ValueError(f'--measure-version {i}={ver}: the Arena does not list that toolchain for '
                             f'this problem (listed: {listed})')
        configured=[]
        for repo in repos.get(entry['source'],[]):
            try:configured.append((repo/'lean-toolchain').read_text().strip().split(':')[-1])
            except OSError:pass
        # A pin for a problem outside this run keeps its listed-version check but needs no repository.
        if repos.get(entry['source']) and ver not in configured:
            raise ValueError(f'--measure-version {i}={ver}: no --repo for corpus {entry["source"]} '
                             f'provides that toolchain (configured: {configured})')
        pins[i]=ver
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    fingerprint={'benchmark':hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
                 'baseline':hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 'model':args.model,'repos':{k:[str(p) for p in v] for k,v in repos.items()},
                 # Heartbeats from different toolchains are not comparable, so a resume that changes a
                 # problem's measurement version would silently mix them inside one run's state.
                 'measure_versions':pins,'sources':{}}
    for e in selected:
        for repo in repos[e['source']]:
            source_path=(repo/e['file_path']).resolve()
            if not source_path.is_relative_to(repo):raise ValueError('Benchmark path escapes repository')
            # An older checkout of the corpus may predate this problem's file; that tree simply cannot
            # host it (its version is not listed for the problem), which must not abort the whole run.
            if e['source']!='putnambench' and not source_path.exists():
                fingerprint['sources'][str(repo)+'/'+e['name']]='absent';continue
            source=(e['header']+e['src']) if e['source']=='putnambench' else source_path.read_text()
            fingerprint['sources'][str(repo)+'/'+e['name']]=hashlib.sha256(
                (source+(repo/'lean-toolchain').read_text()).encode()).hexdigest()
    with file_lock(out,'reduce-run'):
        configfile=out/'inputs.json'
        if configfile.exists():
            # A resume may select a different subset of the SAME run: shared inputs must be
            # identical and every source already fingerprinted must still match.
            stored=json.loads(configfile.read_text())
            clash=[k for k,v in fingerprint['sources'].items() if stored['sources'].get(k,v)!=v]
            # A run recorded before --measure-version existed has no such key, so an absent entry and
            # "no pins" must compare equal; any real change of measurement version still fails the resume.
            if clash or any(stored.get(k)!=fingerprint[k] for k in ('benchmark','baseline','model','repos')) \
                     or (stored.get('measure_versions') or {})!=(fingerprint['measure_versions'] or {}):
                raise ValueError('Run inputs/model/source changed; use a new output directory')
            fingerprint['sources']={**stored['sources'],**fingerprint['sources']}
        if (out/'results.json').exists() and not args.resume and not args.dry_run:
            raise ValueError('Run exists; use --resume')
        atomic_json(configfile,fingerprint)
        plan={'model':args.model,'ids':[ids[e['name']] for e in selected],'measure_versions':pins,
              'rounds':args.rounds,'strategies':args.strategies,'repairs':args.repairs,'jobs':args.jobs,
              'beam':args.beam,'ablate':sorted(set(args.ablate)),'mode':args.mode,
              'issues_per_round':args.issues_per_round,'rma_ablate':sorted(set(args.rma_ablate)),
              'rewrite_first':not args.no_rewrite_first,'local_search_attempts':args.local_search_attempts,
              'context_budget':args.context_budget,'max_output_tokens':args.max_output_tokens,
              'budget_usd':args.budget_usd,'per_problem_usd':args.per_problem_usd,
              'budget':check_budget_shape(args),'compile_jobs':args.compile_jobs,
              'timeout':{'cap':args.timeout,'factor':args.timeout_factor,'floor':args.timeout_floor},
              'local_search_max_baseline_seconds':args.local_search_max_baseline_seconds,
              'quick':({'passes':args.quick_passes,'rounds':args.quick_rounds,'timeout':args.quick_timeout,
                        'problem_seconds':args.quick_problem_seconds,'then_normal_run':not args.quick_only}
                       if args.quick_passes else None),
              'knowledge':str(args.knowledge) if getattr(args,'knowledge',None) else None,
              'golf':({'agents':args.golf_agents,'sessions':args.golf_sessions,'turns':args.golf_turns,
                       'context_tokens':args.golf_context,'memory':str(args.golf_memory) if args.golf_memory else None,
                       'loo':args.golf_loo,'stagger':args.golf_stagger,'foci':args.golf_foci,'fill_n':args.golf_fill_n} if args.mode=='golf' else None),
              'olean_cache':str(args.olean_cache) if args.olean_cache else None,'max_lean':args.max_lean,
              'provider':('self-hosted open weights via vLLM chat completions' if args.model.startswith('vllm:') else
                          'Claude Code CLI (subscription)' if args.model.startswith('claude-cli') else
                          'Claude on Foundry' if args.model.startswith('claude') else 'Responses (external credentials)')
                         +(' + per-unit routing '+json.dumps(unit_models(args)) if unit_models(args) else ''),
              'score_kind':'public Arena formula computed locally: fitted Arena length lexer, local '
                           '#count_heartbeats, zero-shot verified on prepared versions (others as bounds)'}
        atomic_json(out/'plan.json',plan)
        if args.dry_run:print(json.dumps(plan,indent=2));return 0
        ledger=make_ledger(args,out)
        backend=make_backend(args,out,ledger)
        if not args.no_preflight:
            # Fail before compiling baselines if the deployment or key is wrong.
            check=backend.probe();atomic_json(out/'preflight.json',dict(check,ledger=ledger.summary()))
            print(f'preflight ok: {check["model"]} at {check["url"]}',flush=True)
        verifier=LeanVerifier(repos,args.lake,args.elan_home,args.timeout,olean_cache_root=args.olean_cache)
        verifier.limit_processes(args.max_lean)
        hints=json.loads(args.hints.read_text()) if args.hints else {}
        if args.local_context:
            from .library import retrieve
            for e in selected:
                pid=ids[e['name']]
                hints[pid]=hints.get(pid,'')+'\n'+retrieve(e,base[e['name']],repos[e['source']][0])
            atomic_json(out/'retrieved-context.json',hints)
        playbook=Playbook(args.playbook or out/'playbook.jsonl')
        if args.mode=='golf':
            from .golf import GolfPipeline
            from .memory import GolfMemory
            pipeline=GolfPipeline(out,verifier,backend,model=args.model,agents=args.golf_agents,
                sessions=args.golf_sessions,turns=args.golf_turns,context_tokens=args.golf_context,
                compile_jobs=args.compile_jobs,timeout_factor=args.timeout_factor,timeout_floor=args.timeout_floor,
                knowledge=json.loads(args.knowledge.read_text()) if getattr(args,'knowledge',None) else None,
                playbook=None if 'playbook' in args.ablate else playbook,
                memory=GolfMemory(args.golf_memory) if args.golf_memory else None,loo=args.golf_loo,
                stagger=args.golf_stagger,foci=args.golf_foci,fill_n=args.golf_fill_n,
                limit_wait=args.golf_limit_wait)
        elif args.mode=='rma':
            from .core import CorePipeline
            pipeline=CorePipeline(out,verifier,backend,model=args.model,context_budget=args.context_budget,
                rounds=args.rounds,issues_per_round=args.issues_per_round,hints=hints,
                ablations=frozenset(args.rma_ablate),rewrite_first=not args.no_rewrite_first,
                local_search_attempts=args.local_search_attempts,compile_jobs=args.compile_jobs,
                knowledge=json.loads(args.knowledge.read_text()) if getattr(args,'knowledge',None) else None,
                timeout_factor=args.timeout_factor,timeout_floor=args.timeout_floor,
                local_search_max_baseline_seconds=args.local_search_max_baseline_seconds,
                playbook=None if 'playbook' in args.ablate else playbook)
        else:
            pipeline=ReductionPipeline(out,verifier,backend,model=args.model,context_budget=args.context_budget,
                strategies=args.strategies,repairs=args.repairs,rounds=args.rounds,hints=hints,
                playbook=playbook,beam=args.beam,ablate=frozenset(args.ablate))
        pipeline.measure_versions=pins
        official={}
        if args.baseline_results:
            official={x['name']:x for x in json.loads(args.baseline_results.read_text())['rows']}
        previous={}
        if args.resume and (out/'results.json').exists():
            previous={r['id']:r for r in json.loads((out/'results.json').read_text()).get('results',[])}
        results=[];errors=[]
        def export():
            # Every problem's kernel-verified best lives in its state file, so problems
            # improved by an earlier invocation of this run are never exported as baseline.
            winners={}
            for e in entries:
                statefile=out/'problems'/ids[e['name']]/'state.json'
                if statefile.exists():
                    winners[e['name']]=declaration(e,json.loads(statefile.read_text())['best_body'])
            merged=list({**previous,**{r['id']:r for r in results}}.values())
            # Every problem counts in the run score. A problem without local state keeps its
            # official row, which describes the baseline proof only if that proof was the one scored.
            per={}
            for e in entries:
                statefile=out/'problems'/ids[e['name']]/'state.json'
                score=json.loads(statefile.read_text()).get('score') if statefile.exists() else None
                if score:
                    per[ids[e['name']]]={'lower':score['best']['lower']['score'],'upper':score['best']['upper']['score'],
                                         'baseline_lower':score['baseline']['lower']['score'],
                                         'baseline_upper':score['baseline']['upper']['score'],
                                         'basis':'local measurement','unverified_versions':score['unverified_versions']}
                elif e['name'] in official:
                    value=parse_official(official[e['name']])['score']
                    per[ids[e['name']]]={'lower':value,'upper':value,'baseline_lower':value,'baseline_upper':value,
                                         'basis':'official row of the baseline proof'}
            estimate={'run_lower':run_score({k:v['lower'] for k,v in per.items()},ids.values()),
                      'run_upper':run_score({k:v['upper'] for k,v in per.items()},ids.values()),
                      'problems_without_score':sorted(set(ids.values())-set(per)),'per_problem':per}
            # Net change against the run's own starting proofs, on the same public-rule footing.
            for bound in ('lower','upper'):
                start=run_score({k:v['baseline_'+bound] for k,v in per.items()},ids.values())
                estimate['baseline_run_'+bound]=start;estimate['net_gain_'+bound]=estimate['run_'+bound]-start
            rows=[{'name':e['name'],'proof':winners.get(e['name'],base[e['name']])} for e in entries]
            target=out/'submission.jsonl';tmp=target.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));tmp.replace(target)
            atomic_json(out/'results.json',{'results':merged,'errors':errors,'plan':plan,
                        'reserved_usd':ledger.reserved(),'ledger':ledger.summary(),
                        'improved':sum(1 for r in merged if r['improved']),
                        'estimated_score':estimate,'submission_sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
            return estimate
        estimate=export()

        def run_batch(pipe, batch, label='', **kw):
            """Run `batch` on the worker pool; returns {name: exception} for the problems that failed."""
            nonlocal estimate
            failed={}
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futures={pool.submit(pipe.problem,ids[e['name']],e,base[e['name']],
                            official=official.get(e['name']),**kw):e for e in batch}
                for future in as_completed(futures):
                    e=futures[future]
                    try:
                        result=future.result();results.append(result)
                        print(json.dumps({'pass':label,'id':result['id'],'improved':result['improved'],
                            'tokens_proxy':result['measurement']['tokens_proxy'],
                            'heartbeats':result['measurement']['heartbeats'],
                            'baseline':result['baseline'],'attempts':result['attempts'],
                            'stop':result['stop_reason']}),flush=True)
                    except Exception as exc:
                        failed[e['name']]=exc;print(f'{ids[e["name"]]} {label} failed: {exc}',flush=True)
                    estimate=export()
            return failed

        if not args.quick_passes:
            for name,exc in run_batch(pipeline,selected,resume=args.resume).items():
                errors.append({'name':name,'error':str(exc)})
        else:
            import time
            # Easy problems first, several fast passes; a slow problem never blocks a pass.
            quick=CorePipeline(out,LeanVerifier(repos,args.lake,args.elan_home,min(args.timeout,args.quick_timeout),
                                                olean_cache_root=args.olean_cache),
                backend,model=args.model,context_budget=args.context_budget,rounds=args.rounds,
                issues_per_round=args.issues_per_round,hints=hints,ablations=frozenset(args.rma_ablate),
                rewrite_first=not args.no_rewrite_first,local_search_attempts=args.local_search_attempts,
                compile_jobs=args.compile_jobs,timeout_factor=args.timeout_factor,timeout_floor=args.timeout_floor,
                local_search_max_baseline_seconds=args.local_search_max_baseline_seconds,
                playbook=None if 'playbook' in args.ablate else playbook,knowledge=pipeline.knowledge)
            quick.measure_versions=pins
            deferredfile=out/'quick_deferred.json'
            deferred=json.loads(deferredfile.read_text()) if deferredfile.exists() else {}

            def cost(e):
                """(known?, seconds or proxy): measured compile time of the starting proof when a state exists,
                else the official current heartbeats (unknowns go after every measured problem)."""
                statefile=out/'problems'/ids[e['name']]/'state.json'
                if statefile.exists():
                    return (0,float(json.loads(statefile.read_text()).get('baseline_seconds') or 0))
                row=official.get(e['name'])
                return (1,float(parse_official(row)['heartbeats']) if row else float(len(base[e['name']])))

            for qpass in range(1,args.quick_passes+1):
                easy=sorted((e for e in selected if e['name'] not in deferred
                             and not (cost(e)[0]==0 and cost(e)[1]>args.quick_timeout)),key=cost)
                print(f'quick pass {qpass}/{args.quick_passes}: {len(easy)} easy problems '
                      f'{[ids[e["name"]] for e in easy]}; deferred {sorted(ids[n] for n in deferred)}',flush=True)
                for name,exc in run_batch(quick,easy,f'quick{qpass}',resume=True,max_rounds=args.quick_rounds,
                                          deadline=time.time()+args.quick_problem_seconds).items():
                    deferred[name]=f'quick pass {qpass}: {exc}'[:300];atomic_json(deferredfile,deferred)
            if not args.quick_only:
                print(f'normal run: all {len(selected)} problems, easy first; {args.rounds} more rounds each',flush=True)
                pipeline.measure_versions=pins
                for name,exc in run_batch(pipeline,sorted(selected,key=cost),'normal',resume=True,
                                          max_rounds=args.rounds).items():
                    errors.append({'name':name,'error':str(exc)})
        with zipfile.ZipFile(out/'submission.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in ['submission.jsonl','results.json','plan.json','inputs.json']:z.write(out/name,name)
        usage=ledger.summary()
        print(f'Exported {len(entries)} proofs to {out / "submission.jsonl"}; '
              f'{sum(1 for r in {r["id"]:r for r in results}.values() if r["improved"])}/{len(selected)} improved; '
              f'{usage["reserved_usd"]:.4f} USD committed '
              f'({usage["held_usd"]:.4f} held on {usage["unsettled_calls"]} unsettled calls); '
              f'estimated Arena score {estimate["run_lower"]:.2f}% (unverified versions failing) to '
              f'{estimate["run_upper"]:.2f}% (unverified versions passing)')
        return 1 if errors else 0
