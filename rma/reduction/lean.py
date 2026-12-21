"""Lean admission gate, pinned compilation, explicitly approximate scoring, and
compiler diagnostics turned into a localized repair observation."""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
import hashlib
import os
from pathlib import Path
import json
import re
import signal
import subprocess
import tempfile
import time


def strip_comments(text: str) -> str:
    out=[]; i=0; depth=0
    while i<len(text):
        if depth:
            if text.startswith('/-',i): depth+=1; i+=2
            elif text.startswith('-/',i): depth-=1; i+=2
            else: i+=1
        elif text.startswith('/-',i): depth=1; i+=2; out.append(' ')
        elif text.startswith('--',i):
            j=text.find('\n',i); i=len(text) if j<0 else j
        elif text[i]=='"':
            # Strings are unnecessary for submitted proof bodies and could hide diagnostics tricks.
            raise ValueError('String literals are not supported in reduction candidates')
        else: out.append(text[i]); i+=1
    if depth: raise ValueError('Unclosed block comment')
    return ''.join(out)


# Lean commands spelled with a leading `#`. These, and any `#word` in command position or spelled
# like a command (see FORBIDDEN), are forbidden, not the character: `#s`
# and `#(filter p s)` are Mathlib's Finset/Multiset cardinality notation and appear in ordinary
# proofs (Arena row 12, `interleaved_affine_gaps_imply_tensor_gaps`, uses `#(filter …)`), and a
# bare-`#` rule used to reject the ORIGINAL proof of such a row, leaving it "unreducible".
HASH_COMMANDS = ('eval', 'eval!', 'reduce', 'reduce!', 'print', 'check', 'check_failure', 'exit', 'guard',
                 'guard_msgs', 'guard_expr', 'guard_target', 'guard_hyp', 'synth', 'help', 'lint', 'find',
                 'where', 'version', 'time', 'instances', 'simp', 'norm_num', 'conv', 'whnf', 'explode',
                 'show', 'min_imports', 'redundant_imports', 'count_heartbeats', 'reduce_count',
                 'adaptation_note', 'allow_unused_tactic', 'leansearch', 'loogle', 'moogle', 'find_home',
                 'unfold?', 'linter', 'html', 'widget', 'test', 'sample', 'exact?', 'print_axioms', 'compile',
                 'discr_tree_key', 'discr_tree_simp_key', 'eval_tactic', 'find_syntax', 'help_tactic',
                 'long_instructions', 'stacked_widget', 'string_diagram', 'aesop_rules', 'aesop_stats')
_HASH_COMMAND = '#(?:' + '|'.join(re.escape(c) for c in HASH_COMMANDS) + r')(?![\w?!])'
_FORBIDDEN_SRC = (r'\b(sorry|admit|axiom|unsafe|native_decide|ofReduceBool|ofReduceNat|'
    r'run_tac|run_elab|run_cmd|elab|elab_rules|macro|macro_rules|syntax|notation|'
    r'set_option|attribute|implemented_by|extern|initialize|builtin_initialize|'
    r'theorem|lemma|opaque|namespace|section|end|import|export|instance)\b|'
    # a known `#command` anywhere, or ANY `#word` at command position (start of a line, followed by
    # whitespace/end: `#exit`, `#eval x`, `#reduce_count in`), which is where a stray command
    # would terminate the declaration; `#s = 3` mid-line and `#(…)` stay admissible
    + _HASH_COMMAND + r'|(?m:^[ \t]*#[A-Za-z_]\w*[!?]?(?=[ \t]|$))'
    # an unlisted command mid-line: after a tactic separator or `by` (where `#s` cannot be a term),
    # or spelled like a command (`#check_simp`, `#import_path`, `#find?`), which cardinality never is
    r'|(?:;|<;>|\bby)[ \t]*#[A-Za-z_]|#[a-z]\w*(?:_\w+|[!?])(?![\w])|\bIO\.')
# Search tactics (`exact?`, `simp?`, `hint`, ...) re-run their search on every compile and print
# suggestions; they belong in probe compiles, never in a submitted proof.
SEARCH_TACTICS = r'(?<![\w.])(?:exact|apply|rw|simp|simp_all|simpa|dsimp|grind|aesop|norm_num|field_simp|unfold|rfl|says)\?|\bhint\b|\brw_search\b'
FORBIDDEN = re.compile(_FORBIDDEN_SRC + '|' + SEARCH_TACTICS)
# A PROBE compile (golf agent's `probe` tool) may hold `sorry` and search tactics: it is never measured
# for promotion, only read for errors, goals and `Try this:` suggestions. Commands stay forbidden.
PROBE_FORBIDDEN = re.compile(_FORBIDDEN_SRC.replace('sorry|admit|', '', 1))


def extract_body(text: str, *, probe: bool = False) -> str:
    """The proof body after `:=`: a tactic block (`by ...`) or a term (`fun h => ...`, `⟨_, rfl⟩`,
    `h.symm ▸ ...`). Term-mode bodies are often the shortest proof, so both are admitted.
    `probe=True` admits `sorry` and search tactics for an unmeasured probe compile."""
    blocks=re.findall(r'```(?:lean4?|Lean)?\s*\n(.*?)```',text,re.S)
    if blocks:
        if len(blocks)!=1: raise ValueError('Expected exactly one Lean proof block')
        text=blocks[0]
    body=text.strip()+'\n'
    clean=strip_comments(body)
    if not clean.strip(): raise ValueError('Empty proof body')
    if (PROBE_FORBIDDEN if probe else FORBIDDEN).search(clean): raise ValueError('Disallowed Lean construct in proof body')
    return body


def proxy_tokens(body: str) -> int:
    return len(re.findall(r'\w+|[^\w\s]',strip_comments(body)))


def model_tokens(body: str) -> int:
    """A second length estimate from RMA's tokenizer. The Arena counts proof length
    with its own tokenizer; two disagreeing proxies are reported, neither is claimed."""
    try:
        from rma.budget import count_tokens
        return int(count_tokens(strip_comments(body)))
    except Exception:
        return 0


def proof_body(statement: str, proof: str) -> str:
    if not proof.startswith(statement): raise ValueError('Theorem statement changed')
    tail=proof[len(statement):]
    match=re.match(r'\s*:=\s*',tail)
    if not match: raise ValueError('Missing proof separator')
    return extract_body(tail[match.end():])


def declaration(entry: dict, body: str) -> str:
    sep=re.match(r'\s*:=\s*',entry['src'][len(entry['statement']):])
    if not sep: raise ValueError('Invalid benchmark declaration')
    return entry['statement']+sep[0]+body.strip()+'\n'


# Lines that begin a new top-level command; a proof body ends before the first of them.
# `termination_by`, `decreasing_by`, `where` and match arms stay with the declaration.
_TOPLEVEL=re.compile(r'(?m)^(?:@\[|/--|/-!|#|(?:(?:private|protected|public|noncomputable|partial|unsafe|'
    r'scoped|local)\s+)*(?:theorem|lemma|def|abbrev|instance|example|structure|inductive|class|'
    r'namespace|section|end|open|variable|universe|set_option|attribute|macro|syntax|notation|elab|'
    r'alias|opaque|axiom|mutual|omit|include|export|irreducible_def)\b)')


def locate_declaration(source: str, entry: dict) -> str:
    """The target's original declaration text in THIS version of its source file.

    The benchmark's `src` is the declaration at the pinned commit. Another listed
    version may carry a different proof of the same statement, so when `src` is
    absent the declaration is found by its unique statement and ends before the next
    top-level command. The statement itself is never guessed."""
    if source.count(entry['src'])==1: return entry['src']
    statement=entry['statement']
    if source.count(statement)!=1: raise ValueError('Original declaration not uniquely located')
    start=source.index(statement)
    sep=re.match(r'\s*:=',source[start+len(statement):])
    if not sep: raise ValueError('Declaration separator not found after the statement')
    following=_TOPLEVEL.search(source,start+len(statement)+sep.end())
    original=source[start:following.start() if following else len(source)].rstrip()
    if source.count(original)!=1: raise ValueError('Original declaration not uniquely located')
    return original


DIAGNOSTIC=re.compile(r'(?m)^\S*?\.lean:(\d+):(\d+): (error|warning|information|info): ')


def diagnostics(log: str, base_line: int=0, *, limit=6, severities=('error',)) -> list[dict]:
    """Lean's `file:line:col: severity: message` stream, re-anchored onto the
    submitted declaration so a repair request can point at the failing tactic."""
    found=list(DIAGNOSTIC.finditer(log)); out=[]
    for i,m in enumerate(found):
        if m[3] not in severities: continue
        end=found[i+1].start() if i+1<len(found) else len(log)
        out.append({'line':int(m[1]),'rel_line':int(m[1])-base_line,'col':int(m[2]),
                    'severity':m[3],'message':log[m.end():end].strip()[:600]})
    return out[:limit]


def annotate(code: str, errors: list[dict], *, window=2, limit=3) -> str:
    """The failing declaration with its error lines marked, instead of a raw log tail."""
    lines=code.splitlines(); shown=[]
    for err in errors[:limit]:
        idx=err.get('rel_line',0)-1
        if not 0<=idx<len(lines): continue
        lo,hi=max(0,idx-window),min(len(lines),idx+window+1)
        block=[('>>> ' if j==idx else '    ')+f'{j+1:>3}| '+lines[j] for j in range(lo,hi)]
        shown.append('\n'.join(block)+f'\n    error at column {err["col"]}: '+err['message'])
    return '\n\n'.join(shown)


@dataclass
class Measurement:
    valid: bool
    heartbeats: int | None
    tokens_proxy: int
    exit_code: int
    axioms: list[str]
    log: str
    toolchain: str
    proof_sha256: str
    instrumented: bool
    errors: list = field(default_factory=list)
    tokens_model: int = 0
    tokens_arena: int = 0
    warnings: list = field(default_factory=list)
    audited: bool = True
    # Wall-clock seconds of the compile (drives per-corpus timeouts) and whether it was killed.
    seconds: float = 0.0
    timed_out: bool = False
    # Structured messages from `lean --json` (only when requested): each has line, col, rel_line,
    # severity ('error'|'warning'|'information'), kind and text. Lean prints information messages
    # (proof states, `Try this:` suggestions, heartbeat counts) WITHOUT a `file:line:col: info:` prefix
    # in plain mode, so they are only positionally recoverable through this channel.
    messages: list = field(default_factory=list)

    def summary(self):
        data=asdict(self); data.pop('log'); data['messages']=len(self.messages); return data

    def infos(self):
        return [m for m in self.messages if m.get('severity')=='information']

    def feedback(self, code: str, *, fallback=9000) -> str:
        """Localized compiler feedback for the repair turn, with the raw tail only
        when nothing parseable was emitted (timeouts, kernel panics, fatal errors)."""
        marked=annotate(code,self.errors) if self.errors else ''
        if marked:
            return 'Compiler errors located in the submitted declaration:\n'+marked
        return 'Compiler log (tail):\n'+self.log[-fallback:]


def parse_json_messages(raw: str, base_line: int=0) -> tuple[list[dict], str]:
    """`lean --json` output -> (messages, plain log). Each stdout line is one JSON message
    `{"severity","pos":{"line","column"},"data","kind",...}`; lake noise and non-JSON lines are kept
    verbatim in the log. The synthesized log uses the `file:line:col: severity: text` form so every
    downstream regex (axiom audit, heartbeat count, `diagnostics`) keeps working."""
    messages, log = [], []
    for line in raw.splitlines():
        text=line.strip()
        if text.startswith('{') and text.endswith('}'):
            try: row=json.loads(text)
            except json.JSONDecodeError: row=None
            if isinstance(row,dict) and 'severity' in row and isinstance(row.get('pos'),dict):
                pos=row['pos']; number=int(pos.get('line') or 0); col=int(pos.get('column') or 0)
                data=str(row.get('data',''))
                messages.append({'line':number,'col':col,'rel_line':number-base_line,'severity':row['severity'],
                                 'kind':row.get('kind',''),'text':data,
                                 'end_line':int((row.get('endPos') or {}).get('line') or number),
                                 'end_col':int((row.get('endPos') or {}).get('column') or col)})
                log.append(f"{row.get('fileName','')}:{number}:{col}: {row['severity']}: {data}")
                continue
        log.append(line)
    return messages,'\n'.join(log)+('\n' if log else '')


def read_source(repo: Path, relpath: str) -> str:
    """The benchmark source file, snapshotted from `git show HEAD:<relpath>` when the
    repo is a git working tree, falling back to a plain disk read otherwise (e.g. in
    unit-test fixtures that are not git checkouts).

    Several corpora used by `rma reduce` are shared checkouts that OTHER concurrent
    processes patch in place (a competing solver track, a different session's probe
    run). A live `path.read_text()` on such a tree can silently grab a half-patched or
    corrupted file mid-edit, which then reads as "Baseline does not compile" even
    though the real, git-committed source is fine. Reading through git instead makes
    the baseline immune to any uncommitted, in-progress mutation of the shared tree."""
    try:
        proc=subprocess.run(['git','-C',str(repo),'show',f'HEAD:{relpath}'],
                             capture_output=True,text=True,timeout=30)
        if proc.returncode==0: return proc.stdout
    except Exception: pass
    return (repo/relpath).read_text()


_CACHED=('--include=*/','--include=*.olean*','--include=*.ir','--include=*.ir.sig','--exclude=*')


def elan_root(elan_home: Path | None) -> Path:
    return Path(elan_home or os.environ.get('ELAN_HOME') or Path.home()/'.elan')


def olean_cache(repo: Path, root: Path, elan_home: Path | None=None, *, build=True) -> dict | None:
    """A local-disk copy of everything `lake env lean` would read for `repo`, so a compile can run the
    toolchain's `lean` directly with LEAN_PATH (10-90 s) instead of `lake env lean` on a loaded network
    file system (40+ min for a Mathlib file on Lustre). The compiled file is byte-identical either way, so
    heartbeats are the same; only the I/O moves. Layout: ROOT/<repo name>-<hash>/{<package>...,self} with
    `.toolchain` and a `.done` marker written last (a half-built cache is never used).
    Returns {'lean': path, 'env': {'LEAN_PATH': ...}} or None when unavailable."""
    repo=Path(repo).resolve()
    try: toolchain=(repo/'lean-toolchain').read_text().strip()
    except OSError: return None
    name=toolchain.replace('/','--').replace(':','---')
    tc=elan_root(elan_home)/'toolchains'/name
    if not (tc/'bin'/'lean').exists(): return None
    cache=Path(root)/f'{repo.name}-{hashlib.sha256(str(repo).encode()).hexdigest()[:8]}'
    if not (cache/'.done').exists():
        if not build: return None
        import shutil
        if not shutil.which('rsync'): return None
        cache.mkdir(parents=True,exist_ok=True)
        sources=[(d.name,d/'.lake'/'build'/'lib'/'lean') for d in sorted((repo/'.lake'/'packages').glob('*'))
                 if (d/'.lake'/'build'/'lib'/'lean').is_dir()]
        sources.append(('self',repo/'.lake'/'build'/'lib'/'lean'))
        for pkg,src in sources:
            if not src.is_dir(): continue
            (cache/pkg).mkdir(exist_ok=True)
            subprocess.run(['rsync','-a',*_CACHED,f'{src}/',f'{cache/pkg}/'],check=True,capture_output=True)
        (cache/'.toolchain').write_text(name+'\n'); (cache/'.done').touch()
    dirs=[str(tc/'lib'/'lean')]+[str(d) for d in sorted(cache.iterdir()) if d.is_dir() and d.name!='core']
    return {'lean':str(tc/'bin'/'lean'),'env':{'LEAN_PATH':':'.join(dirs)},'cache':str(cache)}


class LeanVerifier:
    def __init__(self, repos: dict[str, list[Path]], lake: Path, elan_home: Path | None=None,
                 timeout=90, olean_cache_root: Path | None=None):
        self.repos={k:[Path(p).resolve() for p in v] for k,v in repos.items()}
        self.lake=Path(lake).resolve(); self.elan_home=elan_home; self.timeout=timeout
        # Optional local-disk olean caches (see `olean_cache`); built lazily, once per repository.
        self.olean_cache_root=Path(olean_cache_root) if olean_cache_root else None
        self._fast={}
        # At most this many Lean processes at once across all problems, agents and gate checks of the run
        # (a Mathlib compile holds 2-4 GB; the login node gives the user ~20 GB). None = unlimited.
        self.slots=None

    def limit_processes(self, n: int | None):
        import threading
        self.slots=threading.BoundedSemaphore(n) if n else None

    def fast_path(self, repo: Path):
        if self.olean_cache_root is None: return None
        if repo not in self._fast:
            try: self._fast[repo]=olean_cache(repo,self.olean_cache_root,self.elan_home)
            except (OSError,subprocess.CalledProcessError): self._fast[repo]=None
        return self._fast[repo]

    def verify(self, entry: dict, body: str, *, measure=True, version=0, options=(), timeout=None,
               messages=False, probe=False) -> Measurement:
        """`options` are boolean `set_option … true in` switches (e.g. linters) for an
        unmeasured probe compile; they are never combined with heartbeat measurement.
        `timeout` (seconds) overrides the verifier-wide cap for this compile, never exceeding it.
        `messages=True` compiles with `lean --json` and fills Measurement.messages.
        `probe=True` admits `sorry` and search tactics (`exact?`, `simp?`, ...): such a compile is never
        `valid` (sorry fails the axiom audit) but still reports errors, `Try this:` suggestions and, with
        `measure=True`, the heartbeats of the part that elaborated -- the golf agent's profiler."""
        if options and measure:
            raise ValueError('Linter options are only allowed on unmeasured probe compiles')
        limit=self.timeout if timeout is None else max(1,min(float(timeout),float(self.timeout)))
        body=extract_body(body,probe=probe)
        repo=self.repos[entry['source']][version]
        toolchain=(repo/'lean-toolchain').read_text().strip()
        declared={v for row in entry.get('version_info',[]) for v in row}
        if declared and toolchain.split(':')[-1] not in declared:
            raise ValueError(f'Unlisted toolchain for {entry["name"]}: {toolchain}')
        if entry['source']=='putnambench': source=entry['header']+entry['src']
        else:
            path=(repo/entry['file_path']).resolve()
            if not path.is_relative_to(repo): raise ValueError('Benchmark path escapes repository')
            source=read_source(repo,entry['file_path'])
        original=locate_declaration(source,entry)
        decl=code=declaration(entry,body)
        if measure:
            pos=source.index(original); doc=source.rfind('/--',0,pos)
            if doc>=0 and not source[doc:pos].split('-/',1)[1].strip():
                source=source[:doc]+source[doc:].replace('/--','/-',1)
            if entry['source']=='strata':
                harness='''open Lean Elab Command in
elab "#reduce_count " "in" cmd:command : command => do
  let start ← IO.getNumHeartbeats
  elabCommand cmd
  let finish ← IO.getNumHeartbeats
  logInfo m!"Used {(finish - start) / 1000} heartbeats"
'''
                at=source.index('namespace ');source=source[:at]+harness+'\n'+source[at:]
                marker='#reduce_count in\n'
            else:
                source,n=re.subn(r'(?m)^(public )?import ',lambda m:(m[1] or '')+
                    'import Mathlib.Util.CountHeartbeats\n'+m[0],source,count=1)
                if not n: raise ValueError('No import position for measurement')
                marker='#count_heartbeats in\n'
            code='set_option Elab.async false in\nset_option maxHeartbeats 2000000 in\n'+marker+code
        code=''.join(f'set_option {o} true in\n' for o in options)+code
        # `#print axioms` is rejected inside a `module` header. That is a property of the file,
        # not of the proof, so a CROSS-VERSION compatibility check (version>0) drops the audit and
        # measures what the Arena's zero-shot axis measures: does this proof still compile unchanged.
        # The pinned version keeps the audit, so the promotion gate never loses its axiom guarantee.
        audited=not (version and re.search(r'(?m)^\s*module\b',source))
        source=source.replace(original,code,1)+(f'\n#print axioms {entry["name"]}\n' if audited else '')
        # Diagnostics are re-anchored onto the declaration itself, so the
        # instrumentation prefix never shifts the reported tactic line.
        base=source[:source.index(decl)].count('\n')
        env=os.environ.copy()
        if self.elan_home: env['ELAN_HOME']=str(self.elan_home)
        fast=self.fast_path(repo)
        if fast: env.update(fast['env'])
        launcher=[fast['lean']] if fast else [str(self.lake),'env','lean']
        with tempfile.NamedTemporaryFile(mode='w',suffix='.lean',prefix='RMAReduce',dir=repo,delete=False) as f:
            f.write(source); path=Path(f.name)
        if self.slots: self.slots.acquire()
        started=time.monotonic(); timed_out=False
        try:
            with tempfile.TemporaryFile(mode='w+') as log:
                proc=subprocess.Popen(launcher+(['--json'] if messages else [])+[str(path)],
                    cwd=repo,env=env,text=True,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try: proc.wait(timeout=limit)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait();timed_out=True
                log.seek(0); text=log.read()
        finally:
            path.unlink(missing_ok=True)
            if self.slots: self.slots.release()
        seconds=time.monotonic()-started
        structured=[]
        if messages:
            structured,text=parse_json_messages(text,base)
        if timed_out:
            text+=f'\nRMA: compile killed after {limit:.0f} s (timeout)\n'
        matches=re.findall(r'depends on axioms:\s*\[([^\]]*)\]',text)
        axioms=[x.strip() for x in matches[-1].split(',') if x.strip()] if matches else []
        has_audit=bool(matches) or 'does not depend on any axioms' in text
        counts=re.findall(r'Used (\d+) heartbeats',text)
        hb=int(counts[-1]) if counts else None
        valid=(proc.returncode==0 and (has_audit if audited else True)
               and set(axioms)<= {'propext','Classical.choice','Quot.sound'}
               and (not measure or hb is not None))
        from .score import arena_tokens
        return Measurement(valid,hb,proxy_tokens(body),proc.returncode,axioms,text,toolchain,
                           hashlib.sha256(declaration(entry,body).encode()).hexdigest(),measure,
                           diagnostics(text,base),model_tokens(body),arena_tokens(body),
                           diagnostics(text,base,limit=20,severities=('warning',)),audited,
                           seconds,timed_out,structured)


def local_score(measurement: Measurement, baseline: Measurement) -> float:
    """A local length/HB utility; NOT the official Arena token count or score."""
    if not measurement.valid: return float('-inf')
    return 100*((1-measurement.tokens_proxy/max(1,baseline.tokens_proxy))+
                (1-(measurement.heartbeats or 0)/max(1,baseline.heartbeats or 0)))/2
