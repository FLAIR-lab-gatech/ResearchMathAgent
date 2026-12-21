"""Claude Code CLI transport (subscription) with the same contract as ResponsesBackend/ClaudeBackend.

`--model claude-cli:<model>` (e.g. claude-cli:opus) sends each unit call through `claude -p`, the same
path mini_reduce uses. No API key: it runs on the Claude Code login of this machine. The ledger still
reserves before dispatch and settles to the metered token usage the CLI reports, priced at the
nominal LIST_RATES['claude-cli'] so budgets and per-problem caps keep working.
Unlike the Foundry transport there is no max_tokens cap, so adaptive thinking cannot truncate the answer
(the 2026-09-21 Foundry run lost 6-7 calls per problem to "Model stopped with max_tokens").
"""
from __future__ import annotations
import copy
import json
import re
import subprocess
import tempfile
from pathlib import Path
from rma.models import ModelRequestError, ModelConfigurationError
from .backend import Ledger, atomic_json

PREFIX = 'claude-cli'
# Anthropic API list pricing of prompt caching, relative to the base input rate: a cache WRITE costs
# 1.25x, a cache READ 0.1x. The CLI re-sends a stable prefix on every turn of a golf session, so most of
# its input is cache reads; pricing them at the full rate would overstate a $3/problem run about 5x.
CACHE_WRITE, CACHE_READ = 1.25, 0.10


def billable_usage(raw: dict) -> dict:
    """CLI usage -> {'input_tokens': base-rate-equivalent input, 'output_tokens', + the raw split}.
    Settling `input_tokens` at the list input rate then equals the API's list-price bill."""
    plain, write, read = (int(raw.get(k, 0) or 0) for k in
                          ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
    return {'input_tokens': plain + round(CACHE_WRITE*write) + round(CACHE_READ*read),
            'output_tokens': int(raw.get('output_tokens', 0) or 0),
            'raw_input_tokens': plain, 'cache_write_tokens': write, 'cache_read_tokens': read}



LIMIT = re.compile(r"hit your (session|usage|weekly) limit|usage limit reached|rate limit", re.I)


class UsageLimitReached(ModelRequestError):
    """The subscription refused the call (session/weekly limit); retrying after the reset is the remedy."""


def release_limit_refusals(ledger: Ledger, artifacts: Path) -> int:
    """Settle at zero every earlier call of this ledger that the subscription refused (its saved response
    is an error naming a usage limit, with zero usage). Ledgers written before refusals were recognised
    kept such calls held at the full reservation, which stopped problems on budget they never spent."""
    n = 0
    for e in ledger.entries():
        if e.get('settled') or e.get('status') == 'end_turn':
            continue
        resp = Path(artifacts)/e['id']/'response.json'
        try:
            r = json.loads(resp.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if r.get('is_error') and LIMIT.search(r.get('text') or '') and not any((r.get('usage') or {}).values()):
            ledger.finish(e['id'], status='usage_limit', settle_usage={'input_tokens': 0, 'output_tokens': 0})
            n += 1
    return n

class ClaudeCLIBackend:
    """Callable `(unit, observation) -> text` for critic/solver/meeting/revise units."""

    def __init__(self, *, model: str, ledger: Ledger, artifacts: Path, effort='high',
                 max_output=12000, timeout=1800, scope=None, executable='claude'):
        if not model.startswith(PREFIX):
            raise ModelConfigurationError(f'{model!r} is not a {PREFIX}:<model> name')
        if effort not in ('low', 'medium', 'high', 'xhigh', 'max'):
            raise ModelConfigurationError(f'Unsupported effort {effort!r}')
        self.model, self.ledger, self.artifacts = model, ledger, Path(artifacts)
        self.cli_model = model.split(':', 1)[1] if ':' in model else 'opus'
        self.effort, self.max_output, self.timeout, self.scope = effort, max_output, timeout, scope
        self.executable, self.url = executable, f'claude -p --model {self.cli_model} (subscription)'

    def scoped(self, scope: str):
        clone = copy.copy(self); clone.scope = scope; return clone

    def probe(self):
        cheap = copy.copy(self); cheap.effort = 'low'
        text = cheap('preflight', 'Reply with exactly: OK')
        mine = [e for e in self.ledger.entries() if e.get('unit') == 'preflight'][-1]
        return {'model': self.model, 'url': self.url, 'reply': text.strip()[:40],
                'usage': mine.get('usage', {}), 'reserved_usd': float(mine['reserved_usd'])}

    def __call__(self, unit: str, observation: str, system: str | None = None) -> str:
        """`system`: a stable prefix sent as the system prompt (replacing Claude Code's coding-agent one).
        The CLI places its cache breakpoint after the system prompt, so a prefix shared by many calls (a golf
        session's brief and problem) is billed as cache reads after the first call."""
        rec = self.ledger.reserve((system or '') + observation, self.max_output, scope=self.scope,
                                  model=self.model, unit=unit)
        folder = self.artifacts / rec['id']; folder.mkdir(parents=True)
        argv = [self.executable, '-p', '--model', self.cli_model, '--effort', self.effort, '--output-format', 'json',
                '--tools', '', '--no-session-persistence', '--strict-mcp-config']
        if system:
            argv += ['--system-prompt', system]
        atomic_json(folder/'request.json', {'argv': argv[:-1] + ['<system prompt>'] if system else argv,
                                            'system': system, 'prompt': observation})
        try:
            p = subprocess.run(argv, input=observation, capture_output=True, text=True, timeout=self.timeout,
                               cwd=tempfile.gettempdir())
            reply = json.loads(p.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
            self.ledger.finish(rec['id'], status='transport_error', error=type(exc).__name__)
            raise ModelRequestError(f'claude CLI call failed ({type(exc).__name__}); reservation retained') from exc
        raw = reply.get('usage') or {}
        usage = billable_usage(raw)
        text = reply.get('result') or ''
        atomic_json(folder/'response.json', {'is_error': reply.get('is_error'), 'subtype': reply.get('subtype'),
                                             'usage': usage, 'cli_cost_usd': reply.get('total_cost_usd'),
                                             'text': text})
        completed = not reply.get('is_error') and reply.get('subtype', 'success') == 'success' and bool(text.strip())
        # The subscription refused the call before running it ("You've hit your session limit"): nothing was
        # billed (zero usage, zero cost), so the hold is released instead of counting against the budget.
        limited = bool(reply.get('is_error')) and bool(LIMIT.search(text)) and not any(usage.values())
        self.ledger.finish(rec['id'], status='end_turn' if completed else ('usage_limit' if limited else
                                                                           (reply.get('subtype') or 'error')),
                           usage=usage, cli_cost_usd=reply.get('total_cost_usd'),
                           settle_usage=usage if completed or limited else None)
        if limited:
            raise UsageLimitReached(f'claude subscription limit: {text.strip()[:200]}')
        if not completed:
            raise ModelRequestError(f'claude CLI returned no answer ({reply.get("subtype")}); see response artifact')
        return text
