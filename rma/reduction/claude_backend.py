"""Claude (Microsoft Foundry) transport with the same contract as ResponsesBackend.

Same ledger protocol: reserve the worst case before dispatch, settle a completed
response down to metered usage, retain the hold on any failure. Credentials are
read from the Claude Code Foundry env file (ANTHROPIC_FOUNDRY_API_KEY) or the
environment; they never enter argv, logs or artifacts.
"""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
from rma.models import ModelRequestError, ModelConfigurationError
from .backend import Ledger, atomic_json

FOUNDRY_ENV = Path(os.path.expanduser('~/.config/claude/foundry.env'))
DEFAULT_RESOURCE = 'zelinnairr'


def foundry_key() -> str:
    key = os.environ.get('ANTHROPIC_FOUNDRY_API_KEY', '').strip()
    if not key and FOUNDRY_ENV.exists():
        for line in FOUNDRY_ENV.read_text().splitlines():
            line = line.strip()
            if line.startswith('export ANTHROPIC_FOUNDRY_API_KEY='):
                key = line.split('=', 1)[1].strip().strip('"').strip("'")
    if not key:
        raise ModelConfigurationError('ANTHROPIC_FOUNDRY_API_KEY not set and not found in ' + str(FOUNDRY_ENV))
    return key


class ClaudeBackend:
    """Callable `(unit, observation) -> text` for critic/solver/revise units."""

    def __init__(self, *, model: str, ledger: Ledger, artifacts: Path, effort='high',
                 max_output=12000, timeout=900, scope=None, resource=DEFAULT_RESOURCE,
                 system: str | None = None):
        if not model.strip():
            raise ModelConfigurationError('Deployment/model name is required')
        if effort not in ('low', 'medium', 'high', 'xhigh', 'max'):
            raise ModelConfigurationError(f'Unsupported effort {effort!r}')
        self.model, self.ledger, self.artifacts = model, ledger, Path(artifacts)
        self.effort, self.max_output, self.timeout, self.scope = effort, max_output, timeout, scope
        self.resource, self.system = resource, system
        self.url = f'https://{resource}.services.ai.azure.com/anthropic/v1/messages'
        self._client = None

    def _get_client(self):
        if self._client is None:
            if os.environ.get("RMA_FORBID_CLAUDE", "").strip() in ("1", "true", "yes"):
                raise ModelConfigurationError("RMA_FORBID_CLAUDE is set: refusing a Claude (Foundry) call")
            try:
                from anthropic import AnthropicFoundry
            except ImportError as exc:
                raise ModelConfigurationError('The anthropic package (with AnthropicFoundry) is not installed') from exc
            # resource= and base_url= are mutually exclusive; the env var of the same
            # name would otherwise collide with an explicit base_url.
            self._client = AnthropicFoundry(api_key=foundry_key(), resource=self.resource,
                                            timeout=self.timeout, max_retries=0)
        return self._client

    def scoped(self, scope: str):
        clone = copy.copy(self); clone.scope = scope; return clone

    def probe(self):
        cheap = copy.copy(self); cheap.effort = 'low'; cheap.max_output = min(self.max_output, 2000)
        text = cheap('preflight', 'Reply with exactly: OK')
        mine = [e for e in self.ledger.entries() if e.get('unit') == 'preflight'][-1]
        return {'model': self.model, 'url': self.url, 'reply': text.strip()[:40],
                'usage': mine.get('usage', {}), 'reserved_usd': float(mine['reserved_usd'])}

    def __call__(self, unit: str, observation: str) -> str:
        # Configuration errors (no key, RMA_FORBID_CLAUDE, no SDK) surface BEFORE any reservation, as
        # ModelConfigurationError: a retained hold and a retryable transport error would drain the budget.
        client = self._get_client()
        rec = self.ledger.reserve(observation, self.max_output, scope=self.scope,
                                  model=self.model, unit=unit)
        folder = self.artifacts / rec['id']; folder.mkdir(parents=True)
        kwargs = dict(model=self.model, max_tokens=self.max_output,
                      messages=[{'role': 'user', 'content': observation}],
                      output_config={'effort': self.effort})
        if not self.model.startswith('claude-fable'):
            kwargs['thinking'] = {'type': 'adaptive'}   # Fable: always on, parameter must be omitted
        if self.system:
            kwargs['system'] = self.system
        atomic_json(folder/'request.json', kwargs)
        try:
            with client.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
        except Exception as exc:  # anthropic.APIError, httpx errors, timeouts
            self.ledger.finish(rec['id'], status='transport_error', error=type(exc).__name__)
            raise ModelRequestError(f'Claude request failed ({type(exc).__name__}); reservation retained') from exc
        usage = {'input_tokens': int(msg.usage.input_tokens), 'output_tokens': int(msg.usage.output_tokens)}
        text = '\n'.join(b.text for b in msg.content if getattr(b, 'type', '') == 'text')
        atomic_json(folder/'response.json', {'id': msg.id, 'model': msg.model, 'stop_reason': msg.stop_reason,
                                             'usage': usage, 'text': text})
        completed = msg.stop_reason in ('end_turn', 'stop_sequence')
        # max_tokens truncation and refusals keep the conservative hold and are not returned as candidates.
        self.ledger.finish(rec['id'], status=msg.stop_reason or 'unknown', usage=usage,
                           response_id=msg.id, settle_usage=usage if completed else None)
        if msg.stop_reason == 'refusal':
            raise ModelRequestError('Model refused; see response artifact')
        if not completed:
            raise ModelRequestError(f'Model stopped with {msg.stop_reason}; see response artifact')
        return text
