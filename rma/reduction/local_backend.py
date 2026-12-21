"""Self-hosted open-weights transport (vLLM / any OpenAI-compatible /v1/chat/completions server).

`--model vllm:<served-model-name>` sends each unit call to a local server, for the Arena's
open-source track: no API model is involved at any point. The endpoint comes from `--endpoint`, or
the `url` of `--endpoint-file` (the JSON the serving sbatch writes once the server is up), or
RMA_VLLM_ENDPOINT. Plain http is allowed here (a compute-node address); credentials never are.

Same contract as ResponsesBackend: reserve before dispatch, settle to the metered usage the server
reports, retain the hold on any failure. Open-weights calls cost GPU time, not dollars, so the
ledger prices them at the nominal LIST_RATES['vllm'] -- small, positive, and only there so the
per-problem caps and the run budget keep their meaning (a cap of N "USD" ~ N/0.01 million tokens).
"""
from __future__ import annotations
import copy
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit
from rma.models import ModelRequestError, ModelConfigurationError
from .backend import Ledger, atomic_json

PREFIX = 'vllm'
_THINK = re.compile(r'<think>.*?</think>', re.S)


def resolve_endpoint(endpoint: str | None = None, endpoint_file: Path | None = None) -> str:
    url = endpoint or ''
    if not url and endpoint_file is not None:
        try:
            url = json.loads(Path(endpoint_file).read_text()).get('url', '')
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelConfigurationError(f'Cannot read endpoint file {endpoint_file}: {exc}') from exc
    url = url or os.environ.get('RMA_VLLM_ENDPOINT', '')
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ModelConfigurationError('vllm:<model> needs --endpoint http(s)://host:port/v1 (or --endpoint-file)')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ModelConfigurationError('Endpoint must not embed credentials, a query or a fragment')
    return url.rstrip('/')


class ChatCompletionsBackend:
    """Callable `(unit, observation) -> text` for critic/solver/meeting/revise units."""

    def __init__(self, *, model: str, ledger: Ledger, artifacts: Path, endpoint: str, max_output=12000,
                 timeout=1800, scope=None, temperature=None, top_p=None, chat_template_kwargs=None,
                 system: str | None = None):
        if not model.startswith(PREFIX + ':') or not model.split(':', 1)[1].strip():
            raise ModelConfigurationError(f'{model!r} is not a {PREFIX}:<served-model-name> name')
        self.model, self.served = model, model.split(':', 1)[1]
        self.ledger, self.artifacts, self.url = ledger, Path(artifacts), endpoint.rstrip('/') + '/chat/completions'
        self.max_output, self.timeout, self.scope = max_output, timeout, scope
        self.temperature, self.top_p = temperature, top_p
        self.chat_template_kwargs, self.system = dict(chat_template_kwargs or {}), system

    def scoped(self, scope: str):
        clone = copy.copy(self); clone.scope = scope; return clone

    def probe(self):
        cheap = copy.copy(self); cheap.max_output = min(self.max_output, 2000)
        text = cheap('preflight', 'Reply with exactly: OK')
        mine = [e for e in self.ledger.entries() if e.get('unit') == 'preflight'][-1]
        return {'model': self.model, 'url': self.url, 'reply': text.strip()[:40],
                'usage': mine.get('usage', {}), 'reserved_usd': float(mine['reserved_usd'])}

    def __call__(self, unit: str, observation: str) -> str:
        rec = self.ledger.reserve(observation, self.max_output, scope=self.scope, model=self.model, unit=unit)
        folder = self.artifacts / rec['id']; folder.mkdir(parents=True)
        messages = ([{'role': 'system', 'content': self.system}] if self.system else []) + \
                   [{'role': 'user', 'content': observation}]
        body = {'model': self.served, 'messages': messages, 'max_tokens': self.max_output}
        if self.temperature is not None: body['temperature'] = self.temperature
        if self.top_p is not None: body['top_p'] = self.top_p
        if self.chat_template_kwargs: body['chat_template_kwargs'] = self.chat_template_kwargs
        atomic_json(folder/'request.json', dict(body, url=self.url))
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode())
        except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as exc:
            self.ledger.finish(rec['id'], status='transport_error', error=type(exc).__name__)
            raise ModelRequestError(f'vLLM request failed ({type(exc).__name__}: {str(exc)[:200]}); '
                                    'reservation retained') from exc
        choice = (result.get('choices') or [{}])[0]
        message = choice.get('message') or {}
        text = _THINK.sub('', message.get('content') or '').strip()
        raw = result.get('usage') or {}
        usage = {'input_tokens': raw.get('prompt_tokens'), 'output_tokens': raw.get('completion_tokens')}
        finish = choice.get('finish_reason')
        atomic_json(folder/'response.json', {'id': result.get('id'), 'model': result.get('model'),
                                             'finish_reason': finish, 'usage': usage, 'text': text,
                                             'reasoning_chars': len(message.get('reasoning_content')
                                                                    or message.get('reasoning') or '')})
        completed = finish == 'stop' and bool(text)
        # A length-truncated or empty answer keeps the hold (no candidate is returned), as on the API paths.
        self.ledger.finish(rec['id'], status=finish or 'unknown', usage=usage, response_id=result.get('id'),
                           settle_usage=usage if completed else None)
        if not completed:
            raise ModelRequestError(f'Model stopped with {finish!r} and {len(text)} answer chars; see response artifact')
        return text
