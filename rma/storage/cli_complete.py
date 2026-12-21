"""One-shot completions through the local `claude` CLI (Claude subscription)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from rma import config as _cfg


def claude_code_available() -> str | None:
    """Return the path to the ``claude`` binary, or None if not installed.

    Honours the RMA_CLAUDE_BIN env override (binary path), then PATH, then a
    couple of common install locations — so a server whose PATH lacks the
    npm-global bin dir can still find it.
    """
    override = os.environ.get("RMA_CLAUDE_BIN", "").strip()
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        return override
    found = shutil.which("claude")
    if found:
        return found
    for cand in (
        os.path.expanduser("~/software/npm-global/bin/claude"),
        os.path.expanduser("~/.npm-global/bin/claude"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _cli_slot():
    """Machine-wide cap on concurrent `claude` CLI calls.

    Every process on this box funnels through complete_via_cli -- benchmark arms,
    the judge, the daily cycle -- and the CLI hard-times-out at 900 s once a few
    requests overlap. Two whole experiment arms were lost to exactly that: both
    of their calls timed out, the retry timed out too, and the run still reported
    success with no output. An advisory lock over N slot files caps in-flight
    calls no matter which process started them. Waiting costs seconds; a timeout
    costs fifteen minutes and the result.

    CLAUDE_CLI_SLOTS=0 disables the gate (the default is 2).
    """
    import contextlib
    import fcntl
    import time as _t

    n = int(os.environ.get("CLAUDE_CLI_SLOTS", "2"))
    d = Path(os.environ.get("CLAUDE_CLI_SLOT_DIR",
                            str(Path(tempfile.gettempdir()) / "rma_cli_slots")))

    @contextlib.contextmanager
    def _ctx():
        if n <= 0:
            yield
            return
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            yield          # cannot make the slot dir: never block real work
            return
        while True:
            for i in range(n):
                f = open(d / f"slot{i}", "a+")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    f.close()
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
                    f.close()
                return
            _t.sleep(2.0)

    return _ctx()


def complete_via_cli(prompt: str, system: str = "", model: str | None = None,
                     timeout: int = 900) -> str | None:
    import os as _os
    if _os.environ.get("RMA_FORBID_CLAUDE", "").strip() in ("1", "true", "yes"):
        raise RuntimeError("RMA_FORBID_CLAUDE is set: refusing a Claude CLI completion")
    """One-shot completion on the Claude Pro/Max subscription via the `claude`
    CLI (no tools, no Vertex/API). Returns text, or None on failure.

    CLAUDE_CLI_TIMEOUT raises the ceiling. The 900 s default is comfortable for a
    reply but not for a long document: one benchmark cell asked for an improved
    proof from a 14k-character prompt and returned empty twice in a row, having
    burned 1197 s and 2097 s, because the generation itself needed longer than the
    limit. A timeout that cuts off work we have already paid for is worse than a
    slow call.
    """
    timeout = int(os.environ.get("CLAUDE_CLI_TIMEOUT", timeout))
    with _cli_slot():
        return _complete_via_cli_locked(prompt, system, model, timeout)


def _complete_via_cli_locked(prompt: str, system: str = "", model: str | None = None,
                             timeout: int = 900) -> str | None:
    binary = claude_code_available()
    if not binary:
        return None
    cmd = [binary, "-p", prompt, "--output-format", "json", "--no-session-persistence"]
    if system:
        cmd += ["--append-system-prompt", system]
    # Pass the model through verbatim. Collapsing it to a floating alias
    # ("claude-opus-4-8" -> "opus") meant a run could silently land on a
    # different Opus build than the one the paper reports.
    cmd += ["--model", (model or _cfg.DEFAULT_MODEL)]
    cmd += ["--effort", _cfg.DEFAULT_EFFORT]
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    env.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(_cfg.DEFAULT_MAX_OUTPUT_TOKENS))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except Exception:
        return None
    out = (proc.stdout or "").strip()
    if not out:
        return None
    try:
        obj = json.loads(out)
        if isinstance(obj, dict):
            return (obj.get("result") or obj.get("text") or "").strip() or None
    except Exception:
        return out
    return None
