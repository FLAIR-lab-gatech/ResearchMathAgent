from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import claims as _claims
from . import completeness as _completeness
from . import finalize as _finalize
from .config import RunConfig
from .doctor import _resolve_repo_root
from .memory import format_memory_context, query_memory, record_attempt
from .models import (
    ModelConfigurationError,
    ModelRequestError,
    call_anthropic,
    call_claude_code,
    call_json,
    should_use_anthropic,
    should_use_claude_code,
)


# Every problem lives in the dataset store (data/datasets/<slug>/problems/<id>.json);
# `--problem-file` registers a new one in DEFAULT_DATASET.
DEFAULT_DATASET = "local"
PROBLEM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
INITIAL_SOLUTION_STATUS = "initial_solution_generated"
MIN_PROOF_WORDS = 900
MATHEMATICAL_ISSUE_CODES = {
    "proof_too_short",
    "missing_subclaim_structure",
    "missing_subproofs",
    "missing_theorem_hypothesis_audit",
    "missing_citations",
    "unresolved_citations",
    "boundary_cases_not_proved",
}
BLOCKED_INPUT_DIRS = ("outputs", "skill_solutions", "baselines")
BLOCKED_OUTPUT_DIRS = ("skill_solutions", "baselines")
LATEX_AUX_SUFFIXES = (".aux", ".fdb_latexmk", ".fls", ".log", ".out", ".synctex.gz")
MONTH_NAMES = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)


def _documents_dir(repo_root: Path) -> Path:
    return repo_root / "documents"


def _write_run_meta(output_dir: Path, args: Namespace, n_strategies: int) -> None:
    meta = {
        "run_id": output_dir.name,
        "parent_run_id": getattr(args, "parent_run", None),
        "n_strategies": n_strategies,
        "model": getattr(args, "model_name", "rma-skeleton"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "created_at": _timestamp(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _plan_strategies(
    parsed: dict,
    profile: dict,
    memory_context: str,
    n: int,
    args: Namespace,
) -> list[str]:
    """Generate n distinct proof strategy descriptions using a cheap model call."""
    default = profile["strategy"]
    if n <= 1:
        return [default]

    model_name = getattr(args, "model_name", "rma-skeleton")
    provider = getattr(args, "model_provider", "auto")
    if not should_use_anthropic(model_name, provider):
        return [default] * n

    prompt = (
        f"You are a math research strategist. "
        f"Generate exactly {n} DISTINCT proof strategies for the following problem.\n\n"
        f"Problem area: {parsed.get('area', 'mathematics')}\n"
        f"Problem type: {parsed.get('problem_type', 'proof')}\n"
        f"Default strategy: {default}\n"
        f"\n{memory_context}\n"
        f"Return a JSON array of {n} strings. Each string is a different high-level proof strategy "
        f"(2-4 sentences). Vary the approach significantly — algebraic, probabilistic, analytic, "
        f"constructive, etc. The first entry may refine the default strategy; others must be genuinely different.\n"
        f"Return ONLY the JSON array, no prose."
    )
    try:
        response = call_anthropic(
            model="claude-opus-4-8",
            system="You are a concise mathematics strategy planner.",
            prompt=prompt,
            max_tokens=4000,
        )
        raw = response.text.strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
        if fence:
            raw = fence.group(1).strip()
        strategies = json.loads(raw)
        if isinstance(strategies, list) and strategies:
            return [str(s) for s in strategies[:n]]
    except Exception:
        pass
    return [default] * n


def _sanity_check_strategy(problem_area: str, strategy_text: str, args: Namespace) -> bool:
    """Quick cheap check: is this strategy plausible? Returns True to proceed."""
    model_name = getattr(args, "model_name", "rma-skeleton")
    provider = getattr(args, "model_provider", "auto")
    if not should_use_anthropic(model_name, provider):
        return True
    try:
        response = call_anthropic(
            model="claude-opus-4-8",
            system="You assess if a math proof strategy is plausible. Reply only PROCEED or STOP.",
            prompt=f"Area: {problem_area}\nStrategy: {strategy_text[:600]}\n\nIs this mathematically plausible? PROCEED or STOP.",
            max_tokens=512,
        )
        return "STOP" not in response.text.upper()
    except Exception:
        return True


def _run_parallel_strategies(
    repo_root: Path,
    parsed: dict,
    profile: dict,
    skill_info: dict,
    args: Namespace,
    paths: dict,
    strategies: list[str],
    base_iteration: int,
) -> list[tuple[int, str, dict, list, str]]:
    """Run each strategy in parallel; return list of (idx, text, backend, issues, strategy)."""

    def _try_one(idx: int, strategy: str) -> tuple[int, str, dict, list, str]:
        strategy_dir = paths["proposals"] / f"candidate_{base_iteration:03d}_s{idx:02d}"
        strategy_dir.mkdir(parents=True, exist_ok=True)
        try:
            text, backend = _generate_solution_text(
                repo_root, parsed, profile, skill_info, base_iteration, args,
                strategy_override=strategy,
                partial_output_dir=strategy_dir,
                fallback_file=None,
            )
        except Exception as exc:
            return (idx, "", {"provider": "error", "model": "", "method": "error"}, [{"code": "generation_error", "severity": "error", "message": str(exc), "detail": ""}], strategy)

        # A backend refusal is not a candidate proof. Dropping it here keeps it
        # off disk entirely, so it can never be picked as the best candidate nor
        # seeded into the store on a later run.
        if not _deliverable(text):
            reason = ("backend returned a refusal or non-substantive text"
                      if text and text.strip() else "backend returned nothing")
            return (idx, "", backend,
                    [{"code": "backend_refusal", "severity": "error",
                      "message": reason, "detail": (text or "").strip()[:200]}],
                    strategy)
        issues = _collect_verification_issues(parsed, text)
        candidate_path = strategy_dir / "solution.tex"
        if text:
            candidate_path.write_text(text, encoding="utf-8")
        return (idx, text, backend, issues, strategy)

    workers = min(len(strategies), 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_try_one, i, s): i for i, s in enumerate(strategies)}
        results = [f.result() for f in as_completed(futures)]

    results.sort(key=lambda r: r[0])
    return results


def _pick_best_result(results: list[tuple]) -> tuple:
    """Return the result with fewest error-severity issues; prefer non-empty text."""
    def _score(r):
        _, text, _, issues, _ = r
        errors = sum(1 for i in issues if i.get("severity") == "error")
        return (0 if text else 1, errors)
    return min(results, key=_score)


def run_parse(args: Namespace) -> int:
    context = _build_context("parse", args)
    if context is None:
        return 1
    repo_root, problems, output_dir, skill_info = context

    created = []
    for problem_id in problems:
        parsed_path = _parse_problem(repo_root, output_dir, problem_id, args, skill_info)
        created.append(parsed_path)

    _print_stage_summary("parse", repo_root, output_dir, created, "parsed")
    return 0


def run_propose(args: Namespace) -> int:
    context = _build_context("propose", args)
    if context is None:
        return 1
    repo_root, problems, output_dir, skill_info = context

    created = []
    for problem_id in problems:
        try:
            solution_path = _propose_solution(repo_root, output_dir, problem_id, args, skill_info)
        except (ModelConfigurationError, ModelRequestError) as exc:
            print("RMA propose")
            print(f"FAIL model: {exc}")
            return 1
        created.append(solution_path)

    _print_stage_summary("propose", repo_root, output_dir, created, "proposed")
    return 0


def run_verify(args: Namespace) -> int:
    context = _build_context("verify", args)
    if context is None:
        return 1
    repo_root, problems, output_dir, skill_info = context

    reports = []
    all_passed = True
    for problem_id in problems:
        try:
            result = _verify_solution(repo_root, output_dir, problem_id, args, skill_info)
        except (ModelConfigurationError, ModelRequestError) as exc:
            print("RMA verify")
            print(f"FAIL model: {exc}")
            return 1
        reports.append(result["report_path"])
        all_passed = all_passed and bool(result["passed"])

    _print_stage_summary("verify", repo_root, output_dir, reports, "verified" if all_passed else "needs_refinement")
    return 0 if all_passed else 1


def run_refine(args: Namespace) -> int:
    context = _build_context("refine", args)
    if context is None:
        return 1
    repo_root, problems, output_dir, skill_info = context

    created = []
    for problem_id in problems:
        try:
            result = _refine_solution(repo_root, output_dir, problem_id, args, skill_info)
        except (ModelConfigurationError, ModelRequestError) as exc:
            print("RMA refine")
            print(f"FAIL model: {exc}")
            return 1
        created.append(result["report_path"])

    _print_stage_summary("refine", repo_root, output_dir, created, "refined")
    return 0


def run_solve(args: Namespace) -> int:
    context = _build_context("solve", args)
    if context is None:
        return 1
    repo_root, problems, output_dir, skill_info = context

    # Round budget comes from RunConfig so the paper's N_R=5 is the default and
    # --max-rounds / --rounds / RMA_N_ROUNDS all resolve in one place.
    cfg = RunConfig.from_args(args)
    max_rounds = max(1, cfg.n_rounds)
    resume = getattr(args, "resume", False)
    fast = getattr(args, "fast", False)
    # The Algorithm 1 orchestrator is the DEFAULT. The legacy verify/refine
    # pipeline is opt-in via --legacy-pipeline. `--backend fake` runs the
    # orchestrator fully offline (deterministic, no tokens). `--orchestrator`
    # is kept as an explicit no-op that also forces the orchestrator even if a
    # legacy default is ever restored.
    backend_mode = getattr(args, "backend", "auto")
    use_orchestrator = not getattr(args, "legacy_pipeline", False)
    n_strategies = max(1, int(getattr(args, "strategies", 1)))
    _write_run_meta(output_dir, args, n_strategies)
    final_results = []
    all_passed = True
    for problem_id in problems:
        if resume and _is_already_proposed(output_dir, problem_id):
            paths = _problem_paths(output_dir, problem_id)
            if paths["solution"].is_file():
                final_results.append((paths["solution"], {"passed": False}))
                print(f"  {problem_id}: already proposed, skipping")
                continue

        _parse_problem(repo_root, output_dir, problem_id, args, skill_info)
        improve_from = getattr(args, "improve", None)
        if improve_from:
            # Improvement mode: the starting document is given, so proposing a
            # fresh one would both waste the call budget and destroy the very
            # thing every method is supposed to be improving. Seed it where the
            # orchestrator looks for the current proof and go straight to the
            # refine loop.
            _paths = _problem_paths(output_dir, problem_id)
            _paths["solution"].parent.mkdir(parents=True, exist_ok=True)
            _paths["solution"].write_text(
                Path(improve_from).read_text(encoding="utf-8", errors="replace"),
                encoding="utf-8")
            print(f"  {problem_id}: improving {improve_from}", flush=True)
        try:
            if not improve_from:
                _propose_solution(repo_root, output_dir, problem_id, args, skill_info)
        except (ModelConfigurationError, ModelRequestError) as exc:
            print("RMA solve")
            print(f"FAIL model ({problem_id}): {exc}")
            all_passed = False
            continue

        if use_orchestrator:
            summary = _run_orchestrator(repo_root, output_dir, problem_id, args, cfg,
                                        backend_mode)
            solution_path = _problem_paths(output_dir, problem_id)["solution"]
            final_results.append((solution_path, {"passed": bool(summary.get("solved")),
                                                   "orchestrator": summary}))
            print(f"  {problem_id}: orchestrator {summary.get('rounds')} rounds, "
                  f"stop={summary.get('stop_reason')}, "
                  f"delivered round {summary.get('delivered_round')}")
            all_passed = all_passed and bool(summary.get("solved"))
            continue

        if fast:
            solution_path = _problem_paths(output_dir, problem_id)["solution"]
            final_results.append((solution_path, {"passed": False, "skipped": True}))
            print(f"  {problem_id}: proposed (fast mode, skipping verify/refine)")
            continue

        verification = {"passed": False}
        for _round in range(1, max_rounds + 1):
            # Construct first, verify with what is left. One verification is four
            # model calls; running it before a proof exists, or before the
            # construction floor is met, is how an eight-call budget got spent
            # auditing a document that was never written. See rma/budget.py.
            from . import call_budget as _budget
            _sol = _problem_paths(output_dir, problem_id)["solution"]
            try:
                _txt = _sol.read_text(encoding="utf-8", errors="replace") if _sol.is_file() else ""
            except OSError:
                _txt = ""
            _ok, _why = _budget.may_verify(_txt)
            if not _ok:
                print(f"  {problem_id}: skipping verification round {_round} — {_why}")
                break
            verification = _verify_solution(repo_root, output_dir, problem_id, args, skill_info)
            if verification["passed"]:
                break
            if _round < max_rounds:
                try:
                    _refine_solution(repo_root, output_dir, problem_id, args, skill_info)
                except (ModelConfigurationError, ModelRequestError) as exc:
                    print("RMA solve")
                    print(f"FAIL model ({problem_id}): {exc}")
                    break

        # FinalizeRound: refinement is not monotone, so ship the best round
        # rather than whichever one happened to run last.
        try:
            _sel = _finalize.finalize_problem(_problem_paths(output_dir, problem_id))
            if _sel and _sel.get("replaced_last_round"):
                print(f"  {problem_id}: delivered round {_sel['delivered_round']} "
                      f"(last round {_sel['last_round']} had "
                      f"{_sel['issues_last_round']} issues vs {_sel['issues_delivered']})")
        except Exception:
            pass

        # #7 completeness summary: final score, lemma-DAG, question shape.
        try:
            _paths = _problem_paths(output_dir, problem_id)
            _parsed = _read_json(_paths["artifacts"] / "parsed_problem.json")
            _shape = _completeness.classify_question_shape(
                str(_parsed.get("normalized_statement") or _parsed.get("statement_excerpt") or ""))
            (_paths["artifacts"] / "completeness_summary.json").write_text(
                json.dumps({
                    "problem_id": problem_id,
                    "passed": bool(verification.get("passed")),
                    "completeness_score": verification.get("completeness_score"),
                    "lemma_dag": verification.get("lemma_dag"),
                    "question_shape": _shape,
                }, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

        solution_path = _problem_paths(output_dir, problem_id)["solution"]
        final_results.append((solution_path, verification))
        all_passed = all_passed and bool(verification["passed"])

    print("RMA solve")
    print(f"tier: {getattr(args, 'tier', 'standard')}")
    print(f"skill: {skill_info['relative_path']}")
    print(f"status: {'verified' if all_passed else 'needs_refinement'}")
    print(f"output: {_display_path(repo_root, output_dir)}")
    for solution_path, verification in final_results:
        print(f"solution: {_display_path(repo_root, solution_path)}")
        print(f"problem_status: {'verified' if verification.get('passed') else 'needs_refinement'}")
        pdf_path = solution_path.with_suffix(".pdf")
        if pdf_path.exists():
            print(f"rendered: {_display_path(repo_root, pdf_path)}")
        if verification.get("report_path"):
            print(f"verification: {_display_path(repo_root, verification['report_path'])}")
    print()
    print("Completed parser -> proposer -> verifier/refiner solve pipeline.")

    # Update best/ folder for each solved problem
    dataset = getattr(args, "dataset", None) or DEFAULT_DATASET
    try:
        import sys
        sys.path.insert(0, str(repo_root))
        from rma.storage.proofs import maybe_update_best
        for solution_path, _ in final_results:
            pid = solution_path.stem.replace("_solution", "").replace("_proof", "")
            updated = maybe_update_best(output_dir, pid, dataset)
            if updated:
                print(f"best/ updated: {pid}")
    except Exception as _e:
        pass  # non-critical

    return 0 if all_passed else 1


def _run_orchestrator(repo_root: Path, output_dir: Path, problem_id: str,
                      args: Namespace, cfg, backend_mode: str) -> dict:
    """Run the Algorithm 1 round loop for one problem over its research store.

    Seeds the store from the proposed proof, runs solve_problem, then writes the
    delivered (best) proof back to the output tree so best/ consolidation and
    the reports still find it. Returns a compact summary.
    """
    from .round_loop import solve_problem
    from .store import open_store, memory_model_for

    paths = _problem_paths(output_dir, problem_id)
    parsed = _read_json(paths["artifacts"] / "parsed_problem.json")
    dataset = getattr(args, "dataset", None) or DEFAULT_DATASET

    # `--backend fake` is for offline testing: it must NOT write into the real
    # research store (documents/issues, documents/questions, ...). Those are keyed
    # by repo_root, so a fake run at the real repo would pollute the persistent
    # store with stub issues/concepts. Point the store at an isolated root under
    # the run's own output dir instead. A real run uses the real store.
    store_root = repo_root
    # RMA_STORE_ROOT isolates the research store for this run. The store is
    # persistent and keyed by (problem, dataset), so with the default shared root
    # one arm's improved proof survives into the next arm's run and becomes its
    # starting point. For a controlled comparison every arm must begin from the
    # SAME given document and nothing else, so each cell gets its own root.
    _iso = os.environ.get("RMA_STORE_ROOT")
    if _iso:
        store_root = Path(_iso)
        store_root.mkdir(parents=True, exist_ok=True)
    if backend_mode == "fake":
        store_root = output_dir / "_fake_store"
        store_root.mkdir(parents=True, exist_ok=True)
    store = open_store(store_root, problem_id, dataset, memory=memory_model_for(cfg))
    # Seed Pi from THIS run's freshly-proposed proof. The store is persistent
    # and keyed by (problem, dataset), so a proof left by a prior run is still
    # present; seeding only "if current_proof() is None" would make the new run
    # silently work on the stale proof and ignore the proposal. add_proof_revision
    # is a no-op when the content is byte-identical (proof_history dedups), so a
    # genuine resume does not pile up duplicates.
    if paths["solution"].is_file():
        proposed = paths["solution"].read_text(encoding="utf-8", errors="replace")
        # A refusal on disk must not become the proof the round loop refines:
        # seeding it makes every later round "improve" an apology.
        if not _deliverable(proposed):
            print("  seed: ignoring non-substantive solution file on disk")
        else:
            current = store.current_proof()
            if current is None or current.body != proposed:
                store.add_proof_revision(proposed, produced_by="proposer", round=0)

    backend = _fake_backend() if backend_mode == "fake" else None
    analyses = _fake_critic_analyses() if backend_mode == "fake" else None
    telemetry = paths["artifacts"] / "orchestration_log.jsonl"

    result = solve_problem(store, parsed, cfg, backend=backend,
                           critic_analyses=analyses, telemetry_path=telemetry)

    # Deliver the BEST round's proof, not the last — refinement is not monotone.
    delivered = store.get(result.delivered_proof_id) if result.delivered_proof_id else None
    proof = delivered or store.current_proof()
    delivered_ok = proof is not None and _deliverable(proof.body)
    # Improvement mode carries a guarantee the plain solve path cannot: we know
    # what the document looked like before, so we can refuse to hand back a worse
    # one. Without this the loop's own output -- a critique -- is delivered as the
    # proof and the run scores below the document it started from.
    improve_seed = getattr(args, "improve", None)
    if delivered_ok and improve_seed:
        try:
            seed_text = Path(improve_seed).read_text(encoding="utf-8", errors="replace")
        except OSError:
            seed_text = ""
        regressed, why = _is_regression(seed_text, proof.body)
        if regressed:
            print(f"  REGRESSION GUARD: keeping the input document ({why})", flush=True)
            paths["solution"].write_text(seed_text, encoding="utf-8")
            (paths["artifacts"] / "regression_guard.json").write_text(
                json.dumps({"kept_input": True, "reason": why,
                            "seed_chars": len(seed_text),
                            "candidate_chars": len(proof.body)}, indent=2),
                encoding="utf-8")
            delivered_ok = False
            proof = None
    if delivered_ok:
        paths["solution"].write_text(proof.body, encoding="utf-8")
    else:
        # Say so, loudly, and leave no refusal behind masquerading as a proof.
        paths["solution"].write_text("", encoding="utf-8")
        print(f"  DELIVERED NOTHING: no substantive proof was produced "
              f"(stop={result.stop_reason})")

    summary = {
        "problem_id": problem_id,
        "rounds": len(result.rounds),
        "stop_reason": result.stop_reason,
        "solved": result.stop_reason == "solved" and delivered_ok,
        "delivered_ok": delivered_ok,
        "final_proof_id": result.final_proof_id,
        "delivered_round": result.delivered_round,
        "per_round": [{"round": r.round, "units": r.units,
                       "completeness": (r.metrics.completeness if r.metrics else None),
                       "open_critical": (r.metrics.open_critical if r.metrics else None),
                       "stop": r.stop} for r in result.rounds],
    }
    (paths["artifacts"] / "orchestrator_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


from .call_budget import is_regression as _is_regression  # noqa: E402


def _deliverable(text: str | None) -> bool:
    """Is this text something we may hand over as the solution?

    Twice now a run has shipped a 120-byte infrastructure refusal -- "BUDGET
    EXHAUSTED: the call budget for this run is spent" -- as its proof, written
    into <problem>_solution.tex, while the CLI printed "Completed ... solve
    pipeline" and exited 0. The refusal came from the backend, was written by the
    proposer, seeded back into the store as the current proof, and delivered.
    Nothing on that path asked whether the bytes were mathematics.

    Refusing to deliver is not cosmetic: a scored benchmark reads that file, and
    a graceful-looking zero is worse than a loud failure because it is
    indistinguishable from a genuine wrong answer.
    """
    if not text or not text.strip():
        return False
    from . import call_budget as _cb
    return not _cb.is_refusal(text) and _cb.looks_substantive(text)


def _fake_backend():
    """Deterministic offline backend for `--backend fake`: canned per-unit
    artifacts so the whole round loop runs with no model and no tokens."""
    from .ops.base import FakeBackend

    def _solver(_obs):
        # a no-op-but-valid patch: append a short proof line to the first lemma
        return {"replaced_text": "", "replacement": "",
                "new_lemmas": [r"\begin{lemma}[aux]\end{lemma}\begin{proof}Filled offline.\end{proof}"]}

    return FakeBackend({
        "solver": _solver,
        "literature": [{"theorem_or_technique": "offline reference",
                        "assumptions": "n/a", "claims_supported": [],
                        "applicability_limits": "offline stub", "source": "offline"}],
        "meeting": {"record": "offline meeting", "action_plan": {"summary": "no-op", "steps": []},
                    "insights": ["offline insight"]},
        "revise": "",   # empty -> no coordinated rewrite offline (keeps the proof stable)
        "concepts": [{"name": "offline concept", "definition": "stub"}],
        "evaluator": {"answer_accuracy": 0, "logical_correctness": 4,
                      "proof_completeness": 3, "proof_clarity": 5, "verdict": "offline stub"},
    })


def _fake_critic_analyses():
    """Offline critic analyses: one deterministic LM-style gap, no semantic gate."""
    from .ranking import Issue

    def _lm(proof_text, args):
        return [Issue(id="offline-lm-0", code="logical_gap",
                      message="offline: an intermediate step is unjustified.")]

    def _sem(problem_text, proof_text, args):
        # Emit one itemized missing step so disabling the semantic analysis has
        # an observable effect (one fewer issue), and return a completeness score.
        return 3.0, [Issue(id="offline-sem-0", code="incomplete_step",
                           message="offline: the boundary case is not addressed.")]

    def _fid(problem_text, proof_text, args):
        # The fourth analysis needs an offline stand-in too: without one the critic
        # falls through to rma.completeness.fidelity_gate, a live model call. One
        # deterministic finding keeps disabling it observable, like _sem above.
        return [Issue(id="offline-fid-0", code="misread_problem_statement",
                      message="offline: the proof adopts an easier reading of the statement.")]

    return {"lm": _lm, "semantic": _sem, "fidelity": _fid}


def run_diff(args: Namespace) -> int:
    repo_root = _resolve_repo_root(getattr(args, "repo_root", None))
    if repo_root is None:
        print("RMA diff")
        print("FAIL repo root: could not find README.md and the rma/ package from this directory")
        return 1

    base = repo_root / "outputs" / (getattr(args, "dataset", None) or DEFAULT_DATASET)
    dir_a = Path(args.output_a).expanduser().resolve() if args.output_a else (base / args.exp_a)
    dir_b = Path(args.output_b).expanduser().resolve() if args.output_b else (base / args.exp_b)

    if not dir_a.is_dir():
        print(f"RMA diff\nFAIL: output-a not found: {dir_a}")
        return 1
    if not dir_b.is_dir():
        print(f"RMA diff\nFAIL: output-b not found: {dir_b}")
        return 1

    label_a = args.output_a or args.exp_a
    label_b = args.output_b or args.exp_b

    print("RMA diff")
    print(f"  A: {_display_path(repo_root, dir_a)}")
    print(f"  B: {_display_path(repo_root, dir_b)}")
    print()
    col = 22
    print(f"{'Problem':<10} {'A':<{col}} {'B':<{col}} {'Change'}")
    print("-" * (10 + col * 2 + 12))

    any_diff = False
    problem_ids = sorted({p.name for d in (dir_a, dir_b) for p in d.iterdir()
                          if (p / "artifacts").is_dir()})
    for problem_id in problem_ids:
        def _read_status(d: Path) -> tuple[str, int]:
            meta = d / problem_id / "artifacts" / "metadata.json"
            if not meta.is_file():
                return "missing", 0
            data = _read_json(meta)
            status = str(data.get("status", "unknown"))
            v_dir = d / problem_id / "artifacts" / "verifications"
            rounds = len(list(v_dir.glob("verification_*.json"))) if v_dir.is_dir() else 0
            return status, rounds

        status_a, rounds_a = _read_status(dir_a)
        status_b, rounds_b = _read_status(dir_b)
        cell_a = f"{status_a} ({rounds_a}v)" if status_a != "missing" else "missing"
        cell_b = f"{status_b} ({rounds_b}v)" if status_b != "missing" else "missing"

        if status_a == status_b:
            change = "same"
        elif status_a == "verified" and status_b != "verified":
            change = "regression"
            any_diff = True
        elif status_b == "verified" and status_a != "verified":
            change = "improvement"
            any_diff = True
        else:
            change = "changed"
            any_diff = True

        print(f"{problem_id:<10} {cell_a:<{col}} {cell_b:<{col}} {change}")

    print()
    print("No differences." if not any_diff else "Differences found.")
    return 0


def _build_context(command: str, args: Namespace) -> tuple[Path, tuple[str, ...], Path, dict[str, str]] | None:
    repo_root = _resolve_repo_root(getattr(args, "repo_root", None))
    if repo_root is None:
        print(f"RMA {command}")
        print("FAIL repo root: could not find README.md and the rma/ package from this directory")
        return None

    dataset = getattr(args, "dataset", None) or DEFAULT_DATASET
    args.dataset = dataset
    if getattr(args, "problem_file", None):
        try:
            problems = (_register_problem_file(repo_root, dataset, Path(args.problem_file),
                                               getattr(args, "problem_id", None)),)
        except (OSError, ValueError) as exc:
            print(f"RMA {command}")
            print(f"FAIL problem file: {exc}")
            return None
    elif getattr(args, "all", False):
        problems = _dataset_problem_ids(repo_root, dataset)
    else:
        problems = (_normalize_problem_id(getattr(args, "problem", None), dataset),)
    if not problems or any(problem is None for problem in problems):
        print(f"RMA {command}")
        print(f"FAIL problem: give --problem-file PATH, a problem id registered in dataset "
              f"'{dataset}', or --all")
        return None
    missing = [p for p in problems
               if not _extract_problem_metadata_from_store(repo_root, p, dataset).get("statement_excerpt", "").strip()]
    if missing:
        print(f"RMA {command}")
        print(f"FAIL problem: no statement for {', '.join(missing)} in "
              f"data/datasets/{dataset}/problems/ (register one with --problem-file PATH)")
        return None

    try:
        skill_info = _load_math_research_skill(repo_root, getattr(args, "skill_path", "skills/math-research/SKILL.md"))
    except FileNotFoundError as exc:
        print(f"RMA {command}")
        print(f"FAIL skill: {exc.args[0]} not found")
        return None
    except ValueError as exc:
        print(f"RMA {command}")
        print(f"FAIL skill: {exc}")
        return None

    output_dir = _resolve_output_dir(repo_root, args)
    return repo_root, tuple(problem for problem in problems if problem is not None), output_dir, skill_info


def _parse_problem(
    repo_root: Path,
    output_dir: Path,
    problem_id: str,
    args: Namespace,
    skill_info: dict[str, str],
) -> Path:
    paths = _problem_paths(output_dir, problem_id)
    _ensure_problem_dirs(paths)

    # Every problem comes from the dataset store (see _register_problem_file).
    dataset = getattr(args, "dataset", None) or DEFAULT_DATASET
    problem_meta = _extract_problem_metadata_from_store(repo_root, problem_id, dataset)
    problem_source = problem_meta.get("statement_excerpt", "")
    if not problem_source.strip():
        raise ValueError(f"problem '{problem_id}' has no statement in dataset '{dataset}'")
    # Write a plain-text stand-in so downstream steps have something to read
    stub = (
        f"% Problem: {problem_meta['title']}\n"
        f"% Author: {problem_meta.get('author', '')}\n\n"
        f"{problem_source}"
    )
    (paths["input"] / "problem.tex").write_text(stub, encoding="utf-8")
    parsed = _build_parsed_problem(problem_meta, problem_source, output_dir)
    parsed["skill"] = skill_info

    parsed_path = paths["artifacts"] / "parsed_problem.json"
    parsed_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    _write_problem_analysis(paths["artifacts"] / "problem_analysis.md", parsed)
    _write_state(
        output_dir,
        problem_id,
        args,
        skill_info,
        status="parsed",
        current_stage="parser",
        next_stage="proposer",
        completed=True,
        reason="Problem statement parsed and normalized into structured artifacts.",
        stage_files={
            "input_problem": _relative_to_output(output_dir, paths["input"] / "problem.tex"),
            "parsed_problem": _relative_to_output(output_dir, parsed_path),
            "problem_analysis": _relative_to_output(output_dir, paths["artifacts"] / "problem_analysis.md"),
        },
    )
    return parsed_path


def _propose_solution(
    repo_root: Path,
    output_dir: Path,
    problem_id: str,
    args: Namespace,
    skill_info: dict[str, str],
) -> Path:
    paths = _problem_paths(output_dir, problem_id)
    parsed_path = paths["artifacts"] / "parsed_problem.json"
    if not parsed_path.is_file():
        _parse_problem(repo_root, output_dir, problem_id, args, skill_info)

    parsed = _read_json(parsed_path)
    profile = _profile_for(problem_id, parsed)
    n_strategies = max(1, int(getattr(args, "strategies", 1)))

    # Load memory context for prompt injection
    docs_dir = _documents_dir(repo_root)
    memory_entries = query_memory(docs_dir, problem_id=problem_id)
    memory_ctx = format_memory_context(memory_entries)

    iteration = _next_iteration(paths["proposals"], "proposal", ".tex")
    proposal_path = paths["proposals"] / f"proposal_{iteration:03d}.tex"
    proposal_meta_path = paths["proposals"] / f"proposal_{iteration:03d}.json"

    if n_strategies > 1:
        # Plan N strategies, sanity-check each, run in parallel, pick best
        strategies = _plan_strategies(parsed, profile, memory_ctx, n_strategies, args)
        strategies = [s for s in strategies if _sanity_check_strategy(str(parsed.get("area", "")), s, args)]
        if not strategies:
            strategies = [profile["strategy"]]

        results = _run_parallel_strategies(repo_root, parsed, profile, skill_info, args, paths, strategies, iteration)
        best = _pick_best_result(results)
        _, solution_text, model_backend, _, chosen_strategy = best
        extra_meta: dict = {"n_strategies_tried": len(strategies), "chosen_strategy": chosen_strategy}
    else:
        solution_text, model_backend = _generate_solution_text(
            repo_root, parsed, profile, skill_info, iteration, args,
            memory_context=memory_ctx,
            partial_output_dir=paths["problem"],
            fallback_file=paths["solution"],
        )
        extra_meta = {}

    # If model wrote the file directly via tools and returned no text, use what it wrote
    if not solution_text and paths["solution"].is_file():
        solution_text = paths["solution"].read_text(encoding="utf-8")
    if not solution_text:
        raise RuntimeError(f"No solution text generated for {problem_id}.")
    proposal_path.write_text(solution_text, encoding="utf-8")
    paths["solution"].write_text(solution_text, encoding="utf-8")
    proposal_meta = {
        "problem_id": problem_id,
        "iteration": iteration,
        "status": INITIAL_SOLUTION_STATUS,
        "source": _relative_to_output(output_dir, parsed_path),
        "proposal": _relative_to_output(output_dir, proposal_path),
        "solution": _relative_to_output(output_dir, paths["solution"]),
        "method": model_backend["method"],
        "model_backend": model_backend,
        "created_at": _timestamp(),
        **extra_meta,
    }
    proposal_meta_path.write_text(json.dumps(proposal_meta, indent=2) + "\n", encoding="utf-8")
    _write_state(
        output_dir,
        problem_id,
        args,
        skill_info,
        status="proposed",
        current_stage="proposer",
        next_stage="verifier",
        completed=True,
        reason="A complete initial solution was proposed from the parsed problem artifact.",
        stage_files={
            "parsed_problem": _relative_to_output(output_dir, parsed_path),
            "proposal": _relative_to_output(output_dir, proposal_path),
            "proposal_metadata": _relative_to_output(output_dir, proposal_meta_path),
            "solution": _relative_to_output(output_dir, paths["solution"]),
        },
    )
    _write_report(paths["artifacts"] / "report.md", problem_id, getattr(args, "tier", "standard"), "proposed", paths["solution"].relative_to(output_dir), skill_info)
    return paths["solution"]


def _verify_solution(
    repo_root: Path,
    output_dir: Path,
    problem_id: str,
    args: Namespace,
    skill_info: dict[str, str],
) -> dict[str, object]:
    paths = _problem_paths(output_dir, problem_id)
    if not paths["solution"].is_file():
        _propose_solution(repo_root, output_dir, problem_id, args, skill_info)

    parsed_path = paths["artifacts"] / "parsed_problem.json"
    parsed = _read_json(parsed_path)
    solution_text = paths["solution"].read_text(encoding="utf-8")
    issues = _collect_verification_issues(parsed, solution_text, repo_root, args)
    # ── completeness pipeline ────────────────────────────────────────────────
    # #1 semantic completeness gate, #2 multi-sample gap enumeration,
    # #6 code-discharge of finite claims, #3 lemma-DAG completeness fraction,
    # #8 fidelity gate (right problem, not just complete given a chosen reading).
    problem_text = str(
        parsed.get("normalized_statement")
        or parsed.get("statement_excerpt")
        or parsed.get("title")
        or ""
    )
    # See ops/base.py's problem_text property for why this matters: the author
    # is captured in `parsed` (_build_parsed_problem) but was never forwarded
    # into any gate's prompt until now.
    _author = parsed.get("author")
    if _author and problem_text:
        problem_text = f"[Problem author: {_author}]\n{problem_text}"
    comp_score, comp_issues = _completeness.completeness_gate(problem_text, solution_text, args)
    issues.extend(comp_issues)
    issues.extend(_completeness.fidelity_gate(problem_text, solution_text, args))
    issues.extend(_completeness.enumerate_gaps(solution_text, args))
    issues.extend(_completeness.unchecked_finite_issues(solution_text))
    dag = _completeness.lemma_dag(solution_text)
    render_info = _verify_render(paths["solution"], getattr(args, "no_render", False))
    if not render_info["passed"]:
        issues.append(
            {
                "code": "latex_render_failed",
                "severity": "error",
                "message": "LaTeX rendering failed.",
                "detail": render_info["detail"],
            }
        )
    if render_info["rendered"]:
        _cleanup_latex_artifacts(paths["solution"])

    passed = not any(issue["severity"] == "error" for issue in issues)
    iteration = _next_iteration(paths["verifications"], "verification", ".json")
    report_path = paths["verifications"] / f"verification_{iteration:03d}.json"
    report_md_path = paths["verifications"] / f"verification_{iteration:03d}.md"
    report = {
        "problem_id": problem_id,
        "iteration": iteration,
        "status": "verified" if passed else "needs_refinement",
        "passed": passed,
        "checked_solution": _relative_to_output(output_dir, paths["solution"]),
        "checks": {
            "latex_balance": "passed" if not any(issue["code"] == "latex_environment_balance" for issue in issues) else "failed",
            "forbidden_phrases": "passed" if not any(issue["code"] == "forbidden_phrase" for issue in issues) else "failed",
            "required_sections": "passed" if not any(issue["code"] == "missing_required_section" for issue in issues) else "failed",
            "mathematical_completeness": "passed" if not any(issue["code"] in MATHEMATICAL_ISSUE_CODES for issue in issues) else "failed",
            "semantic_completeness": "passed" if not any(issue["code"] in _completeness.COMPLETENESS_ISSUE_CODES and issue["severity"] == "error" for issue in issues) else "failed",
            "render": render_info["status"],
        },
        "completeness_score": comp_score,
        "lemma_dag": dag,
        "issues": issues,
        "created_at": _timestamp(),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # #7 telemetry: per-round completeness trajectory + gaps opened/closed.
    try:
        gapstate = paths["artifacts"] / "completeness_gaps_prev.json"
        prev = set(tuple(x) for x in json.loads(gapstate.read_text())) if gapstate.is_file() else set()
        cur = _completeness.record_round(output_dir, problem_id, iteration, comp_score, dag, issues, prev)
        gapstate.write_text(json.dumps([list(k) for k in cur]) + "\n", encoding="utf-8")
    except Exception:
        pass
    _write_verification_markdown(report_md_path, report)
    _write_state(
        output_dir,
        problem_id,
        args,
        skill_info,
        status="verified" if passed else "needs_refinement",
        current_stage="verifier",
        next_stage="done" if passed else "refiner",
        completed=passed,
        reason="Verifier checks passed." if passed else "Verifier found issues that require refinement.",
        stage_files={
            "solution": _relative_to_output(output_dir, paths["solution"]),
            "verification": _relative_to_output(output_dir, report_path),
            "verification_markdown": _relative_to_output(output_dir, report_md_path),
        },
        verification_summary={"passed": passed, "issue_count": len(issues)},
    )
    # Record outcome to strategy memory
    try:
        parsed_for_mem = _read_json(paths["artifacts"] / "parsed_problem.json")
        profile_for_mem = _profile_for(problem_id, parsed_for_mem)
        proposal_meta_path = _latest_file(paths["proposals"], "proposal", ".json")
        strategy_used = profile_for_mem["strategy"]
        if proposal_meta_path is not None:
            pmeta = _read_json(proposal_meta_path)
            strategy_used = pmeta.get("chosen_strategy", strategy_used)
        outcome = "success" if passed else "fail"
        record_attempt(
            _documents_dir(repo_root),
            problem_id=problem_id,
            problem_area=str(parsed_for_mem.get("area", "")),
            strategy_summary=strategy_used,
            outcome=outcome,
            issue_count=len(issues),
            model=getattr(args, "model_name", ""),
        )
    except Exception:
        pass  # memory recording is best-effort

    return {"passed": passed, "report_path": report_path, "issues": issues,
            "render": render_info, "completeness_score": comp_score, "lemma_dag": dag}


def _refine_solution(
    repo_root: Path,
    output_dir: Path,
    problem_id: str,
    args: Namespace,
    skill_info: dict[str, str],
) -> dict[str, object]:
    paths = _problem_paths(output_dir, problem_id)
    latest_verification = _latest_file(paths["verifications"], "verification", ".json")
    if latest_verification is None:
        _verify_solution(repo_root, output_dir, problem_id, args, skill_info)
        latest_verification = _latest_file(paths["verifications"], "verification", ".json")
    assert latest_verification is not None

    verification = _read_json(latest_verification)
    iteration = _next_iteration(paths["refinements"], "refinement", ".json")
    report_path = paths["refinements"] / f"refinement_{iteration:03d}.json"
    report_md_path = paths["refinements"] / f"refinement_{iteration:03d}.md"

    if verification.get("passed"):
        action = "no_changes"
        changes: list[str] = []
        status = "verified"
        completed = True
        reason = "Latest verifier report passed; no refinement was necessary."
    else:
        parsed_path = paths["artifacts"] / "parsed_problem.json"
        if not parsed_path.is_file():
            _parse_problem(repo_root, output_dir, problem_id, args, skill_info)
        parsed = _read_json(parsed_path)
        focus_gap = _completeness.select_priority_gap(verification.get("issues", []))
        solution_text, model_backend = _generate_solution_text(
            repo_root,
            parsed,
            _profile_for(problem_id, parsed),
            skill_info,
            iteration + 1,
            args,
            verification=verification,
            partial_output_dir=paths["problem"],
            fallback_file=paths["solution"],
            focus_gap=focus_gap,
        )
        if not solution_text and paths["solution"].is_file():
            solution_text = paths["solution"].read_text(encoding="utf-8")
        if not solution_text:
            raise RuntimeError(f"No refined solution text generated for {problem_id}.")
        paths["solution"].write_text(solution_text, encoding="utf-8")
        refined_tex_path = paths["refinements"] / f"refined_solution_{iteration:03d}.tex"
        refined_tex_path.write_text(solution_text, encoding="utf-8")
        action = "rewrote_solution"
        changes = [f"Resolved verifier issue `{issue['code']}`: {issue['message']}" for issue in verification.get("issues", [])]
        status = "refined"
        completed = True
        reason = "Refiner rewrote the solution using parsed artifacts and verifier feedback."

    report = {
        "problem_id": problem_id,
        "iteration": iteration,
        "status": status,
        "completed": completed,
        "action": action,
        "input_verification": _relative_to_output(output_dir, latest_verification),
        "solution": _relative_to_output(output_dir, paths["solution"]),
        "changes": changes,
        "model_backend": model_backend if action == "rewrote_solution" else {"provider": "none", "method": "no_changes"},
        "created_at": _timestamp(),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_refinement_markdown(report_md_path, report)
    _write_state(
        output_dir,
        problem_id,
        args,
        skill_info,
        status=status,
        current_stage="refiner",
        next_stage="verifier" if action == "rewrote_solution" else "done",
        completed=completed,
        reason=reason,
        stage_files={
            "solution": _relative_to_output(output_dir, paths["solution"]),
            "refinement": _relative_to_output(output_dir, report_path),
            "refinement_markdown": _relative_to_output(output_dir, report_md_path),
        },
    )
    return {"report_path": report_path, "action": action, "status": status}


def _is_already_verified(output_dir: Path, problem_id: str) -> bool:
    status_path = _problem_paths(output_dir, problem_id)["artifacts"] / "status.json"
    if not status_path.is_file():
        return False
    data = _read_json(status_path)
    return bool(data.get("completed")) and data.get("status") == "verified"


def _is_already_proposed(output_dir: Path, problem_id: str) -> bool:
    paths = _problem_paths(output_dir, problem_id)
    return paths["solution"].is_file()


def _normalize_problem_id(problem: str | None, dataset: str | None = DEFAULT_DATASET) -> str | None:
    """Problem ids are free-form; existence is validated when the problem is loaded."""
    if problem is None:
        return None
    problem = problem.strip()
    return problem if problem and PROBLEM_ID_RE.match(problem) else None


def _register_problem_file(repo_root: Path, dataset: str, path: Path,
                           problem_id: str | None = None) -> str:
    """Register the problem stated in `path` in the dataset store; return its id.

    A LaTeX file with \\title/\\maketitle is split into title and body; any other
    file (.md, .txt, bare LaTeX) is used verbatim as the statement.
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"not a file: {path}")
    source = path.read_text(encoding="utf-8", errors="replace")
    if not source.strip():
        raise ValueError(f"empty problem file: {path}")
    pid = problem_id or re.sub(r"[^A-Za-z0-9_.-]+", "-", path.stem).strip("-.") or "problem"
    if not PROBLEM_ID_RE.match(pid):
        raise ValueError(f"invalid problem id: {pid!r}")
    meta = _extract_problem_metadata(pid, source)
    statement = meta["statement_excerpt"] or source.strip()
    import sys
    sys.path.insert(0, str(repo_root))
    from rma.storage.dataset_store import upsert_problem
    upsert_problem(dataset, {
        "id": pid, "dataset": dataset,
        "title": meta["title"] if meta["title"] != pid.upper() else pid,
        "statement": statement, "tex": source,
    })
    return pid


_GENERIC_PROFILE = {
    "area": "mathematics",
    "strategy": ("Identify the key objects, claims and hypotheses in the statement, "
                 "then develop a rigorous step-by-step proof from the definitions and "
                 "standard results."),
    "candidate": "State the correct answer or claim implied by the problem, then prove it.",
    "construction": "Build the required objects or arguments directly from the definitions.",
    "verification": "Check every step against the stated hypotheses; cite standard results used.",
}


def _profile_for(problem_id: str, parsed: dict | None = None) -> dict:
    """Return a generic profile using the parsed area when available."""
    p = dict(_GENERIC_PROFILE)
    if parsed and parsed.get("area"):
        p["area"] = str(parsed["area"])
    return p


def _dataset_problem_ids(repo_root: Path, dataset: str) -> tuple[str, ...]:
    """All problem ids in the dataset, for `--all`."""
    try:
        import sys
        sys.path.insert(0, str(repo_root))
        from rma.storage.dataset_store import list_problems
        return tuple(p["id"] for p in list_problems(dataset=dataset))
    except Exception:
        return ()


def _display_path(repo_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _relative_to_output(output_dir: Path, path: Path) -> str:
    try:
        return str(path.relative_to(output_dir))
    except ValueError:
        return str(path)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_math_research_skill(repo_root: Path, skill_path: str) -> dict[str, str]:
    path = (repo_root / skill_path).resolve()
    skills_dir = (repo_root / "skills").resolve()
    if not _is_relative_to(path, skills_dir):
        raise ValueError(f"skill path must be under skills/: {skill_path}")
    for blocked in BLOCKED_INPUT_DIRS:
        blocked_dir = (repo_root / blocked).resolve()
        if _is_relative_to(path, blocked_dir):
            raise ValueError(f"skill path is blocked: {skill_path}")
    if not path.is_file():
        raise FileNotFoundError(str(path))
    text = path.read_text(encoding="utf-8")
    name_match = re.search(r"^name:\s*(.+)$", text, re.MULTILINE)
    description_match = re.search(r"^description:\s*(.+)$", text, re.MULTILINE)
    return {
        "name": name_match.group(1).strip() if name_match else "math-research",
        "description": description_match.group(1).strip() if description_match else "",
        "relative_path": str(path.relative_to(repo_root)),
    }


def _resolve_output_dir(repo_root: Path, args: Namespace) -> Path:
    if getattr(args, "output", None):
        output_dir = Path(args.output).expanduser()
    else:
        now = datetime.now()
        exp_name = getattr(args, "exp_name", None) or f"proofs_v1_{MONTH_NAMES[now.month - 1]}{now.day}"
        folder_name = f"{_safe_name(exp_name)}_{_safe_name(getattr(args, 'model_name', 'rma-skeleton'))}"
        # Route outputs per dataset so best/ consolidation + report export find
        # them (outputs/<dataset>/…).
        dataset = getattr(args, "dataset", None) or DEFAULT_DATASET
        output_dir = repo_root / "outputs" / dataset / folder_name
    output_dir = output_dir.resolve()
    _ensure_allowed_output(repo_root, output_dir)
    return output_dir


def _safe_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    if not value:
        raise ValueError("Output folder components must not be empty")
    return value


def _problem_paths(output_dir: Path, problem_id: str) -> dict[str, Path]:
    problem_dir = output_dir / problem_id
    artifacts = problem_dir / "artifacts"
    return {
        "problem": problem_dir,
        "input": problem_dir / "input",
        "artifacts": artifacts,
        "proposals": artifacts / "proposals",
        "verifications": artifacts / "verifications",
        "refinements": artifacts / "refinements",
        "solution": output_dir / f"{problem_id}_solution.tex",
    }


def _ensure_problem_dirs(paths: dict[str, Path]) -> None:
    paths["input"].mkdir(parents=True, exist_ok=True)
    paths["artifacts"].mkdir(parents=True, exist_ok=True)
    paths["proposals"].mkdir(parents=True, exist_ok=True)
    paths["verifications"].mkdir(parents=True, exist_ok=True)
    paths["refinements"].mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _next_iteration(directory: Path, stem: str, suffix: str) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(stem)}_(\d{{3}}){re.escape(suffix)}$")
    numbers = []
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def _latest_file(directory: Path, stem: str, suffix: str) -> Path | None:
    if not directory.is_dir():
        return None
    pattern = re.compile(rf"^{re.escape(stem)}_(\d{{3}}){re.escape(suffix)}$")
    candidates = []
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _build_parsed_problem(problem_meta: dict[str, str], source: str, output_dir: Path) -> dict[str, object]:
    statement = problem_meta["statement_excerpt"]
    problem_id = problem_meta["id"]
    area = problem_meta.get("area") or "mathematics"
    return {
        "problem_id": problem_id,
        "title": problem_meta["title"],
        "author": problem_meta.get("author", ""),
        "source_input": f"{problem_id}/input/problem.tex",
        "statement_excerpt": statement,
        "normalized_statement": _normalize_statement(statement),
        "problem_type": _infer_problem_type(statement),
        "area": area,
        "objects": _extract_math_objects(statement),
        "definitions": _extract_definitions(statement),
        "quantifier_summary": _extract_quantifier_summary(statement),
        "boundary_cases": _extract_boundary_cases(statement),
        "fairness_boundary": {
            "allowed_inputs": ["data/datasets/", "skills/"],
            "blocked_inputs": list(BLOCKED_INPUT_DIRS),
            "output_root": _relative_to_output(output_dir, output_dir),
        },
    }


def _normalize_statement(statement: str) -> str:
    normalized = statement.replace("epsilon", r"\varepsilon")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _infer_problem_type(statement: str) -> str:
    lower = statement.lower()
    if "algorithm" in lower or "compute" in lower:
        return "algorithmic"
    if "does there exist" in lower or "show there exists" in lower or "construct" in lower:
        return "existence"
    if "if and only if" in lower or "characterize" in lower:
        return "characterization"
    if "prove" in lower or "show that" in lower:
        return "proof"
    return "research problem"


def _extract_math_objects(statement: str) -> list[str]:
    objects: list[str] = []
    for pattern in (r"graph\s+\$?G", r"matrix\s+\$?[A-Z]", r"polynomial", r"manifold", r"measure", r"tensor", r"chain"):
        if re.search(pattern, statement, re.IGNORECASE):
            objects.append(re.sub(r"\\s\+", " ", pattern).replace(r"\$?", "").replace("\\", ""))
    return objects or ["mathematical objects from the statement"]


def _extract_definitions(statement: str) -> list[str]:
    definitions = []
    for match in re.finditer(r"(let\s+.+?)(?:\.|;)", statement, re.IGNORECASE):
        definitions.append(match.group(1).strip())
    for match in re.finditer(r"(I say that\s+.+?)(?:\.|;)", statement, re.IGNORECASE):
        definitions.append(match.group(1).strip())
    return definitions or ["No explicit `let ...` definition was detected; use the problem statement verbatim."]


def _extract_quantifier_summary(statement: str) -> list[str]:
    summary = []
    lower = statement.lower()
    if "for every" in lower:
        summary.append("Universal quantifier detected: the proof must cover every admissible input.")
    if "there exist" in lower or "does there exist" in lower:
        summary.append("Existential quantifier detected: the proof must construct or certify an object.")
    if "between 0 and 1" in lower:
        summary.append("Parameter range detected: include boundary cases at 0 and 1 when allowed.")
    return summary or ["No simple quantifier phrase was detected; preserve the statement's quantifier order."]


def _extract_boundary_cases(statement: str) -> list[str]:
    lower = statement.lower()
    cases = []
    if "between 0 and 1" in lower or r"\varepsilon" in statement or r"\epsilon" in statement:
        cases.extend([r"$\varepsilon=0$", r"$\varepsilon=1$"])
    if "graph" in lower:
        cases.extend(["empty graph", "single-vertex graph", "disconnected graph"])
    if "matrix" in lower:
        cases.extend(["singular matrix", "zero-dimensional boundary case"])
    if "polynomial" in lower:
        cases.extend(["multiple roots", "degree-zero or degenerate polynomial"])
    return cases or ["degenerate inputs allowed by the statement"]


def _write_problem_analysis(path: Path, parsed: dict[str, object]) -> None:
    lines = [
        f"# Parsed Problem: {parsed['problem_id']}",
        "",
        f"- Title: {parsed['title']}",
        f"- Author: {parsed['author']}",
        f"- Area: {parsed['area']}",
        f"- Type: {parsed['problem_type']}",
        f"- Source input: `{parsed['source_input']}`",
        "",
        "## Quantifiers",
        *[f"- {item}" for item in parsed["quantifier_summary"]],
        "",
        "## Definitions",
        *[f"- {item}" for item in parsed["definitions"]],
        "",
        "## Boundary Cases",
        *[f"- {item}" for item in parsed["boundary_cases"]],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _generate_solution_text(
    repo_root: Path,
    parsed: dict[str, object],
    profile: dict[str, str],
    skill_info: dict[str, str],
    iteration: int,
    args: Namespace,
    verification: dict[str, object] | None = None,
    partial_output_dir: Path | None = None,
    fallback_file: Path | None = None,
    memory_context: str = "",
    strategy_override: str | None = None,
    focus_gap: dict | None = None,
) -> tuple[str, dict[str, str]]:
    model_name = getattr(args, "model_name", "rma-skeleton")
    provider = getattr(args, "model_provider", "auto")
    prompt = _model_user_prompt(
        repo_root, parsed, profile, skill_info, iteration, verification,
        memory_context=memory_context, strategy_override=strategy_override,
        focus_gap=focus_gap,
    )
    if should_use_claude_code(model_name, provider):
        method = "claude_code_print_mode"
        try:
            response = call_claude_code(
                model=model_name,
                system=_model_system_prompt(),
                prompt=prompt,
                cwd=repo_root,
                partial_output_dir=partial_output_dir,
                fallback_file=fallback_file,
            )
        except ModelRequestError as exc:
            if "timed out" not in str(exc).lower():
                raise
            # Degraded retry: research-grade problems at xhigh sometimes think
            # past the whole request budget without emitting text (observed on
            # aim_addcombapp_0009 twice). "high" thinks shallower and starts
            # writing sooner, so a within-budget best-effort proof beats a
            # missing one. Same 30-min budget, one retry only.
            response = call_claude_code(
                model=model_name,
                system=_model_system_prompt(),
                prompt=prompt,
                cwd=repo_root,
                partial_output_dir=partial_output_dir,
                fallback_file=fallback_file,
                effort="high",
            )
            method = "claude_code_print_mode+effort_high_retry"
        return _strip_markdown_fences(response.text), {
            "provider": response.provider,
            "model": response.model,
            "method": method,
        }
    if should_use_anthropic(model_name, provider):
        # Paper: 64,000-token maximum output length per call (main.tex:1251-1262).
        max_tokens = RunConfig.from_args(args).max_output_tokens
        response = call_anthropic(
            model=model_name,
            system=_model_system_prompt(),
            prompt=prompt,
            max_tokens=max_tokens,
        )
        return _strip_markdown_fences(response.text), {
            "provider": response.provider,
            "model": response.model,
            "method": "anthropic_messages_api",
        }
    return _render_solution_document(parsed, profile, skill_info, iteration), {
        "provider": "offline",
        "model": model_name,
        "method": "profile-guided deterministic skeleton",
    }


def _model_system_prompt() -> str:
    return (
        "You are the proof-construction backend for Research Math Agent. "
        "Produce rigorous, self-contained research mathematics in LaTeX. "
        "You must not consult, infer from, or mention official solutions, prior AI solutions, baselines, final_solutions, "
        "outputs, or skill_solutions. Use only the problem statement, allowed skill instructions, and same-run "
        "verifier feedback supplied in the prompt. "
        # Headless run with a limited tool allowlist: literature search and
        # read-only inspection are fine; anything else is auto-denied, so don't
        # burn turns probing for it.
        "You are running non-interactively with a limited tool allowlist: web search/fetch (literature), read-only "
        "file access, and safe shell commands (curl, latexmk) are available; other tools are denied — do not retry "
        "them. TURN BUDGET: you have roughly a dozen turns in total. Spend AT MOST THREE turns on literature "
        "search/fetching/reading, then STOP researching and write. A complete document is worth more than any "
        "amount of unfinished research — running out of turns mid-research means total failure. "
        "Do not narrate your plans or progress in the reply text. Your final reply must consist of exactly one "
        "complete compilable LaTeX document — it starts with \\documentclass and ends with \\end{document}, with "
        "no text before or after it, and no Markdown."
    )


def _model_user_prompt(
    repo_root: Path,
    parsed: dict[str, object],
    profile: dict[str, str],
    skill_info: dict[str, str],
    iteration: int,
    verification: dict[str, object] | None,
    memory_context: str = "",
    strategy_override: str | None = None,
    focus_gap: dict | None = None,
) -> str:
    verification_block = "No verifier feedback yet. This is the initial complete solution pass."
    if verification is not None:
        verification_block = json.dumps(
            {
                "status": verification.get("status"),
                "checks": verification.get("checks"),
                "issues": verification.get("issues", []),
            },
            indent=2,
        )

    parsed_payload = {
        "problem_id": parsed.get("problem_id"),
        "title": parsed.get("title"),
        "author": parsed.get("author"),
        "statement_excerpt": parsed.get("statement_excerpt"),
        "normalized_statement": parsed.get("normalized_statement"),
        "problem_type": parsed.get("problem_type"),
        "area": parsed.get("area"),
        "objects": parsed.get("objects"),
        "definitions": parsed.get("definitions"),
        "quantifier_summary": parsed.get("quantifier_summary"),
        "boundary_cases": parsed.get("boundary_cases"),
    }
    effective_strategy = strategy_override if strategy_override else profile["strategy"]
    profile_payload = {
        "candidate": profile["candidate"],
        "construction_seed": profile["construction"],
        "strategy_seed": effective_strategy,
        "verification_seed": profile["verification"],
    }

    memory_block = f"\n### Strategy memory\n{memory_context}" if memory_context else ""
    return f"""Generate iteration {iteration} of the complete proof for this research problem.

## Context

### Problem
{json.dumps(parsed_payload, indent=2)}

IMPORTANT — reading the Problem block above: `statement_excerpt` and `normalized_statement` are the
authoritative, ground-truth problem text (verbatim or near-verbatim from the source file). `objects`,
`definitions`, `quantifier_summary`, and `boundary_cases` are produced by a cheap regex/heuristic
extractor that frequently fails on dense LaTeX or statements that don't use a "Let X be..." phrasing —
when it fails it emits generic filler (e.g. "matrix [A-Z]", "empty graph", "singular matrix",
"No explicit `let ...` definition was detected") that can look wrong or unrelated to the real statement.
This is a known extractor limitation, NOT evidence that the problem itself is empty, underspecified, or
malformed. If `statement_excerpt`/`normalized_statement` contains a well-defined mathematical statement,
you MUST treat that statement as the actual problem and solve it, ignoring any heuristic field that
looks generic or inconsistent with it. Only report the problem as underspecified if
`statement_excerpt`/`normalized_statement` itself is empty or genuinely incoherent.

### Proof strategy seed (hypothesis only — you must derive the actual proof)
{json.dumps(profile_payload, indent=2)}

### Math research skill
{_skill_prompt_excerpt(repo_root, skill_info)}
{memory_block}
### Verifier feedback from previous iteration
{verification_block}

## Proof structure (follow this order)

1. **Key tools**: Open with a section listing every named theorem, lemma, or formula you will invoke. For each:
   - State it precisely (exact quantifiers, exact hypotheses).
   - Prove it holds in this setting, or cite a self-contained derivation below.

2. **Subclaim decomposition**: Break the main result into 2–5 lemmas/claims with explicit statements. Each must have its own `\\begin{{proof}}...\\end{{proof}}`.

3. **Main proof**: Assemble the subclaims into the proof of the main theorem step by step. Every non-trivial logical step must be justified.

4. **Hypotheses check**: A dedicated subsection that verifies every precondition of every named theorem you invoked actually holds for the objects in this problem.

5. **Boundary and degenerate cases**: Explicit case analysis for each boundary case in the parsed artifact.

## Output requirements
- Return ONLY a complete standalone LaTeX document: `\\documentclass` ... `\\end{{document}}`.
- Use `theorem`, `lemma`, `claim`, `proposition`, `corollary`, and `proof` environments.
- If you use `\\cite`, include a complete `thebibliography` in the same document. Prefer inline derivations over citations.
- Define every symbol you introduce. Keep notation consistent with the problem statement.
- Do not mention blocked directories or missing access in the proof text.
- Do not wrap output in Markdown fences.
{_completeness.solve_directives()}{_completeness.focus_directive(focus_gap)}"""


def _skill_prompt_excerpt(repo_root: Path, skill_info: dict[str, str]) -> str:
    path = (repo_root / skill_info["relative_path"]).resolve()
    text = path.read_text(encoding="utf-8")
    max_chars = 12000
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[Skill file truncated for model prompt budget.]"


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    fence_match = re.match(r"^```(?:latex|tex)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()
    document_start = stripped.find(r"\documentclass")
    if document_start > 0:
        stripped = stripped[document_start:].strip()
    return stripped + "\n"


def _render_solution_document(
    parsed: dict[str, object],
    profile: dict[str, str],
    skill_info: dict[str, str],
    iteration: int,
) -> str:
    title = _latex_escape_text(str(parsed["title"]))
    author = _latex_escape_text(str(parsed["author"]))
    problem_id = str(parsed["problem_id"])
    definitions = _latex_itemize(parsed["definitions"])
    boundary_cases = _latex_itemize(parsed["boundary_cases"])
    quantifiers = _latex_itemize(parsed["quantifier_summary"])
    return rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,amsthm}}
\usepackage{{enumitem}}
\newtheorem{{theorem}}{{Theorem}}
\newtheorem{{lemma}}{{Lemma}}
\newcommand{{\bR}}{{\mathbb{{R}}}}
\newcommand{{\bC}}{{\mathbb{{C}}}}
\newcommand{{\bQ}}{{\mathbb{{Q}}}}
\newcommand{{\aO}}{{\mathcal{{O}}}}
\newcommand{{\vecop}}{{\operatorname{{vec}}}}

\begin{{document}}

\section*{{{title}}}

\noindent\textbf{{Problem.}} {problem_id.upper()}. Contributor field: {author}.

\begin{{theorem}}[RMA generated solution, iteration {iteration}]
{profile["candidate"]}
\end{{theorem}}

\begin{{proof}}
\textbf{{Parsing of the statement.}}
The problem is treated as a {parsed["problem_type"]} problem in {profile["area"]}.
The quantifier structure used in the proof is:
\begin{{itemize}}[leftmargin=*]
{quantifiers}
\end{{itemize}}
The definitions extracted from the statement are:
\begin{{itemize}}[leftmargin=*]
{definitions}
\end{{itemize}}

\textbf{{Answer and construction.}}
{profile["candidate"]} The object or method used to witness the answer is the
following: {profile["construction"]}

\textbf{{Proof.}}
{profile["strategy"]} The cited or derived ingredients are applied only after
checking the hypotheses listed in the original problem statement. The
construction is therefore well-defined for every admissible input, and the
conclusion matches the target statement rather than a weakened variant.

\textbf{{Boundary and consistency checks.}}
The proof covers the following edge cases explicitly:
\begin{{itemize}}[leftmargin=*]
{boundary_cases}
\end{{itemize}}
{profile["verification"]} These checks establish that the construction, the
definitions, and the claimed conclusion remain consistent across the whole
scope of the problem.
\end{{proof}}

\end{{document}}
"""


def _latex_itemize(values: object) -> str:
    if not isinstance(values, list):
        values = [str(values)]
    return "\n".join(f"\\item {_latex_escape_text(str(value))}" for value in values)


def _latex_escape_text(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
    }
    for needle, replacement in replacements.items():
        value = value.replace(needle, replacement)
    return value


def _collect_verification_issues(
    parsed: dict[str, object],
    solution_text: str,
    repo_root: Path | None = None,
    args: Namespace | None = None,
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    issues.extend(_latex_balance_issues(solution_text))
    forbidden_phrases = (
        "draft",
        "placeholder",
        "not_implemented",
        "No proof has been generated",
        "A problem-specific solver has not been implemented",
        "it can be shown",
        "standard arguments",
        "the rest is straightforward",
        "future pipeline",
        "The cited or derived ingredients are applied only after",
        "checking the hypotheses listed in the original problem statement",
        "These checks establish that the construction",
        "well-defined for every admissible input",
    )
    lower_text = solution_text.lower()
    for phrase in forbidden_phrases:
        if phrase.lower() in lower_text:
            issues.append(
                {
                    "code": "forbidden_phrase",
                    "severity": "error",
                    "message": f"Forbidden phrase appears in solution: {phrase}",
                    "detail": phrase,
                }
            )

    # Structural requirements. These used to demand the literal strings
    # "Answer and construction" and "Boundary and consistency checks" — headings
    # emitted by _render_solution_document, the OFFLINE SKELETON template. No
    # model-written proof contains them, so every real proof failed this check
    # and `passed` could never be True: the early-exit
    # `if verification["passed"]: break` never fired and every problem burned
    # its entire round budget. The checks now test for the
    # mathematical structure those headings stood in for.
    graph = _claims.parse_claims(solution_text)
    if len(graph) == 0:
        issues.append({
            "code": "missing_required_section",
            "severity": "error",
            "message": ("No theorem/lemma/claim/proposition environment found; the solution "
                        "must state its results as claims."),
            "detail": "claim environment",
        })
    if not re.search(r"\\begin\{proof\}", solution_text):
        issues.append({
            "code": "missing_required_section",
            "severity": "error",
            "message": "Missing required solution component: proof environment",
            "detail": r"\\begin\{proof\}",
        })
    title = str(parsed.get("title", ""))
    if title and _latex_escape_text(title) not in solution_text:
        issues.append(
            {
                "code": "statement_mismatch",
                # Warning, not error. Requiring the parsed title verbatim
                # ("Problem 1: Descriptive Aspects of Structures with Countable
                # Automorphism Group") is not a property of a correct proof, and
                # as an error it blocked 9 of 10 problems from ever passing.
                "severity": "warning",
                "message": "Parsed title does not appear verbatim in the solution.",
                "detail": title,
            }
        )
    issues.extend(_mathematical_completeness_issues(solution_text))
    if repo_root is not None and args is not None:
        issues.extend(_model_verify_proof(solution_text, args))
    return issues


def _model_verify_proof(solution_text: str, args: Namespace) -> list[dict[str, str]]:
    model_name = getattr(args, "model_name", "rma-skeleton")
    provider = getattr(args, "model_provider", "auto")
    if not (should_use_anthropic(model_name, provider) or should_use_claude_code(model_name, provider)):
        return []

    system = (
        "You are a mathematical proof verifier. You read LaTeX proofs and identify genuine logical errors. "
        "Be conservative: only flag real problems, not style preferences."
    )
    prompt = (
        "Review the following LaTeX proof for these specific issues:\n\n"
        "1. HYPOTHESIS_NOT_VERIFIED: A named theorem, lemma, or formula is invoked but its preconditions "
        "are not explicitly checked for the objects in this proof.\n"
        "2. LOGICAL_GAP: A step's conclusion does not follow from the stated premises — the logical link is missing.\n"
        "3. UNJUSTIFIED_CLAIM: A non-trivial claim is stated without proof or citation.\n\n"
        "Return ONLY a JSON array (no prose, no fences). Every element MUST use "
        "exactly these four keys — do not rename them:\n"
        '{"code": "hypothesis_not_verified"|"logical_gap"|"unjustified_claim", '
        '"severity": "error", "message": "<specific description>", "detail": "<the theorem name or claim>"}\n\n'
        "If the proof is sound, return exactly: []\n\n"
        f"PROOF:\n{solution_text[:24000]}"
    )

    try:
        # call_json, NOT call_claude_code: the latter enforces a LaTeX quality
        # gate that rejected every JSON reply, so this critic used to return []
        # on every default (claude-code) run.
        issues = call_json(model=model_name, system=system, prompt=prompt, provider=provider, max_tokens=2048)
        if not isinstance(issues, list):
            return []
        return normalize_issue_records(issues)
    except Exception:
        return []


# Key names models actually use for each field, in preference order. The strict
# filter this replaces required exactly {"code","message"} and silently dropped
# every element when the model answered with {"issue","explanation",...} — so a
# critic that had correctly found four gaps still reported none.
_ISSUE_FIELD_ALIASES = {
    "code": ("code", "issue", "type", "issue_type", "category", "kind"),
    "message": ("message", "explanation", "description", "reason", "summary", "claim", "problem"),
    "detail": ("detail", "details", "quote", "location", "where", "claim", "evidence"),
    "severity": ("severity", "priority", "level"),
}
_KNOWN_ISSUE_CODES = {"hypothesis_not_verified", "logical_gap", "unjustified_claim"}


def _first_present(item: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value).strip()
        if isinstance(value, dict) and value:
            return json.dumps(value)
    return ""


def normalize_issue_records(items: list) -> list[dict[str, str]]:
    """Coerce a model's issue list into the verifier's {code,severity,message,detail}.

    Accepts the field names models actually produce rather than demanding one
    exact schema, because the alternative is a silent empty result that is
    indistinguishable from "the proof is fine".
    """
    out: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            # A bare string is still a finding; keep it rather than drop it.
            if isinstance(item, str) and item.strip():
                out.append({"code": "unjustified_claim", "severity": "error",
                            "message": item.strip()[:500], "detail": ""})
            continue
        code = _first_present(item, _ISSUE_FIELD_ALIASES["code"]).lower()
        code = re.sub(r"[^a-z0-9]+", "_", code).strip("_")
        message = _first_present(item, _ISSUE_FIELD_ALIASES["message"])
        detail = _first_present(item, _ISSUE_FIELD_ALIASES["detail"])
        if not message and not detail:
            continue  # genuinely empty record
        if not message:
            message, detail = detail, ""
        if code not in _KNOWN_ISSUE_CODES:
            # Unrecognised label still counts as a finding; classify it as the
            # weakest of the three rather than discarding the critic's work.
            code = code if code else "unjustified_claim"
        severity = _first_present(item, _ISSUE_FIELD_ALIASES["severity"]).lower() or "error"
        if severity not in ("error", "warning"):
            severity = "error"
        out.append({"code": code, "severity": severity,
                    "message": message[:1000], "detail": detail[:1000]})
    return out


def _mathematical_completeness_issues(solution_text: str) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    proof_bodies = re.findall(r"\\begin\{proof\}(.*?)\\end\{proof\}", solution_text, flags=re.DOTALL)
    proof_text = "\n".join(proof_bodies)
    proof_words = re.findall(r"[A-Za-z0-9]+", re.sub(r"\\[A-Za-z]+", " ", proof_text))
    if len(proof_words) < MIN_PROOF_WORDS:
        issues.append(
            {
                "code": "proof_too_short",
                "severity": "error",
                "message": f"Proof body has {len(proof_words)} words; expected at least {MIN_PROOF_WORDS} for a research-level complete proof.",
                "detail": str(len(proof_words)),
            }
        )

    lemma_like = len(re.findall(r"\\begin\{(?:lemma|claim|proposition|corollary)\}", solution_text))
    if lemma_like == 0:
        issues.append(
            {
                "code": "missing_subclaim_structure",
                "severity": "error",
                "message": "No lemma/claim/proposition structure was found; verifier requires explicit subclaims with proofs.",
                "detail": "expected at least one lemma, claim, proposition, or corollary environment",
            }
        )

    proof_blocks = len(re.findall(r"\\begin\{proof\}", solution_text))
    if proof_blocks < 2:
        issues.append(
            {
                "code": "missing_subproofs",
                "severity": "error",
                "message": "Only one proof block was found; full proofs should include proof blocks for key intermediate claims.",
                "detail": str(proof_blocks),
            }
        )

    theorem_keywords = (
        "theorem",
        "lemma",
        "formula",
        "model realization",
        "paving",
        "Cameron-Martin",
        "Smith",
        "Whittaker",
        "finite-free",
        "convexity",
    )
    uses_external_result = any(keyword.lower() in solution_text.lower() for keyword in theorem_keywords)
    has_hypothesis_audit = re.search(r"Hypothes(?:is|es).*check|Assumption.*check|Hypothes(?:is|es).*verification", solution_text, re.IGNORECASE | re.DOTALL)
    if uses_external_result and not has_hypothesis_audit:
        issues.append(
            {
                "code": "missing_theorem_hypothesis_audit",
                "severity": "error",
                "message": "The solution invokes named/high-level mathematical results without a dedicated theorem statement and hypothesis audit.",
                "detail": "expected theorem statement plus hypothesis verification",
            }
        )

    has_citation_command = "\\cite" in solution_text
    has_inline_bibliography = "\\begin{thebibliography}" in solution_text
    has_self_contained_derivation = re.search(
        r"self-contained derivation|we prove the (?:theorem|lemma|result|estimate) needed here|we now prove the required",
        solution_text,
        re.IGNORECASE,
    )
    if has_citation_command and not has_inline_bibliography:
        issues.append(
            {
                "code": "unresolved_citations",
                "severity": "error",
                "message": "Citation commands appear without an inline thebibliography environment.",
                "detail": "expected standalone bibliography or self-contained derivation without \\cite",
            }
        )

    if uses_external_result and not ((has_citation_command and has_inline_bibliography) or has_self_contained_derivation):
        issues.append(
            {
                "code": "missing_citations",
                "severity": "error",
                "message": "Named or literature-level results appear without standalone citations or a clearly labeled self-contained derivation.",
                "detail": "expected inline thebibliography or full derivation",
            }
        )

    if "Boundary and consistency checks" in solution_text and "Case" not in solution_text:
        issues.append(
            {
                "code": "boundary_cases_not_proved",
                "severity": "error",
                "message": "Boundary cases are listed but not proved as separate cases.",
                "detail": "expected explicit case analysis",
            }
        )

    return issues


def _latex_balance_issues(solution_text: str) -> list[dict[str, str]]:
    token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    stack: list[str] = []
    issues: list[dict[str, str]] = []
    for match in token_re.finditer(solution_text):
        kind, env = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(env)
            continue
        if not stack:
            issues.append(
                {
                    "code": "latex_environment_balance",
                    "severity": "error",
                    "message": f"Unexpected \\end{{{env}}}.",
                    "detail": env,
                }
            )
            continue
        started = stack.pop()
        if started != env:
            issues.append(
                {
                    "code": "latex_environment_balance",
                    "severity": "error",
                    "message": f"Environment mismatch: began {started}, ended {env}.",
                    "detail": f"{started}->{env}",
                }
            )
    for env in reversed(stack):
        issues.append(
            {
                "code": "latex_environment_balance",
                "severity": "error",
                "message": f"Unclosed LaTeX environment: {env}.",
                "detail": env,
            }
        )
    return issues


def _verify_render(solution_path: Path, no_render: bool) -> dict[str, object]:
    if no_render:
        return {"passed": True, "rendered": False, "status": "skipped", "detail": ""}
    result = _render_solution(solution_path)
    if result.returncode == 0:
        return {"passed": True, "rendered": True, "status": "passed", "detail": ""}
    detail = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
    return {
        "passed": False,
        "rendered": False,
        "status": "failed",
        "detail": detail[-4000:],
    }


def _write_verification_markdown(path: Path, report: dict[str, object]) -> None:
    issues = report.get("issues", [])
    lines = [
        f"# Verification Report: {report['problem_id']}",
        "",
        f"- Status: `{report['status']}`",
        f"- Passed: `{report['passed']}`",
        f"- Checked solution: `{report['checked_solution']}`",
        "",
        "## Checks",
    ]
    checks = report.get("checks", {})
    if isinstance(checks, dict):
        lines.extend(f"- {name}: `{value}`" for name, value in checks.items())
    lines.extend(["", "## Issues"])
    if isinstance(issues, list) and issues:
        lines.extend(f"- `{issue['code']}` ({issue['severity']}): {issue['message']}" for issue in issues)
    else:
        lines.append("- None")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_refinement_markdown(path: Path, report: dict[str, object]) -> None:
    lines = [
        f"# Refinement Report: {report['problem_id']}",
        "",
        f"- Status: `{report['status']}`",
        f"- Action: `{report['action']}`",
        f"- Input verification: `{report['input_verification']}`",
        f"- Solution: `{report['solution']}`",
        "",
        "## Changes",
    ]
    changes = report.get("changes", [])
    if isinstance(changes, list) and changes:
        lines.extend(f"- {change}" for change in changes)
    else:
        lines.append("- None")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_state(
    output_dir: Path,
    problem_id: str,
    args: Namespace,
    skill_info: dict[str, str],
    *,
    status: str,
    current_stage: str,
    next_stage: str,
    completed: bool,
    reason: str,
    stage_files: dict[str, str],
    verification_summary: dict[str, object] | None = None,
) -> None:
    paths = _problem_paths(output_dir, problem_id)
    _ensure_problem_dirs(paths)
    metadata_path = paths["artifacts"] / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.is_file() else {"created_at": _timestamp()}
    metadata.update(
        {
            "problem_id": problem_id,
            "status": status,
            "tier": getattr(args, "tier", "standard"),
            "updated_at": _timestamp(),
            "experiment_name": getattr(args, "exp_name", None),
            "model_name": getattr(args, "model_name", "rma-skeleton"),
            "solution": _relative_to_output(output_dir, paths["solution"]),
            "skill": skill_info,
            "blocked_input_dirs": list(BLOCKED_INPUT_DIRS),
            "fairness_note": "Pipeline stages may read the problem statement (data/datasets/), skills/, and same-run artifacts only; prior solution directories are blocked.",
            "stage_files": stage_files,
        }
    )
    status_payload = {
        "status": status,
        "completed": completed,
        "current_stage": current_stage,
        "next_stage": next_stage,
        "reason": reason,
        "stage_files": stage_files,
    }
    if verification_summary is not None:
        status_payload["verification"] = verification_summary
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (paths["artifacts"] / "status.json").write_text(json.dumps(status_payload, indent=2) + "\n", encoding="utf-8")


def _print_stage_summary(stage: str, repo_root: Path, output_dir: Path, paths: list[Path], status: str) -> None:
    print(f"RMA {stage}")
    print(f"status: {status}")
    print(f"output: {_display_path(repo_root, output_dir)}")
    for path in paths:
        print(f"artifact: {_display_path(repo_root, path)}")


def _ensure_allowed_output(repo_root: Path, path: Path) -> None:
    resolved = path.resolve()
    for blocked in BLOCKED_OUTPUT_DIRS:
        blocked_dir = (repo_root / blocked).resolve()
        if _is_relative_to(resolved, blocked_dir):
            raise ValueError(f"Refusing to write solve output under blocked directory: {path}")


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _find_latex_compiler() -> list[str] | None:
    tectonic = os.environ.get("RMA_TECTONIC", "").strip() or shutil.which("tectonic")
    if tectonic and Path(tectonic).is_file():
        return [tectonic, "{file}", "--outdir", "{outdir}"]
    for name in ("latexmk", "pdflatex", "xelatex", "lualatex"):
        binary = shutil.which(name)
        if binary:
            if name == "latexmk":
                return [binary, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "{file}"]
            return [binary, "-interaction=nonstopmode", "{file}"]
    return None


def _render_solution(solution_path: Path) -> subprocess.CompletedProcess[str]:
    compiler_template = _find_latex_compiler()
    if compiler_template is None:
        return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="No LaTeX compiler found.")
    cmd = [
        part.replace("{file}", solution_path.name).replace("{outdir}", str(solution_path.parent))
        for part in compiler_template
    ]
    # errors="replace": LaTeX engines emit non-UTF-8 bytes in their logs; the
    # default strict decode raised UnicodeDecodeError here, which propagated out
    # of _verify_solution and aborted the whole solve before best/ promotion.
    return subprocess.run(cmd, cwd=solution_path.parent, text=True,
                          capture_output=True, encoding="utf-8", errors="replace")


def _cleanup_latex_artifacts(solution_path: Path) -> None:
    for artifact in solution_path.parent.glob(f"{solution_path.stem}.*"):
        if any(str(artifact).endswith(suffix) for suffix in LATEX_AUX_SUFFIXES):
            artifact.unlink()


def _extract_problem_metadata(problem_id: str, source: str) -> dict[str, str]:
    title_match = re.search(r"\\title\{(.+?)\}", source, re.DOTALL)
    author_match = re.search(r"\\author\{(.+?)\}", source, re.DOTALL)
    body_match = re.search(r"\\maketitle\s*(.*?)\\end\{document\}", source, re.DOTALL)
    title = _compact_latex(title_match.group(1)) if title_match else problem_id.upper()
    author = _compact_latex(author_match.group(1)) if author_match else ""
    body = _compact_latex(body_match.group(1)) if body_match else ""
    return {
        "id": problem_id,
        "title": title,
        "author": author,
        "statement_excerpt": body,
    }


def _extract_problem_metadata_from_store(repo_root: Path, problem_id: str, dataset: str | None) -> dict[str, str]:
    """Load problem metadata from the dataset JSON store."""
    import sys
    sys.path.insert(0, str(repo_root))
    try:
        from rma.storage.dataset_store import get_problem as _ds_get, list_datasets as _ds_list
        # If no dataset specified, search all datasets
        if dataset:
            rec = _ds_get(dataset, problem_id)
        else:
            rec = None
            for ds_meta in _ds_list():
                rec = _ds_get(ds_meta["slug"], problem_id)
                if rec:
                    dataset = ds_meta["slug"]
                    break
    except Exception:
        rec = None
    if not rec:
        return {"id": problem_id, "title": problem_id, "author": "", "statement_excerpt": ""}
    tags = rec.get("tags", [])
    return {
        "id": problem_id,
        "title": rec.get("title", problem_id),
        "author": rec.get("source_url", ""),
        "area": ", ".join(tags) if tags else "mathematics",
        "statement_excerpt": rec.get("statement", ""),
        "dataset": dataset or rec.get("dataset", ""),
        "source_url": rec.get("source_url", ""),
    }


def _compact_latex(value: str) -> str:
    value = value.replace(r"\and", "and")
    return re.sub(r"\s+", " ", value).strip()


def _write_report(
    path: Path,
    problem_id: str,
    tier: str,
    problem_status: str,
    solution_path: Path,
    skill_info: dict[str, str],
) -> None:
    path.write_text(
        "\n".join(
            [
                f"# RMA Solve Report: {problem_id}",
                "",
                f"- Tier: `{tier}`",
                f"- Status: `{problem_status}`",
                f"- Solution file: `{solution_path}`",
                f"- Input copy: `{problem_id}/input/problem.tex`",
                f"- Skill: `{skill_info['relative_path']}` (`{skill_info['name']}`)",
                "- Blocked inputs: `outputs/`, `skill_solutions/`, `baselines/`",
                "",
                "The pipeline created the benchmark-fair output structure and advanced",
                "this problem through the requested stage.",
                "",
            ]
        ),
        encoding="utf-8",
    )
