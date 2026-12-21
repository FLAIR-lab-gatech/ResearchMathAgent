from __future__ import annotations

import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from rma.solve import run_parse, run_propose, run_refine, run_solve, run_verify

DEMO_PROBLEM = r"""\documentclass{article}
\title{Light vertex subsets}
\begin{document}
\maketitle
Prove that there is a constant $c>0$ such that for every graph $G$ and every
$\varepsilon\in(0,1)$ there is an $\varepsilon$-light vertex subset of size at
least $c\varepsilon|V|$.
\end{document}
"""
SECOND_PROBLEM = "Prove that every finite group of prime order is cyclic."


class SolveTest(unittest.TestCase):
    """Problems come from files registered in a temporary dataset store."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        patcher = patch("rma.storage.dataset_store.DATASETS_DIR", self.tmp / "datasets")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        self.problem_file = self.tmp / "q6.tex"
        self.problem_file.write_text(DEMO_PROBLEM, encoding="utf-8")
        second = self.tmp / "group.txt"
        second.write_text(SECOND_PROBLEM, encoding="utf-8")
        from rma.solve import _register_problem_file
        _register_problem_file(Path("."), "local", self.problem_file)
        _register_problem_file(Path("."), "local", second, "group")

    def _args(
        self,
        output: Path,
        problem: str | None = "q6",
        all_problems: bool = False,
        no_render: bool = True,
        model_name: str = "rma-skeleton",
        model_provider: str = "auto",
    ) -> Namespace:
        return Namespace(
            problem=problem,
            all=all_problems,
            tier="standard",
            output=str(output),
            exp_name="proofs_test",
            model_name=model_name,
            model_provider=model_provider,
            no_render=no_render,
            max_rounds=3,
            skill_path="skills/math-research/SKILL.md",
            repo_root=".",
            # These tests exercise the LEGACY parse->propose->verify pipeline
            # (now opt-in; the orchestrator is the default).
            legacy_pipeline=True,
            orchestrator=False,
            backend="auto",
            dataset="local",
            problem_file=None,
            problem_id=None,
        )

    def test_solve_creates_single_problem_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "q6_run"
            result = run_solve(self._args(output))

            self.assertEqual(result, 1)
            self.assertTrue((output / "q6" / "input" / "problem.tex").is_file())
            self.assertTrue((output / "q6_solution.tex").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "parsed_problem.json").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "proposals" / "proposal_001.tex").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "verifications" / "verification_001.json").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "verifications" / "verification_003.json").is_file())
            solution = (output / "q6_solution.tex").read_text(encoding="utf-8")
            self.assertIn(r"\varepsilon", solution)
            self.assertNotIn("No proof has been generated", solution)
            metadata = json.loads((output / "q6" / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["problem_id"], "q6")
            self.assertEqual(metadata["status"], "needs_refinement")
            self.assertEqual(metadata["skill"]["relative_path"], "skills/math-research/SKILL.md")
            self.assertEqual(metadata["skill"]["name"], "math-research")
            self.assertIn("baselines", metadata["blocked_input_dirs"])
            self.assertIn("outputs", metadata["blocked_input_dirs"])
            verification = json.loads((output / "q6" / "artifacts" / "verifications" / "verification_003.json").read_text(encoding="utf-8"))
            self.assertFalse(verification["passed"])
            self.assertEqual(verification["checks"]["mathematical_completeness"], "failed")

    def test_solve_rejects_invalid_problem_id(self) -> None:
        result = run_solve(self._args(self.tmp / "unused", problem="not-registered"))
        self.assertEqual(result, 1)
        result = run_solve(self._args(self.tmp / "unused", problem="bad id!"))
        self.assertEqual(result, 1)

    def test_solve_registers_problem_file(self) -> None:
        output = self.tmp / "file_run"
        args = self._args(output, problem=None)
        args.problem_file = str(self.problem_file)
        args.problem_id = "fresh"
        self.assertEqual(run_solve(args), 1)
        self.assertTrue((output / "fresh_solution.tex").is_file())
        problem_tex = (output / "fresh" / "input" / "problem.tex").read_text(encoding="utf-8")
        self.assertIn("light vertex subset", problem_tex)

    def test_solve_all_creates_unified_initial_solutions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "all_run"
            result = run_solve(self._args(output, problem=None, all_problems=True))

            self.assertEqual(result, 1)
            for pid in ("group", "q6"):
                solution = output / f"{pid}_solution.tex"
                status = json.loads((output / pid / "artifacts" / "status.json").read_text(encoding="utf-8"))
                text = solution.read_text(encoding="utf-8")
                self.assertTrue(solution.is_file())
                self.assertEqual(status["status"], "needs_refinement")
                self.assertFalse(status["completed"])
                self.assertNotIn("draft", text.lower())
                self.assertNotIn("placeholder", text.lower())
                self.assertNotIn("not_implemented", text)
                self.assertNotIn("A problem-specific solver has not been implemented", text)

    def test_stage_commands_are_individually_runnable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "stage_run"

            self.assertEqual(run_parse(self._args(output)), 0)
            parsed = output / "q6" / "artifacts" / "parsed_problem.json"
            self.assertTrue(parsed.is_file())

            self.assertEqual(run_propose(self._args(output)), 0)
            self.assertTrue((output / "q6_solution.tex").is_file())

            self.assertEqual(run_verify(self._args(output)), 1)
            verification = output / "q6" / "artifacts" / "verifications" / "verification_001.json"
            self.assertTrue(verification.is_file())
            verification_data = json.loads(verification.read_text(encoding="utf-8"))
            self.assertFalse(verification_data["passed"])
            self.assertEqual(verification_data["checks"]["mathematical_completeness"], "failed")

            self.assertEqual(run_refine(self._args(output)), 0)
            refinement = output / "q6" / "artifacts" / "refinements" / "refinement_001.json"
            self.assertTrue(refinement.is_file())
            self.assertEqual(json.loads(refinement.read_text(encoding="utf-8"))["action"], "rewrote_solution")

    def test_verify_autoruns_missing_prior_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "auto_run"
            self.assertEqual(run_verify(self._args(output)), 1)
            self.assertTrue((output / "q6" / "artifacts" / "parsed_problem.json").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "proposals" / "proposal_001.tex").is_file())
            self.assertTrue((output / "q6" / "artifacts" / "verifications" / "verification_001.json").is_file())

    def test_claude_api_model_requires_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "claude_api_missing_key"
            with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}, clear=False), patch(
                "rma.models._load_anthropic_api_key_from_keychain",
                return_value=None,
            ):
                result = run_propose(self._args(output, model_name="claude-sonnet-4-6"))

            self.assertEqual(result, 1)
            self.assertTrue((output / "q6" / "artifacts" / "parsed_problem.json").is_file())
            self.assertFalse((output / "q6_solution.tex").exists())

    def test_claude_code_model_requires_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "claude_code_missing_cli"
            with patch("rma.models.shutil.which", return_value=None):
                result = run_propose(self._args(output, model_name="claude-code", model_provider="claude-code"))

            self.assertEqual(result, 1)
            self.assertTrue((output / "q6" / "artifacts" / "parsed_problem.json").is_file())
            self.assertFalse((output / "q6_solution.tex").exists())


if __name__ == "__main__":
    unittest.main()
