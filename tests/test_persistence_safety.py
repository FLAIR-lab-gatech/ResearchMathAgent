"""T0.5 — silent-data-loss holes in the issue store.

Each test fails against the pre-T0.5 code. These are not hypothetical: every
one of them loses or fabricates research state without raising anything.
"""
from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rma.storage.issues import create_issue, list_issues


class ConcurrentIssueIdTest(unittest.TestCase):
    """_short_id is a max+1 scan; concurrent creates collided and lost writes."""

    def test_concurrent_issue_ids_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ThreadPoolExecutor(max_workers=8) as pool:
                issues = list(pool.map(
                    lambda i: create_issue(root, "q6", title=f"issue {i}"),
                    range(20),
                ))
            ids = [i["id"] for i in issues]
            self.assertEqual(len(set(ids)), 20, f"id collision: {sorted(ids)}")
            on_disk = list_issues(root, "q6", "local")
            self.assertEqual(len(on_disk), 20, "a concurrent write was lost")

    def test_writes_are_atomic_no_tmp_residue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_issue(root, "q6", title="t")
            leftovers = list((root / "documents" / "issues").rglob("*.tmp"))
            self.assertEqual(leftovers, [], f"temp files left behind: {leftovers}")


class ListDoesNotMutateTest(unittest.TestCase):
    """Reading a collection must not write to it."""

    def test_list_issues_does_not_create(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            issues = list_issues(root, "q6", "local")
            self.assertEqual(issues, [])
            files = list((root / "documents" / "issues").rglob("*.json"))
            self.assertEqual(files, [], f"listing fabricated records: {files}")

    def test_seeding_is_available_when_explicitly_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            issues = list_issues(root, "q6", "local", seed_if_empty=True)
            self.assertEqual(len(issues), 1)
            self.assertTrue(issues[0]["title"].startswith("Proof:"))

if __name__ == "__main__":
    unittest.main()
