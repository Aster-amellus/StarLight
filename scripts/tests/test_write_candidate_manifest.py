from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "write-candidate-manifest.py"


class CandidateManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "manifest.tsv"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_manifest(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

    def create(self, *includes: Path, output: Path | None = None, command: str = "create") -> subprocess.CompletedProcess[str]:
        output = output or self.output
        args = [command, "--output", str(output)]
        for include in includes:
            args.extend(["--include", str(include)])
        return self.run_manifest(*args)

    def rows(self, path: Path | None = None) -> list[dict[str, str]]:
        with (path or self.output).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    def test_manifest_records_regular_file_content_and_mode(self) -> None:
        file = self.source / "compiler"
        file.write_bytes(b"compiler bytes")
        file.chmod(0o755)
        result = self.create(self.source)
        self.assertEqual(0, result.returncode, result.stderr)
        row = next(row for row in self.rows() if row["path"].endswith("/compiler"))
        self.assertEqual("file", row["kind"])
        self.assertEqual("100755", row["mode"])
        self.assertEqual(str(len(b"compiler bytes")), row["size"])
        self.assertEqual(64, len(row["sha256"]))

    def test_verify_detects_mode_change(self) -> None:
        file = self.source / "file"
        file.write_text("same", encoding="utf-8")
        file.chmod(0o644)
        self.assertEqual(0, self.create(self.source).returncode)
        file.chmod(0o755)
        result = self.run_manifest("verify", "--manifest", str(self.output))
        self.assertEqual(1, result.returncode)
        self.assertIn("mode", result.stderr)

    def test_symlink_hashes_link_text_without_following(self) -> None:
        (self.source / "target-a").write_text("A", encoding="utf-8")
        (self.source / "target-b").write_text("A", encoding="utf-8")
        link = self.source / "link"
        link.symlink_to("target-a")
        self.assertEqual(0, self.create(self.source).returncode)
        row = next(row for row in self.rows() if row["path"].endswith("/link"))
        self.assertEqual("symlink", row["kind"])
        link.unlink()
        link.symlink_to("target-b")
        self.assertEqual(1, self.run_manifest("verify", "--manifest", str(self.output)).returncode)

    def test_explicit_missing_path_is_recorded_and_verified(self) -> None:
        missing = self.source / "tracked-deletion.rs"
        result = self.create(missing)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("missing", self.rows()[0]["kind"])
        missing.write_text("restored", encoding="utf-8")
        self.assertEqual(1, self.run_manifest("verify", "--manifest", str(self.output)).returncode)

    def test_verify_detects_untracked_addition_under_included_directory(self) -> None:
        (self.source / "one.txt").write_text("one", encoding="utf-8")
        self.assertEqual(0, self.create(self.source).returncode)
        (self.source / "two.txt").write_text("two", encoding="utf-8")
        result = self.run_manifest("verify", "--manifest", str(self.output))
        self.assertEqual(1, result.returncode)
        self.assertIn("added", result.stderr)

    def test_explicit_ordinary_ignored_root_binds_its_complete_tree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task2-manifest-", dir=ROOT / "temp_result") as ignored_root:
            ignored = Path(ignored_root)
            evidence = ignored / "evidence.txt"
            evidence.write_text("ignored evidence", encoding="utf-8")
            output = self.root / "ordinary.tsv"
            result = self.create(ignored, output=output)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertTrue(any(row["path"].endswith("evidence.txt") for row in self.rows(output)))
            roots = [row for row in self.rows(output) if row["record"] == "ordinary-root"]
            self.assertEqual(
                [ignored.relative_to(ROOT).as_posix()], [row["path"] for row in roots]
            )
            evidence.write_text("changed evidence", encoding="utf-8")
            verify = self.run_manifest("verify", "--manifest", str(output))
            self.assertEqual(1, verify.returncode)
            self.assertIn("content changed", verify.stderr)

    def test_broader_ordinary_root_still_excludes_independently_ignored_descendant(self) -> None:
        with tempfile.TemporaryDirectory(prefix=".task2-manifest-", dir=ROOT) as broad_root:
            broad = Path(broad_root)
            (broad / "visible.txt").write_text("visible", encoding="utf-8")
            ignored = broad / "target"
            ignored.mkdir()
            (ignored / "cache.bin").write_bytes(b"cache")
            output = self.root / "broad.tsv"

            result = self.create(broad, output=output)

            self.assertEqual(0, result.returncode, result.stderr)
            paths = {row["path"] for row in self.rows(output) if row["record"] == "entry"}
            self.assertTrue(any(path.endswith("visible.txt") for path in paths))
            self.assertFalse(any(path.endswith("cache.bin") for path in paths))

    def test_empty_include_ignored_root_keeps_create_time_policy_on_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task2-manifest-", dir=ROOT / "temp_result") as ignored_root:
            ignored = Path(ignored_root)
            result = self.run_manifest(
                "create", "--output", str(self.output), "--include-ignored", str(ignored)
            )
            self.assertEqual(0, result.returncode, result.stderr)
            (ignored / "added-later.txt").write_text("new evidence", encoding="utf-8")

            verify = self.run_manifest("verify", "--manifest", str(self.output))

            self.assertEqual(1, verify.returncode)
            self.assertIn("added", verify.stderr)

    def test_overlapping_ordinary_and_include_ignored_roots_replay_both_policies(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task2-manifest-", dir=ROOT / "temp_result") as broad_root:
            broad = Path(broad_root)
            nested = broad / "nested-evidence"
            nested.mkdir()
            output = self.root / "overlap.tsv"
            result = self.run_manifest(
                "create",
                "--output",
                str(output),
                "--include",
                str(broad),
                "--include-ignored",
                str(nested),
            )
            self.assertEqual(0, result.returncode, result.stderr)
            root_rows = [row for row in self.rows(output) if row["record"].endswith("-root")]
            self.assertEqual(
                [
                    ("include-ignored-root", nested.relative_to(ROOT).as_posix()),
                    ("ordinary-root", broad.relative_to(ROOT).as_posix()),
                ],
                sorted((row["record"], row["path"]) for row in root_rows),
            )
            (nested / "new.txt").write_text("new", encoding="utf-8")
            verify = self.run_manifest("verify", "--manifest", str(output))
            self.assertEqual(1, verify.returncode)
            self.assertIn("added", verify.stderr)

    def test_explicit_ignored_evidence_root_includes_complete_tree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task2-manifest-", dir=ROOT / "temp_result") as ignored_root:
            ignored = Path(ignored_root)
            (ignored / "nested").mkdir()
            evidence = ignored / "nested" / "evidence.txt"
            evidence.write_text("evidence", encoding="utf-8")
            result = self.run_manifest(
                "create", "--output", str(self.output), "--include-ignored", str(ignored)
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertTrue(any(row["path"].endswith("evidence.txt") for row in self.rows()))

    def test_output_inside_included_root_excludes_only_itself(self) -> None:
        (self.source / "evidence.txt").write_text("evidence", encoding="utf-8")
        output = self.source / "manifest.tsv"
        result = self.create(self.source, output=output)
        self.assertEqual(0, result.returncode, result.stderr)
        paths = {row["path"] for row in self.rows(output)}
        self.assertFalse(any(path.endswith("/manifest.tsv") for path in paths))
        self.assertTrue(any(path.endswith("/evidence.txt") for path in paths))

    def test_create_and_seal_are_no_clobber(self) -> None:
        (self.source / "file").write_text("content", encoding="utf-8")
        self.assertEqual(0, self.create(self.source).returncode)
        original = self.output.read_bytes()
        result = self.create(self.source)
        self.assertEqual(2, result.returncode)
        self.assertEqual(original, self.output.read_bytes())
        seal = self.root / "seal.tsv"
        self.assertEqual(0, self.create(self.source, output=seal, command="seal").returncode)
        self.assertEqual(2, self.create(self.source, output=seal, command="seal").returncode)

    def test_verify_detects_changed_evidence_script(self) -> None:
        script = self.source / "perf-dashboard.py"
        script.write_text("print('before')\n", encoding="utf-8")
        self.assertEqual(0, self.create(script).returncode)
        script.write_text("print('after')\n", encoding="utf-8")
        result = self.run_manifest("verify", "--manifest", str(self.output))
        self.assertEqual(1, result.returncode)
        self.assertIn("content", result.stderr)

    def test_manifest_header_and_rows_are_stably_sorted(self) -> None:
        (self.source / "z").write_text("z", encoding="utf-8")
        (self.source / "a").write_text("a", encoding="utf-8")
        self.assertEqual(0, self.create(self.source).returncode)
        lines = self.output.read_text(encoding="utf-8").splitlines()
        self.assertEqual("record\tpath\tkind\tmode\tsize\tsha256", lines[0])
        self.assertEqual(lines[1:], sorted(lines[1:]))


if __name__ == "__main__":
    unittest.main()
