import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VERIFIER = ROOT / "scripts" / "verify-sysy-corpus.py"


class VerifySysyCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "corpus"
        self.root.mkdir()
        self.manifest = Path(self.temporary.name) / "manifest.json"

    def write_file(self, relative: str, contents: bytes) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    def write_manifest(self, *, raw: str | None = None) -> None:
        if raw is not None:
            self.manifest.write_text(raw, encoding="utf-8")
            return
        files = []
        suites = {}
        for suite_path in sorted(path for path in self.root.iterdir() if path.is_dir()):
            counts = {
                "source_count": 0,
                "input_count": 0,
                "output_count": 0,
                "file_count": 0,
                "bytes": 0,
            }
            for path in sorted(suite_path.rglob("*")):
                if not path.is_file():
                    continue
                contents = path.read_bytes()
                relative = path.relative_to(self.root).as_posix()
                files.append(
                    {
                        "path": relative,
                        "bytes": len(contents),
                        "sha256": hashlib.sha256(contents).hexdigest(),
                    }
                )
                counts[{".sy": "source_count", ".in": "input_count", ".out": "output_count"}[path.suffix]] += 1
                counts["file_count"] += 1
                counts["bytes"] += len(contents)
            suites[suite_path.name] = counts
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "corpus_id": "unit-test",
                    "suites": suites,
                    "files": files,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def run_verifier(self, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "python3",
                str(VERIFIER),
                "--root",
                str(self.root),
                "--manifest",
                str(self.manifest),
                *extra,
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    def seed_valid_corpus(self) -> None:
        self.write_file("tiny/example.sy", b"int main() { return 0; }\n")
        self.write_file("tiny/example.out", b"0\n")
        self.write_manifest()

    def test_accepts_exact_locked_corpus(self):
        self.seed_valid_corpus()
        result = self.run_verifier()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["source_count"], 1)
        self.assertEqual(report["file_count"], 2)

    def test_rejects_changed_file(self):
        self.seed_valid_corpus()
        self.write_file("tiny/example.sy", b"int main() { return 1; }\n")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("hash mismatch", result.stderr)

    def test_rejects_missing_and_unlocked_files(self):
        self.seed_valid_corpus()
        (self.root / "tiny/example.out").unlink()
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing corpus file", result.stderr)

        self.write_file("tiny/example.out", b"0\n")
        self.write_file("tiny/extra.in", b"1\n")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("unlocked corpus file", result.stderr)

    def test_rejects_undeclared_root_entry(self):
        self.seed_valid_corpus()
        self.write_file("other/extra.sy", b"int main() { return 0; }\n")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("undeclared corpus root entry", result.stderr)

    def test_rejects_symlink_and_parent_traversal(self):
        self.seed_valid_corpus()
        target = self.root / "tiny/example.out"
        target.unlink()
        target.symlink_to("example.sy")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-regular file", result.stderr)

        self.write_manifest(
            raw='{"schema_version":1,"corpus_id":"x","suites":{"tiny":{"source_count":0,"input_count":0,"output_count":0,"file_count":1,"bytes":0}},"files":[{"path":"../escape.sy","bytes":0,"sha256":"' + "0" * 64 + '"}]}'
        )
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("safe relative path", result.stderr)

    def test_rejects_duplicate_json_fields(self):
        self.seed_valid_corpus()
        self.write_manifest(raw='{"schema_version":1,"schema_version":1}')
        result = self.run_verifier()
        self.assertEqual(result.returncode, 2)
        self.assertIn("duplicate JSON field", result.stderr)

    def test_official_profile_fails_closed_on_wrong_population(self):
        self.seed_valid_corpus()
        result = self.run_verifier("--profile", "official-200")
        self.assertEqual(result.returncode, 2)
        self.assertIn("official-200 requires", result.stderr)


if __name__ == "__main__":
    unittest.main()
