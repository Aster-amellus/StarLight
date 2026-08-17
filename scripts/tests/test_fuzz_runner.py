from __future__ import annotations

import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "fuzz-runner.py"


class FuzzRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        (ROOT / "temp_result").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="fuzz-runner-test-", dir=ROOT / "temp_result")
        self.root = Path(self.temp.name)
        self.compiler = self.root / "fake-compiler.py"
        self.compiler.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                args = sys.argv[1:]
                source = Path(args[0])
                output = Path(args[args.index("-o") + 1])
                text = source.read_text(encoding="utf-8")
                if "--type-spec" in args:
                    type_spec = Path(args[args.index("--type-spec") + 1])
                    spec_text = type_spec.read_text(encoding="utf-8")
                    if "SIMULATED_INVALID_TYPE_SPEC" in spec_text:
                        print("failed to validate type spec: synthetic invalid descriptor", file=sys.stderr)
                        sys.exit(1)
                    if "SIMULATED_OVERSIZE" in spec_text:
                        print("failed to parse type spec: input exceeds maximum size", file=sys.stderr)
                        sys.exit(1)
                if "CRASH" in text:
                    raise RuntimeError("synthetic compiler crash")
                if "SLEEP" in text:
                    import time
                    time.sleep(10)
                if "FAIL" in text:
                    print("synthetic compile failure", file=sys.stderr)
                    sys.exit(1)
                if "VERIFY" in text:
                    print("verifier failed on synthetic input", file=sys.stderr)
                    sys.exit(1)
                if "--require-vector" in args and "NO_VECTOR_PLAN" in text:
                    print(
                        "vector lowering required but no legal vector plan was produced",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                if "typedef int I" in text and "--common-c-features" not in args:
                    print("typedef declaration requires CommonC feature 'typedefs'", file=sys.stderr)
                    sys.exit(1)
                if text.count("case 1:") > 1:
                    print("duplicate case value 1", file=sys.stderr)
                    sys.exit(1)
                if "O1_DIFF" in text:
                    output.write_text("optimized\\n" if "-O1" in args else "baseline\\n", encoding="utf-8")
                else:
                    output.write_text(text, encoding="utf-8")
                sys.exit(0)
                """
            ),
            encoding="utf-8",
        )
        self.compiler.chmod(0o755)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.toolchain_policy = self.root / "toolchain-policy.json"
        self.toolchain_policy.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "tools": {
                        name: {"version_regex": "^.*$"}
                        for name in [
                            "clang",
                            "riscv64-linux-gnu-gcc",
                            "qemu-riscv64",
                            "csmith",
                            "yarpgen",
                            "creduce",
                        ]
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.write_fake_runtime_tools()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_fuzz(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        command = [sys.executable, str(SCRIPT), *args]
        if args and args[0] == "run" and "--toolchain-policy" not in args:
            command.extend(["--toolchain-policy", str(self.toolchain_policy)])
        return subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
            env=merged_env,
        )

    def write_case(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def write_manifest(
        self,
        rows: list[dict[str, object]],
        *,
        minimum_executed: int | None = None,
        maximum_inconclusive: int = 0,
        bucket_minimum_executed: dict[str, int] | None = None,
    ) -> Path:
        path = self.root / "manifest.json"
        lane = rows[0].get("stage", "pr") if rows else "pr"
        cases = []
        bucket_populations: dict[str, int] = {}
        for index, row in enumerate(rows, start=1):
            self.assertEqual(lane, row.get("stage", lane))
            generator = row["generator"]
            bucket = row.get("bucket", generator)
            seed_range = row.get("seed_range")
            population = seed_range["count"] if isinstance(seed_range, dict) else 1
            bucket_populations[bucket] = bucket_populations.get(bucket, 0) + population
            modes_value = row.get("modes", "")
            self.assertIsInstance(modes_value, str)
            modes = [item for item in modes_value.split(",") if item]
            expect = row.get("expect", "accept")
            case = {
                "id": row.get("id", f"case-{index}-{generator}"),
                "bucket": bucket,
                "generator": generator,
                "case": row.get("case", ""),
                "profile": row.get("profile", "sysy2022"),
                "features": [
                    item for item in str(row.get("features", "")).split(",") if item
                ],
                "type_features": [
                    item for item in str(row.get("type_features", "")).split(",") if item
                ],
                "type_spec": row.get("type_spec", ""),
                "reference_case": row.get("reference_case", ""),
                "target": row.get("target", "scalar-rv64gc"),
                "vector_policy": row.get("vector_policy", "none"),
                "modes": modes,
                "expect": expect,
                "options": shlex.split(str(row.get("options", ""))),
            }
            if isinstance(seed_range, dict):
                case["seed_range"] = seed_range
            else:
                case["seed"] = row.get("seed", "")
            if row.get("qemu_vlen"):
                case["qemu_vlen"] = int(row["qemu_vlen"])
            if expect == "reject":
                case["expected_mode"] = row.get("expected_mode", modes[0] if modes else "hir")
                case["expected_class"] = row.get("expected_class", "compile-fail")
            cases.append(case)
        if not bucket_populations:
            bucket_populations["empty"] = 1
        document = {
            "schema_version": 2,
            "lane": lane,
            "requirements": {
                "minimum_cases": max(1, sum(bucket_populations.values())),
                "minimum_executed": (
                    max(1, sum(bucket_populations.values()))
                    if minimum_executed is None
                    else minimum_executed
                ),
                "maximum_inconclusive": maximum_inconclusive,
                "buckets": [
                    {
                        "name": name,
                        "minimum_executed": (
                            bucket_minimum_executed.get(name, population)
                            if bucket_minimum_executed is not None
                            else population
                        ),
                    }
                    for name, population in sorted(bucket_populations.items())
                ],
            },
            "cases": cases,
        }
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return path

    def rows(self, out: Path) -> list[dict[str, str]]:
        with (out / "summary.tsv").open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    def write_checked_weekly_smoke_manifest(self) -> Path:
        checked = json.loads(
            (ROOT / "fuzz" / "manifests" / "weekly.json").read_text(encoding="utf-8")
        )
        checked["cases"] = [
            row for row in checked["cases"] if row["generator"] != "yarpgen"
        ]
        generated = next(row for row in checked["cases"] if row["generator"] == "csmith")
        generated["seed_range"]["count"] = 1
        checked["requirements"] = {
            "minimum_cases": 3,
            "minimum_executed": 3,
            "maximum_inconclusive": 0,
            "buckets": [
                {"name": "csmith", "minimum_executed": 1},
                {"name": "reducer", "minimum_executed": 2},
            ],
        }
        path = self.root / "weekly-smoke.json"
        path.write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")
        return path

    def tool_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            "PATH": f"{self.tools}{os.pathsep}{os.environ.get('PATH', '')}",
            "RISCV_GCC": str(self.tools / "riscv64-linux-gnu-gcc"),
            "QEMU_RISCV64": str(self.tools / "qemu-riscv64"),
        }
        if extra:
            env.update(extra)
        return env

    def write_fake_runtime_tools(self) -> None:
        linker = self.tools / "riscv64-linux-gnu-gcc"
        linker.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                args = sys.argv[1:]
                output = Path(sys.argv[sys.argv.index("-o") + 1])
                if "-S" in args:
                    sources = [Path(arg) for arg in args if arg.endswith((".c", ".cpp"))]
                    if len(sources) != 1:
                        sys.exit(2)
                    text = sources[0].read_text(encoding="utf-8")
                    if "INVALID" in text:
                        print("invalid generated program", file=sys.stderr)
                        sys.exit(1)
                    if "UB_SANITIZER" in text and any(
                        arg.startswith("-fsanitize=undefined") for arg in args
                    ):
                        text = "RUNTIME_SIGNAL\\n"
                    if "RAW_REFERENCE" in text:
                        text = "RAW_FF\\n"
                    if "ORACLE_TIMEOUT" in text:
                        import time
                        time.sleep(10)
                    output.write_text(text, encoding="utf-8")
                    sys.exit(0)
                inputs = [
                    Path(arg)
                    for arg in args
                    if arg.endswith((".s", ".S"))
                    and Path(arg).name
                    not in {
                        "rv64-completion.S",
                        "rv64-csmith-completion.S",
                        "rv64-yarpgen-completion.S",
                    }
                ]
                if not inputs:
                    sys.exit(2)
                linked = inputs[0].read_bytes()
                for arg in args:
                    source = Path(arg)
                    if source.name == "csmith-2.3.0.c":
                        linked += b"\\n" + source.read_bytes()
                output.write_bytes(linked)
                """
            ),
            encoding="utf-8",
        )
        linker.chmod(0o755)
        qemu = self.tools / "qemu-riscv64"
        qemu.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import os
                import signal
                import struct
                import sys
                import zlib
                from pathlib import Path

                program = Path(sys.argv[-1]).read_bytes()
                if b"RUNTIME_NONZERO" in program:
                    sys.exit(9)
                if b"RUNTIME_SIGNAL" in program:
                    os.kill(os.getpid(), signal.SIGSEGV)
                flags = 0
                if b"RESULT_U64" in program:
                    result = 0xfedcba9876543210
                    flags = 1
                elif b"RESULT_ZERO" in program:
                    result = 0
                elif b"RESULT_NEGATIVE" in program:
                    result = 0xffffffff
                elif b"EXIT7" in program:
                    result = 7
                elif b"RAW_FF" in program:
                    result = 0xffffffff
                elif b"RAW_FE" in program:
                    result = 0xfefefefe
                else:
                    result = zlib.crc32(program)
                checksum = result ^ 0x9e3779b97f4a7c15
                record = bytearray(
                    b"STLRUN1\\0"
                    + struct.pack("<IIQQ", 1, flags, result, checksum)
                    + b"COMPLETE"
                )
                if b"BAD_MAGIC" in program:
                    record[0] ^= 1
                if b"BAD_VERSION" in program:
                    record[8] = 2
                if b"BAD_FLAGS" in program:
                    record[12] = 2
                if b"BAD_PADDING" in program:
                    record[20] = 1
                if b"BAD_CHECKSUM" in program:
                    record[24] ^= 1
                if b"BAD_MARKER" in program:
                    record[32] ^= 1
                if b"TRUNCATED_RECORD" in program:
                    record = record[:-1]
                if b"EXTRA_RECORD" in program:
                    record += b"x"
                if b"RUNTIME_STDERR" in program:
                    sys.stderr.buffer.write(b"unexpected runtime output")
                sys.stdout.buffer.write(record)
                sys.exit(0)
                """
            ),
            encoding="utf-8",
        )
        qemu.chmod(0o755)

    def write_fake_host_compilers(self, *, disagree: bool = False) -> None:
        for name in ["gcc", "clang"]:
            tool = self.tools / name
            tool.write_text(
                textwrap.dedent(
                    f"""\
                    #!/usr/bin/env python3
                    import sys
                    from pathlib import Path

                    output = Path(sys.argv[sys.argv.index("-o") + 1])
                    sources = [Path(arg) for arg in sys.argv[1:] if arg.endswith((".c", ".cpp"))]
                    text = "\\n".join(source.read_text(encoding="utf-8") for source in sources)
                    if "INVALID" in text:
                        print("invalid generated program", file=sys.stderr)
                        sys.exit(1)
                    if "UB_SANITIZER" in text and any(
                        arg.startswith("-fsanitize=undefined") for arg in sys.argv[1:]
                    ):
                        text = "RUNTIME_SIGNAL\\n"
                    if "HOST_DISAGREE" in text and {name == "clang"!r}:
                        text = "clang-only\\n"
                    if "RAW_REFERENCE" in text and {name == "clang"!r}:
                        text = "RAW_FE\\n"
                    if "ORACLE_TIMEOUT" in text:
                        import time
                        time.sleep(10)
                    output.write_text(text, encoding="utf-8")
                    """
                ),
                encoding="utf-8",
            )
            tool.chmod(0o755)

    def write_fake_csmith(self, generated_source: str) -> Path:
        csmith = self.root / "fake-csmith.py"
        csmith.write_text(
            textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                output = Path(sys.argv[sys.argv.index("--output") + 1])
                Path("platform.info").write_text("isolated\\n", encoding="utf-8")
                output.write_text({generated_source!r}, encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        csmith.chmod(0o755)
        return csmith

    def write_seeded_fake_yarpgen(self, markers: dict[str, str] | None = None) -> Path:
        yarpgen = self.root / "fake-seeded-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                markers = {markers or {}!r}
                out = Path(sys.argv[sys.argv.index("-o") + 1])
                seed = sys.argv[sys.argv.index("-s") + 1]
                out.mkdir(parents=True, exist_ok=True)
                marker = markers.get(seed, "")
                (out / "driver.c").write_text(
                    "/* seed=%s %s */\\nint main(void){{return 0;}}\\n" % (seed, marker),
                    encoding="utf-8",
                )
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        return yarpgen

    def write_adaptable_fake_yarpgen(self, expression: str) -> Path:
        continuation = chr(92)
        function_template = "\n".join(
            [
                "/*",
                "yarpgen version 2.0 (build 2d09a39 on 2026:08:17)",
                "Seed: @SEED@",
                "Invocation: synthetic",
                "*/",
                '#include "init.h"',
                f"#define max(a,b) {continuation}",
                f"    ({{ __typeof__ (a) _a = (a); {continuation}",
                f"       __typeof__ (b) _b = (b); {continuation}",
                "       _a > _b ? _a : _b; })",
                f"#define min(a,b) {continuation}",
                f"    ({{ __typeof__ (a) _a = (a); {continuation}",
                f"       __typeof__ (b) _b = (b); {continuation}",
                "       _a < _b ? _a : _b; })",
                "void test() {",
                f"    var_1 = (unsigned int) {expression};",
                "}",
                "",
            ]
        )
        driver = textwrap.dedent(
            """\
            #include <stdio.h>

            unsigned long long int seed = 0;
            void hash(unsigned long long int *seed, unsigned long long int const v) {
                *seed ^= v + 0x9e3779b9 + ((*seed)<<6) + ((*seed)>>2);
            }

            unsigned int var_1 = 7U;
            void init() {
            }

            void checksum() {
                hash(&seed, var_1);
            }
            void test();

            int main() {
                init();
                test();
                checksum();
                printf("%llu\\n", seed);
            }
            """
        )
        yarpgen = self.root / "fake-adaptable-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                out = Path(sys.argv[sys.argv.index("-o") + 1])
                seed = sys.argv[sys.argv.index("-s") + 1]
                out.mkdir(parents=True, exist_ok=True)
                (out / "func.c").write_text({function_template!r}.replace("@SEED@", seed), encoding="utf-8")
                (out / "driver.c").write_text({driver!r}, encoding="utf-8")
                (out / "init.h").write_text("extern unsigned int var_1;\\n", encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        return yarpgen

    def test_pr_manifest_records_accept_and_expected_reject_behaviors(self) -> None:
        accept = self.write_case("accept.c", "int main(void){return 0;}\n")
        reject = self.write_case("reject.c", "FAIL\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(accept),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                },
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(reject),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "reject",
                    "options": "",
                },
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={
                "STARLIGHT_GIT_HEAD": "0123456789abcdef0123456789abcdef01234567",
                "STARLIGHT_GIT_STATUS_SHORT": "dirty",
                "RISCV_GCC": str(self.tools / "riscv64-linux-gnu-gcc"),
                "QEMU_RISCV64": str(self.tools / "qemu-riscv64"),
            },
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual(["PASS", "PASS"], [row["status"] for row in rows])
        self.assertEqual("compile-fail", rows[1]["class"])
        self.assertEqual(["", ""], [row["type_features"] for row in rows])
        self.assertEqual(["", ""], [row["type_spec"] for row in rows])
        first_artifact = ROOT / rows[0]["artifact_dir"]
        command = (first_artifact / "hir.o0.cmd").read_text(encoding="utf-8")
        self.assertNotIn("--type-features", command)
        self.assertNotIn("--type-spec", command)
        self.assertTrue((out / "toolchain.txt").is_file())
        toolchain = (out / "toolchain.txt").read_text(encoding="utf-8")
        self.assertIn("git_head=0123456789abcdef0123456789abcdef01234567\n", toolchain)
        self.assertIn("git_status_short=dirty\n", toolchain)
        self.assertIn(f"riscv64-linux-gnu-gcc_path={(self.tools / 'riscv64-linux-gnu-gcc').resolve()}\n", toolchain)
        self.assertIn(f"qemu-riscv64_path={(self.tools / 'qemu-riscv64').resolve()}\n", toolchain)
        self.assertIn(
            f"toolchain_policy={self.toolchain_policy.relative_to(ROOT).as_posix()}\n",
            toolchain,
        )
        self.assertIn(
            f"toolchain_policy_sha256={hashlib.sha256(self.toolchain_policy.read_bytes()).hexdigest()}\n",
            toolchain,
        )
        self.assertIn("oracle_target=riscv64-linux-gnu\n", toolchain)
        self.assertIn(
            "oracle_reference_matrix=gcc:o0,gcc:o2,clang:o0,clang:o2\n",
            toolchain,
        )
        self.assertIn("oracle_sanitizer_matrix=", toolchain)
        completion_digest = hashlib.sha256(
            (ROOT / "fuzz" / "runtime" / "rv64-completion.S").read_bytes()
        ).hexdigest()
        self.assertIn(f"completion_harness_sha256={completion_digest}\n", toolchain)
        yarpgen_completion_digest = hashlib.sha256(
            (ROOT / "fuzz" / "runtime" / "rv64-yarpgen-completion.S").read_bytes()
        ).hexdigest()
        self.assertIn(
            f"yarpgen_completion_harness_sha256={yarpgen_completion_digest}\n",
            toolchain,
        )
        yarpgen_runtime_digest = hashlib.sha256(
            (ROOT / "fuzz" / "runtime" / "yarpgen-result.c").read_bytes()
        ).hexdigest()
        self.assertIn(f"yarpgen_runtime_sha256={yarpgen_runtime_digest}\n", toolchain)
        validation = json.loads((out / "toolchain-validation.json").read_text(encoding="utf-8"))
        self.assertEqual("pass", validation["status"])
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(2, coverage["executed"])
        self.assertTrue(coverage["requirements_met"])
        self.assertEqual({"corpus": 2}, {row["name"]: row["executed"] for row in coverage["buckets"]})

    def test_empty_manifest_is_never_a_successful_run(self) -> None:
        manifest = self.write_manifest([])
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(2, result.returncode)
        self.assertIn("manifest.cases must be a non-empty array", result.stderr)

    def test_manifest_rejects_unknown_duplicate_and_wrong_version_fields(self) -> None:
        source = self.write_case("accept.c", "int main(void){return 0;}\n")
        base = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "modes": "hir",
                    "expect": "accept",
                }
            ]
        )
        document = json.loads(base.read_text(encoding="utf-8"))
        mutations = [
            ({**document, "unknown": True}, "unknown field(s): unknown"),
            ({**document, "schema_version": 1}, "schema_version must be 2"),
            (
                {
                    **document,
                    "cases": [{**document["cases"][0], "unknown": True}],
                },
                "cases[0] has unknown field(s): unknown",
            ),
        ]
        for index, (mutation, message) in enumerate(mutations):
            with self.subTest(message=message):
                manifest = self.root / f"invalid-{index}.json"
                manifest.write_text(json.dumps(mutation), encoding="utf-8")
                result = self.run_fuzz(
                    "run",
                    "--manifest",
                    str(manifest),
                    "--out",
                    str(self.root / f"invalid-out-{index}"),
                    "--compiler",
                    str(self.compiler),
                )
                self.assertEqual(2, result.returncode)
                self.assertIn(message, result.stderr)

        duplicate = self.root / "duplicate.json"
        duplicate.write_text('{"schema_version":2,"schema_version":2}\n', encoding="utf-8")
        result = self.run_fuzz(
            "run",
            "--manifest",
            str(duplicate),
            "--out",
            str(self.root / "duplicate-out"),
            "--compiler",
            str(self.compiler),
        )
        self.assertEqual(2, result.returncode)
        self.assertIn("duplicate JSON field: schema_version", result.stderr)

    def test_generator_seed_range_expands_to_stable_cases_and_commands(self) -> None:
        self.write_fake_host_compilers()
        yarpgen = self.write_seeded_fake_yarpgen()
        manifest = self.write_manifest(
            [
                {
                    "id": "generated",
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed_range": {"start": 41, "count": 3},
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual(["generated-41", "generated-42", "generated-43"], [row["case_id"] for row in rows])
        self.assertEqual(["41", "42", "43"], [row["seed"] for row in rows])
        for row in rows:
            artifact = ROOT / row["artifact_dir"]
            command = shlex.split((artifact / "generator.cmd").read_text(encoding="utf-8"))
            self.assertEqual(row["seed"], command[command.index("-s") + 1])
            self.assertIn(f"seed={row['seed']}", (artifact / "input.c").read_text(encoding="utf-8"))
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(2, coverage["schema_version"])
        self.assertEqual(3, coverage["population"])
        self.assertEqual(3, coverage["executed"])
        self.assertEqual(0, coverage["inconclusive"])
        self.assertTrue(coverage["requirements_met"])

    def test_generator_seed_range_and_reserved_options_are_strict(self) -> None:
        manifest = self.write_manifest(
            [
                {
                    "id": "generated",
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed_range": {"start": 41, "count": 2},
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        document = json.loads(manifest.read_text(encoding="utf-8"))
        mutations = []

        both = json.loads(json.dumps(document))
        both["cases"][0]["seed"] = "99"
        mutations.append((both, "cannot declare both seed and seed_range"))

        wrong_generator = json.loads(json.dumps(document))
        wrong_generator["cases"][0]["generator"] = "manual"
        mutations.append((wrong_generator, "seed_range is only valid for csmith or yarpgen"))

        zero_count = json.loads(json.dumps(document))
        zero_count["cases"][0]["seed_range"]["count"] = 0
        mutations.append((zero_count, "seed_range.count must be a positive integer"))

        unknown_range_field = json.loads(json.dumps(document))
        unknown_range_field["cases"][0]["seed_range"]["end"] = 42
        mutations.append((unknown_range_field, "seed_range has unknown field(s): end"))

        too_many = json.loads(json.dumps(document))
        too_many["cases"][0]["seed_range"]["count"] = 10_001
        mutations.append((too_many, "seed_range.count exceeds 10000"))

        long_id = json.loads(json.dumps(document))
        long_id["cases"][0]["id"] = "x" * 79
        mutations.append((long_id, "produces an id that is not a stable identifier"))

        reserved = json.loads(json.dumps(document))
        reserved["cases"][0]["options"] = ["-s", "99"]
        mutations.append((reserved, "options cannot override the generator seed or output path"))

        adapter_policy = json.loads(json.dumps(document))
        adapter_policy["cases"][0]["options"] = ["--inp-as-args=all"]
        mutations.append((adapter_policy, "options cannot override the YARPGen adapter policy"))

        bad_budget = json.loads(json.dumps(document))
        bad_budget["requirements"]["maximum_inconclusive"] = 3
        mutations.append((bad_budget, "maximum_inconclusive exceeds its case population"))

        for index, (mutation, message) in enumerate(mutations):
            with self.subTest(message=message):
                invalid = self.root / f"invalid-range-{index}.json"
                invalid.write_text(json.dumps(mutation), encoding="utf-8")
                result = self.run_fuzz(
                    "run",
                    "--manifest",
                    str(invalid),
                    "--out",
                    str(self.root / f"invalid-range-out-{index}"),
                    "--compiler",
                    str(self.compiler),
                )
                self.assertEqual(2, result.returncode)
                self.assertIn(message, result.stderr)

    def test_manifest_rejects_incoherent_vector_execution_targets(self) -> None:
        source = self.write_case("accept.c", "int main(void){return 0;}\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "modes": "o1-equivalence",
                    "expect": "accept",
                }
            ]
        )
        document = json.loads(manifest.read_text(encoding="utf-8"))
        base_case = document["cases"][0]
        mutations = [
            ({**base_case, "target": "rvv11-scalable:128"}, "target is unsupported"),
            (
                {
                    **base_case,
                    "target": "rvv10-scalable:128",
                    "vector_policy": "required",
                },
                "qemu_vlen is required",
            ),
            (
                {
                    **base_case,
                    "target": "rvv10-fixed:128",
                    "qemu_vlen": 256,
                    "vector_policy": "required",
                },
                "must equal the fixed target width",
            ),
            (
                {
                    **base_case,
                    "target": "rvv10-scalable:256",
                    "qemu_vlen": 128,
                    "vector_policy": "required",
                },
                "must be at least the scalable minimum",
            ),
            ({**base_case, "qemu_vlen": 128}, "only valid for an RVV target"),
            (
                {**base_case, "vector_policy": "required"},
                "must be 'none' for scalar-rv64gc",
            ),
            (
                {
                    **base_case,
                    "target": "rvv10-scalable:128",
                    "qemu_vlen": 128,
                    "vector_policy": "none",
                },
                "must be 'optional', 'required', or 'fallback'",
            ),
            (
                {
                    **base_case,
                    "target": "rvv10-scalable:128",
                    "qemu_vlen": 128,
                    "vector_policy": "required",
                    "modes": ["hir"],
                },
                "requires an O1 execution mode",
            ),
        ]
        for index, (case, message) in enumerate(mutations):
            with self.subTest(message=message):
                invalid = self.root / f"invalid-vector-target-{index}.json"
                invalid.write_text(
                    json.dumps({**document, "cases": [case]}),
                    encoding="utf-8",
                )
                result = self.run_fuzz(
                    "run",
                    "--manifest",
                    str(invalid),
                    "--out",
                    str(self.root / f"invalid-vector-target-out-{index}"),
                    "--compiler",
                    str(self.compiler),
                )
                self.assertEqual(2, result.returncode)
                self.assertIn(message, result.stderr)

    def test_required_vector_target_reaches_compiler_linker_and_qemu(self) -> None:
        source = self.write_case("vector.c", "RESULT_ZERO\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "target": "rvv10-scalable:128",
                    "qemu_vlen": "256",
                    "vector_policy": "required",
                    "modes": "o1-equivalence",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "vector-required"
        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )
        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("rvv10-scalable:128", row["target"])
        self.assertEqual("256", row["qemu_vlen"])
        self.assertEqual("required", row["vector_policy"])
        artifact = ROOT / row["artifact_dir"]
        o0_command = (artifact / "equiv.o0/run.o0.cmd").read_text(encoding="utf-8")
        o1_command = (artifact / "equiv.o1/run.o1.cmd").read_text(encoding="utf-8")
        self.assertIn("--target rvv10-scalable:128", o0_command)
        self.assertNotIn("--require-vector", o0_command)
        self.assertIn("--require-vector", o1_command)
        self.assertIn("-march=rv64gcv", (artifact / "equiv.o1/run.o1/link.cmd").read_text())
        self.assertIn(
            "-cpu rv64,v=true,vlen=256,elen=64,vext_spec=v1.0",
            (artifact / "equiv.o1/run.o1/run.cmd").read_text(),
        )
        toolchain = (out / "toolchain.txt").read_text(encoding="utf-8")
        self.assertIn("candidate_targets=rvv10-scalable:128\n", toolchain)
        self.assertIn("candidate_qemu_vlens=256\n", toolchain)

    def test_expected_vector_fallback_is_probed_without_weakening_o1(self) -> None:
        source = self.write_case("fallback.c", "/* NO_VECTOR_PLAN */\nRESULT_ZERO\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "target": "rvv10-fixed:128",
                    "qemu_vlen": "128",
                    "vector_policy": "fallback",
                    "modes": "o1-equivalence",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "vector-fallback"
        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )
        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual(
            [("vector-admission", "PASS", "none"), ("o1-equivalence", "PASS", "none")],
            [(row["mode"], row["status"], row["class"]) for row in rows],
        )
        self.assertEqual("expected-accept", rows[0]["expectation"])
        artifact = ROOT / rows[0]["artifact_dir"]
        self.assertIn(
            "--require-vector",
            (artifact / "vector-admission/asm.o1.cmd").read_text(),
        )
        self.assertNotIn(
            "--require-vector",
            (artifact / "equiv.o1/run.o1.cmd").read_text(),
        )

    def test_expected_vector_fallback_rejects_new_vectorization(self) -> None:
        source = self.write_case("not-fallback.c", "RESULT_ZERO\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "target": "rvv10-fixed:128",
                    "qemu_vlen": "128",
                    "vector_policy": "fallback",
                    "modes": "o1-equivalence",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "unexpected-vectorization"
        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )
        self.assertEqual(1, result.returncode)
        first = self.rows(out)[0]
        self.assertEqual("vector-admission", first["mode"])
        self.assertEqual("FAIL", first["status"])
        self.assertEqual("unexpected-vectorization", first["class"])

    def test_toolchain_policy_rejects_invalid_schema_and_required_version_mismatch(self) -> None:
        source = self.write_case("accept.c", "int main(void){return 0;}\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "modes": "run",
                    "expect": "accept",
                }
            ]
        )
        base = json.loads(self.toolchain_policy.read_text(encoding="utf-8"))
        invalid_policies = [
            ({**base, "unknown": True}, "unknown field(s): unknown"),
            (
                {**base, "tools": {name: value for name, value in base["tools"].items() if name != "creduce"}},
                "tool set mismatch: missing creduce",
            ),
            (
                {
                    **base,
                    "tools": {
                        **base["tools"],
                        "clang": {"version_regex": "["},
                    },
                },
                "version_regex is invalid",
            ),
        ]
        for index, (document, message) in enumerate(invalid_policies):
            with self.subTest(message=message):
                policy = self.root / f"invalid-policy-{index}.json"
                policy.write_text(json.dumps(document), encoding="utf-8")
                out = self.root / f"invalid-policy-out-{index}"
                result = self.run_fuzz(
                    "run",
                    "--manifest",
                    str(manifest),
                    "--out",
                    str(out),
                    "--compiler",
                    str(self.compiler),
                    "--toolchain-policy",
                    str(policy),
                )
                self.assertEqual(2, result.returncode)
                self.assertIn(message, result.stderr)
                self.assertFalse(out.exists())

        mismatch = {
            **base,
            "tools": {
                **base["tools"],
                "riscv64-linux-gnu-gcc": {"version_regex": "^impossible-version$"},
            },
        }
        mismatch_policy = self.root / "mismatch-policy.json"
        mismatch_policy.write_text(json.dumps(mismatch), encoding="utf-8")
        mismatch_out = self.root / "mismatch-out"
        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(mismatch_out),
            "--compiler",
            str(self.compiler),
            "--toolchain-policy",
            str(mismatch_policy),
        )

        self.assertEqual(2, result.returncode)
        self.assertIn("toolchain policy mismatch", result.stderr)
        validation = json.loads(
            (mismatch_out / "toolchain-validation.json").read_text(encoding="utf-8")
        )
        self.assertEqual("version-mismatch", validation["status"])
        self.assertTrue(validation["tools"]["riscv64-linux-gnu-gcc"]["required"])
        self.assertFalse(validation["tools"]["riscv64-linux-gnu-gcc"]["version_matches"])
        self.assertFalse((mismatch_out / "summary.tsv").exists())

    def test_expected_reject_requires_exact_mode_and_class(self) -> None:
        source = self.write_case("generic-reject.c", "FAIL\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "modes": "hir",
                    "expect": "reject",
                    "expected_class": "invalid-source",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(1, result.returncode)
        row = self.rows(out)[0]
        self.assertEqual("FAIL", row["status"])
        self.assertEqual("compile-fail", row["class"])
        self.assertEqual("invalid-source", row["expected_class"])
        self.assertEqual("unexpected-failure", row["expectation"])

    def test_missing_source_is_a_stable_harness_failure(self) -> None:
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": "fuzz/corpus/does-not-exist.c",
                    "modes": "hir",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(1, result.returncode)
        row = self.rows(out)[0]
        self.assertEqual("harness", row["mode"])
        self.assertEqual("missing-source", row["class"])
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(0, coverage["executed"])
        self.assertFalse(coverage["requirements_met"])

    def test_type_spec_path_command_and_metadata_are_reproducible(self) -> None:
        source = self.write_case("configured.c", "int main(void){return 0;}\n")
        specs = self.root / "specs"
        specs.mkdir()
        spec = specs / "aliases.json"
        spec.write_text(
            '{"schema_version":1,"aliases":[{"name":"WORD","target":"int","binding":"contextual"}]}\n',
            encoding="utf-8",
        )
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "aliases",
                    "type_spec": "specs/aliases.json",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        artifact = ROOT / row["artifact_dir"]
        snapshot = artifact / "type-spec.json"
        digest = hashlib.sha256(spec.read_bytes()).hexdigest()
        self.assertEqual(spec.read_bytes(), snapshot.read_bytes())
        self.assertEqual("aliases", row["type_features"])
        self.assertEqual(digest, row["type_spec_sha256"])
        self.assertEqual("expected-accept", row["expectation"])
        argv = shlex.split((artifact / "hir.o0.cmd").read_text(encoding="utf-8"))
        self.assertEqual("common-c", argv[argv.index("--language-profile") + 1])
        self.assertEqual("typedefs", argv[argv.index("--common-c-features") + 1])
        self.assertEqual("aliases", argv[argv.index("--type-features") + 1])
        self.assertEqual(str(snapshot.resolve()), argv[argv.index("--type-spec") + 1])
        metadata = (artifact / "case-metadata.txt").read_text(encoding="utf-8")
        self.assertIn(f"type_spec_sha256={digest}\n", metadata)
        toolchain = (out / "toolchain.txt").read_text(encoding="utf-8")
        self.assertIn("type_spec_count=1\n", toolchain)
        self.assertIn(f"type_spec_0_sha256={digest}\n", toolchain)

    def test_missing_type_spec_is_a_stable_harness_failure(self) -> None:
        source = self.write_case("configured.c", "int main(void){return 0;}\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "profile": "common-c",
                    "type_features": "aliases",
                    "type_spec": "missing.json",
                    "modes": "hir",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("missing-type-spec", row["class"])
        self.assertEqual("not-evaluated", row["expectation"])
        artifact = ROOT / row["artifact_dir"]
        self.assertIn(
            "type_spec_sha256=missing\n",
            (artifact / "case-metadata.txt").read_text(encoding="utf-8"),
        )
        self.assertIn("type spec does not exist", (artifact / "stderr.txt").read_text(encoding="utf-8"))

    def test_type_spec_expectations_distinguish_all_four_outcomes(self) -> None:
        accept = self.write_case("accept.c", "int main(void){return 0;}\n")
        valid = self.write_case("valid.json", '{"schema_version":1,"aliases":[]}\n')
        invalid = self.write_case("invalid.json", "SIMULATED_INVALID_TYPE_SPEC\n")
        rows = []
        for name, source, spec, expect in [
            ("expected-accept", accept, valid, "accept"),
            ("expected-reject", accept, invalid, "reject"),
            ("unexpected-accept", accept, valid, "reject"),
            ("unexpected-reject", accept, invalid, "accept"),
        ]:
            rows.append(
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "seed": name,
                    "profile": "common-c",
                    "type_features": "aliases",
                    "type_spec": spec.name,
                    "modes": "hir",
                    "expect": expect,
                    **({"expected_class": "invalid-type-spec"} if expect == "reject" else {}),
                }
            )
        manifest = self.write_manifest(rows)
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        results = self.rows(out)
        self.assertEqual(
            ["expected-accept", "expected-reject", "unexpected-accept", "unexpected-reject"],
            [row["expectation"] for row in results],
        )
        self.assertEqual(
            ["none", "invalid-type-spec", "unexpected-accept", "invalid-type-spec"],
            [row["class"] for row in results],
        )

    def test_type_spec_oversize_classification_uses_small_simulation(self) -> None:
        source = self.write_case("accept.c", "int main(void){return 0;}\n")
        self.write_case("oversize.json", "SIMULATED_OVERSIZE\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "profile": "common-c",
                    "type_features": "aliases",
                    "type_spec": "oversize.json",
                    "modes": "hir",
                    "expect": "reject",
                    "expected_class": "invalid-type-spec",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("expected-reject", row["expectation"])
        self.assertEqual("invalid-type-spec", row["class"])

    def test_type_spec_differential_without_plain_c_reference_fails_required_run(self) -> None:
        source = self.write_case("configured.c", "WORD main(void){return 0;}\n")
        self.write_case("aliases.json", '{"schema_version":1,"aliases":[]}\n')
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "profile": "common-c",
                    "type_features": "aliases",
                    "type_spec": "aliases.json",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("SKIP", row["status"])
        self.assertEqual("configured-source-no-reference", row["class"])
        artifact = ROOT / row["artifact_dir"]
        self.assertFalse((artifact / "gcc-o0").exists())
        self.assertIn("no equivalent ordinary-C", (artifact / "reference-policy.txt").read_text(encoding="utf-8"))

    def test_type_spec_differential_uses_explicit_plain_c_reference(self) -> None:
        self.write_fake_host_compilers()
        text = "int main(void){return 0;}\n"
        source = self.write_case("configured.c", text)
        reference = self.write_case("reference.c", text)
        self.write_case("aliases.json", '{"schema_version":1,"aliases":[]}\n')
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "type-spec",
                    "case": str(source),
                    "profile": "common-c",
                    "type_features": "aliases",
                    "type_spec": "aliases.json",
                    "reference_case": str(reference),
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("PASS", row["status"])
        artifact = ROOT / row["artifact_dir"]
        self.assertEqual(reference.read_bytes(), (artifact / "reference.c").read_bytes())
        self.assertIn("ordinary-C equivalent", (artifact / "reference-policy.txt").read_text(encoding="utf-8"))

    def test_result_directory_is_no_clobber(self) -> None:
        source = self.write_case("accept.c", "int main(void){return 0;}\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"
        self.assertEqual(
            0,
            self.run_fuzz("run", "--manifest", str(manifest), "--out", str(out), "--compiler", str(self.compiler)).returncode,
        )

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(2, result.returncode)
        self.assertIn("refusing to overwrite", result.stderr)

    def test_missing_csmith_fails_required_run_and_can_be_explicitly_skipped(self) -> None:
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "csmith",
                    "case": "",
                    "seed": "123",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"CSMITH": "definitely-missing-csmith"},
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("SKIP", rows[0]["status"])
        self.assertEqual("missing-tool", rows[0]["class"])
        self.assertIn("csmith_path=missing\n", (out / "toolchain.txt").read_text(encoding="utf-8"))
        validation = json.loads((out / "toolchain-validation.json").read_text(encoding="utf-8"))
        self.assertEqual("required-tool-missing", validation["status"])
        self.assertEqual(["csmith"], validation["missing_required_tools"])
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(0, coverage["executed"])
        self.assertFalse(coverage["requirements_met"])

        optional_out = self.root / "optional-out"
        optional = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(optional_out),
            "--compiler",
            str(self.compiler),
            "--allow-skip",
            env={"CSMITH": "definitely-missing-csmith"},
        )
        self.assertEqual(0, optional.returncode, optional.stderr)
        self.assertEqual("SKIP", self.rows(optional_out)[0]["status"])
        optional_coverage = json.loads((optional_out / "coverage.json").read_text(encoding="utf-8"))
        self.assertFalse(optional_coverage["requirements_met"])

    def test_csmith_adapter_rejects_unrecognized_generator_shape(self) -> None:
        csmith = self.write_fake_csmith(
            '#define NO_LONGLONG\n#include "csmith.h"\nint main(void){return 0;}\n'
        )
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "csmith",
                    "case": "",
                    "seed": "123",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"CSMITH": str(csmith)},
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("FAIL", rows[0]["status"])
        self.assertEqual("unsupported-generator-shape", rows[0]["class"])
        artifact = ROOT / rows[0]["artifact_dir"]
        self.assertEqual("isolated\n", (artifact / "platform.info").read_text(encoding="utf-8"))
        self.assertFalse((artifact / "gcc-o0").exists())
        self.assertFalse((ROOT / "platform.info").exists())

    def test_yarpgen_adapter_preserves_multi_file_output_model(self) -> None:
        yarpgen = self.root / "fake-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                out = Path(sys.argv[sys.argv.index("-o") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "shared.h").write_text("int f(void);\\n", encoding="utf-8")
                (out / "func.c").write_text('#include "shared.h"\\nint f(void){return 7;}\\n', encoding="utf-8")
                (out / "driver.c").write_text('#include "shared.h"\\nint main(void){return f();}\\n', encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "case": "",
                    "seed": "77",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"YARPGEN": str(yarpgen)},
        )

        self.assertEqual(0, result.returncode, result.stderr)
        artifact = Path(ROOT, self.rows(out)[0]["artifact_dir"])
        sources = (artifact / "yarpgen-sources.txt").read_text(encoding="utf-8")
        self.assertIn("driver.c", sources)
        self.assertIn("func.c", sources)
        self.assertEqual(
            '#include "shared.h"\nint main(void){return f();}\n',
            (artifact / "input.c").read_text(encoding="utf-8"),
        )

    def test_yarpgen_adapter_builds_auditable_self_contained_kernel(self) -> None:
        yarpgen = self.write_adaptable_fake_yarpgen("max((var_1), (1U))")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed": "201",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "scalar-integers",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "--std=c",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"YARPGEN": str(yarpgen)},
        )

        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("PASS", row["status"])
        artifact = ROOT / row["artifact_dir"]
        adapted = (artifact / "input.c").read_text(encoding="utf-8")
        self.assertIn("void test(void)", adapted)
        self.assertIn("starlight_yarpgen_hash(var_1);", adapted)
        self.assertIn("?", adapted)
        for forbidden in ["#include", "#define", "__typeof__", "printf", "&seed"]:
            self.assertNotIn(forbidden, adapted)
        adapter = json.loads((artifact / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual(1, adapter["checksum_calls_rewritten"])
        self.assertEqual(1, adapter["minmax_calls_rewritten"])
        generator_command = shlex.split(
            (artifact / "generator.cmd").read_text(encoding="utf-8")
        )
        for option in [
            "--inp-as-args=none",
            "--emit-align-attr=none",
            "--emit-pragmas=none",
            "--param-shuffle=false",
            "--max-array-dims=1",
        ]:
            self.assertIn(option, generator_command)

    def test_yarpgen_adapter_rejects_side_effecting_minmax_argument(self) -> None:
        yarpgen = self.write_adaptable_fake_yarpgen("max((var_1++), (1U))")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed": "201",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "scalar-integers",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "--std=c",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"YARPGEN": str(yarpgen)},
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("FAIL", row["status"])
        self.assertEqual("unsupported-generator-shape", row["class"])
        artifact = ROOT / row["artifact_dir"]
        self.assertIn(
            "may have side effects",
            (artifact / "stderr.txt").read_text(encoding="utf-8"),
        )
        self.assertFalse((artifact / "gcc-o0").exists())

    def test_yarpgen_differential_fails_helper_required_bundle_before_reference(self) -> None:
        yarpgen = self.root / "fake-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                out = Path(sys.argv[sys.argv.index("-o") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "shared.h").write_text("int f(void);\\n", encoding="utf-8")
                (out / "func.c").write_text('#include "shared.h"\\nint f(void){return 7;}\\n', encoding="utf-8")
                (out / "driver.c").write_text('#include "shared.h"\\nint main(void){return f();}\\n', encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "case": "",
                    "seed": "77",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"YARPGEN": str(yarpgen), "PATH": os.environ.get("PATH", "")},
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("FAIL", rows[0]["status"])
        self.assertEqual("unsupported-generator-shape", rows[0]["class"])
        artifact = Path(ROOT, rows[0]["artifact_dir"])
        self.assertFalse((artifact / "gcc-o0").exists())
        self.assertTrue((artifact / "unsupported-generator-shape.txt").is_file())

    def test_yarpgen_differential_passes_self_contained_single_source(self) -> None:
        self.write_fake_host_compilers()
        yarpgen = self.root / "fake-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                out = Path(sys.argv[sys.argv.index("-o") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "driver.c").write_text('int main(void){return 0;}\\n', encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "case": "",
                    "seed": "88",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("none", rows[0]["class"])
        artifact = Path(ROOT, rows[0]["artifact_dir"])
        self.assertTrue((artifact / "gcc-o0" / "completion.json").is_file())
        self.assertTrue((artifact / "gcc-o2" / "completion.json").is_file())
        self.assertTrue((artifact / "clang-o0" / "completion.json").is_file())
        self.assertTrue((artifact / "clang-o2" / "completion.json").is_file())
        self.assertTrue((artifact / "starlight-o0" / "run.o0" / "completion.json").is_file())
        self.assertTrue((artifact / "starlight-o1" / "run.o1" / "completion.json").is_file())
        self.assertTrue((artifact / "sanitizer-gcc-o0" / "completion.json").is_file())
        self.assertTrue((artifact / "sanitizer-clang-o2" / "completion.json").is_file())

    def test_yarpgen_single_self_contained_source_runs_differential(self) -> None:
        self.write_fake_host_compilers()
        yarpgen = self.root / "fake-yarpgen.py"
        yarpgen.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                out = Path(sys.argv[sys.argv.index("-o") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "driver.c").write_text("int main(void){return 0;}\\n", encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        yarpgen.chmod(0o755)
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "case": "",
                    "seed": "78",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("none", rows[0]["class"])
        artifact = Path(ROOT, rows[0]["artifact_dir"])
        self.assertTrue((artifact / "gcc-o0").is_dir())
        self.assertTrue((artifact / "gcc-o2").is_dir())
        self.assertTrue((artifact / "clang-o0").is_dir())
        self.assertTrue((artifact / "clang-o2").is_dir())
        self.assertTrue((artifact / "starlight-o0").is_dir())
        self.assertTrue((artifact / "starlight-o1").is_dir())

    def test_generated_oracle_inconclusive_budget_is_bounded_by_execution_quota(self) -> None:
        self.write_fake_host_compilers()
        yarpgen = self.write_seeded_fake_yarpgen(
            {
                "1": "ORACLE_TIMEOUT",
                "2": "UB_SANITIZER",
                "3": "HOST_DISAGREE",
            }
        )
        manifest = self.write_manifest(
            [
                {
                    "id": "oracle-budget",
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed_range": {"start": 1, "count": 4},
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ],
            minimum_executed=1,
            maximum_inconclusive=3,
            bucket_minimum_executed={"yarpgen": 1},
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            "--timeout",
            "1",
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual(
            ["oracle-timeout", "oracle-undefined-behavior", "oracle-inconclusive", "none"],
            [row["class"] for row in rows],
        )
        self.assertEqual(["SKIP", "SKIP", "SKIP", "PASS"], [row["status"] for row in rows])
        self.assertEqual(
            ["oracle-inconclusive", "oracle-inconclusive", "oracle-inconclusive", "expected-accept"],
            [row["expectation"] for row in rows],
        )
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(1, coverage["executed"])
        self.assertEqual(3, coverage["inconclusive"])
        self.assertEqual(3, coverage["maximum_inconclusive"])
        self.assertEqual(1, coverage["passed"])
        self.assertEqual(0, coverage["failed"])
        self.assertTrue(coverage["requirements_met"])
        self.assertEqual(3, coverage["buckets"][0]["inconclusive"])

        over_budget_manifest = self.root / "over-budget.json"
        over_budget = json.loads(manifest.read_text(encoding="utf-8"))
        over_budget["requirements"]["maximum_inconclusive"] = 2
        over_budget_manifest.write_text(json.dumps(over_budget), encoding="utf-8")
        over_budget_out = self.root / "over-budget-out"
        over_budget_result = self.run_fuzz(
            "run",
            "--manifest",
            str(over_budget_manifest),
            "--out",
            str(over_budget_out),
            "--compiler",
            str(self.compiler),
            "--timeout",
            "1",
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(1, over_budget_result.returncode, over_budget_result.stderr)
        over_budget_coverage = json.loads(
            (over_budget_out / "coverage.json").read_text(encoding="utf-8")
        )
        self.assertEqual(3, over_budget_coverage["inconclusive"])
        self.assertEqual(0, over_budget_coverage["failed"])
        self.assertFalse(over_budget_coverage["requirements_met"])

    def test_candidate_timeout_cannot_consume_oracle_inconclusive_budget(self) -> None:
        self.write_fake_host_compilers()
        yarpgen = self.write_seeded_fake_yarpgen({"1": "SLEEP"})
        manifest = self.write_manifest(
            [
                {
                    "id": "candidate-timeout",
                    "stage": "nightly",
                    "generator": "yarpgen",
                    "seed_range": {"start": 1, "count": 2},
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ],
            minimum_executed=1,
            maximum_inconclusive=1,
            bucket_minimum_executed={"yarpgen": 1},
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            "--timeout",
            "1",
            env=self.tool_env({"YARPGEN": str(yarpgen)}),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual(["FAIL", "PASS"], [row["status"] for row in rows])
        self.assertEqual(["timeout", "none"], [row["class"] for row in rows])
        coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(2, coverage["executed"])
        self.assertEqual(0, coverage["inconclusive"])
        self.assertEqual(1, coverage["failed"])
        self.assertTrue(coverage["requirements_met"])

    def test_csmith_adapter_runs_same_kernel_and_runtime_across_oracles(self) -> None:
        self.write_fake_host_compilers()
        csmith = self.write_fake_csmith(
            textwrap.dedent(
                """\
                /*
                 * Options: --seed 123 --no-argc
                 */
                #define NO_LONGLONG
                #include "csmith.h"
                static uint32_t g_1 = 1U;
                static uint32_t func_1(void) {
                    return safe_add_func_uint32_t_u_u(g_1, 2U);
                }
                int main(void) {
                    int print_hash_value = 0;
                    platform_main_begin();
                    crc32_gentab();
                    g_1 = func_1();
                    transparent_crc(g_1, "g_1", print_hash_value);
                    platform_main_end(crc32_context ^ 0xFFFFFFFFUL, print_hash_value);
                    return 0;
                }
                """
            )
        )
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "csmith",
                    "case": "",
                    "seed": "123",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "scalar-integers",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"CSMITH": str(csmith)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("none", rows[0]["class"])
        artifact = Path(ROOT, rows[0]["artifact_dir"])
        adapted = (artifact / "adapted.c").read_text(encoding="utf-8")
        self.assertIn("typedef signed char int8_t;", adapted)
        self.assertIn("uint32_t safe_add_func_uint32_t_u_u", adapted)
        self.assertNotIn("#include", adapted)
        self.assertNotIn("platform_main_", adapted)
        self.assertNotIn("transparent_crc", adapted)
        self.assertNotIn("static uint32_t g_1", adapted)
        report = json.loads((artifact / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual("csmith-2.3.0-scalar-v1", report["adapter"])
        self.assertEqual(2, report["top_level_static_removed"])
        self.assertEqual(1, report["checksum_calls_rewritten"])
        self.assertEqual(
            ["safe_add_func_uint32_t_u_u"],
            report["safe_math_wrappers"],
        )
        generator_command = shlex.split(
            (artifact / "generator.cmd").read_text(encoding="utf-8")
        )
        self.assertEqual("123", generator_command[generator_command.index("--seed") + 1])
        self.assertIn("--no-pointers", generator_command)
        self.assertIn("--no-consts", generator_command)
        self.assertIn("--concise", generator_command)
        for directory in [
            "gcc-o0",
            "gcc-o2",
            "clang-o0",
            "clang-o2",
            "sanitizer-gcc-o0",
            "sanitizer-gcc-o2",
            "sanitizer-clang-o0",
            "sanitizer-clang-o2",
        ]:
            self.assertTrue((artifact / directory / "completion.json").is_file())
            link_command = (artifact / directory / "link.cmd").read_text(encoding="utf-8")
            self.assertIn("csmith-2.3.0.c", link_command)
            self.assertIn("rv64-csmith-completion.S", link_command)
        toolchain = (out / "toolchain.txt").read_text(encoding="utf-8")
        self.assertIn("csmith_runtime_sha256=", toolchain)
        self.assertIn("csmith_completion_harness_sha256=", toolchain)

    def test_csmith_adapter_accepts_a_program_without_checksum_variables(self) -> None:
        self.write_fake_host_compilers()
        csmith = self.write_fake_csmith(
            textwrap.dedent(
                """\
                // Options: --seed 130 --no-argc
                #define NO_LONGLONG
                #include "csmith.h"
                static uint8_t func_1(void) {
                    uint32_t local = 0x85F70AD6U;
                    return local;
                }
                int main(void) {
                    int print_hash_value = 0;
                    platform_main_begin();
                    crc32_gentab();
                    func_1();
                    platform_main_end(crc32_context ^ 0xFFFFFFFFUL, print_hash_value);
                    return 0;
                }
                """
            )
        )
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "csmith",
                    "seed": "130",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "scalar-integers",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"CSMITH": str(csmith)}),
        )

        self.assertEqual(0, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("PASS", row["status"])
        artifact = ROOT / row["artifact_dir"]
        report = json.loads((artifact / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual(0, report["checksum_calls_rewritten"])
        adapted = (artifact / "adapted.c").read_text(encoding="utf-8")
        self.assertIn("starlight_csmith_begin();", adapted)
        self.assertNotIn("platform_main_end", adapted)

    def test_csmith_adapter_fails_closed_on_unsupported_constructs(self) -> None:
        base = textwrap.dedent(
            """\
            /*
             * Options: --seed 123 --no-argc
             */
            #define NO_LONGLONG
            #include "csmith.h"
            static uint32_t g_1 = 1U;
            REPLACEMENT
            int main(void) {
                int print_hash_value = 0;
                platform_main_begin();
                crc32_gentab();
                transparent_crc(g_1, "g_1", print_hash_value);
                platform_main_end(crc32_context ^ 0xFFFFFFFFUL, print_hash_value);
                return 0;
            }
            """
        )
        mutations = [
            (
                base.replace("#define NO_LONGLONG", "#define NO_LONGLONG\n#define EXTRA 1").replace(
                    "REPLACEMENT", ""
                ),
                "directive",
            ),
            (
                base.replace(
                    "REPLACEMENT",
                    "uint32_t func_1(void) { static uint32_t local = 1U; return local; }",
                ),
                "block-static",
            ),
            (
                base.replace(
                    "REPLACEMENT",
                    "uint32_t func_1(void) { return safe_unknown_func_uint32_t_u(g_1); }",
                ),
                "safe-wrapper",
            ),
            (
                base.replace("static uint32_t g_1", "static const uint32_t g_1").replace(
                    "REPLACEMENT", ""
                ),
                "const-qualifier",
            ),
        ]
        for index, (source, label) in enumerate(mutations):
            with self.subTest(label=label):
                csmith = self.write_fake_csmith(source)
                manifest = self.write_manifest(
                    [
                        {
                            "stage": "nightly",
                            "generator": "csmith",
                            "seed": "123",
                            "profile": "common-c",
                            "features": "typedefs",
                            "type_features": "scalar-integers",
                            "modes": "differential",
                            "expect": "accept",
                        }
                    ]
                )
                out = self.root / f"unsupported-csmith-{index}"
                result = self.run_fuzz(
                    "run",
                    "--manifest",
                    str(manifest),
                    "--out",
                    str(out),
                    "--compiler",
                    str(self.compiler),
                    env={"CSMITH": str(csmith)},
                )
                self.assertEqual(1, result.returncode, result.stderr)
                row = self.rows(out)[0]
                self.assertEqual("FAIL", row["status"])
                self.assertEqual("unsupported-generator-shape", row["class"])
                artifact = ROOT / row["artifact_dir"]
                self.assertFalse((artifact / "gcc-o0").exists())

    def test_timeout_is_classified_as_timeout(self) -> None:
        source = self.write_case("sleep.c", "SLEEP\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            "--timeout",
            "0.1",
        )

        self.assertEqual(1, result.returncode)
        rows = self.rows(out)
        self.assertEqual("FAIL", rows[0]["status"])
        self.assertEqual("timeout", rows[0]["class"])

    def test_compiler_crash_is_classified_as_compiler_crash(self) -> None:
        source = self.write_case("crash.c", "CRASH\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz("run", "--manifest", str(manifest), "--out", str(out), "--compiler", str(self.compiler))

        self.assertEqual(1, result.returncode)
        self.assertEqual("compiler-crash", self.rows(out)[0]["class"])

    def test_expected_reject_does_not_mask_crash_verifier_or_timeout(self) -> None:
        cases = [
            (self.write_case("crash.c", "CRASH\n"), "compiler-crash"),
            (self.write_case("verify.c", "VERIFY\n"), "verifier-fail"),
            (self.write_case("sleep.c", "SLEEP\n"), "timeout"),
        ]
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "hir",
                    "expect": "reject",
                }
                for source, _ in cases
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            "--timeout",
            "0.1",
        )

        self.assertEqual(1, result.returncode)
        rows = self.rows(out)
        self.assertEqual([failure_class for _, failure_class in cases], [row["class"] for row in rows])
        self.assertEqual(["FAIL", "FAIL", "FAIL"], [row["status"] for row in rows])
        self.assertEqual(
            ["unexpected-failure", "unexpected-failure", "unexpected-failure"],
            [row["expectation"] for row in rows],
        )

    def test_expected_reject_does_not_mask_differential_miscompile(self) -> None:
        self.write_fake_host_compilers()
        source = self.write_case("miscompile.c", "O1_DIFF\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "reject",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode)
        row = self.rows(out)[0]
        self.assertEqual("FAIL", row["status"])
        self.assertEqual("miscompile", row["class"])
        self.assertEqual("unexpected-failure", row["expectation"])

    def test_expected_unsupported_syntax_reject_is_stable(self) -> None:
        source = self.write_case("unsupported.c", "UNSUPPORTED\n")
        unsupported_compiler = self.root / "unsupported-compiler.py"
        unsupported_compiler.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                print("requires --language-profile common-c", file=sys.stderr)
                sys.exit(1)
                """
            ),
            encoding="utf-8",
        )
        unsupported_compiler.chmod(0o755)
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "seed": "",
                    "profile": "sysy2022",
                    "features": "",
                    "modes": "hir",
                    "expect": "reject",
                    "expected_class": "unsupported-syntax",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz("run", "--manifest", str(manifest), "--out", str(out), "--compiler", str(unsupported_compiler))

        self.assertEqual(0, result.returncode, result.stderr)
        rows = self.rows(out)
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("unsupported-syntax", rows[0]["class"])

    def test_o1_equivalence_compares_completion_records(self) -> None:
        same_nonzero = self.write_case("same_nonzero.c", "EXIT7\n")
        mismatch = self.write_case("mismatch.c", "O1_DIFF\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(same_nonzero),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "o1-equivalence",
                    "expect": "accept",
                    "options": "",
                },
                {
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(mismatch),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "o1-equivalence",
                    "expect": "accept",
                    "options": "",
                },
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode)
        rows = self.rows(out)
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("FAIL", rows[1]["status"])
        self.assertEqual("miscompile", rows[1]["class"])

    def test_run_requires_a_complete_valid_runtime_record(self) -> None:
        cases = [
            ("result-zero", "RESULT_ZERO", "PASS", "none"),
            ("result-negative", "RESULT_NEGATIVE", "PASS", "none"),
            ("result-u64", "RESULT_U64", "PASS", "none"),
            ("bad-magic", "BAD_MAGIC", "FAIL", "invalid-completion"),
            ("bad-version", "BAD_VERSION", "FAIL", "invalid-completion"),
            ("bad-flags", "BAD_FLAGS", "FAIL", "invalid-completion"),
            ("bad-padding", "BAD_PADDING", "FAIL", "invalid-completion"),
            ("bad-checksum", "BAD_CHECKSUM", "FAIL", "invalid-completion"),
            ("bad-marker", "BAD_MARKER", "FAIL", "invalid-completion"),
            ("truncated", "TRUNCATED_RECORD", "FAIL", "invalid-completion"),
            ("extra", "EXTRA_RECORD", "FAIL", "invalid-completion"),
            ("stderr", "RUNTIME_STDERR", "FAIL", "invalid-completion"),
            ("nonzero", "RUNTIME_NONZERO", "FAIL", "runtime-nonzero"),
            ("crash", "RUNTIME_SIGNAL", "FAIL", "runtime-crash"),
        ]
        manifest_rows = []
        for case_id, marker, _, _ in cases:
            source = self.write_case(f"{case_id}.c", marker + "\n")
            manifest_rows.append(
                {
                    "id": case_id,
                    "stage": "pr",
                    "generator": "corpus",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "run",
                    "expect": "accept",
                }
            )
        manifest = self.write_manifest(manifest_rows)
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = {row["case_id"]: row for row in self.rows(out)}
        self.assertEqual(len(cases), len(rows))
        for case_id, _, status, failure_class in cases:
            with self.subTest(case_id=case_id):
                self.assertEqual(status, rows[case_id]["status"])
                self.assertEqual(failure_class, rows[case_id]["class"])

        zero_artifact = ROOT / rows["result-zero"]["artifact_dir"] / "run.o0"
        negative_artifact = ROOT / rows["result-negative"]["artifact_dir"] / "run.o0"
        u64_artifact = ROOT / rows["result-u64"]["artifact_dir"] / "run.o0"
        self.assertEqual(40, len((zero_artifact / "stdout.txt").read_bytes()))
        self.assertEqual(
            0,
            json.loads((zero_artifact / "completion.json").read_text(encoding="utf-8"))[
                "result_i32"
            ],
        )
        self.assertEqual(
            -1,
            json.loads((negative_artifact / "completion.json").read_text(encoding="utf-8"))[
                "result_i32"
            ],
        )
        self.assertEqual(
            0xFEDCBA9876543210,
            json.loads((u64_artifact / "completion.json").read_text(encoding="utf-8"))[
                "result_u64"
            ],
        )
        invalid_artifact = ROOT / rows["bad-checksum"]["artifact_dir"] / "run.o0"
        self.assertIn(
            "completion checksum mismatch",
            (invalid_artifact / "completion-error.txt").read_text(encoding="utf-8"),
        )

    def test_differential_filters_invalid_or_disagreeing_reference_programs(self) -> None:
        self.write_fake_host_compilers()
        invalid = self.write_case("invalid.c", "INVALID\n")
        disagree = self.write_case("disagree.c", "HOST_DISAGREE\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "manual",
                    "case": str(invalid),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                },
                {
                    "stage": "nightly",
                    "generator": "manual",
                    "case": str(disagree),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "differential",
                    "expect": "accept",
                    "options": "",
                },
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode)
        rows = self.rows(out)
        self.assertEqual(["SKIP", "SKIP"], [row["status"] for row in rows])
        self.assertEqual(["oracle-reject", "oracle-inconclusive"], [row["class"] for row in rows])

    def test_differential_filters_sanitizer_traps_before_using_an_oracle(self) -> None:
        self.write_fake_host_compilers()
        source = self.write_case("undefined.c", "UB_SANITIZER\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "manual",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("SKIP", row["status"])
        self.assertEqual("oracle-undefined-behavior", row["class"])
        artifact = ROOT / row["artifact_dir"]
        command = (artifact / "sanitizer-gcc-o0" / "compile.cmd").read_text(
            encoding="utf-8"
        )
        self.assertIn("-fsanitize=undefined", command)
        self.assertIn("-fsanitize-undefined-trap-on-error", command)
        self.assertIn("-ffreestanding", command)
        self.assertIn("-fno-stack-protector", command)
        self.assertFalse((artifact / "gcc-o0").exists())

    def test_differential_requires_both_reference_compilers(self) -> None:
        self.write_fake_host_compilers()
        source = self.write_case("requires-both.c", "int main(void){return 0;}\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "manual",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env({"HOST_CLANG": "definitely-missing-clang"}),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("SKIP", row["status"])
        self.assertEqual("missing-tool", row["class"])

    def test_reference_comparison_preserves_non_utf8_bytes(self) -> None:
        self.write_fake_host_compilers()
        source = self.write_case("raw-output.c", "RAW_REFERENCE\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "nightly",
                    "generator": "manual",
                    "case": str(source),
                    "profile": "common-c",
                    "modes": "differential",
                    "expect": "accept",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env=self.tool_env(),
        )

        self.assertEqual(1, result.returncode, result.stderr)
        row = self.rows(out)[0]
        self.assertEqual("SKIP", row["status"])
        self.assertEqual("oracle-inconclusive", row["class"])
        artifact = ROOT / row["artifact_dir"]
        diagnostic = (artifact / "reference-gcc-o0-vs-clang-o0.diff").read_text(
            encoding="utf-8"
        )
        self.assertIn("binary output mismatch\n", diagnostic)
        self.assertIn("first_difference=16\n", diagnostic)
        self.assertIn("left_hex=0100000000000000ffffffff00000000", diagnostic)
        self.assertIn("right_hex=0100000000000000fefefefe00000000", diagnostic)

    def test_predicate_succeeds_only_when_failure_class_reproduces(self) -> None:
        source = self.write_case("verify.c", "VERIFY\n")
        artifact = self.root / "predicate-artifacts"

        matched = self.run_fuzz(
            "predicate",
            "--input",
            str(source),
            "--failure-class",
            "verifier-fail",
            "--compiler",
            str(self.compiler),
            "--artifact",
            str(artifact),
        )
        missed = self.run_fuzz(
            "predicate",
            "--input",
            str(source),
            "--failure-class",
            "miscompile",
            "--compiler",
            str(self.compiler),
        )

        self.assertEqual(0, matched.returncode, matched.stderr)
        self.assertNotEqual(0, missed.returncode)
        self.assertIn("wanted=verifier-fail", (artifact / "predicate.txt").read_text(encoding="utf-8"))

    def test_creduce_predicate_records_profile_features_and_compiler(self) -> None:
        creduce = self.root / "fake-creduce.py"
        marker = self.root / "creduce-marker.txt"
        creduce.write_text(
            textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                import shutil
                import subprocess
                import sys
                import tempfile
                from pathlib import Path

                predicate = Path(sys.argv[1])
                source = Path(sys.argv[2])
                text = predicate.read_text(encoding="utf-8")
                required = [
                    "--profile common-c",
                    "--features typedefs",
                    "--type-features aliases",
                    '--type-spec "$script_dir/type-spec.json"',
                    "--compiler {self.compiler.resolve()}",
                    "--timeout 20.0",
                ]
                if not all(item in text for item in required):
                    sys.exit(3)
                Path({str(marker)!r}).write_text(text, encoding="utf-8")
                with tempfile.TemporaryDirectory(prefix="fake-creduce-") as temp:
                    copied = Path(temp) / source.name
                    shutil.copy2(source, copied)
                    completed = subprocess.run([str(predicate)], cwd=temp, check=False)
                sys.exit(completed.returncode)
                """
            ),
            encoding="utf-8",
        )
        creduce.chmod(0o755)
        source = self.write_case("failing.c", "FAIL\n")
        type_spec = self.write_case(
            "reducer-types.json",
            '{"schema_version":1,"aliases":[{"name":"WORD","target":"int","binding":"contextual"}]}\n',
        )
        manifest = self.write_manifest(
            [
                {
                    "stage": "weekly",
                    "generator": "manual",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "typedefs",
                    "type_features": "aliases",
                    "type_spec": type_spec.name,
                    "modes": "hir,reduce",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"CREDUCE": str(creduce)},
        )

        self.assertEqual(1, result.returncode)
        self.assertTrue(marker.is_file())
        rows = self.rows(out)
        self.assertEqual("FAIL", rows[0]["status"])
        self.assertEqual("PASS", rows[1]["status"])
        self.assertEqual("reduce", rows[1]["mode"])
        artifact = ROOT / rows[0]["artifact_dir"]
        self.assertEqual(type_spec.read_bytes(), (artifact / "type-spec.json").read_bytes())
        predicate_text = marker.read_text(encoding="utf-8")
        self.assertNotIn(str(type_spec.resolve()), predicate_text)

    def test_reducer_smoke_passes_only_after_real_predicate_backed_reduction(self) -> None:
        creduce = self.root / "fake-creduce.py"
        marker = self.root / "reducer-smoke-marker.txt"
        creduce.write_text(
            textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                import shutil
                import subprocess
                import sys
                import tempfile
                from pathlib import Path

                predicate = Path(sys.argv[1]).resolve()
                source = Path(sys.argv[2]).resolve()
                with tempfile.TemporaryDirectory(dir=source.parent) as temp:
                    temp_source = Path(temp) / source.name
                    shutil.copy2(source, temp_source)
                    completed = subprocess.run([str(predicate)], cwd=temp, check=False)
                if completed.returncode != 0:
                    sys.exit(completed.returncode)
                Path({str(marker)!r}).write_text("predicate preserved failure\\n", encoding="utf-8")
                sys.exit(0)
                """
            ),
            encoding="utf-8",
        )
        creduce.chmod(0o755)
        source = self.write_case("reducer_smoke.c", "typedef int I;\nint main(){ I value = 1; return value; }\n")
        manifest = self.write_manifest(
            [
                {
                    "stage": "weekly",
                    "generator": "manual",
                    "case": str(source),
                    "seed": "",
                    "profile": "common-c",
                    "features": "",
                    "modes": "hir,reduce,reducer-smoke",
                    "expect": "accept",
                    "options": "",
                }
            ]
        )
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"CREDUCE": str(creduce)},
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertTrue(marker.is_file())
        rows = self.rows(out)
        self.assertEqual(1, len(rows))
        self.assertEqual("reducer-smoke", rows[0]["mode"])
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("unsupported-syntax", rows[0]["class"])

    def test_weekly_manifest_contains_deterministic_reducer_smoke(self) -> None:
        manifest = ROOT / "fuzz" / "manifests" / "weekly.json"
        rows = json.loads(manifest.read_text(encoding="utf-8"))["cases"]

        self.assertTrue(
            any(
                row["generator"] == "manual"
                and "reducer-smoke" in row["modes"]
                and row["expect"] == "accept"
                for row in rows
            ),
            "weekly manifest must include a deterministic reducer-smoke failure",
        )

    def test_checked_in_generated_lanes_lock_seed_volume_and_execution_quotas(self) -> None:
        nightly = json.loads(
            (ROOT / "fuzz" / "manifests" / "nightly.json").read_text(encoding="utf-8")
        )
        weekly = json.loads(
            (ROOT / "fuzz" / "manifests" / "weekly.json").read_text(encoding="utf-8")
        )

        self.assertEqual(2, nightly["schema_version"])
        self.assertEqual(220, nightly["requirements"]["minimum_cases"])
        self.assertEqual(200, nightly["requirements"]["minimum_executed"])
        self.assertEqual(20, nightly["requirements"]["maximum_inconclusive"])
        nightly_by_generator = {row["generator"]: row for row in nightly["cases"]}
        self.assertEqual({"start": 101, "count": 120}, nightly_by_generator["csmith"]["seed_range"])
        self.assertEqual(
            {"start": 201, "count": 100}, nightly_by_generator["yarpgen"]["seed_range"]
        )
        self.assertEqual(["typedefs"], nightly_by_generator["yarpgen"]["features"])
        self.assertEqual(
            ["scalar-integers"], nightly_by_generator["yarpgen"]["type_features"]
        )
        self.assertEqual(
            {"csmith": 100, "yarpgen": 100},
            {
                row["name"]: row["minimum_executed"]
                for row in nightly["requirements"]["buckets"]
            },
        )

        self.assertEqual(2, weekly["schema_version"])
        self.assertEqual(2402, weekly["requirements"]["minimum_cases"])
        self.assertEqual(2002, weekly["requirements"]["minimum_executed"])
        self.assertEqual(400, weekly["requirements"]["maximum_inconclusive"])
        weekly_by_generator = {row["generator"]: row for row in weekly["cases"]}
        self.assertEqual(
            {"start": 1001, "count": 1200}, weekly_by_generator["csmith"]["seed_range"]
        )
        self.assertEqual(
            {"start": 1001, "count": 1200}, weekly_by_generator["yarpgen"]["seed_range"]
        )
        self.assertIn("reduce", weekly_by_generator["csmith"]["modes"])
        self.assertIn("reduce", weekly_by_generator["yarpgen"]["modes"])
        self.assertEqual(
            {"csmith": 1000, "yarpgen": 1000, "reducer": 2},
            {
                row["name"]: row["minimum_executed"]
                for row in weekly["requirements"]["buckets"]
            },
        )

    def test_pr_manifest_covers_type_spec_validation_gates_and_namespaces(self) -> None:
        manifest = ROOT / "fuzz" / "manifests" / "pr.json"
        rows = json.loads(manifest.read_text(encoding="utf-8"))["cases"]

        type_spec_rows = [row for row in rows if row["generator"] == "type-spec"]
        invalid_specs = {
            Path(row.get("type_spec", "")).name
            for row in type_spec_rows
            if "/invalid/" in row.get("type_spec", "")
        }
        self.assertEqual(
            {
                "unknown-version.json",
                "unknown-field.json",
                "duplicate-json-field.json",
                "missing-schema-version.json",
                "missing-alias-binding.json",
                "invalid-identifier.json",
                "keyword-alias.json",
                "duplicate-alias.json",
            },
            invalid_specs,
        )
        cases = {Path(row["case"]).name for row in type_spec_rows}
        self.assertTrue(
            {
                "contextual-namespaces.c",
                "contextual-shadow-is-not-a-type.c",
                "reserved-shadow.c",
                "reserved-parameter.c",
                "reserved-tag.c",
                "reserved-member.c",
            }.issubset(cases)
        )
        gate_shapes = {
            (
                row["profile"],
                ",".join(row.get("type_features", [])),
                bool(row.get("type_spec")),
                row["expect"],
            )
            for row in type_spec_rows
            if Path(row["case"]).name == "probe.c"
        }
        self.assertTrue(
            {
                ("common-c", "", True, "reject"),
                ("sysy2022", "aliases", True, "reject"),
                ("sysy2022", "", True, "reject"),
                ("common-c", "aliases", False, "accept"),
                ("sysy2022", "aliases", False, "reject"),
            }.issubset(gate_shapes)
        )
        differential_rows = [row for row in type_spec_rows if "differential" in row["modes"]]
        self.assertTrue(differential_rows)
        self.assertTrue(all(row.get("reference_case") for row in differential_rows))

    def test_pr_manifest_locks_scalar_and_rvv_semantic_coverage(self) -> None:
        manifest = json.loads(
            (ROOT / "fuzz" / "manifests" / "pr.json").read_text(encoding="utf-8")
        )
        rows = manifest["cases"]
        by_bucket = {
            name: [row for row in rows if row["bucket"] == name]
            for name in {row["bucket"] for row in rows}
        }

        self.assertEqual(70, manifest["requirements"]["minimum_cases"])
        self.assertEqual(28, len(by_bucket["scalar-semantics"]))
        self.assertEqual(8, len(by_bucket["rvv-required"]))
        self.assertEqual(4, len(by_bucket["rvv-fallback"]))
        self.assertTrue(
            all("differential" in row["modes"] for row in by_bucket["scalar-semantics"])
        )
        self.assertTrue(
            all(row["vector_policy"] == "required" for row in by_bucket["rvv-required"])
        )
        self.assertTrue(
            all(row["vector_policy"] == "fallback" for row in by_bucket["rvv-fallback"])
        )
        self.assertEqual(
            {128, 256},
            {row["qemu_vlen"] for row in by_bucket["rvv-required"]},
        )

    def test_checked_in_weekly_manifest_fails_when_required_tools_are_missing(self) -> None:
        manifest = self.write_checked_weekly_smoke_manifest()
        out = self.root / "out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(self.compiler),
            env={"CSMITH": "definitely-missing-csmith", "CREDUCE": "definitely-missing-creduce"},
        )

        self.assertEqual(1, result.returncode, result.stderr)
        rows = self.rows(out)
        reducer_rows = [row for row in rows if row["mode"] == "reducer-smoke"]
        self.assertEqual(1, len(reducer_rows))
        self.assertEqual("SKIP", reducer_rows[0]["status"])
        self.assertEqual("missing-tool", reducer_rows[0]["class"])

    def test_checked_in_weekly_manifest_parses_missing_optional_cells(self) -> None:
        manifest = self.write_checked_weekly_smoke_manifest()
        compiler = self.root / "weekly-compiler.py"
        compiler.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env python3
                import sys
                from pathlib import Path

                source = Path(sys.argv[1])
                output = Path(sys.argv[sys.argv.index("-o") + 1])
                text = source.read_text(encoding="utf-8")
                if "case 1:" in text:
                    print("duplicate case value 1", file=sys.stderr)
                    sys.exit(1)
                if "typedef int I" in text:
                    print("synthetic compile failure", file=sys.stderr)
                    sys.exit(1)
                output.write_text(text, encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        compiler.chmod(0o755)
        creduce = self.root / "fake-creduce.py"
        creduce.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        creduce.chmod(0o755)
        out = self.root / "weekly-out"

        result = self.run_fuzz(
            "run",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--compiler",
            str(compiler),
            "--allow-skip",
            env={"CSMITH": "definitely-missing-csmith", "CREDUCE": str(creduce)},
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        rows = self.rows(out)
        self.assertEqual(["generate", "hir", "reducer-smoke"], [row["mode"] for row in rows])
        self.assertEqual("PASS", rows[-1]["status"])


if __name__ == "__main__":
    unittest.main()
