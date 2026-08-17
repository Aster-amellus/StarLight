from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import math
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "perf-dashboard.py"
SPEC = importlib.util.spec_from_file_location("perf_dashboard", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
dashboard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = dashboard
SPEC.loader.exec_module(dashboard)


SUMMARY_HEADER = (
    "case\tstatus\tgcc_sec\tstarlight_sec\tgcc_spread_pct\t"
    "starlight_spread_pct\tscore\tgcc_asm\tstarlight_asm\tdiff\n"
)

T3_SENTINEL_CASES = (
    "03_sort1",
    "huffman-01",
    "knapsack_naive-1",
    "many_mat_cal-1",
    "01_mm2",
    "conv2d-1",
    "transpose2",
    "crypto-1",
)


class BootstrapDiffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def make_result(
        self,
        name: str,
        scores: dict[str, float],
        *,
        batches: dict[str, tuple[list[float], list[float]]] | None = None,
        runs: int = 5,
        iterations: int = 3,
        spread: float = 0.0,
        compile_ns: dict[str, int] | None = None,
        protocol_overrides: dict[str, str] | None = None,
    ) -> Path:
        result = self.root / name
        result.mkdir()
        summary = result / "summary.tsv"
        lines = [SUMMARY_HEADER]
        for case, score in scores.items():
            gcc_dir = result / case / "gcc"
            star_dir = result / case / "starlight"
            gcc_dir.mkdir(parents=True)
            star_dir.mkdir(parents=True)
            gcc_asm = Path(case) / "gcc" / f"{case}.gcc.s"
            star_asm = Path(case) / "starlight" / f"{case}.starlight.s"
            (result / gcc_asm).write_text(".text\n", encoding="utf-8")
            (result / star_asm).write_text(".text\n", encoding="utf-8")
            gcc_values, star_values = (batches or {}).get(
                case, ([score / 100.0] * runs, [1.0] * runs)
            )
            for path, values in (
                (gcc_dir / "time.times.tsv", gcc_values),
                (star_dir / "time.times.tsv", star_values),
            ):
                path.write_text(
                    "".join(
                        f"{index}\t{value:.12f}\t{int(value * 1_000_000_000)}\t0\n"
                        for index, value in enumerate(values, 1)
                    ),
                    encoding="utf-8",
                )
            lines.append(
                f"{case}\tPASS\t{score / 100:.12f}\t1.000000000\t{spread:.6f}\t"
                f"{spread:.6f}\t{score:.12f}\t{gcc_asm}\t{star_asm}\t{case}/diff.txt\n"
            )
        lines.append("AVERAGE\tSCORED_ONLY\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n")
        summary.write_text("".join(lines), encoding="utf-8")

        compile_values = compile_ns or {case: 10_000_000 for case in scores}
        (result / "compile-times.tsv").write_text(
            "case\tstatus\telapsed_ns\telapsed_sec\n"
            + "".join(
                f"{case}\tPASS\t{value}\t{value / 1_000_000_000:.9f}\n"
                for case, value in compile_values.items()
            ),
            encoding="utf-8",
        )
        protocol = {
            "git_head": "deadbeef",
            "git_status_short": "clean",
            "compiler_path": str(result / "compiler.bin"),
            "compiler_sha256": "compiler-" + name,
            "rust_version": "rustc 1.85.0",
            "riscv_gcc_path": "/toolchain/riscv64-linux-gnu-gcc",
            "riscv_gcc_version": "gcc 13.2",
            "riscv_gcc_sha256": "gcc-digest",
            "qemu_path": "/usr/bin/qemu-riscv64",
            "qemu_version": "qemu 8.2",
            "qemu_sha256": "qemu-digest",
            "runtime_archive_path": "/w/compiler2025-main/libsysy_riscv.a",
            "runtime_archive_sha256": "runtime-digest",
            "docker_image_id": "sha256:image",
            "march": "rv64gc",
            "mabi": "lp64d",
            "starlight_opt": "-O1",
            "gcc_opt": "-O3",
            "cases_dir": "/w/Test_Cases/performance",
            "bench_profile": "full",
            "bench_case_filter": " ".join(scores),
            "bench_skip_cases": "",
            "runs": str(runs),
            "bench_iterations": str(iterations),
            "bench_warmup_runs": "1",
            "bench_time_source": "wall",
            "bench_time_mode": "median",
            "bench_output_oracle": "auto",
            "timeout": "60s",
            "score_precision": "9",
            "toolchain_protocol_sha256": "protocol-digest",
        }
        protocol.update(protocol_overrides or {})
        (result / "toolchain.txt").write_text(
            "".join(f"{key}={value}\n" for key, value in protocol.items()),
            encoding="utf-8",
        )
        (result / "compiler.bin").write_bytes(name.encode("utf-8"))
        (result / "compiler.bin").chmod(0o755)
        return summary

    def run_main(self, *args: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = dashboard.main(list(args))
        return status, stdout.getvalue(), stderr.getvalue()

    def triplet(self, ratio_changes: list[float]) -> dict[str, float]:
        return {
            f"many_mat_cal-{index}": 100.0 * (1.0 + change / 100.0)
            for index, change in enumerate(ratio_changes, 1)
        }

    def run_gate(
        self,
        profile: str,
        before: Path,
        after: Path,
        output_name: str,
        *extra: str,
    ) -> tuple[int, str, str, Path]:
        output = self.root / output_name
        status, stdout, stderr = self.run_main(
            "--bootstrap-resamples",
            "100",
            "--gate-profile",
            profile,
            "--gate-output",
            str(output),
            *extra,
            "--diff",
            str(before),
            str(after),
        )
        return status, stdout, stderr, output

    def test_raw_batches_follow_summary_relative_paths(self) -> None:
        summary = self.make_result(
            "before",
            {"many_mat_cal-1": 100.0},
            batches={"many_mat_cal-1": ([1.0, 2.0], [4.0, 5.0])},
            runs=2,
        )
        row = dashboard.read_summary(summary)[0]
        raw = dashboard.read_raw_case_batches(row)
        self.assertEqual((1.0, 2.0), raw.gcc)
        self.assertEqual((4.0, 5.0), raw.starlight)

    def test_raw_batches_accept_normal_sysy_exit_status(self) -> None:
        summary = self.make_result("before", {"00_main": 100.0}, runs=2)
        for side in ("gcc", "starlight"):
            path = summary.parent / "00_main" / side / "time.times.tsv"
            path.write_text(
                path.read_text(encoding="utf-8").replace("\t0\n", "\t3\n"),
                encoding="utf-8",
            )

        row = dashboard.read_summary(summary)[0]
        raw = dashboard.read_raw_case_batches(row)

        self.assertIsNotNone(raw)
        self.assertEqual(2, len(raw.gcc))
        self.assertEqual(2, len(raw.starlight))

    def test_bootstrap_keeps_case_population_fixed(self) -> None:
        before = [
            dashboard.RawCaseBatches("gcc-O3", "a", (1.0,), (1.0,)),
            dashboard.RawCaseBatches("gcc-O3", "b", (4.0,), (1.0,)),
        ]
        after = [
            dashboard.RawCaseBatches("gcc-O3", "a", (2.0,), (1.0,)),
            dashboard.RawCaseBatches("gcc-O3", "b", (2.0,), (1.0,)),
        ]
        interval = dashboard.bootstrap_geomean_change(before, after, resamples=50, seed=7)
        self.assertAlmostEqual(0.0, interval.point_pct, places=10)
        self.assertAlmostEqual(0.0, interval.lower_pct, places=10)
        self.assertAlmostEqual(0.0, interval.upper_pct, places=10)

    def test_bootstrap_is_reproducible_for_fixed_seed(self) -> None:
        before = [dashboard.RawCaseBatches("gcc-O3", "a", (1.0, 2.0, 4.0), (1.0, 3.0, 5.0))]
        after = [dashboard.RawCaseBatches("gcc-O3", "a", (2.0, 4.0, 8.0), (1.0, 2.0, 6.0))]
        first = dashboard.bootstrap_geomean_change(before, after, resamples=200, seed=19)
        second = dashboard.bootstrap_geomean_change(before, after, resamples=200, seed=19)
        self.assertEqual(first, second)

    def test_diff_reports_ratio_change_not_absolute_score_points(self) -> None:
        before = self.make_result("before", {"many_mat_cal-1": 200.0})
        after = self.make_result("after", {"many_mat_cal-1": 220.0})
        status, stdout, _ = self.run_main("--diff", str(before), str(after))
        self.assertEqual(0, status)
        self.assertIn("delta | ratio_change", stdout)
        self.assertIn("20.00 | 10.00%", stdout)
        self.assertIn("10.00%", stdout)

    def test_family_confidence_keeps_each_family_population_fixed(self) -> None:
        scores = {"many_mat_cal-1": 100.0, "many_mat_cal-2": 400.0, "crypto-1": 100.0}
        after_scores = {"many_mat_cal-1": 200.0, "many_mat_cal-2": 200.0, "crypto-1": 110.0}
        before = self.make_result("before", scores)
        after = self.make_result("after", after_scores)
        status, stdout, _ = self.run_main(
            "--require-confidence", "--bootstrap-resamples", "50", "--diff", str(before), str(after)
        )
        self.assertEqual(0, status)
        self.assertRegex(stdout, r"many_mat_cal[^\n]*0\.00%")
        self.assertRegex(stdout, r"crypto[^\n]*10\.00%")

    def test_missing_raw_batches_is_inconclusive(self) -> None:
        before = self.make_result("before", {"many_mat_cal-1": 100.0})
        after = self.make_result("after", {"many_mat_cal-1": 101.0})
        (before.parent / "many_mat_cal-1" / "gcc" / "time.times.tsv").unlink()
        status, stdout, stderr = self.run_main(
            "--require-confidence", "--diff", str(before), str(after)
        )
        self.assertEqual(2, status)
        self.assertIn("confidence: INCONCLUSIVE", stdout + stderr)
        self.assertIn("time.times.tsv", stdout + stderr)

    def test_raw_batch_count_must_match_protocol_runs(self) -> None:
        before = self.make_result("before", {"many_mat_cal-1": 100.0}, runs=5)
        after = self.make_result("after", {"many_mat_cal-1": 101.0}, runs=5)
        raw = before.parent / "many_mat_cal-1" / "gcc" / "time.times.tsv"
        raw.write_text(raw.read_text(encoding="utf-8").splitlines(keepends=True)[0], encoding="utf-8")
        status, stdout, stderr = self.run_main(
            "--require-confidence", "--diff", str(before), str(after)
        )
        self.assertEqual(2, status)
        self.assertIn("expected 5 raw batches", stdout + stderr)

    def test_compile_time_report_sums_only_compiler_processes(self) -> None:
        before = self.make_result(
            "before", {"many_mat_cal-1": 100.0, "many_mat_cal-2": 100.0},
            compile_ns={"many_mat_cal-1": 20_000_000, "many_mat_cal-2": 30_000_000},
        )
        after = self.make_result(
            "after", {"many_mat_cal-1": 100.0, "many_mat_cal-2": 100.0},
            compile_ns={"many_mat_cal-1": 40_000_000, "many_mat_cal-2": 60_000_000},
        )
        status, stdout, _ = self.run_main(
            "--require-confidence", "--bootstrap-resamples", "20", "--diff", str(before), str(after)
        )
        self.assertEqual(0, status)
        self.assertIn("before=0.050000s", stdout)
        self.assertIn("after=0.100000s", stdout)
        self.assertIn("ratio=2.000", stdout)

    def test_required_confidence_rejects_incompatible_protocol_metadata(self) -> None:
        before = self.make_result("before", {"many_mat_cal-1": 100.0})
        after = self.make_result(
            "after", {"many_mat_cal-1": 101.0}, protocol_overrides={"march": "rv64imafdc_zba"}
        )
        status, stdout, stderr = self.run_main("--require-confidence", "--diff", str(before), str(after))
        self.assertEqual(2, status)
        self.assertIn("march", stdout + stderr)

    def test_cases_filter_preserves_requested_fixed_population(self) -> None:
        before = self.make_result("before", self.triplet([1.0, 1.0, 1.0]) | {"extra-1": 100.0})
        after = self.make_result("after", self.triplet([2.0, 2.0, 2.0]) | {"extra-1": 300.0})
        requested = ["many_mat_cal-1", "many_mat_cal-2", "many_mat_cal-3"]
        status, stdout, _ = self.run_main(
            "--require-confidence", "--bootstrap-resamples", "20", "--cases", *requested,
            "--diff", str(before), str(after)
        )
        self.assertEqual(0, status)
        self.assertIn("Compared cases: 3", stdout)
        self.assertNotIn("extra-1", stdout)

    def test_cases_filter_allows_triplet_vs_full_population_with_same_protocol(self) -> None:
        requested = ["many_mat_cal-1", "many_mat_cal-2", "many_mat_cal-3"]
        before = self.make_result("before", {case: 100.0 for case in requested})
        after = self.make_result("after", {case: 101.0 for case in requested} | {"crypto-1": 99.0})
        status, _, stderr = self.run_main(
            "--require-confidence", "--bootstrap-resamples", "20", "--cases", *requested,
            "--diff", str(before), str(after)
        )
        self.assertEqual(0, status, stderr)

    def test_without_cases_rejects_population_mismatch(self) -> None:
        before = self.make_result("before", {"many_mat_cal-1": 100.0})
        after = self.make_result("after", {"many_mat_cal-1": 100.0, "crypto-1": 100.0})
        status, _, stderr = self.run_main("--require-confidence", "--diff", str(before), str(after))
        self.assertEqual(2, status)
        self.assertIn("case sets differ", stderr)

    def test_t2_strong_accepts_exact_zero_median_and_minus_one_case(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5)
        after = self.make_result("after", self.triplet([-1.0, 0.0, 2.0]), runs=9, iterations=5)
        status, _, stderr, output = self.run_gate("t2-strong", before, after, "t2.tsv")
        self.assertEqual(0, status, stderr)
        self.assertIn("\tPASS\t", output.read_text(encoding="utf-8"))

    def test_t2_conditional_requires_five_percent_median(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5)
        after = self.make_result("after", self.triplet([-1.0, 4.999, 10.0]), runs=9, iterations=5)
        status, _, _, _ = self.run_gate("t2-conditional", before, after, "t2-cond.tsv")
        self.assertEqual(1, status)

    def test_t3_accepts_exact_zero_geomean_and_minus_one_case(self) -> None:
        before_scores = {case: 100.0 for case in T3_SENTINEL_CASES}
        after_scores = dict(before_scores)
        after_scores[T3_SENTINEL_CASES[0]] = 99.0
        after_scores[T3_SENTINEL_CASES[1]] = 100.0 / 0.99
        before = self.make_result("before", before_scores, runs=9, iterations=5)
        after = self.make_result("after", after_scores, runs=9, iterations=5)
        status, _, stderr, _ = self.run_gate("t3", before, after, "t3.tsv")
        self.assertEqual(0, status, stderr)

    def test_t3_rejects_non_sentinel_population(self) -> None:
        before = self.make_result(
            "before", {"crypto-1": 100.0, "sort-1": 100.0, "mm-1": 100.0}, runs=9, iterations=5
        )
        after = self.make_result(
            "after", {"crypto-1": 102.0, "sort-1": 102.0, "mm-1": 102.0}, runs=9, iterations=5
        )

        status, _, _, output = self.run_gate("t3", before, after, "t3-wrong-population.tsv")

        self.assertEqual(2, status)
        self.assertIn("INCONCLUSIVE", output.read_text(encoding="utf-8"))

    def test_gate_requires_complete_finite_spreads(self) -> None:
        for index, spread in enumerate(("NA", "nan")):
            with self.subTest(spread=spread):
                before = self.make_result(
                    f"before-{index}", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5
                )
                after = self.make_result(
                    f"after-{index}", self.triplet([3.0, 4.0, 5.0]), runs=9, iterations=5
                )
                for summary in (before, after):
                    lines = summary.read_text(encoding="utf-8").splitlines()
                    rewritten = [lines[0]]
                    for line in lines[1:]:
                        fields = line.split("\t")
                        if len(fields) == 10 and fields[1] == "PASS":
                            fields[4] = spread
                            fields[5] = spread
                        rewritten.append("\t".join(fields))
                    summary.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

                status, _, _, output = self.run_gate(
                    "t2-strong", before, after, f"bad-spread-{index}.tsv"
                )

                self.assertEqual(2, status)
                self.assertIn("INCONCLUSIVE", output.read_text(encoding="utf-8"))

    def test_inconclusive_gate_preserves_attempt_bindings(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5)
        after = self.make_result("after", self.triplet([2.0, 3.0, 4.0]), runs=9, iterations=5)
        first_case = next(iter(self.triplet([0.0, 0.0, 0.0])))
        (before.parent / first_case / "gcc" / "time.times.tsv").unlink()

        status, _, _, output = self.run_gate("t2-strong", before, after, "missing-raw.tsv")

        self.assertEqual(2, status)
        binding_metrics = {
            fields[3]
            for fields in (
                line.split("\t") for line in output.read_text(encoding="utf-8").splitlines()[1:]
            )
            if fields[2] == "binding"
        }
        self.assertEqual(
            {
                "after_summary",
                "before_summary",
                "effective_cases",
                "before_compiler_sha256",
                "after_compiler_sha256",
                "toolchain_protocol_sha256",
                "bootstrap_seed",
                "bootstrap_resamples",
            },
            binding_metrics,
        )

    def test_initial_protocol_near_gate_requests_confirmation(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]))
        after = self.make_result("after", self.triplet([-1.0, 0.0, 2.0]))
        status, stdout, stderr, output = self.run_gate("t2-strong", before, after, "initial.tsv")
        self.assertEqual(2, status)
        self.assertIn("CONFIRM_REQUIRED", stdout + stderr + output.read_text(encoding="utf-8"))

    def test_confirm_protocol_is_decisive_when_spread_is_bounded(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5)
        after = self.make_result("after", self.triplet([-1.0, 0.0, 2.0]), runs=9, iterations=5)
        status, _, stderr, _ = self.run_gate("t2-strong", before, after, "confirm.tsv")
        self.assertEqual(0, status, stderr)

    def t4_results(self, changes: dict[str, float]) -> tuple[Path, Path]:
        families = ["crypto", "crc", "fft", "shuffle", "transpose", "conv2d"]
        cases = {f"{family_name}-{case_index}": 100.0 for family_name in families for case_index in range(10)}
        after_scores = {
            case: 100.0
            * (1.0 + changes.get(case, changes.get(dashboard.family(case), 2.0)) / 100.0)
            for case in cases
        }
        return self.make_result("before", cases), self.make_result("after", after_scores)

    def test_t4_requires_strictly_more_than_half_percent_lower_bound(self) -> None:
        before, after = self.t4_results(
            {name: 0.5 for name in ["crypto", "crc", "fft", "shuffle", "transpose", "conv2d"]}
        )
        status, _, _, _ = self.run_gate("t4", before, after, "t4-half.tsv")
        self.assertEqual(1, status)

    def test_t4_accepts_exact_minus_one_family_lower_bound(self) -> None:
        before, after = self.t4_results({"crypto": -1.0})
        status, _, stderr, _ = self.run_gate("t4", before, after, "t4-family.tsv")
        self.assertEqual(0, status, stderr)

    def test_t4_rejects_case_at_exact_minus_five_percent(self) -> None:
        before, after = self.t4_results({"crypto-0": -5.0})
        status, _, _, _ = self.run_gate("t4", before, after, "t4-case.tsv")
        self.assertEqual(1, status)

    def test_t4_accepts_compile_ratio_at_exact_five(self) -> None:
        before, after = self.t4_results({})
        cases = [row.case for row in dashboard.read_summary(before)]
        before_compile = {case: 50_000_000 for case in cases}
        after_compile = {case: 250_000_000 for case in cases}
        for summary, values in ((before, before_compile), (after, after_compile)):
            summary.parent.joinpath("compile-times.tsv").write_text(
                "case\tstatus\telapsed_ns\telapsed_sec\n"
                + "".join(f"{case}\tPASS\t{ns}\t{ns / 1e9:.9f}\n" for case, ns in values.items()),
                encoding="utf-8",
            )
        status, _, stderr, _ = self.run_gate("t4", before, after, "t4-compile.tsv")
        self.assertEqual(0, status, stderr)

    def test_gate_profile_without_compatible_raw_protocol_is_inconclusive(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=2, iterations=1)
        after = self.make_result("after", self.triplet([2.0, 2.0, 2.0]), runs=2, iterations=1)
        status, _, _, output = self.run_gate("t2-strong", before, after, "bad-protocol.tsv")
        self.assertEqual(2, status)
        self.assertIn("INCONCLUSIVE", output.read_text(encoding="utf-8"))

    def test_gate_output_is_no_clobber_and_stably_sorted(self) -> None:
        before = self.make_result("before", self.triplet([0.0, 0.0, 0.0]), runs=9, iterations=5)
        after = self.make_result("after", self.triplet([2.0, 3.0, 4.0]), runs=9, iterations=5)
        status, _, _, output = self.run_gate("t2-strong", before, after, "stable.tsv")
        self.assertEqual(0, status)
        original = output.read_bytes()
        rows = output.read_text(encoding="utf-8").splitlines()[1:]
        self.assertEqual(rows, sorted(rows))
        status, _, stderr, _ = self.run_gate("t2-strong", before, after, "stable.tsv")
        self.assertEqual(2, status)
        self.assertIn("refusing to overwrite", stderr)
        self.assertEqual(original, output.read_bytes())


class RunnerMeasurementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.sysroot = self.root / "sysroot"
        loader = self.sysroot / "lib" / "ld-linux-riscv64-lp64d.so.1"
        loader.parent.mkdir(parents=True)
        loader.write_bytes(b"loader")
        self.compiler = self.tools / "compiler"
        self._tool(
            self.compiler,
            """
            import os, pathlib, sys
            if 'FAKE_COMPILER_ARGV' in os.environ:
                pathlib.Path(os.environ['FAKE_COMPILER_ARGV']).write_text('\\0'.join(sys.argv))
            output = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])
            output.write_text('.text\\n.globl main\\nmain:\\n  li a0, 0\\n  ret\\n')
            """,
        )
        self.gcc = self.tools / "riscv64-linux-gnu-gcc"
        self._tool(
            self.gcc,
            """
            import pathlib, sys
            if '--version' in sys.argv:
                print('fake gcc 13.2')
                raise SystemExit(0)
            output = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])
            output.write_text('.text\\n.globl main\\nmain:\\n  li a0, 0\\n  ret\\n')
            output.chmod(0o755)
            """,
        )
        self.qemu = self.tools / "qemu-riscv64"
        self._tool(
            self.qemu,
            """
            import os, pathlib, sys
            if '--version' in sys.argv:
                print('fake qemu 8.2')
                raise SystemExit(0)
            if 'FAKE_QEMU_ARGV' in os.environ:
                pathlib.Path(os.environ['FAKE_QEMU_ARGV']).write_text('\\0'.join(sys.argv))
            """,
        )
        for name in ("size", "nm", "objdump"):
            self._tool(
                self.tools / name,
                f"""
                import sys
                if '--version' in sys.argv:
                    print('fake {name} 2.41')
                """,
            )
        self.runtime_archive = self.root / "libsysy_riscv.a"
        self.runtime_archive.write_bytes(b"test runtime archive\n")
        self.cases = self.root / "cases"
        self.cases.mkdir()
        (self.cases / "00_main.sy").write_text("int main() { return 0; }\n", encoding="utf-8")
        (self.cases / "00_main.out").write_text("0\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _tool(self, path: Path, body: str) -> None:
        path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
        path.chmod(0o755)

    def runner_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "COMPILER_BIN": str(self.compiler),
                "RISCV_GCC": str(self.gcc),
                "RISCV_BINUTILS_DIR": str(self.tools),
                "RISCV_SIZE": str(self.tools / "size"),
                "RISCV_NM": str(self.tools / "nm"),
                "RISCV_OBJDUMP": str(self.tools / "objdump"),
                "QEMU_RISCV64": str(self.qemu),
                "RISCV_SYSROOT": str(self.sysroot),
                "RISCV_MARCH": "rv64gc",
                "RISCV_MABI": "lp64d",
                "STARLIGHT_SYSY_RUNTIME": str(self.runtime_archive),
                "RUNS": "1",
                "BENCH_ITERATIONS": "1",
                "BENCH_WARMUP_RUNS": "0",
                "BENCH_CASES": "00_main",
                "GCC_OPT": "-O3",
                "STARLIGHT_DOCKER_IMAGE_ID": "sha256:test-image",
            }
        )
        return env

    def test_bench_preserves_compiler_time_protocol_and_refuses_clobber(self) -> None:
        output = self.root / "result"
        first = subprocess.run(
            ["bash", str(ROOT / "scripts" / "docker-runner.sh"), "bench", str(self.cases), str(output)],
            cwd=ROOT,
            env=self.runner_env(),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(0, first.returncode, first.stderr)
        self.assertEqual(self.compiler.read_bytes(), (output / "compiler.bin").read_bytes())
        self.assertTrue(os.access(output / "compiler.bin", os.X_OK))
        self.assertEqual(0o755, stat.S_IMODE((output / "compiler.bin").stat().st_mode))
        compile_lines = (output / "compile-times.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual("case\tstatus\telapsed_ns\telapsed_sec", compile_lines[0])
        self.assertRegex(compile_lines[1], r"^00_main\tPASS\t[1-9][0-9]*\t0\.[0-9]{9}$")
        _, _, elapsed_ns, elapsed_sec = compile_lines[1].split("\t")
        self.assertEqual(Decimal(elapsed_ns) / Decimal("1000000000"), Decimal(elapsed_sec))
        toolchain = (output / "toolchain.txt").read_text(encoding="utf-8")
        for field in (
            "git_head=", "git_status_short=", "compiler_sha256=", "riscv_gcc_sha256=",
            "qemu_sha256=", "runtime_archive_sha256=", "docker_image_id=sha256:test-image",
            "compile_timeout=300s", "runtime_timeout=60s",
            "toolchain_protocol_sha256=",
        ):
            self.assertIn(field, toolchain)
        header = (output / "summary.tsv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(
            "case\tstatus\tgcc_sec\tstarlight_sec\tgcc_spread_pct\tstarlight_spread_pct\t"
            "score\tgcc_asm\tstarlight_asm\tdiff",
            header,
        )
        original = (output / "summary.tsv").read_bytes()
        second = subprocess.run(
            ["bash", str(ROOT / "scripts" / "docker-runner.sh"), "bench", str(self.cases), str(output)],
            cwd=ROOT,
            env=self.runner_env(),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(2, second.returncode)
        self.assertIn("refusing to overwrite", second.stderr)
        self.assertEqual(original, (output / "summary.tsv").read_bytes())

    def test_bench_uses_structured_compiler_and_qemu_args(self) -> None:
        output = self.root / "rvv-result"
        compiler_argv = self.root / "compiler.argv"
        qemu_argv = self.root / "qemu.argv"
        env = self.runner_env()
        env.update(
            {
                "FAKE_COMPILER_ARGV": str(compiler_argv),
                "FAKE_QEMU_ARGV": str(qemu_argv),
                "STARLIGHT_COMPILER_ARGS": "-O1\n--target\nrvv10-scalable:128\n--require-vector",
                "RISCV_MARCH": "rv64gcv",
                "QEMU_RISCV64_CPU": "rv64,v=true,vlen=128,elen=64",
                "QEMU_RISCV64_ARGS": "-singlestep",
            }
        )
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "docker-runner.sh"), "bench", str(self.cases), str(output)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)

        compiler_args = compiler_argv.read_text(encoding="utf-8").split("\0")
        self.assertEqual(1, compiler_args.count("-O1"))
        self.assertIn("--target", compiler_args)
        self.assertIn("rvv10-scalable:128", compiler_args)
        self.assertIn("--require-vector", compiler_args)
        self.assertNotIn("-O1 --target rvv10-scalable:128 --require-vector", compiler_args)

        qemu_args = qemu_argv.read_text(encoding="utf-8").split("\0")
        self.assertIn("-cpu", qemu_args)
        self.assertIn("rv64,v=true,vlen=128,elen=64", qemu_args)
        self.assertIn("-singlestep", qemu_args)
        self.assertLess(qemu_args.index("-cpu"), qemu_args.index("-L"))
        self.assertLess(qemu_args.index("-singlestep"), qemu_args.index("-L"))

        toolchain = (output / "toolchain.txt").read_text(encoding="utf-8")
        self.assertIn("march=rv64gcv\n", toolchain)
        self.assertIn("qemu_cpu=rv64,v=true,vlen=128,elen=64\n", toolchain)
        self.assertIn("qemu_args=-singlestep\n", toolchain)
        self.assertIn(
            "starlight_compiler_args=-O1 --target rvv10-scalable:128 --require-vector\n",
            toolchain,
        )

    def test_compile_failure_is_still_recorded_as_compiler_process_time(self) -> None:
        failing = self.tools / "failing-compiler"
        self._tool(
            failing,
            """
            import sys
            print('intentional compile failure', file=sys.stderr)
            raise SystemExit(7)
            """,
        )
        env = self.runner_env()
        env["COMPILER_BIN"] = str(failing)
        output = self.root / "failed-result"
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "docker-runner.sh"), "bench", str(self.cases), str(output)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(1, result.returncode)
        compile_lines = (output / "compile-times.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(2, len(compile_lines))
        self.assertRegex(compile_lines[1], r"^00_main\tFAIL\t[1-9][0-9]*\t0\.[0-9]{9}$")
        summary = (output / "summary.tsv").read_text(encoding="utf-8")
        self.assertIn("00_main\tSTARLIGHT_COMPILE_FAIL\t", summary)

    def test_functional_records_the_exact_unfiltered_case_population(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="task2-functional-cases-", dir=ROOT / "temp_result"
        ) as cases_root:
            cases = Path(cases_root)
            for name in ("01_second", "00_first"):
                (cases / f"{name}.sy").write_text(
                    "int main() { return 0; }\n", encoding="utf-8"
                )
                (cases / f"{name}.out").write_text("0\n", encoding="utf-8")
            output = self.root / "functional-result"
            env = self.runner_env()
            env.pop("FUNCTIONAL_CASES", None)
            env.pop("CASES", None)
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts" / "docker-runner.sh"),
                    "functional",
                    str(cases),
                    str(output),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            population = "00_first\n01_second\n"
            expected_digest = hashlib.sha256(population.encode("utf-8")).hexdigest()
            toolchain = (output / "toolchain.txt").read_text(encoding="utf-8")
            relative_cases = cases.relative_to(ROOT).as_posix()
            for field in (
                f"functional_cases_dir={relative_cases}\n",
                "functional_case_filter=\n",
                "functional_population=00_first,01_second\n",
                "functional_population_count=2\n",
                f"functional_population_sha256={expected_digest}\n",
            ):
                self.assertIn(field, toolchain)
            self.assertEqual(
                [
                    "PASS\t00_first",
                    "PASS\t01_second",
                    f"SUMMARY\tpassed=2\tfailed=0\tskipped=0\twork={output}",
                ],
                (output / "summary.tsv").read_text(encoding="utf-8").splitlines(),
            )

    def test_functional_does_not_treat_qemu_failure_as_guest_exit_status(self) -> None:
        self._tool(
            self.qemu,
            """
            import sys
            if '--version' in sys.argv:
                print('fake qemu 8.2')
                raise SystemExit(0)
            print('qemu: could not load guest executable', file=sys.stderr)
            raise SystemExit(1)
            """,
        )
        (self.cases / "00_main.out").write_text("1\n", encoding="utf-8")
        output = self.root / "functional-qemu-failure"
        result = subprocess.run(
            [
                "bash",
                str(ROOT / "scripts" / "docker-runner.sh"),
                "functional",
                str(self.cases),
                str(output),
            ],
            cwd=ROOT,
            env=self.runner_env(),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(1, result.returncode)
        self.assertIn("compile-link-run-error", (output / "summary.tsv").read_text())
        self.assertIn("unexpected RISC-V runtime diagnostic", (output / "00_main/run.err").read_text())

    def test_docker_wrapper_forwards_only_workspace_compiler(self) -> None:
        docker = self.tools / "docker"
        log = self.root / "docker.log"
        self._tool(
            docker,
            """
            import os, pathlib, sys
            if sys.argv[1:3] == ['image', 'inspect']:
                print('sha256:fake-image')
                raise SystemExit(0)
            pathlib.Path(os.environ['FAKE_DOCKER_LOG']).write_text('\\n'.join(sys.argv[1:]))
            """,
        )
        with tempfile.TemporaryDirectory(prefix="task2-compiler-", dir=ROOT / "temp_result") as compiler_root:
            compiler = Path(compiler_root) / "compiler.bin"
            compiler.write_bytes(b"compiler")
            compiler.chmod(0o755)
            mounted = "/w/" + compiler.relative_to(ROOT).as_posix()
            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{self.tools}:{env['PATH']}",
                    "FAKE_DOCKER_LOG": str(log),
                    "STARLIGHT_DOCKER_BUILD": "0",
                    "COMPILER_BIN": mounted,
                }
            )
            result = subprocess.run(
                ["bash", str(ROOT / "scripts" / "docker-test.sh"), "bench", "cases", "output"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            docker_args = log.read_text(encoding="utf-8")
            self.assertIn(f"COMPILER_BIN={mounted}", docker_args)
            self.assertRegex(docker_args, r"STARLIGHT_GIT_HEAD=[0-9a-f]{40}")
            self.assertIn("STARLIGHT_GIT_STATUS_SHORT=", docker_args)
            log.unlink()
            env["COMPILER_BIN"] = "/tmp/outside-compiler"
            rejected = subprocess.run(
                ["bash", str(ROOT / "scripts" / "docker-test.sh"), "bench", "cases", "output"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(2, rejected.returncode)
            self.assertIn("under /w", rejected.stderr)
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
