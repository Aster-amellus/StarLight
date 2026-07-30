from __future__ import annotations

import csv
import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-optimization-admission.py"
MANIFEST_SCRIPT = ROOT / "scripts" / "write-candidate-manifest.py"
SPEC = importlib.util.spec_from_file_location("check_optimization_admission", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
admission = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = admission
SPEC.loader.exec_module(admission)
SLICE_HEADER = (
    "slice\tstatus\tclass\tgate_profile\tplanning_lower_pct\tfamily\tcases\tdecisive_protocol\t"
    "baseline_summary\tbaseline_compiler\tadmitted_candidate_summary\tadmitted_candidate_compiler\t"
    "gate_output\tartifact_check\treason\n"
)
FINAL_HEADER = (
    "slice\tstatus\tfinal_protocol\tfinal_candidate_summary\tfinal_gate_output\tfinal_artifact_check\treason\n"
)
ORDER = ["P0", "P1", "P4-frame", "P4-layout", "P3-sort", "P3-knapsack", "P2", "P5"]
SLICE_SHAPES = {
    "P1": ("many_mat_cal", ["many_mat_cal-1", "many_mat_cal-2", "many_mat_cal-3"]),
    "P4-frame": ("knapsack", ["knapsack_naive-1", "knapsack_naive-2", "knapsack_naive-3"]),
    "P4-layout": ("huffman", ["huffman-01", "huffman-02", "huffman-03"]),
    "P3-sort": ("03_sort", ["03_sort1", "03_sort2", "03_sort3"]),
    "P3-knapsack": ("knapsack", ["knapsack_naive-1", "knapsack_naive-2", "knapsack_naive-3"]),
    "P2": ("transpose", ["transpose0", "transpose1", "transpose2"]),
    "P5": ("huffman", ["huffman-01", "huffman-02", "huffman-03"]),
}
T4_CASES = sorted(
    "01_mm1 01_mm2 01_mm3 03_sort1 03_sort2 03_sort3 conv2d-1 conv2d-2 conv2d-3 "
    "crc1 crc2 crc3 crypto-1 crypto-2 crypto-3 fft0 fft1 fft2 h-1-01 h-1-02 h-1-03 "
    "h-10-01 h-10-02 h-10-03 h-4-01 h-4-02 h-4-03 h-5-01 h-5-02 h-5-03 "
    "h-8-01 h-8-02 h-8-03 h-9-01 h-9-02 h-9-03 huffman-01 huffman-02 huffman-03 "
    "knapsack_naive-1 knapsack_naive-2 knapsack_naive-3 many_mat_cal-1 many_mat_cal-2 "
    "many_mat_cal-3 matmul1 matmul2 matmul3 optimization_scheduling1 "
    "optimization_scheduling2 optimization_scheduling3 shuffle0 shuffle1 shuffle2 sl1 sl2 "
    "sl3 transpose0 transpose1 transpose2".split()
)
METADATA_KEYS = [
    "schema_version", "generation", "git_head", "git_status_sha256", "source_manifest",
    "source_manifest_sha256", "compiler_manifest", "frozen_compiler",
    "frozen_compiler_sha256", "review_record", "retained_slices", "prefreeze_validation",
    "sentinel_summary", "sentinel_gate", "functional_result_root", "hfunctional_result_root",
    "t4_baseline_summary", "t4_candidate_summary", "t4_gate", "t4_shape_check",
    "final_slices", "architecture_docs",
]


class AdmissionCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(
            prefix="task2-admission-", dir=ROOT / "temp_result"
        )
        self.root = Path(self.temp.name)
        self.cases = ["many_mat_cal-1", "many_mat_cal-2", "many_mat_cal-3"]
        self.tools: dict[str, tuple[Path, str]] = {}
        for logical, version in (
            ("RISCV_GCC", "fake riscv gcc 13.2"),
            ("RISCV_SIZE", "fake riscv size 2.41"),
            ("RISCV_NM", "fake riscv nm 2.41"),
            ("RISCV_OBJDUMP", "fake riscv objdump 2.41"),
        ):
            path = self.root / logical.lower()
            path.write_bytes(logical.encode("ascii"))
            path.chmod(0o755)
            self.tools[logical] = (path, version)
        self.protocol_sha256 = hashlib.sha256(b"test protocol").hexdigest()
        self.before_summary, self.before_compiler = self.make_result("before")
        self.after_summary, self.after_compiler = self.make_result("after")
        self.baseline_inputs = self.make_inputs("baseline-inputs")
        self.candidate_inputs = self.make_inputs("candidate-inputs")

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def make_result(
        self,
        name: str,
        *,
        runs: int = 9,
        iterations: int = 5,
        cases: list[str] | None = None,
        compiler_bytes: bytes | None = None,
    ) -> tuple[Path, Path]:
        cases = cases or self.cases
        result = self.root / name
        result.mkdir()
        summary = result / "summary.tsv"
        summary.write_text(
            "case\tstatus\tgcc_sec\tstarlight_sec\tgcc_spread_pct\tstarlight_spread_pct\tscore\tgcc_asm\tstarlight_asm\tdiff\n"
            + "".join(
                f"{case}\tPASS\t1\t1\t0\t0\t100\t{case}/gcc/x.s\t{case}/starlight/x.s\t{case}/diff\n"
                for case in cases
            ),
            encoding="utf-8",
        )
        for case in cases:
            for side in ("gcc", "starlight"):
                directory = result / case / side
                directory.mkdir(parents=True)
                (directory / "x.s").write_text(".text\n", encoding="utf-8")
                (directory / "time.times.tsv").write_text(
                    "".join(f"{index}\t1.000000000\t1000000000\t0\n" for index in range(1, runs + 1)),
                    encoding="utf-8",
                )
        (result / "compile-times.tsv").write_text(
            "case\tstatus\telapsed_ns\telapsed_sec\n"
            + "".join(f"{case}\tPASS\t10000000\t0.010000000\n" for case in cases),
            encoding="utf-8",
        )
        compiler = result / "compiler.bin"
        compiler.write_bytes(compiler_bytes if compiler_bytes is not None else name.encode())
        compiler.chmod(0o755)
        toolchain = {
            "runs": str(runs),
            "bench_iterations": str(iterations),
            "compiler_path": str(compiler),
            "compiler_sha256": self.digest(compiler),
            "march": "rv64gc",
            "mabi": "lp64d",
            "toolchain_protocol_sha256": self.protocol_sha256,
            "qemu_path": "/test/qemu-riscv64",
            "qemu_version": "qemu 8.2",
            "qemu_sha256": "qemu-digest",
            "runtime_archive_path": "/test/libsysy_riscv.a",
            "runtime_archive_sha256": "runtime-digest",
            "docker_image_id": "sha256:test-image",
            "starlight_opt": "-O1",
            "gcc_opt": "-O3",
            "cases_dir": "/test/performance",
            "bench_profile": "full",
            "bench_case_filter": " ".join(cases),
            "bench_skip_cases": "",
            "bench_warmup_runs": "1",
            "bench_time_source": "wall",
            "bench_time_mode": "median",
            "bench_output_oracle": "auto",
            "timeout": "60s",
            "score_precision": "9",
        }
        for logical, prefix in (
            ("RISCV_GCC", "riscv_gcc"),
            ("RISCV_SIZE", "riscv_size"),
            ("RISCV_NM", "riscv_nm"),
            ("RISCV_OBJDUMP", "riscv_objdump"),
        ):
            path, version = self.tools[logical]
            toolchain[f"{prefix}_path"] = str(path)
            toolchain[f"{prefix}_version"] = version
            toolchain[f"{prefix}_sha256"] = self.digest(path)
        (result / "toolchain.txt").write_text(
            "".join(f"{key}={value}\n" for key, value in toolchain.items()), encoding="utf-8"
        )
        return summary, compiler

    def set_summary_point(self, summary: Path, point: float, runs: int) -> None:
        rows = summary.read_text(encoding="utf-8").splitlines()
        updated = [rows[0]]
        score = 100.0 * (1.0 + point / 100.0)
        for line in rows[1:]:
            fields = line.split("\t")
            fields[2] = f"{score / 100.0:.12f}"
            fields[6] = f"{score:.12f}"
            updated.append("\t".join(fields))
            case = fields[0]
            (summary.parent / case / "gcc" / "time.times.tsv").write_text(
                "".join(
                    f"{index}\t{score / 100.0:.12f}\t{int(score / 100.0 * 1_000_000_000)}\t0\n"
                    for index in range(1, runs + 1)
                ),
                encoding="utf-8",
            )
        summary.write_text("\n".join(updated) + "\n", encoding="utf-8")

    def make_inputs(self, name: str, cases: list[str] | None = None) -> Path:
        cases = cases or self.cases
        root = self.root / name
        root.mkdir()
        for case in cases:
            (root / f"{case}.s").write_text(f"# {name} {case}\n", encoding="utf-8")
            (root / f"{case}.stats").write_text(f"stats\tcase={case}\n", encoding="utf-8")
        return root

    @staticmethod
    def input_digest(root: Path, cases: list[str]) -> str:
        digest = hashlib.sha256()
        for case in cases:
            for kind, suffix in (("assembly", ".s"), ("stats", ".stats")):
                content = (root / f"{case}{suffix}").read_bytes()
                digest.update(case.encode("utf-8"))
                digest.update(b"\0")
                digest.update(kind.encode("ascii"))
                digest.update(b"\0")
                digest.update(str(len(content)).encode("ascii"))
                digest.update(b"\0")
                digest.update(content)
        return digest.hexdigest()

    def artifact_toolchain_sha256(self) -> str:
        normalized = []
        for logical in ("RISCV_GCC", "RISCV_SIZE", "RISCV_NM", "RISCV_OBJDUMP"):
            path, version = self.tools[logical]
            normalized.append(f"{logical}\0{path}\0{self.digest(path)}\0{version}")
        normalized.extend(("RISCV_MARCH\0rv64gc", "RISCV_MABI\0lp64d"))
        return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()

    def make_gate(
        self,
        name: str,
        *,
        profile: str = "t2-strong",
        protocol: str = "9x5",
        point: float = 2.0,
        confirmation: bool = False,
        before_summary: Path | None = None,
        after_summary: Path | None = None,
        before_compiler: Path | None = None,
        after_compiler: Path | None = None,
    ) -> Path:
        before_summary = before_summary or self.before_summary
        after_summary = after_summary or self.after_summary
        before_compiler = before_compiler or self.before_compiler
        after_compiler = after_compiler or self.after_compiler
        self.set_summary_point(after_summary, point, 5 if protocol == "5x3" else 9)
        gate = self.root / name
        family = admission.dashboard.family(self.cases[0])
        rows = [
            [profile, protocol, "binding", "after_compiler_sha256", "-", "-", "-", "=", self.digest(after_compiler), "PASS", str(after_compiler)],
            [profile, protocol, "binding", "after_summary", "-", "-", "-", "=", str(after_summary), "PASS", str(after_summary)],
            [profile, protocol, "binding", "before_compiler_sha256", "-", "-", "-", "=", self.digest(before_compiler), "PASS", str(before_compiler)],
            [profile, protocol, "binding", "before_summary", "-", "-", "-", "=", str(before_summary), "PASS", str(before_summary)],
            [profile, protocol, "binding", "effective_cases", "-", "-", "-", "=", ",".join(self.cases), "PASS", ",".join(self.cases)],
            [profile, protocol, "binding", "toolchain_protocol_sha256", "-", "-", "-", "=", self.protocol_sha256, "PASS", "test protocol"],
            [profile, protocol, "binding", "bootstrap_seed", "-", "-", "-", "=", "20260711", "PASS", "20260711"],
            [profile, protocol, "binding", "bootstrap_resamples", "-", "-", "-", "=", "10000", "PASS", "10000"],
            [profile, protocol, f"family:{family}", "family_median_ratio_change_pct", f"{point:.6f}", f"{point:.6f}", f"{point:.6f}", ">=", "0.000000000", "PASS", ""],
            *[
                [profile, protocol, f"case:default/{case}", "case_ratio_change_pct", f"{point:.6f}", "-", "-", ">=", "-1.000000000", "PASS", ""]
                for case in self.cases
            ],
            [profile, protocol, "protocol", "confirmation_required", "-", "-", "-", "=", str(confirmation).lower(), "PASS", "CONFIRM_REQUIRED" if confirmation else "decisive"],
        ]
        gate.write_text(
            "profile\tprotocol\tscope\tmetric\tpoint\tlower\tupper\toperator\tthreshold\tresult\tdetail\n"
            + "".join("\t".join(row) + "\n" for row in sorted(rows)),
            encoding="utf-8",
        )
        return gate

    def make_dashboard_gate(
        self,
        name: str,
        profile: str,
        before_summary: Path,
        after_summary: Path,
        cases: list[str],
        *,
        point: float = 3.0,
    ) -> Path:
        protocol = admission.dashboard.read_toolchain(after_summary)
        self.set_summary_point(after_summary, point, int(protocol["runs"]))
        gate = self.root / name
        status = admission.dashboard.run_gate(
            admission.dashboard.AdmissionGateProfile(profile),
            before_summary,
            after_summary,
            gate,
            requested_cases=cases,
            resamples=100,
            seed=20_260_711,
            spread_threshold=1.0,
        )
        self.assertEqual(0, status)
        return gate

    def make_artifact(
        self,
        name: str,
        utilization: float = 10.0,
        *,
        used: float | None = None,
        cases: list[str] | None = None,
        baseline_compiler: Path | None = None,
        candidate_compiler: Path | None = None,
        toolchain_sha256: str | None = None,
        baseline_inputs: Path | None = None,
        candidate_inputs: Path | None = None,
        mechanism: bool = True,
        scheduler: dict[str, int] | None = None,
    ) -> Path:
        artifact = self.root / name
        if used is None:
            decimal_places = len(str(utilization).partition(".")[2])
            scale = 10**decimal_places
            work_used = round(utilization * scale)
            work_limit = 100 * scale
        else:
            self.assertEqual(int(used), used)
            self.assertGreater(utilization, 0.0)
            work_used = int(used)
            work_limit = round(work_used * 100.0 / utilization)
        self.assertEqual(0, work_limit % 5)
        self.assertAlmostEqual(utilization, work_used / work_limit * 100.0, places=9)
        work_baseline = work_limit // 5
        work_status = "PASS" if work_used <= work_limit else "FAIL"
        cases = cases or self.cases
        baseline_compiler = baseline_compiler or self.before_compiler
        candidate_compiler = candidate_compiler or self.after_compiler
        baseline_inputs = baseline_inputs or self.baseline_inputs
        candidate_inputs = candidate_inputs or self.candidate_inputs
        bindings = {
            "population": ",".join(cases),
            "baseline_input_root": str(baseline_inputs),
            "candidate_input_root": str(candidate_inputs),
            "baseline_input_sha256": self.input_digest(baseline_inputs, cases),
            "candidate_input_sha256": self.input_digest(candidate_inputs, cases),
            "baseline_compiler_path": str(baseline_compiler),
            "candidate_compiler_path": str(candidate_compiler),
            "baseline_compiler_sha256": self.digest(baseline_compiler),
            "candidate_compiler_sha256": self.digest(candidate_compiler),
            "march": "rv64gc",
            "mabi": "lp64d",
            "toolchain_sha256": toolchain_sha256 or self.artifact_toolchain_sha256(),
        }
        rows = [
            ["binding", "-", "-", metric, "-", "-", "-", "-", "0.000000", "PASS", value]
            for metric, value in bindings.items()
        ]
        for logical in ("RISCV_GCC", "RISCV_SIZE", "RISCV_NM", "RISCV_OBJDUMP"):
            path, version = self.tools[logical]
            rows.append(
                ["tool", "-", "-", logical.lower(), "-", "-", "-", "-", "0.000000", "PASS", f"path={path};sha256={self.digest(path)};version={version}"]
            )
        for case in cases:
            rows.extend(
                [
                    ["budget", case, "-", "program_text", "10", "10", "10", "20", "50.000000", "PASS", ""],
                    ["budget", case, "-", "program_rodata", "10", "10", "10", "20", "50.000000", "PASS", ""],
                    ["budget", case, "-", "program_combined", "20", "20", "20", "40", "50.000000", "PASS", ""],
                    ["budget", case, "-", "predicted_text", "-", "-", "10", "20", "50.000000", "PASS", ""],
                    ["budget", case, "-", "predicted_rodata", "-", "-", "10", "20", "50.000000", "PASS", ""],
                    ["budget", case, "-", "predicted_combined", "-", "-", "20", "40", "50.000000", "PASS", ""],
                    ["budget", case, "-", "nodes_cloned", "N/A-candidate-only", "0", "0", "40", "0.000000", "PASS", ""],
                    ["spill", case, "-", "spills", "0", "0", "0", "0", "0.000000", "PASS", "no-new-spills"],
                    ["spill", case, "-", "reloads", "0", "0", "0", "0", "0.000000", "PASS", "no-new-spills"],
                    ["spill", case, "-", "stores", "0", "0", "0", "0", "0.000000", "PASS", "no-new-spills"],
                ]
            )
        rows.append(
            [
                "budget", cases[0], "-", "ir_nodes_visited",
                str(work_baseline), str(work_used), str(work_used), str(work_limit),
                f"{utilization:.6f}", work_status, "",
            ]
        )
        if mechanism:
            rows.append(["mechanism", cases[0], "foo", "frame_ops_removed", "-", "-", "2", "2", "100.000000", "PASS", "frame-layout:frame-fold"])
        if scheduler is not None:
            for case in cases:
                for metric, value in scheduler.items():
                    rows.append(
                        [
                            "containment", case, "main", metric, "-", str(value), str(value),
                            "N/A", "0.000000", "PASS", "reported scheduler statistic",
                        ]
                    )
        for case in cases:
            case_utilization = max(50.0, utilization) if case == cases[0] else 50.0
            case_status = work_status if case == cases[0] else "PASS"
            rows.append(
                [
                    "case", case, "-", "overall", "20", "20", "-", "-",
                    f"{case_utilization:.6f}", case_status, "exact object/stats check",
                ]
            )
        artifact.write_text(
            "kind\tcase\tfunction\tmetric\tbaseline\tcandidate\tused\tlimit\tutilization_pct\tstatus\tdetail\n"
            + "".join("\t".join(row) + "\n" for row in sorted(rows)), encoding="utf-8"
        )
        return artifact

    def p0_row(self) -> list[str]:
        return ["P0", "retained", "infrastructure", "none", "N/A", "-", "-", "-", "-", "-", "-", "-", "-", "-", ""]

    def retained_row(
        self,
        gate: Path,
        artifact: Path,
        *,
        slice_name: str = "P1",
        profile: str = "t2-strong",
        protocol: str = "9x5",
        planning: str = "2",
    ) -> list[str]:
        family, cases = SLICE_SHAPES[slice_name]
        return [
            slice_name, "retained", "strong", profile, planning, family, ",".join(cases), protocol,
            str(self.before_summary), str(self.before_compiler), str(self.after_summary), str(self.after_compiler),
            str(gate), str(artifact), "",
        ]

    def rejected_row(self, slice_name: str) -> list[str]:
        planning = {"P1": "2", "P4-frame": "1", "P4-layout": "1", "P3-sort": "2", "P3-knapsack": "3", "P2": "2"}.get(slice_name, "N/A")
        family, cases = SLICE_SHAPES[slice_name]
        return [slice_name, "rejected", "none", "none", planning, family, ",".join(cases), "-", "-", "-", "-", "-", "-", "-", "not retained"]

    def write_slices(self, name: str, rows: list[list[str]]) -> Path:
        path = self.root / name
        path.write_text(SLICE_HEADER + "".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def run_checker(
        self,
        phase: str,
        slices: Path,
        *,
        final_slices: Path | None = None,
        metadata: Path | None = None,
        output: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        output = output or self.root / f"{phase}-validation.tsv"
        command = [sys.executable, str(SCRIPT), "--phase", phase, "--slices", str(slices), "--output", str(output)]
        if final_slices is not None:
            command.extend(["--final-slices", str(final_slices)])
        if metadata is not None:
            command.extend(["--metadata", str(metadata)])
        return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)

    @staticmethod
    def relative(path: Path) -> str:
        return path.relative_to(ROOT).as_posix()

    def create_manifest(self, output: Path, *includes: Path) -> None:
        command = [
            sys.executable,
            str(MANIFEST_SCRIPT),
            "create",
            "--output",
            str(output),
        ]
        for include in includes:
            command.extend(["--include", str(include)])
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def make_functional_root(
        self, name: str, compiler: Path, cases_directory: str, *, fail: bool = False
    ) -> Path:
        root = self.root / name
        root.mkdir()
        cases = sorted(path.stem for path in (ROOT / cases_directory).glob("*.sy"))
        if fail:
            summary = (
                f"FAIL\t{cases[0]}\toutput-mismatch\tdiff\n"
                "SUMMARY\tpassed=0\tfailed=1\tskipped=0\twork=x\n"
            )
        else:
            summary = "".join(f"PASS\t{case}\n" for case in cases) + (
                f"SUMMARY\tpassed={len(cases)}\tfailed=0\tskipped=0\twork=x\n"
            )
        (root / "summary.tsv").write_text(summary, encoding="utf-8")
        population = "\n".join(cases) + "\n"
        (root / "toolchain.txt").write_text(
            f"compiler_path={compiler}\n"
            f"compiler_sha256={self.digest(compiler)}\n"
            "starlight_opt=-O1\n"
            f"functional_cases_dir={cases_directory}\n"
            "functional_case_filter=\n"
            f"functional_population={','.join(cases)}\n"
            f"functional_population_count={len(cases)}\n"
            f"functional_population_sha256={hashlib.sha256(population.encode()).hexdigest()}\n",
            encoding="utf-8",
        )
        return root

    def write_metadata(self, name: str, values: dict[str, str]) -> Path:
        path = self.root / name
        path.write_text(
            "key\tvalue\n"
            + "".join(f"{key}\t{values[key]}\n" for key in METADATA_KEYS),
            encoding="utf-8",
        )
        return path

    def test_malformed_or_mixed_slice_schema_is_inconclusive(self) -> None:
        malformed = self.root / "malformed.tsv"
        malformed.write_text("slice\tstatus\tkey\tvalue\nP0\tretained\tx\ty\n", encoding="utf-8")
        self.assertEqual(2, self.run_checker("progress", malformed).returncode)

    def test_duplicate_and_out_of_order_slices_are_rejected(self) -> None:
        duplicate = self.write_slices("duplicate.tsv", [self.p0_row(), self.p0_row()])
        self.assertEqual(2, self.run_checker("progress", duplicate).returncode)
        gate = self.make_gate("gate.tsv")
        artifact = self.make_artifact("artifact.tsv")
        out_of_order = self.write_slices("order.tsv", [self.p0_row(), self.retained_row(gate, artifact, slice_name="P4-frame", planning="1")])
        self.assertEqual(2, self.run_checker("progress", out_of_order, output=self.root / "order-output.tsv").returncode)

    def test_selected_initial_result_that_required_confirmation_is_rejected(self) -> None:
        gate = self.make_gate("initial-gate.tsv", protocol="5x3", confirmation=True)
        artifact = self.make_artifact("artifact.tsv")
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact, protocol="5x3")])
        result = self.run_checker("progress", slices)
        self.assertEqual(2, result.returncode)
        self.assertIn("confirmation", result.stderr.lower())

    def test_valid_retained_confirmed_nine_by_five_slice(self) -> None:
        gate = self.make_gate("confirm-gate.tsv")
        artifact = self.make_artifact("artifact.tsv")
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        result = self.run_checker("progress", slices)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_artifact_population_compiler_and_toolchain_bindings_are_exact(self) -> None:
        gate = self.make_gate("gate.tsv")
        one_case = self.make_artifact("one-case.tsv", cases=[self.cases[0]])
        slices = self.write_slices("one-case-slices.tsv", [self.p0_row(), self.retained_row(gate, one_case)])
        result = self.run_checker("progress", slices, output=self.root / "one-case-output.tsv")
        self.assertEqual(2, result.returncode)
        self.assertIn("population", result.stderr.lower())

        wrong_compiler = self.root / "wrong-compiler.bin"
        wrong_compiler.write_bytes(b"wrong compiler")
        wrong_compiler.chmod(0o755)
        compiler_artifact = self.make_artifact(
            "compiler-mismatch.tsv", candidate_compiler=wrong_compiler
        )
        compiler_slices = self.write_slices(
            "compiler-slices.tsv", [self.p0_row(), self.retained_row(gate, compiler_artifact)]
        )
        self.assertEqual(
            2,
            self.run_checker(
                "progress", compiler_slices, output=self.root / "compiler-output.tsv"
            ).returncode,
        )

        toolchain_artifact = self.make_artifact(
            "toolchain-mismatch.tsv", toolchain_sha256="0" * 64
        )
        toolchain_slices = self.write_slices(
            "toolchain-slices.tsv", [self.p0_row(), self.retained_row(gate, toolchain_artifact)]
        )
        self.assertEqual(
            2,
            self.run_checker(
                "progress", toolchain_slices, output=self.root / "toolchain-output.tsv"
            ).returncode,
        )

    def test_artifact_requires_every_case_hard_shape_and_spill_row(self) -> None:
        for label, predicate in (
            (
                "budget",
                lambda fields: fields[0] == "budget"
                and fields[1] == self.cases[1]
                and fields[3] == "program_rodata",
            ),
            (
                "spill",
                lambda fields: fields[0] == "spill"
                and fields[1] == self.cases[2]
                and fields[3] == "reloads",
            ),
        ):
            artifact = self.make_artifact(f"incomplete-{label}.tsv")
            lines = artifact.read_text(encoding="utf-8").splitlines()
            artifact.write_text(
                "\n".join(
                    line
                    for line in lines
                    if line == lines[0] or not predicate(line.split("\t"))
                )
                + "\n",
                encoding="utf-8",
            )
            with self.subTest(label=label), self.assertRaises(admission.AdmissionError):
                admission.parse_artifact(artifact)

    def test_artifact_recomputes_budget_mechanism_and_spill_pass_semantics(self) -> None:
        mutations = {
            "budget": lambda fields: fields.__setitem__(6, "1000")
            if fields[0] == "budget"
            else None,
            "budget-utilization": lambda fields: fields.__setitem__(8, "49.000000")
            if fields[0] == "budget" and fields[3] == "program_text"
            else None,
            "mechanism": lambda fields: fields.__setitem__(7, "3")
            if fields[0] == "mechanism"
            else None,
            "spill": lambda fields: fields.__setitem__(5, "1")
            if fields[0] == "spill"
            else None,
        }
        for label, mutate in mutations.items():
            artifact = self.make_artifact(f"forged-{label}.tsv")
            lines = artifact.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(lines[1:], 1):
                fields = line.split("\t")
                before = list(fields)
                mutate(fields)
                if fields != before:
                    lines[index] = "\t".join(fields)
                    break
            artifact.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.subTest(label=label), self.assertRaises(admission.AdmissionError):
                admission.parse_artifact(artifact)

    def test_artifact_rejects_duplicate_hard_metric_and_unknown_row_kind(self) -> None:
        for label, mutate in (
            (
                "duplicate",
                lambda lines: lines.append(
                    next(
                        line
                        for line in lines[1:]
                        if line.startswith("budget\tmany_mat_cal-1\t-\tprogram_text\t")
                    )
                ),
            ),
            (
                "unknown",
                lambda lines: lines.append(
                    "forged\tmany_mat_cal-1\t-\tunknown\t-\t-\t-\t-\t"
                    "0.000000\tPASS\tunknown row"
                ),
            ),
        ):
            artifact = self.make_artifact(f"forged-{label}.tsv")
            lines = artifact.read_text(encoding="utf-8").splitlines()
            mutate(lines)
            artifact.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.subTest(label=label), self.assertRaises(admission.AdmissionError):
                admission.parse_artifact(artifact)

    def test_t4_sixty_case_artifact_uses_the_complete_hard_shape(self) -> None:
        self.cases = T4_CASES
        self.baseline_inputs = self.make_inputs("t4-hard-baseline", T4_CASES)
        self.candidate_inputs = self.make_inputs("t4-hard-candidate", T4_CASES)
        artifact = admission.parse_artifact(self.make_artifact("t4-hard-shape.tsv"))
        self.assertEqual(tuple(T4_CASES), artifact.population)
        mandatory_rows = [
            row
            for row in artifact.budgets
            if row["metric"] in admission.MANDATORY_BUDGET_METRICS
        ]
        self.assertEqual(len(T4_CASES) * 7, len(mandatory_rows))

    def test_summary_dependency_rows_seal_raw_toolchain_and_compile_sidecars(self) -> None:
        rows = admission.summary_dependency_rows(
            self.before_summary, self.cases, "P1:baseline"
        )
        expected = {
            self.before_summary.parent / "toolchain.txt",
            self.before_summary.parent / "compile-times.tsv",
            *(
                self.before_summary.parent / case / side / "time.times.tsv"
                for case in self.cases
                for side in ("gcc", "starlight")
            ),
        }
        self.assertEqual(len(expected), len(rows))
        self.assertEqual(
            {path.relative_to(ROOT).as_posix() for path in expected},
            {row[2] for row in rows},
        )
        self.assertTrue(all(row[0] == "summary-dependency" for row in rows))
        self.assertTrue(all(row[1] == "P1:baseline" for row in rows))
        self.assertEqual(
            {self.digest(path) for path in expected}, {row[4] for row in rows}
        )

        with tempfile.TemporaryDirectory(prefix="task2-external-") as directory:
            external = Path(directory) / "evidence.tsv"
            external.write_text("external\n", encoding="utf-8")
            self.assertEqual(str(external.resolve()), admission.external_row(
                "external", "test", external
            )[2])

    def test_validation_coalesces_shared_sidecars_and_preserves_roles(self) -> None:
        gate = self.make_gate("shared-sidecar-gate.tsv", point=0.0)
        lines = self.after_summary.read_text(encoding="utf-8").splitlines()
        updated = [lines[0]]
        for line in lines[1:]:
            fields = line.split("\t")
            fields[7] = str(
                self.before_summary.parent / fields[0] / "gcc" / "x.s"
            )
            updated.append("\t".join(fields))
        self.after_summary.write_text("\n".join(updated) + "\n", encoding="utf-8")
        artifact = self.make_artifact("shared-sidecar-artifact.tsv")
        slices = self.write_slices(
            "shared-sidecar-slices.tsv",
            [self.p0_row(), self.retained_row(gate, artifact)],
        )
        output = self.root / "shared-sidecar-validation.tsv"
        result = self.run_checker("progress", slices, output=output)
        self.assertEqual(0, result.returncode, result.stderr)
        rows = admission.read_table(output, admission.OUTPUT_HEADER)
        dependencies = [row for row in rows if row["kind"] == "summary-dependency"]
        self.assertEqual(
            len(dependencies), len({row["path"] for row in dependencies})
        )
        shared = [
            row
            for row in dependencies
            if row["path"].endswith(
                f"/{self.cases[0]}/gcc/time.times.tsv"
            )
        ]
        self.assertEqual(1, len(shared))
        self.assertIn("P1:baseline", shared[0]["detail"])
        self.assertIn("P1:candidate", shared[0]["detail"])

    def test_gate_requires_the_exact_closed_row_population(self) -> None:
        gate = self.make_gate("gate.tsv")
        lines = gate.read_text(encoding="utf-8").splitlines()
        gate.write_text(
            "\n".join(line for line in lines if "\tbootstrap_seed\t" not in line) + "\n",
            encoding="utf-8",
        )
        artifact = self.make_artifact("artifact.tsv")
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        result = self.run_checker("progress", slices)
        self.assertEqual(2, result.returncode)
        self.assertIn("gate", result.stderr.lower())

    def test_forged_gate_numeric_point_is_rejected_against_bound_summaries(self) -> None:
        gate = self.make_gate("forged-gate.tsv", point=2.0)
        self.set_summary_point(self.after_summary, 0.0, 9)
        artifact = self.make_artifact("artifact.tsv")
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        result = self.run_checker("progress", slices)
        self.assertEqual(2, result.returncode)
        self.assertIn("gate", result.stderr.lower())

    def test_gate_replay_rejects_pass_rows_when_recomputed_comparator_fails(self) -> None:
        gate_path = self.make_gate("false-pass-gate.tsv", point=-2.0)
        gate = admission.parse_gate(gate_path)
        with self.assertRaises(admission.AdmissionError):
            admission.validate_gate_replay(
                gate,
                self.before_summary,
                self.after_summary,
                self.cases,
                "many_mat_cal",
            )

    def test_gate_comparator_preserves_t4_strict_and_inclusive_boundaries(self) -> None:
        self.assertFalse(admission.gate_comparison_passes(0.5, ">", 0.5))
        self.assertTrue(admission.gate_comparison_passes(-1.0, ">=", -1.0))
        self.assertTrue(admission.gate_comparison_passes(5.0, "<=", 5.0))

    def test_gate_replay_rejects_bootstrap_seed_shopping(self) -> None:
        gate_path = self.make_gate("seed-shopping.tsv", point=2.0)
        lines = []
        for line in gate_path.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) == len(admission.GATE_HEADER) and fields[3] == "bootstrap_seed":
                fields[8] = "1"
                fields[10] = "1"
            lines.append("\t".join(fields))
        gate_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        gate = admission.parse_gate(gate_path)
        with self.assertRaises(admission.AdmissionError):
            admission.validate_gate_replay(
                gate,
                self.before_summary,
                self.after_summary,
                self.cases,
                "many_mat_cal",
            )

    def test_real_dashboard_gate_rows_and_numbers_replay_exactly(self) -> None:
        from scripts.tests.test_perf_dashboard import BootstrapDiffTests

        fixture = BootstrapDiffTests(methodName="runTest")
        fixture.setUp()
        try:
            before = fixture.make_result("before", fixture.triplet([0.0, 0.0, 0.0]))
            after = fixture.make_result("after", fixture.triplet([3.0, 3.0, 3.0]))
            status, _, stderr, gate_path = fixture.run_gate(
                "t2-strong", before, after, "real-gate.tsv", "--cases", *self.cases
            )
            self.assertEqual(0, status, stderr)
            gate = admission.parse_gate(gate_path)
            admission.validate_gate_replay(
                gate,
                before,
                after,
                self.cases,
                "many_mat_cal",
                required_resamples=100,
            )
        finally:
            fixture.tearDown()

    def test_real_t3_and_t4_gate_replay_rejects_forged_numeric_rows(self) -> None:
        from scripts.tests.test_perf_dashboard import BootstrapDiffTests

        fixture = BootstrapDiffTests(methodName="runTest")
        fixture.setUp()
        try:
            for profile, cases, metric in (
                (
                    "t3",
                    sorted(admission.dashboard.T3_SENTINEL_CASES),
                    "fixed_population_geomean_ratio_change_pct",
                ),
                ("t4", T4_CASES, "overall_confidence_lower_pct"),
            ):
                before = fixture.make_result(
                    f"{profile}-before", {case: 100.0 for case in cases}
                )
                after = fixture.make_result(
                    f"{profile}-after", {case: 103.0 for case in cases}
                )
                status, _, stderr, gate_path = fixture.run_gate(
                    profile,
                    before,
                    after,
                    f"{profile}-gate.tsv",
                    "--cases",
                    *cases,
                )
                self.assertEqual(0, status, stderr)
                gate = admission.parse_gate(gate_path)
                admission.validate_gate_replay(
                    gate, before, after, cases, "-", required_resamples=100
                )

                lines = gate_path.read_text(encoding="utf-8").splitlines()
                for index, line in enumerate(lines):
                    fields = line.split("\t")
                    if len(fields) > 4 and fields[3] == metric:
                        fields[4] = "99.000000000"
                        lines[index] = "\t".join(fields)
                        break
                gate_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                forged = admission.parse_gate(gate_path)
                with self.assertRaises(admission.AdmissionError):
                    admission.validate_gate_replay(
                        forged, before, after, cases, "-", required_resamples=100
                    )
        finally:
            fixture.tearDown()

    def test_rejected_slice_still_binds_its_fixed_family_and_cases(self) -> None:
        row = self.rejected_row("P1")
        row[5] = "wrong-family"
        slices = self.write_slices("slices.tsv", [self.p0_row(), row])
        result = self.run_checker("progress", slices)
        self.assertEqual(2, result.returncode)

    def test_p5_cannot_use_retained_strong_to_bypass_containment(self) -> None:
        family, cases = SLICE_SHAPES["P5"]
        row = dict(
            zip(
                admission.SLICE_HEADER,
                [
                    "P5",
                    "retained",
                    "strong",
                    "t2-strong",
                    "N/A",
                    family,
                    ",".join(cases),
                    "9x5",
                    "baseline.tsv",
                    "baseline.bin",
                    "candidate.tsv",
                    "candidate.bin",
                    "gate.tsv",
                    "artifact.tsv",
                    "",
                ],
            )
        )
        with self.assertRaises(admission.AdmissionError):
            admission.validate_slice_shape(row)

    def test_profile_gate_path_and_compiler_digest_mismatch_are_rejected(self) -> None:
        gate = self.make_gate("gate.tsv")
        artifact = self.make_artifact("artifact.tsv")
        wrong_profile = self.write_slices("profile.tsv", [self.p0_row(), self.retained_row(gate, artifact, profile="t2-conditional")])
        self.assertEqual(2, self.run_checker("progress", wrong_profile).returncode)
        self.after_compiler.write_bytes(b"changed")
        mismatch = self.write_slices("digest.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        self.assertEqual(2, self.run_checker("progress", mismatch, output=self.root / "digest-output.tsv").returncode)

    def test_exact_79_999_percent_utilization_continues(self) -> None:
        gate = self.make_gate("gate.tsv", point=0.0)
        artifact = self.make_artifact("artifact.tsv", 79.999)
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        self.assertEqual(0, self.run_checker("progress", slices).returncode)

    def test_exact_eighty_percent_pauses_without_planning_lower_benefit(self) -> None:
        gate = self.make_gate("gate.tsv", point=1.999)
        artifact = self.make_artifact("artifact.tsv", 80.0)
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        result = self.run_checker("progress", slices)
        self.assertEqual(1, result.returncode)
        self.assertIn("frozen", result.stdout + result.stderr)

    def test_exact_eighty_percent_continues_after_planning_lower_benefit(self) -> None:
        gate = self.make_gate("gate.tsv", point=2.0)
        artifact = self.make_artifact("artifact.tsv", 80.0)
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        self.assertEqual(0, self.run_checker("progress", slices).returncode)

    def test_later_growth_in_frozen_dimension_is_rejected(self) -> None:
        self.cases = list(SLICE_SHAPES["P4-frame"][1])
        self.before_summary, self.before_compiler = self.make_result("knapsack-before")
        self.after_summary, self.after_compiler = self.make_result("knapsack-after")
        self.baseline_inputs = self.make_inputs("knapsack-baseline-inputs")
        self.candidate_inputs = self.make_inputs("knapsack-candidate-inputs")
        gate1 = self.make_gate("gate1.tsv", point=2.0)
        artifact1 = self.make_artifact("artifact1.tsv", 80.0, used=80)
        gate2 = self.make_gate("gate2.tsv", point=2.0)
        artifact2 = self.make_artifact("artifact2.tsv", 81.0, used=81)
        rows = [
            self.p0_row(),
            self.rejected_row("P1"),
            self.retained_row(gate1, artifact1, slice_name="P4-frame", planning="1"),
            self.rejected_row("P4-layout"),
            self.rejected_row("P3-sort"),
            self.retained_row(gate2, artifact2, slice_name="P3-knapsack", planning="3"),
        ]
        slices = self.write_slices("slices.tsv", rows)
        self.assertEqual(1, self.run_checker("progress", slices).returncode)

    def test_above_one_hundred_percent_is_rejected(self) -> None:
        gate = self.make_gate("gate.tsv", point=3.0)
        artifact = self.make_artifact("artifact.tsv", 100.001)
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        self.assertEqual(2, self.run_checker("progress", slices).returncode)

    def complete_prefreeze(self, point: float) -> tuple[Path, Path, Path]:
        gate = self.make_gate("gate.tsv", point=point)
        artifact = self.make_artifact("artifact.tsv")
        rows = [self.p0_row(), self.retained_row(gate, artifact)]
        rows.extend(self.rejected_row(name) for name in ORDER[2:])
        return self.write_slices("prefreeze.tsv", rows), gate, artifact

    def write_final(
        self,
        gate: Path,
        artifact: Path,
        *,
        protocol: str = "9x5",
        omit: str | None = None,
        p0_artifact: Path | None = None,
        final_summary: Path | None = None,
    ) -> Path:
        p0_artifact = p0_artifact or artifact
        final_summary = final_summary or self.after_summary
        rows = []
        for slice_name in ORDER:
            if slice_name == omit:
                continue
            if slice_name == "P0":
                rows.append([slice_name, "retained", "-", "-", "-", str(p0_artifact), ""])
            elif slice_name == "P1":
                rows.append([slice_name, "retained", protocol, str(final_summary), str(gate), str(artifact), ""])
            else:
                rows.append([slice_name, "rejected", "-", "-", "-", "-", "not retained"])
        path = self.root / "final.tsv"
        path.write_text(FINAL_HEADER + "".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def make_final_evidence(self, *, point: float = 2.0) -> dict[str, Path]:
        slices, _, _ = self.complete_prefreeze(point)
        prefreeze_validation = self.root / "prefreeze-validation.tsv"
        prefreeze = self.run_checker(
            "prefreeze", slices, output=prefreeze_validation
        )
        self.assertEqual(0, prefreeze.returncode, prefreeze.stderr)

        frozen = self.root / "frozen-compiler.bin"
        frozen.write_bytes(b"frozen compiler")
        frozen.chmod(0o755)

        final_summary, final_compiler = self.make_result(
            "p1-final-result", compiler_bytes=frozen.read_bytes()
        )
        final_gate = self.make_gate(
            "p1-final-gate.tsv",
            point=point,
            after_summary=final_summary,
            after_compiler=final_compiler,
        )
        final_inputs = self.make_inputs("p1-final-inputs")
        final_artifact = self.make_artifact(
            "p1-final-artifact.tsv",
            baseline_compiler=self.before_compiler,
            candidate_compiler=frozen,
            baseline_inputs=self.baseline_inputs,
            candidate_inputs=final_inputs,
        )

        t3_cases = sorted(admission.dashboard.T3_SENTINEL_CASES)
        t3_before, _ = self.make_result(
            "t3-before", runs=5, iterations=3, cases=t3_cases
        )
        t3_after, _ = self.make_result(
            "t3-after",
            runs=5,
            iterations=3,
            cases=t3_cases,
            compiler_bytes=frozen.read_bytes(),
        )
        t3_gate = self.make_dashboard_gate(
            "t3-gate.tsv", "t3", t3_before, t3_after, t3_cases
        )
        t3_gate_lines = []
        for line in t3_gate.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) == len(admission.GATE_HEADER) and fields[3] == "bootstrap_resamples":
                fields[8] = "10000"
                fields[10] = "10000"
            t3_gate_lines.append("\t".join(fields))
        t3_gate.write_text("\n".join(t3_gate_lines) + "\n", encoding="utf-8")

        t4_before, t4_before_compiler = self.make_result(
            "t4-before", runs=5, iterations=3, cases=T4_CASES
        )
        t4_after, t4_after_compiler = self.make_result(
            "t4-after",
            runs=5,
            iterations=3,
            cases=T4_CASES,
            compiler_bytes=frozen.read_bytes(),
        )
        t4_gate = self.make_dashboard_gate(
            "t4-gate.tsv", "t4", t4_before, t4_after, T4_CASES
        )
        t4_gate_lines = []
        for line in t4_gate.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) == len(admission.GATE_HEADER) and fields[3] == "bootstrap_resamples":
                fields[8] = "10000"
                fields[10] = "10000"
            t4_gate_lines.append("\t".join(fields))
        t4_gate.write_text("\n".join(t4_gate_lines) + "\n", encoding="utf-8")
        t4_baseline_inputs = self.make_inputs("t4-baseline-inputs", T4_CASES)
        t4_candidate_inputs = self.make_inputs("t4-candidate-inputs", T4_CASES)
        t4_artifact = self.make_artifact(
            "t4-shape-check.tsv",
            cases=T4_CASES,
            baseline_compiler=t4_before_compiler,
            candidate_compiler=frozen,
            baseline_inputs=t4_baseline_inputs,
            candidate_inputs=t4_candidate_inputs,
        )
        final_slices = self.write_final(
            final_gate,
            final_artifact,
            p0_artifact=t4_artifact,
            final_summary=final_summary,
        )

        functional = self.make_functional_root(
            "functional", frozen, "Test_Cases/functional"
        )
        hfunctional = self.make_functional_root(
            "hfunctional", frozen, "Test_Cases/h_functional"
        )
        source = self.root / "candidate-source.txt"
        source.write_text("candidate source\n", encoding="utf-8")
        source_manifest = self.root / "candidate-source.tsv"
        compiler_manifest = self.root / "compiler-manifest.tsv"
        self.create_manifest(source_manifest, source, ROOT / "Test_Cases")
        self.create_manifest(compiler_manifest, frozen)
        review = self.root / "review-record.tsv"
        review.write_text(
            "review\tfinding\tdisposition\tevidence\n"
            "correctness-legality-analysis-invalidation\tnone\tclean\tcorrectness review clean\n"
            "profitability-cost-model-budget\tnone\tclean\tprofitability review clean\n",
            encoding="utf-8",
        )

        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
        git_status = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.encode("utf-8")
        values = {
            "schema_version": "1",
            "generation": "g01",
            "git_head": git_head,
            "git_status_sha256": hashlib.sha256(git_status).hexdigest(),
            "source_manifest": self.relative(source_manifest),
            "source_manifest_sha256": self.digest(source_manifest),
            "compiler_manifest": self.relative(compiler_manifest),
            "frozen_compiler": self.relative(frozen),
            "frozen_compiler_sha256": self.digest(frozen),
            "review_record": self.relative(review),
            "retained_slices": self.relative(slices),
            "prefreeze_validation": self.relative(prefreeze_validation),
            "sentinel_summary": self.relative(t3_after),
            "sentinel_gate": self.relative(t3_gate),
            "functional_result_root": self.relative(functional),
            "hfunctional_result_root": self.relative(hfunctional),
            "t4_baseline_summary": self.relative(t4_before),
            "t4_candidate_summary": self.relative(t4_after),
            "t4_gate": self.relative(t4_gate),
            "t4_shape_check": self.relative(t4_artifact),
            "final_slices": self.relative(final_slices),
            "architecture_docs": ",".join(
                sorted(
                    (
                        "docs/cfg-mir.md",
                        "docs/compiler-architecture.md",
                        "docs/optimization-pipeline.md",
                    )
                )
            ),
        }
        metadata = self.write_metadata("metadata.tsv", values)
        return {
            "slices": slices,
            "final_slices": final_slices,
            "metadata": metadata,
            "source": source,
            "source_manifest": source_manifest,
            "compiler_manifest": compiler_manifest,
            "frozen": frozen,
            "functional": functional,
            "hfunctional": hfunctional,
            "t3_summary": t3_after,
            "t3_gate": t3_gate,
            "t4_before": t4_before,
            "t4_after": t4_after,
            "t4_gate": t4_gate,
            "t4_artifact": t4_artifact,
            "p1_final_artifact": final_artifact,
        }

    def test_final_requires_a_p1_to_p4_planning_lower_winner(self) -> None:
        slices, gate, artifact = self.complete_prefreeze(1.999)
        final = self.write_final(gate, artifact)
        rows = admission.read_table(slices, admission.SLICE_HEADER)
        _, evidence, _, _ = admission.validate_prefreeze_rows(rows, complete=True)
        _, status = admission.validate_final(rows, final, evidence)
        self.assertEqual(1, status)

    def test_final_accepts_one_exact_planning_lower_winner(self) -> None:
        slices, gate, artifact = self.complete_prefreeze(2.0)
        final = self.write_final(gate, artifact)
        rows = admission.read_table(slices, admission.SLICE_HEADER)
        _, evidence, _, _ = admission.validate_prefreeze_rows(rows, complete=True)
        _, status = admission.validate_final(rows, final, evidence)
        self.assertEqual(0, status)

    def test_final_rejects_missing_row(self) -> None:
        slices, gate, artifact = self.complete_prefreeze(2.0)
        final = self.write_final(gate, artifact, omit="P5")
        self.assertEqual(2, self.run_checker("final", slices, final_slices=final).returncode)

    def test_final_five_by_three_cannot_replace_confirmed_slice(self) -> None:
        slices, _, artifact = self.complete_prefreeze(2.0)
        final_summary, final_compiler = self.make_result("final-result", runs=5, iterations=3)
        final_gate = self.make_gate(
            "final-gate.tsv", protocol="5x3", point=2.0,
            after_summary=final_summary, after_compiler=final_compiler,
        )
        final = self.write_final(final_gate, artifact, protocol="5x3")
        self.assertEqual(2, self.run_checker("final", slices, final_slices=final).returncode)

    def test_final_phase_requires_metadata(self) -> None:
        slices, gate, artifact = self.complete_prefreeze(2.0)
        final = self.write_final(gate, artifact)
        result = self.run_checker("final", slices, final_slices=final)
        self.assertEqual(2, result.returncode)
        self.assertIn("metadata", result.stderr.lower())

    def test_final_metadata_keys_are_exact_unique_and_ordered(self) -> None:
        bundle = self.make_final_evidence()
        lines = bundle["metadata"].read_text(encoding="utf-8").splitlines()
        variants = {
            "missing": lines[:-1],
            "reordered": [lines[0], lines[2], lines[1], *lines[3:]],
            "duplicate": [*lines, lines[-1]],
        }
        for name, content in variants.items():
            metadata = self.root / f"metadata-{name}.tsv"
            metadata.write_text("\n".join(content) + "\n", encoding="utf-8")
            result = self.run_checker(
                "final",
                bundle["slices"],
                final_slices=bundle["final_slices"],
                metadata=metadata,
                output=self.root / f"validation-{name}.tsv",
            )
            self.assertEqual(2, result.returncode, (name, result.stderr))

        absolute_lines = list(lines)
        source_index = METADATA_KEYS.index("source_manifest") + 1
        absolute_lines[source_index] = (
            "source_manifest\t" + str(bundle["source_manifest"])
        )
        absolute = self.root / "metadata-absolute.tsv"
        absolute.write_text("\n".join(absolute_lines) + "\n", encoding="utf-8")
        result = self.run_checker(
            "final",
            bundle["slices"],
            final_slices=bundle["final_slices"],
            metadata=absolute,
            output=self.root / "validation-absolute.tsv",
        )
        self.assertEqual(2, result.returncode)

    def test_final_requires_the_fixed_two_clean_reviews(self) -> None:
        bundle = self.make_final_evidence()
        review = self.root / "review-record.tsv"
        review.write_text(
            "review\tfinding\tdisposition\tevidence\n"
            "correctness-legality-analysis-invalidation\tbug\tdeferred\topen finding\n"
            "profitability-cost-model-budget\tnone\tclean\tprofitability review clean\n",
            encoding="utf-8",
        )
        result = self.run_checker(
            "final",
            bundle["slices"],
            final_slices=bundle["final_slices"],
            metadata=bundle["metadata"],
            output=self.root / "review-validation.tsv",
        )
        self.assertEqual(2, result.returncode)

    def test_final_rejects_changed_source_and_compiler_manifest_state(self) -> None:
        bundle = self.make_final_evidence()
        original_source = bundle["source"].read_bytes()
        bundle["source"].write_bytes(b"changed source")
        source_result = self.run_checker(
            "final",
            bundle["slices"],
            final_slices=bundle["final_slices"],
            metadata=bundle["metadata"],
            output=self.root / "source-changed-validation.tsv",
        )
        self.assertEqual(2, source_result.returncode)
        bundle["source"].write_bytes(original_source)

        bundle["frozen"].write_bytes(b"changed compiler")
        compiler_result = self.run_checker(
            "final",
            bundle["slices"],
            final_slices=bundle["final_slices"],
            metadata=bundle["metadata"],
            output=self.root / "compiler-changed-validation.tsv",
        )
        self.assertEqual(2, compiler_result.returncode)

    def test_final_cross_artifact_bindings_and_fully_valid_fixture(self) -> None:
        bundle = self.make_final_evidence()

        def run(label: str, *, metadata: Path | None = None, final: Path | None = None) -> subprocess.CompletedProcess[str]:
            return self.run_checker(
                "final",
                bundle["slices"],
                final_slices=final or bundle["final_slices"],
                metadata=metadata or bundle["metadata"],
                output=self.root / f"{label}-validation.tsv",
            )

        original_t3 = bundle["t3_summary"].read_bytes()
        t3_lines = original_t3.decode("utf-8").splitlines()
        bundle["t3_summary"].write_text("\n".join([t3_lines[0], *t3_lines[2:]]) + "\n", encoding="utf-8")
        self.assertEqual(2, run("bad-t3").returncode)
        bundle["t3_summary"].write_bytes(original_t3)

        original_t4 = bundle["t4_after"].read_bytes()
        t4_lines = original_t4.decode("utf-8").splitlines()
        bundle["t4_after"].write_text("\n".join([t4_lines[0], *t4_lines[2:]]) + "\n", encoding="utf-8")
        self.assertEqual(2, run("bad-t4").returncode)
        bundle["t4_after"].write_bytes(original_t4)

        swapped_baseline_inputs = self.make_inputs("p1-swapped-final-baseline")
        swapped_candidate_inputs = self.make_inputs("p1-swapped-final-candidate")
        swapped_artifact = self.make_artifact(
            "p1-swapped-final-artifact.tsv",
            baseline_compiler=self.before_compiler,
            candidate_compiler=bundle["frozen"],
            baseline_inputs=swapped_baseline_inputs,
            candidate_inputs=swapped_candidate_inputs,
        )
        swapped_final = self.root / "swapped-baseline-final.tsv"
        swapped_lines = bundle["final_slices"].read_text(encoding="utf-8").splitlines()
        swapped_p1 = swapped_lines[2].split("\t")
        swapped_p1[5] = str(swapped_artifact)
        swapped_final.write_text(
            "\n".join([swapped_lines[0], swapped_lines[1], "\t".join(swapped_p1), *swapped_lines[3:]])
            + "\n",
            encoding="utf-8",
        )
        metadata_rows = admission.read_table(bundle["metadata"], ["key", "value"])
        swapped_metadata_values = {row["key"]: row["value"] for row in metadata_rows}
        swapped_metadata_values["final_slices"] = self.relative(swapped_final)
        swapped_metadata = self.write_metadata(
            "swapped-baseline-metadata.tsv", swapped_metadata_values
        )
        swapped_result = run(
            "swapped-baseline", final=swapped_final, metadata=swapped_metadata
        )
        self.assertEqual(2, swapped_result.returncode)
        self.assertIn("baseline binding", swapped_result.stderr.lower())

        wrong_final = self.root / "wrong-p0-final.tsv"
        final_lines = bundle["final_slices"].read_text(encoding="utf-8").splitlines()
        p0 = final_lines[1].split("\t")
        p0[5] = str(bundle["p1_final_artifact"])
        wrong_final.write_text(
            "\n".join([final_lines[0], "\t".join(p0), *final_lines[2:]]) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(2, run("wrong-p0", final=wrong_final).returncode)

        functional_summary = bundle["functional"] / "summary.tsv"
        original_functional = functional_summary.read_bytes()
        functional_summary.write_text(
            "FAIL\tcase-1\toutput-mismatch\tdiff\n"
            "SUMMARY\tpassed=0\tfailed=1\tskipped=0\twork=x\n",
            encoding="utf-8",
        )
        self.assertEqual(2, run("functional-fail").returncode)
        functional_summary.write_bytes(original_functional)
        functional_lines = original_functional.decode("utf-8").splitlines()
        summary_fields = functional_lines[-1].split("\t")
        summary_fields[1] = f"passed={len(functional_lines)}"
        functional_summary.write_text(
            "\n".join([*functional_lines[:-1], "\t".join(summary_fields)]) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(2, run("functional-count").returncode)
        functional_summary.write_bytes(original_functional)

        functional_toolchain = bundle["functional"] / "toolchain.txt"
        original_toolchain = functional_toolchain.read_bytes()
        functional_toolchain.write_text(
            original_toolchain.decode("utf-8").replace(
                "functional_case_filter=\n", "functional_case_filter=00_main\n"
            ),
            encoding="utf-8",
        )
        self.assertEqual(2, run("functional-filter").returncode)
        functional_toolchain.write_bytes(original_toolchain)

        forged_values = {key: "forged" for key in METADATA_KEYS}
        forged_values["schema_version"] = "1"
        forged_values["generation"] = "g01"
        forged = self.write_metadata("forged-metadata.tsv", forged_values)
        self.assertEqual(2, run("forged", metadata=forged).returncode)

        valid = run("valid")
        self.assertEqual(0, valid.returncode, valid.stderr)

    def test_final_validation_seals_prefreeze_final_t3_and_t4_dependencies(self) -> None:
        bundle = self.make_final_evidence()
        output = self.root / "final-dependencies-validation.tsv"
        result = self.run_checker(
            "final",
            bundle["slices"],
            final_slices=bundle["final_slices"],
            metadata=bundle["metadata"],
            output=output,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        rows = admission.read_table(output, admission.OUTPUT_HEADER)
        dependencies = {
            row["path"]: row
            for row in rows
            if row["kind"] == "summary-dependency"
        }
        self.assertEqual(
            len(dependencies),
            sum(row["kind"] == "summary-dependency" for row in rows),
        )

        final_rows = admission.read_table(bundle["final_slices"], admission.FINAL_HEADER)
        final_p1_summary = Path(
            next(row for row in final_rows if row["slice"] == "P1")[
                "final_candidate_summary"
            ]
        )
        t3_gate = admission.parse_gate(bundle["t3_gate"])
        expected = (
            ("P1:baseline", self.before_summary, self.cases),
            ("P1:candidate", self.after_summary, self.cases),
            ("P1:final-baseline", self.before_summary, self.cases),
            ("P1:final-candidate", final_p1_summary, self.cases),
            (
                "T3:baseline",
                Path(t3_gate.bindings["before_summary"]),
                sorted(admission.dashboard.T3_SENTINEL_CASES),
            ),
            (
                "T3:candidate",
                Path(t3_gate.bindings["after_summary"]),
                sorted(admission.dashboard.T3_SENTINEL_CASES),
            ),
            ("T4:baseline", bundle["t4_before"], T4_CASES),
            ("T4:candidate", bundle["t4_after"], T4_CASES),
        )
        for role, summary, cases in expected:
            for dependency in admission.summary_dependency_rows(summary, cases, role):
                sealed = dependencies[dependency[2]]
                self.assertEqual(dependency[4], sealed["sha256"])
                self.assertIn(f"{role}[", sealed["detail"])

    def test_p5_containment_rejects_any_move_or_unrejected_proposal(self) -> None:
        cases = list(SLICE_SHAPES["P5"][1])
        self.cases = cases
        self.baseline_inputs = self.make_inputs("p5-baseline", cases)
        self.candidate_inputs = self.make_inputs("p5-candidate", cases)
        for case in cases:
            (self.candidate_inputs / f"{case}.s").write_bytes(
                (self.baseline_inputs / f"{case}.s").read_bytes()
            )
        for label, scheduler in (
            (
                "valid",
                {"loads_hoisted": 0, "loads_moved": 0, "proposals": 3, "rejected_speculative": 3},
            ),
            (
                "move",
                {"loads_hoisted": 0, "loads_moved": 1, "proposals": 3, "rejected_speculative": 3},
            ),
            (
                "accepted",
                {"loads_hoisted": 0, "loads_moved": 0, "proposals": 3, "rejected_speculative": 2},
            ),
        ):
            artifact_path = self.make_artifact(
                f"p5-{label}.tsv",
                cases=cases,
                mechanism=False,
                scheduler=scheduler,
            )
            artifact = admission.parse_artifact(artifact_path)
            if label == "valid":
                admission.validate_p5_containment(artifact, cases)
            else:
                with self.assertRaises(admission.AdmissionError):
                    admission.validate_p5_containment(artifact, cases)

    def test_final_p5_reuses_original_baseline_toolchain_and_frozen_candidate(self) -> None:
        cases = list(SLICE_SHAPES["P5"][1])
        self.cases = cases
        baseline_inputs = self.make_inputs("p5-final-baseline", cases)
        admitted_inputs = self.make_inputs("p5-admitted-candidate", cases)
        final_inputs = self.make_inputs("p5-frozen-candidate", cases)
        for case in cases:
            assembly = (baseline_inputs / f"{case}.s").read_bytes()
            (admitted_inputs / f"{case}.s").write_bytes(assembly)
            (final_inputs / f"{case}.s").write_bytes(assembly)
        scheduler = {
            "loads_hoisted": 0,
            "loads_moved": 0,
            "proposals": 3,
            "rejected_speculative": 3,
        }
        original = admission.parse_artifact(
            self.make_artifact(
                "p5-original-containment.tsv",
                cases=cases,
                baseline_inputs=baseline_inputs,
                candidate_inputs=admitted_inputs,
                mechanism=False,
                scheduler=scheduler,
            )
        )
        frozen = self.root / "p5-frozen.bin"
        frozen.write_bytes(b"p5 frozen compiler")
        frozen.chmod(0o755)
        valid = admission.parse_artifact(
            self.make_artifact(
                "p5-final-containment.tsv",
                cases=cases,
                baseline_inputs=baseline_inputs,
                candidate_inputs=final_inputs,
                candidate_compiler=frozen,
                mechanism=False,
                scheduler=scheduler,
            )
        )
        admission.validate_final_p5_containment(original, valid, cases, frozen)

        wrong_baseline = self.make_inputs("p5-wrong-baseline", cases)
        wrong_candidate = self.make_inputs("p5-wrong-candidate", cases)
        for case in cases:
            (wrong_candidate / f"{case}.s").write_bytes(
                (wrong_baseline / f"{case}.s").read_bytes()
            )
        changed_baseline = admission.parse_artifact(
            self.make_artifact(
                "p5-changed-baseline.tsv",
                cases=cases,
                baseline_inputs=wrong_baseline,
                candidate_inputs=wrong_candidate,
                candidate_compiler=frozen,
                mechanism=False,
                scheduler=scheduler,
            )
        )
        with self.assertRaises(admission.AdmissionError):
            admission.validate_final_p5_containment(
                original, changed_baseline, cases, frozen
            )

        original_tool = valid.tools["riscv_gcc"]
        valid.tools["riscv_gcc"] = {**original_tool, "version": "changed"}
        with self.assertRaises(admission.AdmissionError):
            admission.validate_final_p5_containment(original, valid, cases, frozen)
        valid.tools["riscv_gcc"] = original_tool

        wrong_compiler = admission.parse_artifact(
            self.make_artifact(
                "p5-wrong-final-compiler.tsv",
                cases=cases,
                baseline_inputs=baseline_inputs,
                candidate_inputs=final_inputs,
                candidate_compiler=self.after_compiler,
                mechanism=False,
                scheduler=scheduler,
            )
        )
        with self.assertRaises(admission.AdmissionError):
            admission.validate_final_p5_containment(
                original, wrong_compiler, cases, frozen
            )

    def test_validation_output_is_no_clobber(self) -> None:
        gate = self.make_gate("gate.tsv")
        artifact = self.make_artifact("artifact.tsv")
        slices = self.write_slices("slices.tsv", [self.p0_row(), self.retained_row(gate, artifact)])
        first = self.run_checker("progress", slices)
        self.assertEqual(0, first.returncode, first.stderr)
        original = (self.root / "progress-validation.tsv").read_bytes()
        second = self.run_checker("progress", slices)
        self.assertEqual(2, second.returncode)
        self.assertEqual(original, (self.root / "progress-validation.tsv").read_bytes())


if __name__ == "__main__":
    unittest.main()
