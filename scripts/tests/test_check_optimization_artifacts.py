from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-optimization-artifacts.py"
SPEC = importlib.util.spec_from_file_location("check_optimization_artifacts", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
artifacts = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = artifacts
SPEC.loader.exec_module(artifacts)


class ArtifactCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self._write_tool(
            "gcc",
            """
            import shutil, sys
            if '--version' in sys.argv:
                print('fake riscv gcc 13.2')
                raise SystemExit(0)
            args = sys.argv[1:]
            output = args[args.index('-o') + 1]
            source = next(arg for arg in args if arg.endswith('.s'))
            shutil.copyfile(source, output)
            """,
        )
        self._write_tool(
            "size",
            """
            import pathlib, sys
            if '--version' in sys.argv:
                print('fake riscv size 2.41')
                raise SystemExit(0)
            obj = pathlib.Path(sys.argv[-1])
            print(f'{obj}:')
            print('section size addr')
            total = 0
            for line in obj.read_text().splitlines():
                fields = line.split()
                if fields[:1] == ['SECTION']:
                    print(f'{fields[1]} {fields[2]} 0')
                    total += int(fields[2])
            print(f'Total {total}')
            """,
        )
        self._write_tool(
            "nm",
            """
            import pathlib, sys
            if '--version' in sys.argv:
                print('fake riscv nm 2.41')
                raise SystemExit(0)
            obj = pathlib.Path(sys.argv[-1])
            address = 0
            for line in obj.read_text().splitlines():
                fields = line.split()
                if fields[:1] == ['SYMBOL']:
                    print(f'{address:016x} {int(fields[2]):016x} T {fields[1]}')
                    address += int(fields[2])
            """,
        )
        self._write_tool(
            "objdump",
            """
            import pathlib, sys
            if '--version' in sys.argv:
                print('fake riscv objdump 2.41')
                raise SystemExit(0)
            obj = pathlib.Path(sys.argv[-1])
            grouped = {}
            for line in obj.read_text().splitlines():
                fields = line.split(maxsplit=3)
                if fields[:1] == ['INSN']:
                    grouped.setdefault(fields[1], []).append((fields[2], fields[3] if len(fields) > 3 else ''))
            address = 0
            for symbol, instructions in grouped.items():
                print(f'{address:016x} <{symbol}>:')
                for opcode, operands in instructions:
                    print(f' {address:04x}: 00000013 {opcode} {operands}')
                    address += 4
            """,
        )
        self.baseline = self.root / "baseline"
        self.candidate = self.root / "candidate"
        self.baseline.mkdir()
        self.candidate.mkdir()
        self.baseline_compiler = self.root / "baseline-compiler.bin"
        self.candidate_compiler = self.root / "candidate-compiler.bin"
        self.baseline_compiler.write_bytes(b"baseline compiler")
        self.candidate_compiler.write_bytes(b"candidate compiler")
        self.baseline_compiler.chmod(0o755)
        self.candidate_compiler.chmod(0o755)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_tool(self, name: str, body: str) -> None:
        path = self.tools / name
        path.write_text(
            "#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8"
        )
        path.chmod(0o755)

    def assembly(
        self,
        text: int,
        rodata: int,
        symbols: dict[str, int],
        instructions: dict[str, list[tuple[str, str]]] | None = None,
    ) -> str:
        lines = [f"SECTION .text {text}", f"SECTION .rodata {rodata}"]
        lines.extend(f"SYMBOL {symbol} {size}" for symbol, size in symbols.items())
        for symbol, insns in (instructions or {}).items():
            lines.extend(f"INSN {symbol} {opcode} {operands}" for opcode, operands in insns)
        return "\n".join(lines) + "\n"

    def candidate_stats(
        self,
        *,
        text_upper: int = 200,
        rodata_upper: int = 40,
        combined_upper: int = 240,
        function_lines: list[str] | None = None,
        work: int = 10,
        work_baseline: int = 10,
        program_ir_nodes: int = 10,
        nodes_cloned: int = 0,
        states: int = 0,
        state_cap: int = 8,
        descriptors: int = 0,
        descriptor_cap: int = 64,
        spills: int = 0,
        reloads: int = 0,
        stores: int = 0,
        audits: list[str] | None = None,
    ) -> str:
        functions = function_lines or [
            "cost-model-function\tsymbol=foo\torigin_symbol=foo\tfunction_key=0\tmodified=1\ttext_upper=80"
        ]
        lines = [
            "cost-model-program"
            f"\ttext_upper={text_upper}\trodata_upper={rodata_upper}\tcombined_upper={combined_upper}"
            f"\tir_nodes_visited={work}\tir_nodes_visited_baseline={work_baseline}"
            f"\tprogram_ir_nodes={program_ir_nodes}\tnodes_cloned={nodes_cloned}"
            f"\tcandidate_states_evaluated={states}\tcandidate_states_limit={state_cap}"
            f"\tdescriptor_count={descriptors}\tdescriptor_limit={descriptor_cap}",
            *functions,
            *(audits or []),
            f"greedy-ra\tspills={spills}\treloads={reloads}\tstores={stores}",
        ]
        return "\n".join(lines) + "\n"

    def write_case(
        self,
        case: str = "case-1",
        *,
        baseline_text: int = 100,
        candidate_text: int = 100,
        baseline_rodata: int = 10,
        candidate_rodata: int = 10,
        baseline_symbols: dict[str, int] | None = None,
        candidate_symbols: dict[str, int] | None = None,
        baseline_instructions: dict[str, list[tuple[str, str]]] | None = None,
        candidate_instructions: dict[str, list[tuple[str, str]]] | None = None,
        candidate_stats: str | None = None,
        baseline_stats: str = "greedy-ra\tspills=0\treloads=0\tstores=0\n",
    ) -> None:
        (self.baseline / f"{case}.s").write_text(
            self.assembly(
                baseline_text,
                baseline_rodata,
                baseline_symbols or {"foo": baseline_text},
                baseline_instructions,
            ),
            encoding="utf-8",
        )
        (self.candidate / f"{case}.s").write_text(
            self.assembly(
                candidate_text,
                candidate_rodata,
                candidate_symbols or {"foo": candidate_text},
                candidate_instructions,
            ),
            encoding="utf-8",
        )
        (self.baseline / f"{case}.stats").write_text(baseline_stats, encoding="utf-8")
        (self.candidate / f"{case}.stats").write_text(
            candidate_stats or self.candidate_stats(), encoding="utf-8"
        )

    def fresh_pair(self, suffix: str) -> None:
        self.baseline = self.root / f"baseline-{suffix}"
        self.candidate = self.root / f"candidate-{suffix}"
        self.baseline.mkdir()
        self.candidate.mkdir()

    def run_checker(
        self,
        *extra: str,
        output: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        output = output or self.root / "artifact-check.tsv"
        env = os.environ.copy()
        env.update(
            {
                "RISCV_GCC": str(self.tools / "gcc"),
                "RISCV_BINUTILS_DIR": str(self.tools),
                "RISCV_SIZE": str(self.tools / "size"),
                "RISCV_NM": str(self.tools / "nm"),
                "RISCV_OBJDUMP": str(self.tools / "objdump"),
                "RISCV_MARCH": "rv64gc",
                "RISCV_MABI": "lp64d",
            }
        )
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--baseline",
                str(self.baseline),
                "--candidate",
                str(self.candidate),
                "--baseline-compiler",
                str(self.baseline_compiler),
                "--candidate-compiler",
                str(self.candidate_compiler),
                "--cases",
                "case-1",
                "--output",
                str(output),
                *extra,
            ],
            text=True,
            capture_output=True,
            env=env,
            cwd=ROOT,
            check=False,
        )

    def test_named_input_flags_match_the_plan_cli(self) -> None:
        self.write_case()
        result = self.run_checker()
        self.assertEqual(0, result.returncode, result.stderr)

    def test_output_has_closed_population_input_compiler_and_toolchain_bindings(self) -> None:
        self.write_case()

        result = self.run_checker()

        self.assertEqual(0, result.returncode, result.stderr)
        with (self.root / "artifact-check.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        bindings = [row for row in rows if row["kind"] == "binding"]
        self.assertEqual(len(bindings), len({row["metric"] for row in bindings}))
        self.assertEqual(
            {
                "population",
                "baseline_input_root",
                "candidate_input_root",
                "baseline_input_sha256",
                "candidate_input_sha256",
                "baseline_compiler_path",
                "candidate_compiler_path",
                "baseline_compiler_sha256",
                "candidate_compiler_sha256",
                "march",
                "mabi",
                "toolchain_sha256",
            },
            {row["metric"] for row in bindings},
        )
        by_metric = {row["metric"]: row for row in bindings}
        self.assertEqual("case-1", by_metric["population"]["detail"])
        self.assertEqual(
            hashlib.sha256(self.baseline_compiler.read_bytes()).hexdigest(),
            by_metric["baseline_compiler_sha256"]["detail"],
        )
        self.assertEqual(
            hashlib.sha256(self.candidate_compiler.read_bytes()).hexdigest(),
            by_metric["candidate_compiler_sha256"]["detail"],
        )
        self.assertTrue(by_metric["baseline_input_sha256"]["detail"])
        self.assertTrue(by_metric["candidate_input_sha256"]["detail"])
        self.assertEqual(4, sum(row["kind"] == "tool" for row in rows))

    def test_real_objdump_columns_keep_hex_letter_opcodes_and_ignore_relocations(self) -> None:
        parsed = artifacts.parse_objdump(
            """
0000000000000000 <foo>:
   0:\t00b50533          \tadd\ta0,a0,a1
   4:\t00000517          \tauipc\ta0,0x0
\t\t4: R_RISCV_PCREL_HI20\ttarget
   8:\t00053083          \tld\tra,0(a0) # comment
   c:\t00008067          \tret
"""
        )

        self.assertEqual(
            [
                ("add", "a0,a0,a1"),
                ("auipc", "a0,0x0"),
                ("ld", "ra,0(a0) # comment"),
                ("ret", ""),
            ],
            parsed["foo"],
        )

    def test_scheduler_containment_stats_are_normalized_by_case_and_function(self) -> None:
        stats = self.candidate_stats() + (
            "machine-schedule\tfoo\tloads_hoisted=0\tloads_moved=0"
            "\tproposals=3\trejected_speculative=3\n"
        )
        self.write_case(candidate_stats=stats)

        result = self.run_checker()

        self.assertEqual(0, result.returncode, result.stderr)
        with (self.root / "artifact-check.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        containment = [row for row in rows if row["kind"] == "containment"]
        self.assertEqual(
            [
                ("case-1", "foo", "loads_hoisted", "0"),
                ("case-1", "foo", "loads_moved", "0"),
                ("case-1", "foo", "proposals", "3"),
                ("case-1", "foo", "rejected_speculative", "3"),
            ],
            [
                (row["case"], row["function"], row["metric"], row["candidate"])
                for row in containment
            ],
        )

    def test_program_section_two_x_equality_passes(self) -> None:
        self.write_case(candidate_text=200, candidate_rodata=20, candidate_stats=self.candidate_stats(text_upper=200, rodata_upper=20, combined_upper=220))
        result = self.run_checker()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("program_combined", (self.root / "artifact-check.tsv").read_text())

    def test_program_section_above_two_x_fails(self) -> None:
        self.write_case(candidate_text=201, candidate_stats=self.candidate_stats(text_upper=300))
        result = self.run_checker()
        self.assertEqual(1, result.returncode)
        self.assertIn("program_text", (self.root / "artifact-check.tsv").read_text())

    def test_exact_eighty_and_one_hundred_percent_budget_rows(self) -> None:
        self.write_case(
            candidate_text=80,
            candidate_rodata=20,
            candidate_stats=self.candidate_stats(text_upper=100, rodata_upper=20, combined_upper=100),
        )
        result = self.run_checker()
        self.assertEqual(0, result.returncode, result.stderr)
        text = (self.root / "artifact-check.tsv").read_text()
        self.assertRegex(text, r"predicted_text[^\n]*80\.000000[^\n]*PASS")
        self.assertRegex(text, r"predicted_combined[^\n]*100\.000000[^\n]*PASS")

    def test_zero_baseline_section_only_allows_zero_candidate(self) -> None:
        self.write_case(baseline_rodata=0, candidate_rodata=0)
        result = self.run_checker()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertRegex((self.root / "artifact-check.tsv").read_text(), r"program_rodata[^\n]*0\.000000")

    def test_nonzero_candidate_against_zero_baseline_fails(self) -> None:
        self.write_case(baseline_rodata=0, candidate_rodata=1)
        self.assertEqual(1, self.run_checker().returncode)

    def test_predicted_upper_bound_violation_fails(self) -> None:
        self.write_case(candidate_text=101, candidate_stats=self.candidate_stats(text_upper=100))
        self.assertEqual(1, self.run_checker().returncode)

    def test_candidate_cost_model_record_is_required(self) -> None:
        self.write_case(candidate_stats="greedy-ra\tspills=0\treloads=0\tstores=0\n")
        result = self.run_checker()
        self.assertEqual(2, result.returncode)
        self.assertIn("cost-model-program", result.stderr)

    def test_legacy_baseline_without_cost_model_records_is_allowed(self) -> None:
        self.write_case()
        self.assertEqual(0, self.run_checker().returncode)

    def test_clone_maps_to_untouched_origin_function(self) -> None:
        stats = self.candidate_stats(function_lines=[
            "cost-model-function\tsymbol=foo.clone.1\torigin_symbol=foo\tfunction_key=0\tmodified=1\ttext_upper=40"
        ])
        self.write_case(candidate_symbols={"foo.clone.1": 40}, candidate_text=40, candidate_stats=stats)
        result = self.run_checker()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("foo.clone.1", (self.root / "artifact-check.tsv").read_text())

    def test_per_function_eight_x_equality_passes(self) -> None:
        stats = self.candidate_stats(function_lines=[
            "cost-model-function\tsymbol=foo\torigin_symbol=foo\tfunction_key=0\tmodified=1\ttext_upper=80"
        ])
        self.write_case(baseline_symbols={"foo": 10}, candidate_symbols={"foo": 80}, candidate_text=80, candidate_stats=stats)
        self.assertEqual(0, self.run_checker().returncode)

    def test_per_function_above_eight_x_fails(self) -> None:
        stats = self.candidate_stats(function_lines=[
            "cost-model-function\tsymbol=foo\torigin_symbol=foo\tfunction_key=0\tmodified=1\ttext_upper=81"
        ])
        self.write_case(baseline_symbols={"foo": 10}, candidate_symbols={"foo": 81}, candidate_text=81, candidate_stats=stats)
        self.assertEqual(1, self.run_checker().returncode)

    def test_work_five_x_equality_passes_and_above_fails(self) -> None:
        self.write_case(candidate_stats=self.candidate_stats(work=50, work_baseline=10))
        self.assertEqual(0, self.run_checker().returncode)
        self.fresh_pair("work-above")
        self.write_case(candidate_stats=self.candidate_stats(work=51, work_baseline=10))
        other_output = self.root / "above.tsv"
        self.assertEqual(1, self.run_checker(output=other_output).returncode)

    def test_zero_work_denominator_only_allows_zero(self) -> None:
        self.write_case(candidate_stats=self.candidate_stats(work=0, work_baseline=0))
        self.assertEqual(0, self.run_checker().returncode)
        self.fresh_pair("zero-fail")
        self.write_case(candidate_stats=self.candidate_stats(work=1, work_baseline=0))
        self.assertEqual(1, self.run_checker(output=self.root / "zero-fail.tsv").returncode)

    def test_clone_four_x_equality_passes_and_above_fails(self) -> None:
        self.write_case(candidate_stats=self.candidate_stats(program_ir_nodes=10, nodes_cloned=40))
        self.assertEqual(0, self.run_checker().returncode)
        self.fresh_pair("clone-fail")
        self.write_case(candidate_stats=self.candidate_stats(program_ir_nodes=10, nodes_cloned=41))
        self.assertEqual(1, self.run_checker(output=self.root / "clone-fail.tsv").returncode)

    def test_candidate_state_and_descriptor_caps_are_exact(self) -> None:
        self.write_case(candidate_stats=self.candidate_stats(states=8, state_cap=8, descriptors=64, descriptor_cap=64))
        self.assertEqual(0, self.run_checker().returncode)
        self.fresh_pair("state-fail")
        self.write_case(candidate_stats=self.candidate_stats(states=9, state_cap=8))
        self.assertEqual(1, self.run_checker(output=self.root / "state-fail.tsv").returncode)

    def test_no_new_spills_rejects_growth(self) -> None:
        self.write_case(candidate_stats=self.candidate_stats(spills=1))
        result = self.run_checker("--no-new-spills")
        self.assertEqual(1, result.returncode)
        self.assertIn("spills", (self.root / "artifact-check.tsv").read_text())

    def test_summary_population_must_match_unique_pass_cases(self) -> None:
        self.write_case()
        summary = self.root / "summary.tsv"
        summary.write_text(
            "case\tstatus\ncase-1\tPASS\ncase-2\tPASS\ncase-2\tPASS\n", encoding="utf-8"
        )
        result = self.run_checker(
            "--cases-from-summary", str(summary)
        )
        self.assertEqual(2, result.returncode)

    def mechanism_case(self, candidate_count: int = 1, *, duplicate_audit: bool = False) -> None:
        baseline_insns = {"foo": [("ld", "a0,0(sp)"), ("sd", "a0,0(sp)"), ("addi", "sp,sp,-16")]}
        candidate_insns = {"foo": [("ld", "a0,0(sp)")] * candidate_count}
        audit = "candidate-audit\tpass=frame-layout\tkind=frame-fold\tfunction_key=0\tdecision=accepted"
        audits = [audit, audit] if duplicate_audit else [audit]
        self.write_case(
            baseline_instructions=baseline_insns,
            candidate_instructions=candidate_insns,
            candidate_stats=self.candidate_stats(audits=audits),
        )

    def test_exact_mechanism_success_and_failure(self) -> None:
        self.mechanism_case()
        requirement = "case-1:frame-layout:frame-fold:frame_ops_removed:2"
        self.assertEqual(0, self.run_checker("--require-mechanism", requirement).returncode)
        self.fresh_pair("mechanism-fail")
        self.mechanism_case()
        self.assertEqual(
            1,
            self.run_checker(
                "--require-mechanism", "case-1:frame-layout:frame-fold:frame_ops_removed:3",
                output=self.root / "mechanism-fail.tsv",
            ).returncode,
        )

    def test_requirements_file_rejects_empty_duplicate_and_out_of_population(self) -> None:
        self.mechanism_case()
        requirements = self.root / "requirements.tsv"
        requirements.write_text("case\tpass\tcandidate_kind\tmetric\tminimum_delta\n", encoding="utf-8")
        self.assertEqual(2, self.run_checker("--requirements-file", str(requirements)).returncode)
        requirements.write_text(
            "case\tpass\tcandidate_kind\tmetric\tminimum_delta\n"
            "case-1\tframe-layout\tframe-fold\tframe_ops_removed\t1\n"
            "case-1\tframe-layout\tframe-fold\tframe_ops_removed\t1\n",
            encoding="utf-8",
        )
        self.assertEqual(2, self.run_checker("--requirements-file", str(requirements), output=self.root / "dup.tsv").returncode)
        requirements.write_text(
            "case\tpass\tcandidate_kind\tmetric\tminimum_delta\n"
            "outside\tframe-layout\tframe-fold\tframe_ops_removed\t1\n",
            encoding="utf-8",
        )
        self.assertEqual(2, self.run_checker("--requirements-file", str(requirements), output=self.root / "outside.tsv").returncode)

    def test_mechanism_replay_cannot_weaken_or_drop_requirement(self) -> None:
        self.mechanism_case()
        source = self.root / "source-artifact.tsv"
        result = self.run_checker(
            "--require-mechanism", "case-1:frame-layout:frame-fold:frame_ops_removed:2", output=source
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.fresh_pair("replay")
        self.mechanism_case()
        replay = self.run_checker("--requirements-from-artifact", str(source), output=self.root / "replay.tsv")
        self.assertEqual(0, replay.returncode, replay.stderr)
        missing = self.run_checker(
            "--requirements-from-artifact", str(self.root / "missing.tsv"), output=self.root / "missing-output.tsv"
        )
        self.assertEqual(2, missing.returncode)

    def test_ambiguous_candidate_audit_to_symbol_mapping_fails(self) -> None:
        self.mechanism_case(duplicate_audit=True)
        result = self.run_checker("--require-mechanism", "case-1:frame-layout:frame-fold:frame_ops_removed:1")
        self.assertEqual(2, result.returncode)
        self.assertIn("ambiguous", result.stderr)

    def test_output_and_side_artifacts_are_no_clobber(self) -> None:
        self.write_case()
        first = self.run_checker()
        self.assertEqual(0, first.returncode, first.stderr)
        for suffix in (".o", ".sections", ".nm", ".objdump"):
            self.assertTrue((self.baseline / f"case-1{suffix}").exists())
            self.assertTrue((self.candidate / f"case-1{suffix}").exists())
        original = (self.root / "artifact-check.tsv").read_bytes()
        second = self.run_checker()
        self.assertEqual(2, second.returncode)
        self.assertEqual(original, (self.root / "artifact-check.tsv").read_bytes())


if __name__ == "__main__":
    unittest.main()
