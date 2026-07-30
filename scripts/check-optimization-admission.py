#!/usr/bin/env python3
"""Validate immutable optimization-slice admission ledgers and final replay evidence."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import math
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = ROOT / "scripts" / "perf-dashboard.py"
MANIFEST_PATH = ROOT / "scripts" / "write-candidate-manifest.py"
DASHBOARD_SPEC = importlib.util.spec_from_file_location("starlight_perf_dashboard", DASHBOARD_PATH)
if DASHBOARD_SPEC is None or DASHBOARD_SPEC.loader is None:
    raise RuntimeError(f"cannot import dashboard parser from {DASHBOARD_PATH}")
dashboard = importlib.util.module_from_spec(DASHBOARD_SPEC)
sys.modules[DASHBOARD_SPEC.name] = dashboard
DASHBOARD_SPEC.loader.exec_module(dashboard)
MANIFEST_SPEC = importlib.util.spec_from_file_location(
    "starlight_candidate_manifest", MANIFEST_PATH
)
if MANIFEST_SPEC is None or MANIFEST_SPEC.loader is None:
    raise RuntimeError(f"cannot import manifest validator from {MANIFEST_PATH}")
manifest = importlib.util.module_from_spec(MANIFEST_SPEC)
sys.modules[MANIFEST_SPEC.name] = manifest
MANIFEST_SPEC.loader.exec_module(manifest)


SLICE_HEADER = [
    "slice",
    "status",
    "class",
    "gate_profile",
    "planning_lower_pct",
    "family",
    "cases",
    "decisive_protocol",
    "baseline_summary",
    "baseline_compiler",
    "admitted_candidate_summary",
    "admitted_candidate_compiler",
    "gate_output",
    "artifact_check",
    "reason",
]
FINAL_HEADER = [
    "slice",
    "status",
    "final_protocol",
    "final_candidate_summary",
    "final_gate_output",
    "final_artifact_check",
    "reason",
]
GATE_HEADER = [
    "profile",
    "protocol",
    "scope",
    "metric",
    "point",
    "lower",
    "upper",
    "operator",
    "threshold",
    "result",
    "detail",
]
ARTIFACT_HEADER = [
    "kind",
    "case",
    "function",
    "metric",
    "baseline",
    "candidate",
    "used",
    "limit",
    "utilization_pct",
    "status",
    "detail",
]
OUTPUT_HEADER = ["kind", "slice", "path", "size", "sha256", "detail"]
SLICE_ORDER = ["P0", "P1", "P4-frame", "P4-layout", "P3-sort", "P3-knapsack", "P2", "P5"]
PLANNING_LOWER = {
    "P0": "N/A",
    "P1": "2",
    "P4-frame": "1",
    "P4-layout": "1",
    "P3-sort": "2",
    "P3-knapsack": "3",
    "P2": "2",
    "P5": "N/A",
}
STATUSES = {"retained", "rejected", "deferred", "contained"}
CLASSES = {"infrastructure", "strong", "conditional", "containment", "none"}
PROFILES = {profile.value for profile in dashboard.AdmissionGateProfile} | {"none"}
GATE_BINDINGS = {
    "after_summary",
    "before_summary",
    "effective_cases",
    "before_compiler_sha256",
    "after_compiler_sha256",
    "toolchain_protocol_sha256",
    "bootstrap_seed",
    "bootstrap_resamples",
}
ARTIFACT_BINDINGS = {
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
}
ARTIFACT_TOOLS = {
    "riscv_gcc": "RISCV_GCC",
    "riscv_size": "RISCV_SIZE",
    "riscv_nm": "RISCV_NM",
    "riscv_objdump": "RISCV_OBJDUMP",
}
MANDATORY_BUDGET_METRICS = {
    "program_text",
    "program_rodata",
    "program_combined",
    "predicted_text",
    "predicted_rodata",
    "predicted_combined",
    "nodes_cloned",
}
WORK_BUDGET_METRICS = {
    "ir_nodes_visited",
    "analysis_rebuilds",
    "cleanup_nodes_visited",
    "lowering_nodes",
    "ra_attempts",
}
CAP_BUDGET_METRICS = {
    "candidate_states_evaluated",
    "descriptor_count",
    "loop_descriptor_count",
    "function_descriptor_count",
}
SPILL_METRICS = {"spills", "reloads", "stores"}
MECHANISM_METRICS = {
    "address_forming_ops_removed",
    "induction_arithmetic_ops_removed",
    "frame_ops_removed",
    "control_ops_removed",
    "calls_removed",
    "memory_ops_removed",
}
CONTAINMENT_METRICS = {
    "loads_hoisted",
    "loads_moved",
    "proposals",
    "rejected_speculative",
}
ARTIFACT_KINDS = {
    "binding",
    "tool",
    "budget",
    "spill",
    "mechanism",
    "containment",
    "case",
}
SLICE_SHAPES = {
    "P1": ("many_mat_cal", ("many_mat_cal-1", "many_mat_cal-2", "many_mat_cal-3")),
    "P4-frame": ("knapsack", ("knapsack_naive-1", "knapsack_naive-2", "knapsack_naive-3")),
    "P4-layout": ("huffman", ("huffman-01", "huffman-02", "huffman-03")),
    "P3-sort": ("03_sort", ("03_sort1", "03_sort2", "03_sort3")),
    "P3-knapsack": ("knapsack", ("knapsack_naive-1", "knapsack_naive-2", "knapsack_naive-3")),
    "P2": ("transpose", ("transpose0", "transpose1", "transpose2")),
    "P5": ("huffman", ("huffman-01", "huffman-02", "huffman-03")),
}
T4_CASES = tuple(
    sorted(
        "01_mm1 01_mm2 01_mm3 03_sort1 03_sort2 03_sort3 conv2d-1 conv2d-2 conv2d-3 "
        "crc1 crc2 crc3 crypto-1 crypto-2 crypto-3 fft0 fft1 fft2 h-1-01 h-1-02 h-1-03 "
        "h-10-01 h-10-02 h-10-03 h-4-01 h-4-02 h-4-03 h-5-01 h-5-02 h-5-03 "
        "h-8-01 h-8-02 h-8-03 h-9-01 h-9-02 h-9-03 huffman-01 huffman-02 huffman-03 "
        "knapsack_naive-1 knapsack_naive-2 knapsack_naive-3 many_mat_cal-1 many_mat_cal-2 "
        "many_mat_cal-3 matmul1 matmul2 matmul3 optimization_scheduling1 "
        "optimization_scheduling2 optimization_scheduling3 shuffle0 shuffle1 shuffle2 sl1 sl2 "
        "sl3 transpose0 transpose1 transpose2".split()
    )
)
METADATA_KEYS = (
    "schema_version",
    "generation",
    "git_head",
    "git_status_sha256",
    "source_manifest",
    "source_manifest_sha256",
    "compiler_manifest",
    "frozen_compiler",
    "frozen_compiler_sha256",
    "review_record",
    "retained_slices",
    "prefreeze_validation",
    "sentinel_summary",
    "sentinel_gate",
    "functional_result_root",
    "hfunctional_result_root",
    "t4_baseline_summary",
    "t4_candidate_summary",
    "t4_gate",
    "t4_shape_check",
    "final_slices",
    "architecture_docs",
)
ARCHITECTURE_DOCS = (
    "docs/cfg-mir.md",
    "docs/compiler-architecture.md",
    "docs/optimization-pipeline.md",
)
BOOTSTRAP_SEED = 20_260_711
BOOTSTRAP_RESAMPLES = 10_000
REVIEW_HEADER = ["review", "finding", "disposition", "evidence"]
REVIEW_CLASSES = (
    "correctness-legality-analysis-invalidation",
    "profitability-cost-model-budget",
)


class AdmissionError(ValueError):
    """Admission evidence is malformed, missing, or incompatible."""


@dataclass
class GateEvidence:
    path: Path
    profile: str
    protocol: str
    bindings: dict[str, str]
    family_points: dict[str, float]
    confirmation_required: bool
    rows: list[dict[str, str]]


@dataclass
class ArtifactEvidence:
    path: Path
    rows: list[dict[str, str]]
    budgets: list[dict[str, str]]
    mechanisms: dict[tuple[str, str, str, str], int]
    bindings: dict[str, str]
    tools: dict[str, dict[str, str]]
    population: tuple[str, ...]
    containment: dict[tuple[str, str, str], int]


@dataclass
class MetadataEvidence:
    path: Path
    values: dict[str, str]
    frozen_compiler: Path
    frozen_compiler_sha256: str
    t4_artifact: ArtifactEvidence


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path: Path, header: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise AdmissionError(f"missing evidence file {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != header:
            raise AdmissionError(
                f"invalid schema in {path}: expected {header}, found {reader.fieldnames}"
            )
        return list(reader)


def ensure_unique_order(rows: list[dict[str, str]], *, complete: bool) -> None:
    names = [row["slice"] for row in rows]
    if len(set(names)) != len(names):
        raise AdmissionError("slice table contains duplicate slice rows")
    expected = SLICE_ORDER if complete else SLICE_ORDER[: len(names)]
    if names != expected:
        qualifier = "complete order" if complete else "chronological prefix"
        raise AdmissionError(f"slice table is not the required {qualifier}: {names}")


def parse_cases(value: str) -> list[str]:
    cases = value.split(",") if value and value != "-" else []
    if cases != sorted(cases) or len(set(cases)) != len(cases):
        raise AdmissionError(f"cases must be a sorted unique comma-separated list: {value}")
    return cases


def parse_gate(path: Path) -> GateEvidence:
    rows = read_table(path, GATE_HEADER)
    if not rows:
        raise AdmissionError(f"gate output is empty: {path}")
    profiles = {row["profile"] for row in rows}
    protocols = {row["protocol"] for row in rows}
    if len(profiles) != 1 or len(protocols) != 1:
        raise AdmissionError(f"gate output mixes profiles/protocols: {path}")
    if any(row["result"] != "PASS" for row in rows):
        raise AdmissionError(f"selected gate output is not wholly PASS: {path}")
    bindings: dict[str, str] = {}
    family_points: dict[str, float] = {}
    confirmation_required = False
    row_keys: set[tuple[str, str]] = set()
    for row in rows:
        row_key = (row["scope"], row["metric"])
        if row_key in row_keys:
            raise AdmissionError(f"duplicate gate row {row_key} in {path}")
        row_keys.add(row_key)
        if row["scope"] == "binding":
            if row["metric"] in bindings:
                raise AdmissionError(f"duplicate gate binding {row['metric']} in {path}")
            bindings[row["metric"]] = row["threshold"]
        if row["metric"] == "family_median_ratio_change_pct":
            if not row["scope"].startswith("family:"):
                raise AdmissionError(f"family median has invalid scope in {path}")
            try:
                family_points[row["scope"].removeprefix("family:")] = float(row["point"])
            except ValueError as error:
                raise AdmissionError(f"invalid family point in {path}") from error
        if row["metric"] == "confirmation_required":
            value = row["threshold"].lower()
            if value not in {"true", "false"}:
                raise AdmissionError(f"invalid confirmation_required binding in {path}")
            confirmation_required = value == "true"
    if set(bindings) != GATE_BINDINGS:
        raise AdmissionError(
            f"gate bindings are not closed in {path}: expected {sorted(GATE_BINDINGS)}, "
            f"found {sorted(bindings)}"
        )
    return GateEvidence(
        path=path,
        profile=next(iter(profiles)),
        protocol=next(iter(protocols)),
        bindings=bindings,
        family_points=family_points,
        confirmation_required=confirmation_required,
        rows=rows,
    )


def parse_tool_detail(value: str, path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in value.split(";"):
        if "=" not in part:
            raise AdmissionError(f"malformed tool detail in {path}: {value!r}")
        key, item = part.split("=", 1)
        if not key or key in fields:
            raise AdmissionError(f"duplicate/empty tool detail key in {path}: {value!r}")
        fields[key] = item
    if set(fields) != {"path", "sha256", "version"} or not all(fields.values()):
        raise AdmissionError(f"incomplete tool detail in {path}: {value!r}")
    return fields


def artifact_input_digest(directory: Path, cases: tuple[str, ...]) -> str:
    if not directory.is_dir():
        raise AdmissionError(f"artifact input root is not a directory: {directory}")
    digest = hashlib.sha256()
    for case in cases:
        for kind, suffix in (("assembly", ".s"), ("stats", ".stats")):
            source = directory / f"{case}{suffix}"
            if not source.is_file():
                raise AdmissionError(f"artifact binding input is missing: {source}")
            content = source.read_bytes()
            digest.update(case.encode("utf-8"))
            digest.update(b"\0")
            digest.update(kind.encode("ascii"))
            digest.update(b"\0")
            digest.update(str(len(content)).encode("ascii"))
            digest.update(b"\0")
            digest.update(content)
    return digest.hexdigest()


def artifact_integer(
    row: dict[str, str], field: str, path: Path, context: str
) -> int:
    value = row[field]
    if re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise AdmissionError(
            f"artifact {context} has invalid nonnegative integer {field}={value!r} in {path}"
        )
    return int(value)


def artifact_utilization(used: int, limit: int) -> float:
    if limit == 0:
        return 0.0 if used == 0 else 100.000001
    return used / limit * 100.0


def validate_artifact_utilization(
    row: dict[str, str], used: int, limit: int, path: Path, context: str
) -> float:
    expected = artifact_utilization(used, limit)
    serialized = f"{expected:.6f}"
    if row["utilization_pct"] != serialized:
        raise AdmissionError(
            f"artifact {context} utilization mismatch in {path}: "
            f"expected {serialized}, found {row['utilization_pct']!r}"
        )
    return expected


def validate_budget_row(row: dict[str, str], path: Path) -> tuple[int, int, float]:
    case = row["case"]
    function = row["function"]
    metric = row["metric"]
    context = f"budget {(case, function, metric)}"
    used = artifact_integer(row, "used", path, context)
    limit = artifact_integer(row, "limit", path, context)
    utilization = validate_artifact_utilization(row, used, limit, path, context)
    expected_status = "PASS" if (used <= limit if limit != 0 else used == 0) else "FAIL"
    if row["status"] != expected_status:
        raise AdmissionError(
            f"artifact {context} status mismatch in {path}: expected {expected_status}"
        )

    if metric in {"program_text", "program_rodata", "program_combined"}:
        if function != "-" or row["detail"]:
            raise AdmissionError(f"malformed artifact {context} in {path}")
        baseline = artifact_integer(row, "baseline", path, context)
        candidate = artifact_integer(row, "candidate", path, context)
        if candidate != used or limit != baseline * 2:
            raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
    elif metric in {"predicted_text", "predicted_rodata", "predicted_combined"}:
        if (
            function != "-"
            or row["baseline"] != "-"
            or row["candidate"] != "-"
            or row["detail"]
        ):
            raise AdmissionError(f"malformed artifact {context} in {path}")
    elif metric == "nodes_cloned":
        if (
            function != "-"
            or row["baseline"] != "N/A-candidate-only"
            or row["detail"]
        ):
            raise AdmissionError(f"malformed artifact {context} in {path}")
        candidate = artifact_integer(row, "candidate", path, context)
        if candidate != used or limit % 4 != 0:
            raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
    elif metric in WORK_BUDGET_METRICS:
        if function != "-" or row["detail"]:
            raise AdmissionError(f"malformed artifact {context} in {path}")
        baseline = artifact_integer(row, "baseline", path, context)
        candidate = artifact_integer(row, "candidate", path, context)
        if candidate != used or limit != baseline * 5:
            raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
    elif metric in CAP_BUDGET_METRICS:
        if (
            function != "-"
            or row["baseline"] != "N/A-candidate-only"
            or row["detail"]
        ):
            raise AdmissionError(f"malformed artifact {context} in {path}")
        candidate = artifact_integer(row, "candidate", path, context)
        if candidate != used:
            raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
    elif metric == "function_text_8x":
        if function in {"", "-"}:
            raise AdmissionError(f"malformed artifact {context} in {path}")
        baseline = artifact_integer(row, "baseline", path, context)
        candidate = artifact_integer(row, "candidate", path, context)
        detail = row["detail"].split(";")
        if len(detail) != 2 or not detail[0].startswith("origin=") or not detail[1].startswith(
            "conservative="
        ):
            raise AdmissionError(f"malformed artifact {context} detail in {path}")
        origin = detail[0].removeprefix("origin=")
        conservative_text = detail[1].removeprefix("conservative=")
        if not origin or re.fullmatch(r"0|[1-9][0-9]*", conservative_text) is None:
            raise AdmissionError(f"malformed artifact {context} detail in {path}")
        conservative = int(conservative_text)
        if used != conservative or candidate > used or limit != baseline * 8:
            raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
    else:
        raise AdmissionError(f"unknown artifact budget metric {metric!r} in {path}")
    return used, limit, utilization


def parse_artifact(path: Path) -> ArtifactEvidence:
    rows = read_table(path, ARTIFACT_HEADER)
    if not rows:
        raise AdmissionError(f"artifact check is empty: {path}")
    unknown_kinds = sorted({row["kind"] for row in rows} - ARTIFACT_KINDS)
    if unknown_kinds:
        raise AdmissionError(f"artifact check has unknown row kinds {unknown_kinds}: {path}")
    if any(row["status"] != "PASS" for row in rows):
        raise AdmissionError(f"selected artifact check contains non-PASS rows: {path}")
    budgets = [row for row in rows if row["kind"] == "budget"]
    if not budgets:
        raise AdmissionError(f"artifact check has no normalized budget rows: {path}")
    mechanisms: dict[tuple[str, str, str, str], int] = {}
    bindings: dict[str, str] = {}
    tools: dict[str, dict[str, str]] = {}
    containment: dict[tuple[str, str, str], int] = {}
    for row in rows:
        if row["kind"] == "binding":
            metric = row["metric"]
            if metric not in ARTIFACT_BINDINGS or metric in bindings:
                raise AdmissionError(f"unknown/duplicate artifact binding {metric} in {path}")
            if (
                any(
                    row[field] != "-"
                    for field in ("case", "function", "baseline", "candidate", "used", "limit")
                )
                or row["utilization_pct"] != "0.000000"
            ):
                raise AdmissionError(f"malformed artifact binding {metric} in {path}")
            bindings[metric] = row["detail"]
            continue
        if row["kind"] == "tool":
            metric = row["metric"]
            if metric not in ARTIFACT_TOOLS or metric in tools:
                raise AdmissionError(f"unknown/duplicate artifact tool {metric} in {path}")
            if (
                any(
                    row[field] != "-"
                    for field in ("case", "function", "baseline", "candidate", "used", "limit")
                )
                or row["utilization_pct"] != "0.000000"
            ):
                raise AdmissionError(f"malformed artifact tool {metric} in {path}")
            tools[metric] = parse_tool_detail(row["detail"], path)
    if set(bindings) != ARTIFACT_BINDINGS:
        raise AdmissionError(
            f"artifact bindings are not closed in {path}: expected {sorted(ARTIFACT_BINDINGS)}, "
            f"found {sorted(bindings)}"
        )
    if set(tools) != set(ARTIFACT_TOOLS):
        raise AdmissionError(
            f"artifact tools are not closed in {path}: expected {sorted(ARTIFACT_TOOLS)}, "
            f"found {sorted(tools)}"
        )
    population = tuple(parse_cases(bindings["population"]))
    if not population:
        raise AdmissionError(f"artifact population is empty in {path}")
    if any(row["case"] not in {"-", *population} for row in rows):
        raise AdmissionError(f"artifact contains a row outside its population in {path}")

    budget_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    budget_utilizations: dict[str, list[float]] = {case: [] for case in population}
    spill_rows: dict[tuple[str, str], dict[str, str]] = {}
    case_rows: dict[str, dict[str, str]] = {}
    for row in rows:
        kind = row["kind"]
        if kind in {"binding", "tool"}:
            continue
        case = row["case"]
        if case not in population:
            raise AdmissionError(f"artifact {kind} row lacks a population case in {path}")
        if kind == "budget":
            key = (case, row["function"], row["metric"])
            if key in budget_rows:
                raise AdmissionError(f"duplicate artifact budget {key} in {path}")
            _, _, utilization = validate_budget_row(row, path)
            budget_rows[key] = row
            budget_utilizations[case].append(utilization)
            continue
        if kind == "spill":
            key = (case, row["metric"])
            context = f"spill {key}"
            if key in spill_rows or row["metric"] not in SPILL_METRICS:
                raise AdmissionError(f"unknown/duplicate artifact {context} in {path}")
            if row["function"] != "-" or row["detail"] != "no-new-spills":
                raise AdmissionError(f"malformed artifact {context} in {path}")
            baseline = artifact_integer(row, "baseline", path, context)
            candidate = artifact_integer(row, "candidate", path, context)
            used = artifact_integer(row, "used", path, context)
            limit = artifact_integer(row, "limit", path, context)
            if used != max(candidate - baseline, 0) or limit != 0:
                raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
            validate_artifact_utilization(row, used, limit, path, context)
            expected_status = "PASS" if candidate <= baseline else "FAIL"
            if row["status"] != expected_status:
                raise AdmissionError(f"artifact {context} status mismatch in {path}")
            spill_rows[key] = row
            continue
        if kind == "mechanism":
            detail = row["detail"].split(":")
            if (
                len(detail) != 2
                or not all(detail)
                or row["function"] in {"", "-"}
                or row["metric"] not in MECHANISM_METRICS
                or row["baseline"] != "-"
                or row["candidate"] != "-"
            ):
                raise AdmissionError(f"malformed mechanism row in {path}")
            key = (case, detail[0], detail[1], row["metric"])
            if key in mechanisms:
                raise AdmissionError(f"duplicate mechanism tuple {key} in {path}")
            used = artifact_integer(row, "used", path, f"mechanism {key}")
            limit = artifact_integer(row, "limit", path, f"mechanism {key}")
            if limit < 1:
                raise AdmissionError(f"invalid mechanism minimum in {path}")
            validate_artifact_utilization(row, used, limit, path, f"mechanism {key}")
            expected_status = "PASS" if used >= limit else "FAIL"
            if row["status"] != expected_status:
                raise AdmissionError(f"artifact mechanism {key} status mismatch in {path}")
            mechanisms[key] = limit
            continue
        if kind == "containment":
            key = (case, row["function"], row["metric"])
            context = f"containment {key}"
            if (
                key in containment
                or row["function"] in {"", "-"}
                or row["metric"] not in CONTAINMENT_METRICS
                or row["baseline"] != "-"
                or row["limit"] != "N/A"
                or row["utilization_pct"] != "0.000000"
                or row["detail"] != "reported scheduler statistic"
            ):
                raise AdmissionError(f"malformed/duplicate artifact {context} in {path}")
            candidate = artifact_integer(row, "candidate", path, context)
            used = artifact_integer(row, "used", path, context)
            if candidate != used:
                raise AdmissionError(f"artifact {context} arithmetic mismatch in {path}")
            containment[key] = candidate
            continue
        if kind == "case":
            if case in case_rows:
                raise AdmissionError(f"duplicate artifact case row for {case} in {path}")
            case_rows[case] = row
            continue
        raise AdmissionError(f"unhandled artifact row kind {kind!r} in {path}")

    if set(case_rows) != set(population):
        raise AdmissionError(
            f"artifact case rows do not exactly match population in {path}: {sorted(case_rows)}"
        )
    for case in population:
        mandatory = {
            metric
            for row_case, function, metric in budget_rows
            if row_case == case and function == "-" and metric in MANDATORY_BUDGET_METRICS
        }
        if mandatory != MANDATORY_BUDGET_METRICS:
            raise AdmissionError(
                f"artifact hard budget shape is incomplete for {case} in {path}: "
                f"expected {sorted(MANDATORY_BUDGET_METRICS)}, found {sorted(mandatory)}"
            )
        spills = {metric for row_case, metric in spill_rows if row_case == case}
        if spills != SPILL_METRICS:
            raise AdmissionError(
                f"artifact spill shape is incomplete for {case} in {path}: "
                f"expected {sorted(SPILL_METRICS)}, found {sorted(spills)}"
            )

        text = budget_rows[(case, "-", "program_text")]
        rodata = budget_rows[(case, "-", "program_rodata")]
        combined = budget_rows[(case, "-", "program_combined")]
        predicted_text = budget_rows[(case, "-", "predicted_text")]
        predicted_rodata = budget_rows[(case, "-", "predicted_rodata")]
        predicted_combined = budget_rows[(case, "-", "predicted_combined")]
        for field in ("baseline", "candidate", "used", "limit"):
            if artifact_integer(combined, field, path, f"combined budget {case}") != (
                artifact_integer(text, field, path, f"text budget {case}")
                + artifact_integer(rodata, field, path, f"rodata budget {case}")
            ):
                raise AdmissionError(f"artifact program combined arithmetic mismatch for {case}")
        if artifact_integer(predicted_text, "used", path, case) != artifact_integer(
            text, "candidate", path, case
        ) or artifact_integer(predicted_rodata, "used", path, case) != artifact_integer(
            rodata, "candidate", path, case
        ):
            raise AdmissionError(f"artifact predicted section arithmetic mismatch for {case}")
        if artifact_integer(predicted_combined, "used", path, case) != artifact_integer(
            combined, "candidate", path, case
        ):
            raise AdmissionError(f"artifact predicted combined arithmetic mismatch for {case}")

        overall = case_rows[case]
        context = f"case overall {case}"
        if (
            overall["function"] != "-"
            or overall["metric"] != "overall"
            or overall["used"] != "-"
            or overall["limit"] != "-"
            or overall["detail"] != "exact object/stats check"
        ):
            raise AdmissionError(f"malformed artifact {context} in {path}")
        if artifact_integer(overall, "baseline", path, context) != artifact_integer(
            combined, "baseline", path, context
        ) or artifact_integer(overall, "candidate", path, context) != artifact_integer(
            combined, "candidate", path, context
        ):
            raise AdmissionError(f"artifact {context} section total mismatch in {path}")
        expected_utilization = f"{max(budget_utilizations[case]):.6f}"
        if overall["utilization_pct"] != expected_utilization:
            raise AdmissionError(
                f"artifact {context} utilization mismatch in {path}: "
                f"expected {expected_utilization}, found {overall['utilization_pct']!r}"
            )

    normalized_tools: list[str] = []
    for metric, logical in ARTIFACT_TOOLS.items():
        detail = tools[metric]
        executable = Path(detail["path"])
        if not executable.is_file() or sha256(executable) != detail["sha256"]:
            raise AdmissionError(f"artifact tool digest mismatch for {metric}: {executable}")
        normalized_tools.append(
            f"{logical}\0{detail['path']}\0{detail['sha256']}\0{detail['version']}"
        )
    normalized_tools.extend(
        (
            f"RISCV_MARCH\0{bindings['march']}",
            f"RISCV_MABI\0{bindings['mabi']}",
        )
    )
    toolchain_sha256 = hashlib.sha256("\n".join(normalized_tools).encode("utf-8")).hexdigest()
    if bindings["toolchain_sha256"] != toolchain_sha256:
        raise AdmissionError(f"artifact toolchain digest mismatch in {path}")

    for side in ("baseline", "candidate"):
        compiler = Path(bindings[f"{side}_compiler_path"])
        if not compiler.is_file() or sha256(compiler) != bindings[f"{side}_compiler_sha256"]:
            raise AdmissionError(f"artifact {side} compiler binding mismatch in {path}")
        root = Path(bindings[f"{side}_input_root"])
        if artifact_input_digest(root, population) != bindings[f"{side}_input_sha256"]:
            raise AdmissionError(f"artifact {side} input digest mismatch in {path}")
    return ArtifactEvidence(
        path, rows, budgets, mechanisms, bindings, tools, population, containment
    )


def verify_summary_population(path: Path, cases: list[str]) -> None:
    rows = dashboard.read_summary(path)
    population = sorted(row.case for row in rows if row.status == "PASS")
    if population != cases:
        raise AdmissionError(
            f"summary PASS population mismatch for {path}: expected {cases}, found {population}"
        )


def verify_protocol(summary: Path, protocol: str) -> None:
    values = dashboard.read_toolchain(summary)
    try:
        actual = f"{int(values['runs'])}x{int(values['bench_iterations'])}"
    except (KeyError, ValueError) as error:
        raise AdmissionError(f"summary lacks valid protocol metadata: {summary}: {error}") from error
    if actual != protocol:
        raise AdmissionError(
            f"summary protocol mismatch for {summary}: ledger={protocol} evidence={actual}"
        )


def require_binding(gate: GateEvidence, key: str, expected: str) -> None:
    actual = gate.bindings.get(key)
    if actual != expected:
        raise AdmissionError(
            f"gate binding mismatch {key}: expected {expected!r}, found {actual!r} in {gate.path}"
        )


def _require_finite_gate_number(
    row: dict[str, str], field: str, expected: float | None, gate: GateEvidence
) -> None:
    actual = row[field]
    if expected is None:
        if actual != "-":
            raise AdmissionError(
                f"gate replay expected {field}='-' for {(row['scope'], row['metric'])} in {gate.path}"
            )
        return
    try:
        number = float(actual)
    except ValueError as error:
        raise AdmissionError(f"invalid gate {field} in {gate.path}: {actual!r}") from error
    if not math.isfinite(number) or abs(number - expected) > 5e-9:
        raise AdmissionError(
            f"gate replay mismatch for {(row['scope'], row['metric'])}/{field}: "
            f"expected {expected:.9f}, found {actual} in {gate.path}"
        )


def gate_comparison_passes(point: float, operator: str, threshold: float) -> bool:
    epsilon = 1e-9
    if operator == ">=":
        return point + epsilon >= threshold
    if operator == ">":
        return point > threshold + epsilon
    if operator == "<=":
        return point <= threshold + epsilon
    raise AdmissionError(f"unknown gate comparator {operator!r}")


def validate_gate_replay(
    gate: GateEvidence,
    before_summary: Path,
    after_summary: Path,
    cases: list[str],
    family_name: str,
    *,
    required_resamples: int = BOOTSTRAP_RESAMPLES,
) -> None:
    before_all = dashboard.read_summary(before_summary)
    after_all = dashboard.read_summary(after_summary)
    before, after, keys = dashboard._filter_fixed_population(
        before_all, after_all, cases, False
    )
    if sorted(case for _, case in keys) != cases:
        raise AdmissionError(f"gate replay population differs from ledger in {gate.path}")
    before_protocol = dashboard.read_toolchain(before_summary)
    after_protocol = dashboard.read_toolchain(after_summary)
    dashboard._validate_protocol_values(before_protocol, after_protocol, explicit_cases=True)
    protocol = dashboard._protocol_name(before_protocol)
    if protocol != gate.protocol:
        raise AdmissionError(f"gate replay protocol mismatch in {gate.path}")
    require_binding(gate, "before_summary", str(before_summary))
    require_binding(gate, "after_summary", str(after_summary))
    require_binding(gate, "effective_cases", ",".join(cases))
    require_binding(gate, "before_compiler_sha256", before_protocol["compiler_sha256"])
    require_binding(gate, "after_compiler_sha256", after_protocol["compiler_sha256"])
    require_binding(
        gate, "toolchain_protocol_sha256", before_protocol["toolchain_protocol_sha256"]
    )
    try:
        seed = int(gate.bindings["bootstrap_seed"])
        resamples = int(gate.bindings["bootstrap_resamples"])
        runs = int(before_protocol["runs"])
    except (KeyError, ValueError) as error:
        raise AdmissionError(f"invalid gate replay binding in {gate.path}") from error
    if seed != BOOTSTRAP_SEED:
        raise AdmissionError(
            f"gate bootstrap seed must be {BOOTSTRAP_SEED} in {gate.path}"
        )
    if resamples != required_resamples:
        raise AdmissionError(
            f"gate bootstrap resamples must be {required_resamples} in {gate.path}"
        )

    before_raw = dashboard._validated_raw(before, runs)
    after_raw = dashboard._validated_raw(after, runs)
    with contextlib.redirect_stdout(io.StringIO()):
        overall, family_intervals = dashboard._confidence_report(
            before, after, before_raw, after_raw, resamples=resamples, seed=seed
        )
        total_compile_ratio, compile_ratios = dashboard._compile_report(
            before_summary, after_summary, set(cases)
        )
    ratios = dashboard._case_ratio_changes(before, after)

    expected_numeric: dict[
        tuple[str, str], tuple[float, float | None, float | None, str, float]
    ] = {}
    profile = gate.profile
    if profile in {"t2-strong", "t2-conditional", "t2-containment"}:
        if len(cases) != 3 or {dashboard.family(case) for case in cases} != {family_name}:
            raise AdmissionError(f"T2 gate does not bind one exact family triplet in {gate.path}")
        threshold = 5.0 if profile == "t2-conditional" else 0.0
        family_values = [value for (_, case), value in ratios.items() if case in cases]
        interval = family_intervals[family_name]
        expected_numeric[(f"family:{family_name}", "family_median_ratio_change_pct")] = (
            statistics.median(family_values),
            interval.lower_pct,
            interval.upper_pct,
            ">=",
            threshold,
        )
        for key, point in ratios.items():
            expected_numeric[(f"case:{key[0]}/{key[1]}", "case_ratio_change_pct")] = (
                point,
                None,
                None,
                ">=",
                -1.0,
            )
    elif profile == "t3":
        if set(cases) != dashboard.T3_SENTINEL_CASES:
            raise AdmissionError(f"T3 gate population is not the fixed eight in {gate.path}")
        expected_numeric[("overall", "fixed_population_geomean_ratio_change_pct")] = (
            overall.point_pct,
            overall.lower_pct,
            overall.upper_pct,
            ">=",
            0.0,
        )
        for key, point in ratios.items():
            expected_numeric[(f"case:{key[0]}/{key[1]}", "case_ratio_change_pct")] = (
                point,
                None,
                None,
                ">=",
                -1.0,
            )
    elif profile == "t4":
        if tuple(cases) != T4_CASES:
            raise AdmissionError(f"T4 gate population is not the fixed 60 in {gate.path}")
        expected_numeric[("overall", "overall_confidence_lower_pct")] = (
            overall.lower_pct,
            overall.lower_pct,
            overall.upper_pct,
            ">",
            0.5,
        )
        for name, interval in family_intervals.items():
            expected_numeric[(f"family:{name}", "family_confidence_lower_pct")] = (
                interval.lower_pct,
                interval.lower_pct,
                interval.upper_pct,
                ">=",
                -1.0,
            )
        for key, point in ratios.items():
            expected_numeric[(f"case:{key[0]}/{key[1]}", "case_ratio_change_pct")] = (
                point,
                None,
                None,
                ">",
                -5.0,
            )
        expected_numeric[("compile:total", "compile_ratio")] = (
            total_compile_ratio,
            None,
            None,
            "<=",
            5.0,
        )
        before_compile = dashboard.read_compile_times(before_summary)
        for case in cases:
            if before_compile[case].elapsed_ns >= 50_000_000:
                expected_numeric[(f"compile:{case}", "compile_ratio")] = (
                    compile_ratios[case],
                    None,
                    None,
                    "<=",
                    5.0,
                )
    else:
        raise AdmissionError(f"unsupported measured gate profile {profile} in {gate.path}")

    expected_keys = {("binding", metric) for metric in GATE_BINDINGS}
    expected_keys.update(expected_numeric)
    expected_keys.add(("protocol", "confirmation_required"))
    if profile == "t2-containment":
        expected_keys.add(("classification", "non_benefit_containment"))
    actual_rows = {(row["scope"], row["metric"]): row for row in gate.rows}
    if set(actual_rows) != expected_keys:
        raise AdmissionError(
            f"gate row population is not closed in {gate.path}: "
            f"missing={sorted(expected_keys - set(actual_rows))}, "
            f"unknown={sorted(set(actual_rows) - expected_keys)}"
        )

    for key, (point, lower, upper, operator, threshold) in expected_numeric.items():
        row = actual_rows[key]
        _require_finite_gate_number(row, "point", point, gate)
        _require_finite_gate_number(row, "lower", lower, gate)
        _require_finite_gate_number(row, "upper", upper, gate)
        if row["operator"] != operator:
            raise AdmissionError(f"gate operator replay mismatch for {key} in {gate.path}")
        try:
            actual_threshold = float(row["threshold"])
        except ValueError as error:
            raise AdmissionError(f"invalid gate threshold for {key} in {gate.path}") from error
        if not math.isfinite(actual_threshold) or abs(actual_threshold - threshold) > 5e-9:
            raise AdmissionError(f"gate threshold replay mismatch for {key} in {gate.path}")
        if not gate_comparison_passes(point, operator, threshold):
            raise AdmissionError(
                f"gate row is marked PASS but the recomputed comparator fails for {key} "
                f"in {gate.path}"
            )

    spreads = [
        value
        for item in before + after
        for value in (item.gcc_spread_pct, item.starlight_spread_pct)
        if value is not None
    ]
    if len(spreads) != 4 * len(cases) or any(
        not math.isfinite(value) or value < 0.0 for value in spreads
    ):
        raise AdmissionError(f"gate replay found invalid spread evidence in {gate.path}")
    near_boundary = any(abs(point - threshold) <= 1.0 + 1e-9 for point, _, _, _, threshold in expected_numeric.values())
    confirmation_expected = (
        profile != "t4"
        and protocol == "5x3"
        and (max(spreads) > 1.0 + 1e-9 or near_boundary)
    )
    if profile != "t4" and protocol == "9x5" and max(spreads) > 1.0 + 1e-9:
        raise AdmissionError(f"9x5 gate replay is still noisy in {gate.path}")
    protocol_row = actual_rows[("protocol", "confirmation_required")]
    if confirmation_expected or protocol_row["threshold"] != "false":
        raise AdmissionError(f"selected gate requires confirmation in {gate.path}")
    if profile == "t2-containment":
        classification = actual_rows[("classification", "non_benefit_containment")]
        if classification["threshold"] != "true":
            raise AdmissionError(f"invalid containment classification in {gate.path}")


def validate_artifact_bindings(
    artifact: ArtifactEvidence,
    cases: list[str],
    baseline_compiler: Path,
    candidate_compiler: Path,
    baseline_summary: Path,
    candidate_summary: Path,
) -> None:
    if artifact.population != tuple(cases):
        raise AdmissionError(
            f"artifact population mismatch in {artifact.path}: expected {cases}, "
            f"found {list(artifact.population)}"
        )
    for side, compiler in (("baseline", baseline_compiler), ("candidate", candidate_compiler)):
        if not same_path(artifact.bindings[f"{side}_compiler_path"], compiler):
            raise AdmissionError(f"artifact {side} compiler path mismatch in {artifact.path}")
        if artifact.bindings[f"{side}_compiler_sha256"] != sha256(compiler):
            raise AdmissionError(f"artifact {side} compiler digest mismatch in {artifact.path}")

    for summary, compiler in (
        (baseline_summary, baseline_compiler),
        (candidate_summary, candidate_compiler),
    ):
        values = dashboard.read_toolchain(summary)
        if values.get("compiler_sha256") != sha256(compiler):
            raise AdmissionError(f"artifact compiler differs from summary {summary}")
        if artifact.bindings["march"] != values.get("march") or artifact.bindings["mabi"] != values.get("mabi"):
            raise AdmissionError(f"artifact target ABI differs from summary {summary}")
        for metric in ARTIFACT_TOOLS:
            prefix = metric
            detail = artifact.tools[metric]
            for key in ("path", "sha256", "version"):
                if detail[key] != values.get(f"{prefix}_{key}"):
                    raise AdmissionError(
                        f"artifact tool binding {metric}/{key} differs from summary {summary}"
                    )


def resolved_evidence_path(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def output_evidence_path(path: str | Path) -> str:
    resolved = resolved_evidence_path(path)
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def external_row(kind: str, slice_name: str, path: Path, detail: str = "") -> list[str]:
    resolved = resolved_evidence_path(path)
    if not resolved.is_file():
        raise AdmissionError(f"missing external evidence {path}")
    return [
        kind,
        slice_name,
        output_evidence_path(resolved),
        str(resolved.stat().st_size),
        sha256(resolved),
        detail,
    ]


def summary_dependency_rows(
    summary: Path, cases: list[str], role: str
) -> list[list[str]]:
    selected: dict[str, object] = {}
    requested = set(cases)
    for row in dashboard.read_summary(summary):
        if row.case not in requested:
            continue
        if row.case in selected:
            raise AdmissionError(
                f"summary has duplicate selected case {row.case} while sealing dependencies: {summary}"
            )
        if row.status != "PASS":
            raise AdmissionError(
                f"summary selected case is not PASS while sealing dependencies: {summary}/{row.case}"
            )
        selected[row.case] = row
    if set(selected) != requested:
        raise AdmissionError(
            f"summary dependency population mismatch for {summary}: "
            f"expected {sorted(requested)}, found {sorted(selected)}"
        )

    dependencies: dict[Path, set[str]] = {}

    def add(path: Path, detail: str) -> None:
        dependencies.setdefault(resolved_evidence_path(path), set()).add(detail)

    add(summary.parent / "toolchain.txt", "toolchain")
    add(summary.parent / "compile-times.tsv", "compile-times")
    for case in sorted(cases):
        row = selected[case]
        for side, assembly in (("gcc", row.gcc_asm), ("starlight", row.starlight_asm)):
            assembly_path = dashboard.resolve_path(assembly, summary)
            add(assembly_path.parent / "time.times.tsv", f"raw:{case}:{side}")
    return [
        external_row(
            "summary-dependency",
            role,
            dependency,
            ",".join(sorted(details)),
        )
        for dependency, details in sorted(
            dependencies.items(), key=lambda item: output_evidence_path(item[0])
        )
    ]


def validate_slice_shape(row: dict[str, str]) -> None:
    name = row["slice"]
    if row["status"] not in STATUSES:
        raise AdmissionError(f"invalid status for {name}: {row['status']}")
    if row["class"] not in CLASSES:
        raise AdmissionError(f"invalid class for {name}: {row['class']}")
    if row["gate_profile"] not in PROFILES:
        raise AdmissionError(f"invalid gate_profile for {name}: {row['gate_profile']}")
    if row["planning_lower_pct"] != PLANNING_LOWER[name]:
        raise AdmissionError(
            f"planning lower endpoint for {name} must be {PLANNING_LOWER[name]}"
        )
    if name != "P0":
        family, fixed_cases = SLICE_SHAPES[name]
        if row["family"] != family or parse_cases(row["cases"]) != list(fixed_cases):
            raise AdmissionError(
                f"{name} must bind fixed family/cases {family}/{','.join(fixed_cases)}"
            )
    if name != "P5" and row["status"] == "contained":
        raise AdmissionError(f"only P5 may use contained status: {name}")
    if name == "P5" and row["status"] == "retained":
        raise AdmissionError("P5 must be contained, rejected, or deferred")
    if name not in {"P0", "P5"} and row["status"] == "retained":
        expected_profile = {
            "strong": "t2-strong",
            "conditional": "t2-conditional",
        }.get(row["class"])
        if expected_profile is None or row["gate_profile"] != expected_profile:
            raise AdmissionError(f"retained measured slice {name} has invalid class/profile")
        if row["reason"]:
            raise AdmissionError(f"retained measured slice {name} must not carry a reason")
    if name == "P5" and row["status"] == "contained":
        if row["class"] != "containment" or row["gate_profile"] not in {
            "none",
            "t2-containment",
        }:
            raise AdmissionError("contained P5 must use containment class/profile")
        if row["reason"]:
            raise AdmissionError("contained P5 must not carry a reason")
    if row["status"] in {"rejected", "deferred"}:
        evidence_fields = (
            "decisive_protocol",
            "baseline_summary",
            "baseline_compiler",
            "admitted_candidate_summary",
            "admitted_candidate_compiler",
            "gate_output",
            "artifact_check",
        )
        if any(row[field] != "-" for field in evidence_fields):
            raise AdmissionError(f"{name} {row['status']} row must leave evidence fields as '-'")
        if not row["reason"]:
            raise AdmissionError(f"{name} {row['status']} row requires a reason")
        if row["class"] != "none" or row["gate_profile"] != "none":
            raise AdmissionError(f"{name} {row['status']} row must use class/profile none")


def validate_p5_containment(artifact: ArtifactEvidence, cases: list[str]) -> None:
    by_function: dict[tuple[str, str], dict[str, int]] = {}
    for (case, function, metric), value in artifact.containment.items():
        if metric not in {"loads_hoisted", "loads_moved", "proposals", "rejected_speculative"}:
            raise AdmissionError(f"unknown P5 containment metric {metric} in {artifact.path}")
        by_function.setdefault((case, function), {})[metric] = value
    if {case for case, _ in by_function} != set(cases):
        raise AdmissionError(f"P5 containment lacks an exact scheduler record for every case")
    expected = {"loads_hoisted", "loads_moved", "proposals", "rejected_speculative"}
    for key, metrics in by_function.items():
        if set(metrics) != expected:
            raise AdmissionError(f"incomplete P5 containment metrics for {key} in {artifact.path}")
        if metrics["loads_hoisted"] != 0 or metrics["loads_moved"] != 0:
            raise AdmissionError(f"P5 committed a scheduler move for {key} in {artifact.path}")
        if metrics["proposals"] != metrics["rejected_speculative"]:
            raise AdmissionError(f"P5 did not reject every scheduler proposal for {key}")


def validate_untimed_p5_bindings(
    artifact: ArtifactEvidence,
    cases: list[str],
    baseline_compiler: Path,
    candidate_compiler: Path,
) -> None:
    if artifact.population != tuple(cases):
        raise AdmissionError(f"untimed P5 artifact population mismatch in {artifact.path}")
    for side, compiler in (("baseline", baseline_compiler), ("candidate", candidate_compiler)):
        if not same_path(artifact.bindings[f"{side}_compiler_path"], compiler):
            raise AdmissionError(f"untimed P5 {side} compiler path mismatch")
        if artifact.bindings[f"{side}_compiler_sha256"] != sha256(compiler):
            raise AdmissionError(f"untimed P5 {side} compiler digest mismatch")
    baseline_root = Path(artifact.bindings["baseline_input_root"])
    candidate_root = Path(artifact.bindings["candidate_input_root"])
    for case in cases:
        if (baseline_root / f"{case}.s").read_bytes() != (candidate_root / f"{case}.s").read_bytes():
            raise AdmissionError(f"untimed P5 assembly differs for {case}")
    validate_p5_containment(artifact, cases)


def validate_measured_slice(row: dict[str, str]) -> tuple[GateEvidence, ArtifactEvidence, list[list[str]]]:
    name = row["slice"]
    cases = parse_cases(row["cases"])
    if not cases:
        raise AdmissionError(f"retained measured slice {name} has no cases")
    if row["class"] == "conditional" and row["gate_profile"] != "t2-conditional":
        raise AdmissionError(f"conditional slice {name} must select t2-conditional")
    if row["class"] == "strong" and row["gate_profile"] != "t2-strong":
        raise AdmissionError(f"strong slice {name} must select t2-strong")
    if row["decisive_protocol"] not in {"5x3", "9x5"}:
        raise AdmissionError(f"invalid decisive protocol for {name}")
    baseline_summary = Path(row["baseline_summary"])
    candidate_summary = Path(row["admitted_candidate_summary"])
    baseline_compiler = Path(row["baseline_compiler"])
    candidate_compiler = Path(row["admitted_candidate_compiler"])
    gate_path = Path(row["gate_output"])
    artifact_path = Path(row["artifact_check"])
    for compiler in (baseline_compiler, candidate_compiler):
        if not compiler.is_file():
            raise AdmissionError(f"missing preserved compiler {compiler}")
    gate = parse_gate(gate_path)
    artifact = parse_artifact(artifact_path)
    if gate.profile != row["gate_profile"]:
        raise AdmissionError(
            f"gate profile mismatch for {name}: ledger={row['gate_profile']} gate={gate.profile}"
        )
    if gate.protocol != row["decisive_protocol"]:
        raise AdmissionError(
            f"gate protocol mismatch for {name}: ledger={row['decisive_protocol']} gate={gate.protocol}"
        )
    if row["decisive_protocol"] == "5x3" and gate.confirmation_required:
        raise AdmissionError(f"selected 5x3 gate for {name} required confirmation")
    require_binding(gate, "before_summary", str(baseline_summary))
    require_binding(gate, "after_summary", str(candidate_summary))
    require_binding(gate, "effective_cases", ",".join(cases))
    require_binding(gate, "before_compiler_sha256", sha256(baseline_compiler))
    require_binding(gate, "after_compiler_sha256", sha256(candidate_compiler))
    verify_summary_population(baseline_summary, cases)
    verify_summary_population(candidate_summary, cases)
    verify_protocol(baseline_summary, row["decisive_protocol"])
    verify_protocol(candidate_summary, row["decisive_protocol"])
    validate_gate_replay(gate, baseline_summary, candidate_summary, cases, row["family"])
    validate_artifact_bindings(
        artifact,
        cases,
        baseline_compiler,
        candidate_compiler,
        baseline_summary,
        candidate_summary,
    )
    if name not in {"P0", "P5"} and not artifact.mechanisms:
        raise AdmissionError(f"retained measured slice {name} has no PASS exact mechanism")
    if name == "P5":
        validate_p5_containment(artifact, cases)
    externals = [
        external_row("summary", name, baseline_summary, "baseline"),
        *summary_dependency_rows(baseline_summary, cases, f"{name}:baseline"),
        external_row("compiler", name, baseline_compiler, "baseline"),
        external_row("summary", name, candidate_summary, "candidate"),
        *summary_dependency_rows(candidate_summary, cases, f"{name}:candidate"),
        external_row("compiler", name, candidate_compiler, "candidate"),
        external_row("gate", name, gate_path),
        external_row("artifact", name, artifact_path),
    ]
    return gate, artifact, externals


def planning_winner(row: dict[str, str], gate: GateEvidence) -> bool:
    if row["slice"] not in {"P1", "P4-frame", "P4-layout", "P3-sort", "P3-knapsack", "P2"}:
        return False
    family_name = row["family"]
    if family_name not in gate.family_points:
        raise AdmissionError(
            f"gate {gate.path} lacks decisive family median for {family_name}"
        )
    return gate.family_points[family_name] + 1e-9 >= float(row["planning_lower_pct"])


def validate_prefreeze_rows(
    rows: list[dict[str, str]], *, complete: bool
) -> tuple[list[list[str]], dict[str, tuple[GateEvidence, ArtifactEvidence]], bool, int]:
    ensure_unique_order(rows, complete=complete)
    output: list[list[str]] = []
    evidence: dict[str, tuple[GateEvidence, ArtifactEvidence]] = {}
    winners = False
    result = 0
    frozen: dict[tuple[str, str, str], float] = {}
    for row in rows:
        validate_slice_shape(row)
        name = row["slice"]
        if name == "P0":
            if row != {
                **row,
                "status": "retained",
                "class": "infrastructure",
                "gate_profile": "none",
                "planning_lower_pct": "N/A",
                "family": "-",
                "cases": "-",
                "decisive_protocol": "-",
                "baseline_summary": "-",
                "baseline_compiler": "-",
                "admitted_candidate_summary": "-",
                "admitted_candidate_compiler": "-",
                "gate_output": "-",
                "artifact_check": "-",
                "reason": "",
            }:
                raise AdmissionError("P0 must be retained infrastructure with no timing evidence")
            output.append(["slice", name, "-", "0", hashlib.sha256(b"").hexdigest(), "infrastructure"])
            continue
        if row["status"] in {"rejected", "deferred"}:
            output.append(["slice", name, "-", "0", hashlib.sha256(b"").hexdigest(), row["status"]])
            continue
        if name == "P5" and row["status"] == "contained" and row["gate_profile"] == "none":
            compilers = (Path(row["baseline_compiler"]), Path(row["admitted_candidate_compiler"]))
            artifact_path = Path(row["artifact_check"])
            artifact = parse_artifact(artifact_path)
            if any(not compiler.is_file() for compiler in compilers):
                raise AdmissionError("untimed P5 containment requires both preserved compilers")
            if any(row[field] != "-" for field in ("baseline_summary", "admitted_candidate_summary", "gate_output", "decisive_protocol")):
                raise AdmissionError("untimed P5 containment leaves summary/gate/protocol as '-'")
            validate_untimed_p5_bindings(artifact, parse_cases(row["cases"]), *compilers)
            output.extend(external_row("compiler", name, path) for path in compilers)
            output.append(external_row("artifact", name, artifact_path))
            evidence[name] = (GateEvidence(Path("-"), "none", "-", {}, {}, False, []), artifact)
            continue
        gate, artifact, externals = validate_measured_slice(row)
        output.extend(externals)
        evidence[name] = (gate, artifact)
        if planning_winner(row, gate):
            winners = True
        for budget in artifact.budgets:
            try:
                util = float(budget["utilization_pct"])
                used = float(budget["used"])
            except ValueError as error:
                raise AdmissionError(f"invalid normalized budget row in {artifact.path}") from error
            if not math_is_finite(util) or not math_is_finite(used):
                raise AdmissionError(f"non-finite normalized budget in {artifact.path}")
            key = (budget["case"], budget["function"], budget["metric"])
            if util > 100.0 + 1e-9:
                result = max(result, 1)
                output.append(["budget", name, output_evidence_path(artifact.path), "0", sha256(artifact.path), f"above-100:{key}:{util:.6f}"])
            if key in frozen and used > frozen[key] + 1e-9:
                result = max(result, 1)
                print(
                    f"frozen dimension grew for {name}: {key} {frozen[key]} -> {used}",
                    file=sys.stderr,
                )
                output.append(["freeze", name, output_evidence_path(artifact.path), "0", sha256(artifact.path), f"frozen-growth:{key}:{frozen[key]}->{used}"])
            if util >= 80.0 - 1e-9 and key not in frozen:
                if not winners:
                    result = max(result, 1)
                    print(
                        f"frozen dimension requires pause for {name}: {key} utilization={util:.6f}%",
                        file=sys.stderr,
                    )
                    output.append(["freeze", name, output_evidence_path(artifact.path), "0", sha256(artifact.path), f"frozen-pause:{key}:{util:.6f}"])
                else:
                    frozen[key] = used
                    output.append(["freeze", name, output_evidence_path(artifact.path), "0", sha256(artifact.path), f"frozen:{key}:{used}"])
    return output, evidence, winners, result


def math_is_finite(value: float) -> bool:
    return value == value and value not in {float("inf"), float("-inf")}


def protocol_strength(protocol: str) -> int:
    if protocol == "5x3":
        return 1
    if protocol == "9x5":
        return 2
    raise AdmissionError(f"unknown comparison protocol {protocol}")


def same_path(left: str | Path, right: str | Path) -> bool:
    return resolved_evidence_path(left) == resolved_evidence_path(right)


def repository_path(value: str, key: str, *, directory: bool = False) -> Path:
    relative = Path(value)
    if (
        not value
        or relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise AdmissionError(f"metadata {key} is not a normalized repository-relative path")
    path = (ROOT / relative).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as error:
        raise AdmissionError(f"metadata {key} escapes the repository: {value}") from error
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        expected = "directory" if directory else "file"
        raise AdmissionError(f"metadata {key} does not name an existing {expected}: {value}")
    return path


def require_metadata_path(value: str, expected: Path, key: str) -> None:
    if not same_path(ROOT / value, expected):
        raise AdmissionError(
            f"metadata {key} does not bind the selected evidence: {value} != {expected}"
        )


def read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        key, separator, value = line.partition("=")
        if not separator or not key or key in values:
            raise AdmissionError(f"invalid/duplicate key-value row at {path}:{line_number}")
        values[key] = value
    return values


def manifest_case_population(
    entries: dict[tuple[str, str], object], relative_directory: str
) -> list[str]:
    directory = (ROOT / relative_directory).resolve()
    roots = [
        manifest.storage_path(shown).resolve()
        for (record, shown) in entries
        if record == "ordinary-root"
    ]
    if not any(root == directory or root in directory.parents for root in roots):
        raise AdmissionError(
            f"source manifest does not bind the complete {relative_directory} root"
        )
    names: list[str] = []
    for (record, _), entry in entries.items():
        if record != "entry" or entry.kind != "file":
            continue
        path = manifest.storage_path(entry.path).resolve()
        if path.parent == directory and path.suffix == ".sy":
            names.append(path.stem)
    names.sort()
    if not names or len(names) != len(set(names)):
        raise AdmissionError(
            f"source manifest has an empty/duplicate SysY population for {relative_directory}"
        )
    return names


def validate_functional_result(
    root: Path,
    cases_directory: str,
    expected_cases: list[str],
    frozen_compiler_sha256: str,
) -> list[list[str]]:
    summary = root / "summary.tsv"
    toolchain_path = root / "toolchain.txt"
    if not summary.is_file() or not toolchain_path.is_file():
        raise AdmissionError(f"functional result is incomplete: {root}")
    lines = summary.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[-1].startswith("SUMMARY\t"):
        raise AdmissionError(f"functional summary lacks its final count row: {summary}")
    observed: list[str] = []
    for line_number, line in enumerate(lines[:-1], 1):
        fields = line.split("\t")
        if len(fields) != 2 or fields[0] != "PASS" or not fields[1]:
            raise AdmissionError(
                f"functional summary contains FAIL/SKIP/malformed row at {summary}:{line_number}"
            )
        observed.append(fields[1])
    if observed != expected_cases or len(observed) != len(set(observed)):
        raise AdmissionError(
            f"functional PASS population mismatch for {summary}: "
            f"expected {expected_cases}, found {observed}"
        )
    count_fields = lines[-1].split("\t")
    if len(count_fields) != 5 or count_fields[0] != "SUMMARY":
        raise AdmissionError(f"malformed functional count row in {summary}")
    expected_counts = {
        "passed": str(len(expected_cases)),
        "failed": "0",
        "skipped": "0",
    }
    counts: dict[str, str] = {}
    for field in count_fields[1:]:
        key, separator, value = field.partition("=")
        if not separator or not key or key in counts:
            raise AdmissionError(f"malformed functional count row in {summary}")
        counts[key] = value
    if set(counts) != {"passed", "failed", "skipped", "work"} or any(
        counts[key] != value for key, value in expected_counts.items()
    ) or not counts["work"]:
        raise AdmissionError(f"functional summary counts do not match its PASS rows: {summary}")

    toolchain = read_key_values(toolchain_path)
    population = ",".join(expected_cases)
    population_sha256 = hashlib.sha256(
        ("\n".join(expected_cases) + "\n").encode("utf-8")
    ).hexdigest()
    expected_metadata = {
        "functional_cases_dir": cases_directory,
        "functional_case_filter": "",
        "functional_population": population,
        "functional_population_count": str(len(expected_cases)),
        "functional_population_sha256": population_sha256,
        "compiler_sha256": frozen_compiler_sha256,
        "starlight_opt": "-O1",
    }
    for key, expected in expected_metadata.items():
        if toolchain.get(key) != expected:
            raise AdmissionError(
                f"functional toolchain binding mismatch {key} in {toolchain_path}: "
                f"expected {expected!r}, found {toolchain.get(key)!r}"
            )
    return [
        external_row("functional-summary", cases_directory, summary),
        external_row("functional-toolchain", cases_directory, toolchain_path),
    ]


def validate_prefreeze_record(path: Path, slices_path: Path) -> None:
    rows = read_table(path, OUTPUT_HEADER)
    ledger_rows = [row for row in rows if row["kind"] == "ledger"]
    if len(ledger_rows) != 1:
        raise AdmissionError(f"prefreeze validation has no unique ledger binding: {path}")
    row = ledger_rows[0]
    if (
        row["slice"] != "prefreeze"
        or not same_path(row["path"], slices_path)
        or row["sha256"] != sha256(slices_path)
    ):
        raise AdmissionError(f"prefreeze validation does not bind current retained slices: {path}")


def validate_review_record(path: Path) -> None:
    rows = read_table(path, REVIEW_HEADER)
    if [row["review"] for row in rows] != list(REVIEW_CLASSES):
        raise AdmissionError(f"review record must contain the two fixed clean review classes: {path}")
    for row in rows:
        if row["finding"] != "none" or row["disposition"] != "clean" or not row["evidence"]:
            raise AdmissionError(f"review record is not a clean two-review record: {path}")


def summary_compiler_sha256(summary: Path) -> str:
    try:
        value = dashboard.read_toolchain(summary)["compiler_sha256"]
    except KeyError as error:
        raise AdmissionError(f"summary lacks compiler_sha256: {summary}") from error
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise AdmissionError(f"summary has invalid compiler_sha256: {summary}")
    return value


def validate_final_baseline_bindings(
    original: ArtifactEvidence, final: ArtifactEvidence
) -> None:
    for key in (
        "baseline_input_root",
        "baseline_input_sha256",
        "baseline_compiler_path",
        "baseline_compiler_sha256",
        "march",
        "mabi",
        "toolchain_sha256",
    ):
        original_value = original.bindings[key]
        final_value = final.bindings[key]
        paths_equal = key.endswith("_root") or key.endswith("_path")
        if (paths_equal and not same_path(original_value, final_value)) or (
            not paths_equal and original_value != final_value
        ):
            raise AdmissionError(f"final artifact changed admitted baseline binding {key}")
    if final.tools != original.tools:
        raise AdmissionError("final artifact changed the admitted toolchain")


def validate_final_p5_containment(
    original: ArtifactEvidence,
    final: ArtifactEvidence,
    cases: list[str],
    frozen_compiler: Path,
) -> None:
    if final.population != tuple(cases):
        raise AdmissionError("final P5 artifact population differs from the fixed triplet")
    validate_final_baseline_bindings(original, final)
    if not same_path(final.bindings["candidate_compiler_path"], frozen_compiler) or final.bindings[
        "candidate_compiler_sha256"
    ] != sha256(frozen_compiler):
        raise AdmissionError("final P5 artifact is not bound to the frozen compiler")
    baseline_root = Path(final.bindings["baseline_input_root"])
    candidate_root = Path(final.bindings["candidate_input_root"])
    for case in cases:
        if (baseline_root / f"{case}.s").read_bytes() != (
            candidate_root / f"{case}.s"
        ).read_bytes():
            raise AdmissionError(f"final P5 assembly differs from its contained baseline: {case}")
    validate_p5_containment(final, cases)


def validate_final(
    prefreeze: list[dict[str, str]],
    final_path: Path,
    original_evidence: dict[str, tuple[GateEvidence, ArtifactEvidence]],
    metadata: MetadataEvidence | None = None,
) -> tuple[list[list[str]], int]:
    final_rows = read_table(final_path, FINAL_HEADER)
    names = [row["slice"] for row in final_rows]
    if names != SLICE_ORDER or len(set(names)) != len(names):
        raise AdmissionError("final-slices must contain exactly one row for every slice in order")
    prefreeze_map = {row["slice"]: row for row in prefreeze}
    output: list[list[str]] = []
    winner = False
    for final in final_rows:
        name = final["slice"]
        original = prefreeze_map[name]
        if final["status"] != original["status"]:
            raise AdmissionError(f"final status disagrees with prefreeze for {name}")
        if final["status"] in {"rejected", "deferred"}:
            if any(final[field] != "-" for field in ("final_protocol", "final_candidate_summary", "final_gate_output", "final_artifact_check")):
                raise AdmissionError(f"non-retained final row {name} must leave evidence fields as '-'")
            if not final["reason"]:
                raise AdmissionError(f"non-retained final row {name} requires a reason")
            continue
        if final["reason"]:
            raise AdmissionError(f"retained/contained final row {name} must not carry a reason")
        final_artifact = parse_artifact(Path(final["final_artifact_check"]))
        output.append(external_row("final-artifact", name, final_artifact.path))
        if name == "P0":
            if any(final[field] != "-" for field in ("final_protocol", "final_candidate_summary", "final_gate_output")):
                raise AdmissionError("P0 final row cites only the full artifact check")
            if metadata is not None and not same_path(
                final_artifact.path, metadata.t4_artifact.path
            ):
                raise AdmissionError("P0 final row must cite the metadata-bound T4 shape check")
            continue
        if name == "P5" and original["status"] == "contained" and original["gate_profile"] == "none":
            if any(final[field] != "-" for field in ("final_protocol", "final_candidate_summary", "final_gate_output")):
                raise AdmissionError("untimed P5 final containment cites only its exact artifact")
            if metadata is None:
                validate_p5_containment(final_artifact, parse_cases(original["cases"]))
            else:
                validate_final_p5_containment(
                    original_evidence[name][1],
                    final_artifact,
                    parse_cases(original["cases"]),
                    metadata.frozen_compiler,
                )
            continue
        final_protocol = final["final_protocol"]
        if protocol_strength(final_protocol) < protocol_strength(original["decisive_protocol"]):
            raise AdmissionError(
                f"final protocol {final_protocol} is weaker than decisive {original['decisive_protocol']} for {name}"
            )
        final_summary = Path(final["final_candidate_summary"])
        final_gate = parse_gate(Path(final["final_gate_output"]))
        if final_gate.profile != original["gate_profile"]:
            raise AdmissionError(f"final gate profile differs from original admission for {name}")
        if final_gate.protocol != final_protocol:
            raise AdmissionError(f"final gate protocol/path mismatch for {name}")
        require_binding(final_gate, "before_summary", original["baseline_summary"])
        require_binding(final_gate, "after_summary", str(final_summary))
        require_binding(final_gate, "effective_cases", original["cases"])
        cases = parse_cases(original["cases"])
        verify_summary_population(final_summary, cases)
        verify_protocol(final_summary, final_protocol)
        validate_gate_replay(
            final_gate,
            Path(original["baseline_summary"]),
            final_summary,
            cases,
            original["family"],
        )
        baseline_compiler = Path(original["baseline_compiler"])
        candidate_compiler = (
            metadata.frozen_compiler
            if metadata is not None
            else Path(final_artifact.bindings["candidate_compiler_path"])
        )
        if metadata is not None and summary_compiler_sha256(final_summary) != metadata.frozen_compiler_sha256:
            raise AdmissionError(f"final summary for {name} is not from the frozen compiler")
        validate_artifact_bindings(
            final_artifact,
            cases,
            baseline_compiler,
            candidate_compiler,
            Path(original["baseline_summary"]),
            final_summary,
        )
        admitted_artifact = original_evidence[name][1]
        if name == "P5":
            if metadata is not None:
                validate_final_p5_containment(
                    admitted_artifact,
                    final_artifact,
                    cases,
                    metadata.frozen_compiler,
                )
            else:
                validate_final_baseline_bindings(admitted_artifact, final_artifact)
                validate_p5_containment(final_artifact, cases)
        else:
            validate_final_baseline_bindings(admitted_artifact, final_artifact)
        for key, minimum in admitted_artifact.mechanisms.items():
            if final_artifact.mechanisms.get(key) != minimum:
                raise AdmissionError(
                    f"final artifact for {name} did not replay admitted mechanism {key}:{minimum}"
                )
        if planning_winner(original, final_gate):
            winner = True
        output.extend(
            [
                *summary_dependency_rows(
                    Path(original["baseline_summary"]),
                    cases,
                    f"{name}:final-baseline",
                ),
                external_row("final-summary", name, final_summary),
                *summary_dependency_rows(
                    final_summary, cases, f"{name}:final-candidate"
                ),
                external_row("final-gate", name, final_gate.path),
            ]
        )
    return output, 0 if winner else 1


def validate_metadata(
    path: Path, slices_path: Path, final_path: Path
) -> tuple[MetadataEvidence, list[list[str]]]:
    rows = read_table(path, ["key", "value"])
    keys = [row["key"] for row in rows]
    if keys != list(METADATA_KEYS) or len(keys) != len(set(keys)):
        raise AdmissionError(
            f"metadata keys are not the exact ordered schema in {path}: {keys}"
        )
    values = {row["key"]: row["value"] for row in rows}
    if any(not value for value in values.values()):
        raise AdmissionError(f"metadata contains an empty value: {path}")
    if values["schema_version"] != "1":
        raise AdmissionError("metadata schema_version must be 1")
    if not re.fullmatch(r"g[0-9]{2}", values["generation"]):
        raise AdmissionError("metadata generation must have the form gNN")
    if not re.fullmatch(r"[0-9a-f]{40}", values["git_head"]):
        raise AdmissionError("metadata git_head is not a lowercase Git object id")
    if not re.fullmatch(r"[0-9a-f]{64}", values["git_status_sha256"]):
        raise AdmissionError("metadata git_status_sha256 is not lowercase SHA-256")
    current_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    current_status = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    if values["git_head"] != current_head:
        raise AdmissionError("metadata git_head differs from the current repository")
    if values["git_status_sha256"] != hashlib.sha256(current_status).hexdigest():
        raise AdmissionError("metadata git_status_sha256 differs from the current repository")

    source_manifest = repository_path(values["source_manifest"], "source_manifest")
    compiler_manifest = repository_path(values["compiler_manifest"], "compiler_manifest")
    frozen_compiler = repository_path(values["frozen_compiler"], "frozen_compiler")
    review_record = repository_path(values["review_record"], "review_record")
    retained_slices = repository_path(values["retained_slices"], "retained_slices")
    prefreeze_validation = repository_path(
        values["prefreeze_validation"], "prefreeze_validation"
    )
    sentinel_summary = repository_path(values["sentinel_summary"], "sentinel_summary")
    sentinel_gate_path = repository_path(values["sentinel_gate"], "sentinel_gate")
    functional_root = repository_path(
        values["functional_result_root"], "functional_result_root", directory=True
    )
    hfunctional_root = repository_path(
        values["hfunctional_result_root"], "hfunctional_result_root", directory=True
    )
    t4_baseline_summary = repository_path(
        values["t4_baseline_summary"], "t4_baseline_summary"
    )
    t4_candidate_summary = repository_path(
        values["t4_candidate_summary"], "t4_candidate_summary"
    )
    t4_gate_path = repository_path(values["t4_gate"], "t4_gate")
    t4_shape_path = repository_path(values["t4_shape_check"], "t4_shape_check")
    selected_final = repository_path(values["final_slices"], "final_slices")
    require_metadata_path(values["retained_slices"], slices_path, "retained_slices")
    require_metadata_path(values["final_slices"], final_path, "final_slices")
    if not same_path(retained_slices, slices_path) or not same_path(selected_final, final_path):
        raise AdmissionError("metadata selected ledgers differ from the command line")

    if not re.fullmatch(r"[0-9a-f]{64}", values["source_manifest_sha256"]):
        raise AdmissionError("metadata source_manifest_sha256 is not lowercase SHA-256")
    if sha256(source_manifest) != values["source_manifest_sha256"]:
        raise AdmissionError("metadata source manifest digest mismatch")
    try:
        source_entries = manifest.read_manifest(source_manifest)
        compiler_entries = manifest.read_manifest(compiler_manifest)
        if manifest.verify_manifest(source_manifest) != 0:
            raise AdmissionError(f"source manifest no longer matches the filesystem: {source_manifest}")
        if manifest.verify_manifest(compiler_manifest) != 0:
            raise AdmissionError(
                f"compiler manifest no longer matches the filesystem: {compiler_manifest}"
            )
    except manifest.ManifestError as error:
        raise AdmissionError(f"invalid final manifest: {error}") from error

    frozen_sha256 = sha256(frozen_compiler)
    if (
        not re.fullmatch(r"[0-9a-f]{64}", values["frozen_compiler_sha256"])
        or values["frozen_compiler_sha256"] != frozen_sha256
    ):
        raise AdmissionError("metadata frozen compiler digest mismatch")
    frozen_entries = [
        entry
        for (record, _), entry in compiler_entries.items()
        if record == "entry" and same_path(manifest.storage_path(entry.path), frozen_compiler)
    ]
    frozen_roots = [
        shown
        for (record, shown) in compiler_entries
        if record == "ordinary-root" and same_path(manifest.storage_path(shown), frozen_compiler)
    ]
    if (
        len(frozen_entries) != 1
        or frozen_entries[0].kind != "file"
        or frozen_entries[0].sha256 != frozen_sha256
        or len(frozen_roots) != 1
    ):
        raise AdmissionError("compiler manifest does not exclusively bind the frozen compiler root")

    validate_review_record(review_record)
    validate_prefreeze_record(prefreeze_validation, slices_path)

    architecture_docs = values["architecture_docs"].split(",")
    if tuple(architecture_docs) != ARCHITECTURE_DOCS:
        raise AdmissionError("metadata architecture_docs is not the exact sorted three-file set")
    architecture_paths = [repository_path(item, "architecture_docs") for item in architecture_docs]

    t3_cases = sorted(dashboard.T3_SENTINEL_CASES)
    sentinel_gate = parse_gate(sentinel_gate_path)
    if sentinel_gate.profile != "t3":
        raise AdmissionError("sentinel_gate is not a T3 gate")
    sentinel_before = Path(sentinel_gate.bindings["before_summary"])
    sentinel_after = Path(sentinel_gate.bindings["after_summary"])
    if not same_path(sentinel_after, sentinel_summary):
        raise AdmissionError("sentinel metadata does not name the gate's candidate summary")
    if not sentinel_before.is_file() or not sentinel_after.is_file():
        raise AdmissionError("sentinel gate binds a missing summary")
    verify_summary_population(sentinel_before, t3_cases)
    verify_summary_population(sentinel_after, t3_cases)
    verify_protocol(sentinel_before, sentinel_gate.protocol)
    verify_protocol(sentinel_after, sentinel_gate.protocol)
    if summary_compiler_sha256(sentinel_after) != frozen_sha256:
        raise AdmissionError("sentinel candidate compiler is not the frozen compiler")
    validate_gate_replay(
        sentinel_gate, sentinel_before, sentinel_after, t3_cases, "sentinel"
    )

    t4_gate = parse_gate(t4_gate_path)
    if t4_gate.profile != "t4" or t4_gate.protocol != "5x3":
        raise AdmissionError("t4_gate is not the fixed 5x3 T4 profile")
    if t4_gate.bindings["bootstrap_resamples"] != "10000":
        raise AdmissionError("T4 requires exactly 10000 bootstrap resamples")
    t4_before = Path(t4_gate.bindings["before_summary"])
    t4_after = Path(t4_gate.bindings["after_summary"])
    if not same_path(t4_before, t4_baseline_summary) or not same_path(
        t4_after, t4_candidate_summary
    ):
        raise AdmissionError("T4 metadata summaries differ from the T4 gate bindings")
    verify_summary_population(t4_before, list(T4_CASES))
    verify_summary_population(t4_after, list(T4_CASES))
    verify_protocol(t4_before, "5x3")
    verify_protocol(t4_after, "5x3")
    if summary_compiler_sha256(t4_after) != frozen_sha256:
        raise AdmissionError("T4 candidate compiler is not the frozen compiler")
    validate_gate_replay(t4_gate, t4_before, t4_after, list(T4_CASES), "t4")

    t4_artifact = parse_artifact(t4_shape_path)
    baseline_compiler = Path(t4_artifact.bindings["baseline_compiler_path"])
    validate_artifact_bindings(
        t4_artifact,
        list(T4_CASES),
        baseline_compiler,
        frozen_compiler,
        t4_before,
        t4_after,
    )

    functional_cases = manifest_case_population(source_entries, "Test_Cases/functional")
    hfunctional_cases = manifest_case_population(source_entries, "Test_Cases/h_functional")
    output = [
        external_row("metadata", "source_manifest", source_manifest),
        external_row("metadata", "compiler_manifest", compiler_manifest),
        external_row("metadata", "frozen_compiler", frozen_compiler),
        external_row("metadata", "review_record", review_record),
        external_row("metadata", "prefreeze_validation", prefreeze_validation),
        external_row("metadata", "sentinel_baseline_summary", sentinel_before),
        external_row("metadata", "sentinel_summary", sentinel_summary),
        external_row("metadata", "sentinel_gate", sentinel_gate_path),
        external_row("metadata", "t4_baseline_summary", t4_baseline_summary),
        external_row("metadata", "t4_candidate_summary", t4_candidate_summary),
        external_row("metadata", "t4_gate", t4_gate_path),
        external_row("metadata", "t4_shape_check", t4_shape_path),
        *(
            external_row("metadata", "architecture_docs", architecture_path)
            for architecture_path in architecture_paths
        ),
        *summary_dependency_rows(sentinel_before, t3_cases, "T3:baseline"),
        *summary_dependency_rows(sentinel_after, t3_cases, "T3:candidate"),
        *summary_dependency_rows(t4_before, list(T4_CASES), "T4:baseline"),
        *summary_dependency_rows(t4_after, list(T4_CASES), "T4:candidate"),
    ]
    output.extend(
        validate_functional_result(
            functional_root,
            "Test_Cases/functional",
            functional_cases,
            frozen_sha256,
        )
    )
    output.extend(
        validate_functional_result(
            hfunctional_root,
            "Test_Cases/h_functional",
            hfunctional_cases,
            frozen_sha256,
        )
    )
    return (
        MetadataEvidence(path, values, frozen_compiler, frozen_sha256, t4_artifact),
        output,
    )


def coalesce_summary_dependencies(rows: list[list[str]]) -> list[list[str]]:
    result = [row for row in rows if row[0] != "summary-dependency"]
    grouped: dict[Path, list[list[str]]] = {}
    for row in rows:
        if row[0] != "summary-dependency":
            continue
        grouped.setdefault(resolved_evidence_path(row[2]), []).append(row)
    for dependency, references in grouped.items():
        sizes = {row[3] for row in references}
        digests = {row[4] for row in references}
        if len(sizes) != 1 or len(digests) != 1:
            raise AdmissionError(
                f"shared summary dependency changed while validation was running: {dependency}"
            )
        roles = sorted({(row[1], row[5]) for row in references})
        result.append(
            [
                "summary-dependency",
                ",".join(sorted({role for role, _ in roles})),
                output_evidence_path(dependency),
                next(iter(sizes)),
                next(iter(digests)),
                ";".join(f"{role}[{detail}]" for role, detail in roles),
            ]
        )
    return result


def write_output(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("x", encoding="utf-8", newline="")
    except FileExistsError as error:
        raise AdmissionError(f"refusing to overwrite existing validation output: {path}") from error
    with handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(sorted(coalesce_summary_dependencies(rows)))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["progress", "prefreeze", "final"])
    parser.add_argument("--slices", required=True, type=Path)
    parser.add_argument("--final-slices", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        print(f"admission error: refusing to overwrite existing validation output: {args.output}", file=sys.stderr)
        return 2
    try:
        slices = read_table(args.slices, SLICE_HEADER)
        complete = args.phase in {"prefreeze", "final"}
        output, evidence, _, result = validate_prefreeze_rows(slices, complete=complete)
        output.append(external_row("ledger", args.phase, args.slices))
        if args.phase == "final":
            if args.final_slices is None:
                raise AdmissionError("--phase final requires --final-slices")
            if args.metadata is None:
                raise AdmissionError("--phase final requires --metadata")
            metadata_evidence, metadata_output = validate_metadata(
                args.metadata, args.slices, args.final_slices
            )
            output.extend(metadata_output)
            output.append(external_row("metadata-table", args.phase, args.metadata))
            final_output, final_result = validate_final(
                slices, args.final_slices, evidence, metadata_evidence
            )
            output.extend(final_output)
            output.append(external_row("final-ledger", "final", args.final_slices))
            result = max(result, final_result)
        elif args.final_slices is not None or args.metadata is not None:
            raise AdmissionError("--final-slices/--metadata are valid only for --phase final")
        write_output(args.output, output)
        return result
    except (
        AdmissionError,
        dashboard.EvidenceError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"admission error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
