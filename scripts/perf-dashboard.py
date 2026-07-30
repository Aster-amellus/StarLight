#!/usr/bin/env python3
"""Summarize StarLight GCC-baseline benchmark artifacts.

This script is intentionally read-only: it consumes existing summary.tsv files
and assembly paths emitted by scripts/docker-test.sh. Optimization commits can
use the same command before/after a change so score and static-mix claims share
one definition.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]

T3_SENTINEL_CASES = frozenset(
    {
        "03_sort1",
        "huffman-01",
        "knapsack_naive-1",
        "many_mat_cal-1",
        "01_mm2",
        "conv2d-1",
        "transpose2",
        "crypto-1",
    }
)


class EvidenceError(ValueError):
    """Benchmark evidence is missing, malformed, or mutually incompatible."""


class AdmissionGateProfile(str, Enum):
    T2_STRONG = "t2-strong"
    T2_CONDITIONAL = "t2-conditional"
    T2_CONTAINMENT = "t2-containment"
    T3 = "t3"
    T4 = "t4"

LOAD_OPS = {"lb", "lbu", "lh", "lhu", "lw", "lwu", "ld", "flw", "fld"}
STORE_OPS = {"sb", "sh", "sw", "sd", "fsw", "fsd"}
DIVREM_OPS = {"div", "divu", "divw", "divuw", "rem", "remu", "remw", "remuw"}
MUL_OPS = {"mul", "mulh", "mulhu", "mulhsu", "mulw"}
BRANCH_OPS = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "j", "jr", "jal", "jalr", "ret", "tail"}
MOVE_OPS = {"mv", "fmv.s", "fmv.w.x", "fmv.x.w", "fsgnj.s", "fsgnj.d"}
PSEUDO_ADDR_OPS = {"la", "lla"}


@dataclass(frozen=True)
class Row:
    summary: Path
    baseline: str
    case: str
    status: str
    gcc_sec: float | None
    starlight_sec: float | None
    gcc_spread_pct: float | None
    starlight_spread_pct: float | None
    score: float | None
    gcc_asm: str
    starlight_asm: str
    diff: str


@dataclass(frozen=True)
class RawCaseBatches:
    baseline: str
    case: str
    gcc: tuple[float, ...]
    starlight: tuple[float, ...]


@dataclass(frozen=True)
class ConfidenceInterval:
    point_pct: float
    lower_pct: float
    upper_pct: float


@dataclass(frozen=True)
class CompileTime:
    status: str
    elapsed_ns: int


@dataclass
class Mix:
    instr: int = 0
    loads: int = 0
    stores: int = 0
    branches: int = 0
    calls: int = 0
    frame_refs: int = 0
    li_la: int = 0
    mul: int = 0
    divrem: int = 0
    moves: int = 0

    def add(self, other: "Mix") -> None:
        self.instr += other.instr
        self.loads += other.loads
        self.stores += other.stores
        self.branches += other.branches
        self.calls += other.calls
        self.frame_refs += other.frame_refs
        self.li_la += other.li_la
        self.mul += other.mul
        self.divrem += other.divrem
        self.moves += other.moves

    def values(self) -> list[int]:
        return [
            self.instr,
            self.loads,
            self.stores,
            self.branches,
            self.calls,
            self.frame_refs,
            self.li_la,
            self.mul,
            self.divrem,
            self.moves,
        ]


def parse_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "NA":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def normalize_baseline(value: str, summary_path: Path) -> str:
    label = value.strip()
    if label in {"-O2", "gcc-O2", "O2"}:
        return "gcc-O2"
    if label in {"-O3", "gcc-O3", "O3"}:
        return "gcc-O3"

    parent = summary_path.parent.name
    if parent in {"gcc-O2", "gcc-O3"}:
        return parent
    if parent in {"-O2", "O2"}:
        return "gcc-O2"
    if parent in {"-O3", "O3"}:
        return "gcc-O3"
    return label or "default"


def resolve_path(raw: str, summary_path: Path) -> Path:
    if not raw or raw == "NA":
        return Path(raw)
    if raw.startswith("/w/"):
        return ROOT / raw.removeprefix("/w/")
    path = Path(raw)
    if path.is_absolute():
        return path
    root_path = ROOT / path
    if root_path.exists():
        return root_path
    return summary_path.parent / path


def read_summary(path: Path) -> list[Row]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            return []

        has_baseline = "baseline" in reader.fieldnames
        rows: list[Row] = []
        for raw in reader:
            case = (raw.get("case") or "").strip()
            if not case or case in {"AVERAGE", "TOTAL", "SUMMARY"}:
                continue
            baseline = normalize_baseline(raw.get("baseline", ""), path) if has_baseline else normalize_baseline("", path)
            rows.append(
                Row(
                    summary=path,
                    baseline=baseline,
                    case=case,
                    status=(raw.get("status") or "").strip(),
                    gcc_sec=parse_float(raw.get("gcc_sec")),
                    starlight_sec=parse_float(raw.get("starlight_sec")),
                    gcc_spread_pct=parse_float(raw.get("gcc_spread_pct")),
                    starlight_spread_pct=parse_float(raw.get("starlight_spread_pct")),
                    score=parse_float(raw.get("score")),
                    gcc_asm=(raw.get("gcc_asm") or "").strip(),
                    starlight_asm=(raw.get("starlight_asm") or "").strip(),
                    diff=(raw.get("diff") or "").strip(),
                )
            )
        return rows


def _read_times(path: Path) -> tuple[float, ...]:
    if not path.is_file():
        raise EvidenceError(f"missing raw batch file {path}")
    values: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, fields in enumerate(reader, 1):
            if len(fields) != 4:
                raise EvidenceError(f"malformed raw batch row {path}:{line_number}")
            try:
                elapsed = float(fields[1])
                status = int(fields[3])
            except ValueError as error:
                raise EvidenceError(
                    f"invalid raw batch value {path}:{line_number}"
                ) from error
            if not math.isfinite(elapsed) or elapsed <= 0.0:
                raise EvidenceError(
                    f"non-positive or non-finite raw batch {path}:{line_number}"
                )
            # SysY programs conventionally return either C success (0) or the
            # language runtime's normal main return status (3).
            if status not in {0, 3}:
                raise EvidenceError(
                    f"failed benchmark batch {path}:{line_number}: exit status {status}"
                )
            values.append(elapsed)
    if not values:
        raise EvidenceError(f"empty raw batch file {path}")
    return tuple(values)


def read_raw_case_batches(row: Row) -> RawCaseBatches:
    root = row.summary.parent / row.case
    return RawCaseBatches(
        row.baseline,
        row.case,
        _read_times(root / "gcc" / "time.times.tsv"),
        _read_times(root / "starlight" / "time.times.tsv"),
    )


def read_toolchain(summary: Path) -> dict[str, str]:
    path = summary.parent / "toolchain.txt"
    if not path.is_file():
        raise EvidenceError(f"missing protocol metadata {path}")
    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if "=" not in line:
            raise EvidenceError(f"malformed protocol row {path}:{line_number}")
        key, value = line.split("=", 1)
        if not key or key in values:
            raise EvidenceError(f"duplicate or empty protocol key {path}:{line_number}")
        values[key] = value
    return values


def read_compile_times(summary: Path) -> dict[str, CompileTime]:
    path = summary.parent / "compile-times.tsv"
    if not path.is_file():
        raise EvidenceError(f"missing compiler timing evidence {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        expected = ["case", "status", "elapsed_ns", "elapsed_sec"]
        if reader.fieldnames != expected:
            raise EvidenceError(
                f"invalid compiler timing schema in {path}: {reader.fieldnames}"
            )
        result: dict[str, CompileTime] = {}
        for raw in reader:
            case = raw["case"]
            if not case or case in result:
                raise EvidenceError(f"duplicate or empty compiler timing case in {path}")
            try:
                elapsed_ns = int(raw["elapsed_ns"])
                elapsed_sec = float(raw["elapsed_sec"])
            except ValueError as error:
                raise EvidenceError(f"invalid compiler timing for {case} in {path}") from error
            if elapsed_ns <= 0 or not math.isfinite(elapsed_sec) or elapsed_sec <= 0.0:
                raise EvidenceError(f"invalid compiler timing for {case} in {path}")
            if abs(elapsed_sec - elapsed_ns / 1_000_000_000) > 5e-10:
                raise EvidenceError(f"inconsistent compiler timing for {case} in {path}")
            result[case] = CompileTime(raw["status"], elapsed_ns)
        return result


_PROTOCOL_COMPATIBILITY_KEYS = (
    "riscv_gcc_version",
    "riscv_gcc_sha256",
    "qemu_version",
    "qemu_sha256",
    "runtime_archive_sha256",
    "docker_image_id",
    "march",
    "mabi",
    "starlight_opt",
    "gcc_opt",
    "runs",
    "bench_iterations",
    "bench_warmup_runs",
    "bench_time_source",
    "bench_time_mode",
    "bench_output_oracle",
    "timeout",
    "score_precision",
    "toolchain_protocol_sha256",
)


def _validate_protocol_values(
    before: dict[str, str], after: dict[str, str], *, explicit_cases: bool
) -> None:
    for key in _PROTOCOL_COMPATIBILITY_KEYS:
        if key not in before or key not in after:
            raise EvidenceError(f"protocol metadata lacks {key}")
        if before[key] != after[key]:
            raise EvidenceError(
                f"incompatible protocol metadata {key}: "
                f"{before[key]!r} != {after[key]!r}"
            )
    if not explicit_cases:
        for key in ("bench_profile", "bench_case_filter", "bench_skip_cases"):
            if before.get(key) != after.get(key):
                raise EvidenceError(f"incompatible protocol metadata {key}")
    for key in ("compiler_sha256", "toolchain_protocol_sha256"):
        if not before.get(key) or not after.get(key):
            raise EvidenceError(f"protocol metadata lacks {key}")


def _protocol_name(values: dict[str, str]) -> str:
    try:
        runs = int(values["runs"])
        iterations = int(values["bench_iterations"])
    except (KeyError, ValueError) as error:
        raise EvidenceError("protocol lacks integer runs/bench_iterations") from error
    if runs <= 0 or iterations <= 0:
        raise EvidenceError("protocol runs and iterations must be positive")
    return f"{runs}x{iterations}"


def dedup(rows: Iterable[Row]) -> list[Row]:
    latest: dict[tuple[str, str], Row] = {}
    for row in rows:
        latest[(row.baseline, row.case)] = row
    return list(latest.values())


def family(case: str) -> str:
    known_prefixes = [
        "01_mm",
        "03_sort",
        "conv2d",
        "huffman",
        "knapsack",
        "many_mat_cal",
        "matmul",
        "optimization_scheduling",
        "shuffle",
        "transpose",
        "crypto",
        "crc",
        "fft",
        "sl",
    ]
    for prefix in known_prefixes:
        if case.startswith(prefix):
            return prefix
    if case.startswith("h-"):
        return "h-*"
    return re.split(r"[-_0-9]", case, maxsplit=1)[0] or case


def scored(rows: Iterable[Row]) -> list[Row]:
    return [row for row in rows if row.status == "PASS" and row.score is not None and row.score > 0.0]


def geomean(values: Iterable[float]) -> float | None:
    vals = [value for value in values if value > 0.0 and math.isfinite(value)]
    if not vals:
        return None
    return math.exp(sum(math.log(value) for value in vals) / len(vals))


def asm_mix(path: Path) -> Mix:
    mix = Mix()
    if not path.is_file():
        return mix

    with path.open(errors="replace") as handle:
        for original in handle:
            line = original.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" in line:
                before, after = line.split(":", 1)
                if before and not any(char.isspace() for char in before):
                    line = after.strip()
                    if not line:
                        continue
            if line.startswith("."):
                continue
            op = re.split(r"[\s,]+", line, maxsplit=1)[0]
            if not op:
                continue

            mix.instr += 1
            if op in LOAD_OPS:
                mix.loads += 1
            elif op in STORE_OPS:
                mix.stores += 1
            if op in BRANCH_OPS:
                mix.branches += 1
            if op == "call":
                mix.calls += 1
            if re.search(r"\((sp|s0)\)", line):
                mix.frame_refs += 1
            if op == "li" or op in PSEUDO_ADDR_OPS:
                mix.li_la += 1
            if op in MUL_OPS:
                mix.mul += 1
            if op in DIVREM_OPS:
                mix.divrem += 1
            if op in MOVE_OPS:
                mix.moves += 1
    return mix


def fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.2f}"


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.2f}%"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def grouped(rows: Iterable[Row], key_fn) -> dict[str, list[Row]]:
    result: dict[str, list[Row]] = {}
    for row in rows:
        result.setdefault(key_fn(row), []).append(row)
    return result


def summarize(name: str, rows: list[Row], limit: int, spread_threshold: float) -> None:
    rows = dedup(rows)
    pass_rows = scored(rows)
    print(f"# {name}")
    print()
    print(f"Input rows: {len(rows)}; scored PASS rows: {len(pass_rows)}")
    print()

    overall_rows: list[list[str]] = []
    for baseline, group_rows in sorted(grouped(pass_rows, lambda row: row.baseline).items()):
        overall_rows.append([baseline, str(len(group_rows)), fmt(geomean(row.score for row in group_rows))])
    print_table(["baseline", "pass_cases", "score_geomean"], overall_rows)

    family_rows: list[list[str]] = []
    for baseline, group_rows in sorted(grouped(pass_rows, lambda row: row.baseline).items()):
        for fam, fam_rows in sorted(grouped(group_rows, lambda row: family(row.case)).items()):
            family_rows.append([baseline, fam, str(len(fam_rows)), fmt(geomean(row.score for row in fam_rows))])
    print_table(["baseline", "family", "cases", "score_geomean"], family_rows)

    worst_rows = sorted(pass_rows, key=lambda row: row.score or float("inf"))[:limit]
    print_table(
        ["baseline", "case", "score", "starlight_spread", "gcc_sec", "starlight_sec"],
        [
            [
                row.baseline,
                row.case,
                fmt(row.score),
                pct(row.starlight_spread_pct),
                fmt(row.gcc_sec),
                fmt(row.starlight_sec),
            ]
            for row in worst_rows
        ],
    )

    high_spread = [
        row
        for row in pass_rows
        if (row.starlight_spread_pct is not None and row.starlight_spread_pct >= spread_threshold)
        or (row.gcc_spread_pct is not None and row.gcc_spread_pct >= spread_threshold)
    ]
    high_spread.sort(key=lambda row: max(row.starlight_spread_pct or 0.0, row.gcc_spread_pct or 0.0), reverse=True)
    print_table(
        ["baseline", "case", "score", "gcc_spread", "starlight_spread"],
        [[row.baseline, row.case, fmt(row.score), pct(row.gcc_spread_pct), pct(row.starlight_spread_pct)] for row in high_spread[:limit]],
    )

    mix_rows: list[list[str]] = []
    for baseline, group_rows in sorted(grouped(pass_rows, lambda row: row.baseline).items()):
        gcc_mix = Mix()
        starlight_mix = Mix()
        missing = 0
        for row in group_rows:
            gcc_path = resolve_path(row.gcc_asm, row.summary)
            starlight_path = resolve_path(row.starlight_asm, row.summary)
            if not gcc_path.is_file() or not starlight_path.is_file():
                missing += 1
            gcc_mix.add(asm_mix(gcc_path))
            starlight_mix.add(asm_mix(starlight_path))
        mix_rows.append(
            [baseline, "StarLight", *[str(value) for value in starlight_mix.values()], str(missing)]
        )
        mix_rows.append([baseline, "GCC", *[str(value) for value in gcc_mix.values()], str(missing)])
    print_table(
        [
            "baseline",
            "compiler",
            "instr",
            "loads",
            "stores",
            "branches",
            "calls",
            "frame_refs",
            "li_la",
            "mul",
            "divrem",
            "moves",
            "missing_asm",
        ],
        mix_rows,
    )


def _score(raw: RawCaseBatches) -> float:
    return statistics.median(raw.gcc) / statistics.median(raw.starlight)


def _percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        raise EvidenceError("cannot compute a percentile of empty evidence")
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def bootstrap_geomean_change(
    before: list[RawCaseBatches],
    after: list[RawCaseBatches],
    *,
    resamples: int,
    seed: int,
) -> ConfidenceInterval:
    if resamples <= 0:
        raise EvidenceError("bootstrap resamples must be positive")
    before_map = {(item.baseline, item.case): item for item in before}
    after_map = {(item.baseline, item.case): item for item in after}
    if not before_map or before_map.keys() != after_map.keys():
        raise EvidenceError("bootstrap case populations differ or are empty")

    keys = sorted(before_map)
    point_ratios = [_score(after_map[key]) / _score(before_map[key]) for key in keys]
    point = geomean(point_ratios)
    if point is None:
        raise EvidenceError("bootstrap point estimate is not finite and positive")

    rng = random.Random(seed)
    changes: list[float] = []
    for _ in range(resamples):
        ratios: list[float] = []
        for key in keys:
            before_item = before_map[key]
            after_item = after_map[key]

            def sample_score(item: RawCaseBatches) -> float:
                gcc = [rng.choice(item.gcc) for _ in item.gcc]
                starlight = [rng.choice(item.starlight) for _ in item.starlight]
                return statistics.median(gcc) / statistics.median(starlight)

            ratios.append(sample_score(after_item) / sample_score(before_item))
        estimate = geomean(ratios)
        if estimate is None:
            raise EvidenceError("bootstrap produced an invalid estimate")
        changes.append((estimate - 1.0) * 100.0)
    changes.sort()
    return ConfidenceInterval(
        (point - 1.0) * 100.0,
        _percentile(changes, 0.025),
        _percentile(changes, 0.975),
    )


def _filter_fixed_population(
    before: list[Row],
    after: list[Row],
    requested_cases: list[str] | None,
    allow_case_mismatch: bool,
) -> tuple[list[Row], list[Row], set[tuple[str, str]]]:
    before_map = {(row.baseline, row.case): row for row in dedup(before)}
    after_map = {(row.baseline, row.case): row for row in dedup(after)}
    before_keys = set(before_map)
    after_keys = set(after_map)
    if requested_cases:
        requested = set(requested_cases)
        if len(requested) != len(requested_cases):
            raise EvidenceError("--cases contains duplicates")
        before_selected = {key for key in before_keys if key[1] in requested}
        after_selected = {key for key in after_keys if key[1] in requested}
        if {key[1] for key in before_selected} != requested:
            raise EvidenceError("before summary lacks requested cases")
        if {key[1] for key in after_selected} != requested:
            raise EvidenceError("after summary lacks requested cases")
        keys = before_selected & after_selected
    else:
        if before_keys != after_keys and not allow_case_mismatch:
            raise EvidenceError("summary case sets differ")
        keys = before_keys & after_keys
    if not keys:
        raise EvidenceError("comparison population is empty")
    return (
        [before_map[key] for key in sorted(keys)],
        [after_map[key] for key in sorted(keys)],
        keys,
    )


def _validated_raw(rows: list[Row], expected_runs: int) -> list[RawCaseBatches]:
    result = []
    for row in rows:
        raw = read_raw_case_batches(row)
        if len(raw.gcc) != expected_runs or len(raw.starlight) != expected_runs:
            raise EvidenceError(
                f"expected {expected_runs} raw batches for {row.case}, found "
                f"gcc={len(raw.gcc)} starlight={len(raw.starlight)}"
            )
        result.append(raw)
    return result


def _case_ratio_changes(
    before: list[Row], after: list[Row]
) -> dict[tuple[str, str], float]:
    before_map = {(row.baseline, row.case): row for row in before}
    result: dict[tuple[str, str], float] = {}
    for row in after:
        key = (row.baseline, row.case)
        old = before_map[key]
        if (
            old.status != "PASS"
            or row.status != "PASS"
            or old.score is None
            or row.score is None
            or old.score <= 0.0
            or row.score <= 0.0
        ):
            raise EvidenceError(f"case {key} lacks a finite positive PASS score")
        result[key] = (row.score / old.score - 1.0) * 100.0
    return result


def _confidence_report(
    before: list[Row],
    after: list[Row],
    before_raw: list[RawCaseBatches],
    after_raw: list[RawCaseBatches],
    *,
    resamples: int,
    seed: int,
) -> tuple[ConfidenceInterval, dict[str, ConfidenceInterval]]:
    overall = bootstrap_geomean_change(
        before_raw, after_raw, resamples=resamples, seed=seed
    )
    before_map = {(item.baseline, item.case): item for item in before_raw}
    after_map = {(item.baseline, item.case): item for item in after_raw}
    families: dict[str, ConfidenceInterval] = {}
    for name in sorted({family(row.case) for row in before}):
        keys = [key for key in sorted(before_map) if family(key[1]) == name]
        families[name] = bootstrap_geomean_change(
            [before_map[key] for key in keys],
            [after_map[key] for key in keys],
            resamples=resamples,
            seed=seed,
        )
    print(
        "confidence: overall "
        f"point={overall.point_pct:.2f}% "
        f"95%=[{overall.lower_pct:.2f}%, {overall.upper_pct:.2f}%]"
    )
    for name, interval in families.items():
        print(
            f"confidence: family {name} point={interval.point_pct:.2f}% "
            f"95%=[{interval.lower_pct:.2f}%, {interval.upper_pct:.2f}%]"
        )
    return overall, families


def _compile_report(
    before_summary: Path, after_summary: Path, cases: set[str]
) -> tuple[float, dict[str, float]]:
    before = read_compile_times(before_summary)
    after = read_compile_times(after_summary)
    if not cases <= before.keys() or not cases <= after.keys():
        raise EvidenceError("compiler timing evidence lacks compared cases")
    ratios = {
        case: after[case].elapsed_ns / before[case].elapsed_ns for case in sorted(cases)
    }
    before_total = sum(before[case].elapsed_ns for case in cases)
    after_total = sum(after[case].elapsed_ns for case in cases)
    ratio = after_total / before_total
    print(
        "compile time: "
        f"before={before_total / 1e9:.6f}s "
        f"after={after_total / 1e9:.6f}s ratio={ratio:.3f}"
    )
    return ratio, ratios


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


def _comparison_passes(point: float, operator: str, threshold: float) -> bool:
    epsilon = 1e-9
    if operator == ">=":
        return point + epsilon >= threshold
    if operator == ">":
        return point > threshold + epsilon
    if operator == "<=":
        return point <= threshold + epsilon
    raise EvidenceError(f"unknown gate comparator {operator}")


def _gate_row(
    profile: AdmissionGateProfile,
    protocol: str,
    scope: str,
    metric: str,
    point: float | None,
    lower: float | None,
    upper: float | None,
    operator: str,
    threshold: float | str,
    result: str,
    detail: str = "",
) -> list[str]:
    number = lambda value: "-" if value is None else f"{value:.9f}"
    threshold_text = (
        f"{threshold:.9f}" if isinstance(threshold, float) else str(threshold)
    )
    return [
        profile.value,
        protocol,
        scope,
        metric,
        number(point),
        number(lower),
        number(upper),
        operator,
        threshold_text,
        result,
        detail,
    ]


def _write_gate(path: Path, rows: list[list[str]]) -> None:
    if path.exists():
        raise EvidenceError(f"refusing to overwrite gate output {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(GATE_HEADER)
        writer.writerows(sorted(rows))


def run_gate(
    profile: AdmissionGateProfile,
    before_summary: Path,
    after_summary: Path,
    output: Path,
    *,
    requested_cases: list[str] | None,
    resamples: int,
    seed: int,
    spread_threshold: float,
) -> int:
    if output.exists():
        print(f"refusing to overwrite gate output {output}", file=sys.stderr)
        return 2

    rows: list[list[str]] = []
    protocol = "unknown"
    bindings = {
        "before_summary": str(before_summary),
        "after_summary": str(after_summary),
        "effective_cases": ",".join(sorted(requested_cases or [])),
        "before_compiler_sha256": "",
        "after_compiler_sha256": "",
        "toolchain_protocol_sha256": "",
        "bootstrap_seed": str(seed),
        "bootstrap_resamples": str(resamples),
    }
    try:
        before_all = read_summary(before_summary)
        after_all = read_summary(after_summary)
        before, after, keys = _filter_fixed_population(
            before_all, after_all, requested_cases, False
        )
        cases = sorted(case for _, case in keys)
        bindings["effective_cases"] = ",".join(cases)

        before_protocol = read_toolchain(before_summary)
        after_protocol = read_toolchain(after_summary)
        _validate_protocol_values(
            before_protocol, after_protocol, explicit_cases=bool(requested_cases)
        )
        protocol = _protocol_name(before_protocol)
        if protocol not in {"5x3", "9x5"}:
            raise EvidenceError(
                f"gate requires a 5x3 or 9x5 raw protocol, found {protocol}"
            )
        bindings["before_compiler_sha256"] = before_protocol["compiler_sha256"]
        bindings["after_compiler_sha256"] = after_protocol["compiler_sha256"]
        bindings["toolchain_protocol_sha256"] = before_protocol[
            "toolchain_protocol_sha256"
        ]

        if profile in {
            AdmissionGateProfile.T2_STRONG,
            AdmissionGateProfile.T2_CONDITIONAL,
            AdmissionGateProfile.T2_CONTAINMENT,
        }:
            if len(cases) != 3 or len({family(case) for case in cases}) != 1:
                raise EvidenceError("T2 requires one exact three-case family")
        elif profile == AdmissionGateProfile.T3:
            if set(cases) != T3_SENTINEL_CASES:
                raise EvidenceError("T3 requires the fixed eight-case sentinel population")
        elif profile == AdmissionGateProfile.T4 and len(cases) != 60:
            raise EvidenceError("T4 requires a fixed 60-case population")

        spreads = [
            value
            for item in before + after
            for value in (item.gcc_spread_pct, item.starlight_spread_pct)
        ]
        if len(spreads) != 4 * len(cases) or any(
            value is None or not math.isfinite(value) or value < 0.0
            for value in spreads
        ):
            raise EvidenceError("gate requires complete finite nonnegative spread evidence")

        expected_runs = int(before_protocol["runs"])
        before_raw = _validated_raw(before, expected_runs)
        after_raw = _validated_raw(after, expected_runs)
        overall, family_intervals = _confidence_report(
            before,
            after,
            before_raw,
            after_raw,
            resamples=resamples,
            seed=seed,
        )
        total_compile_ratio, compile_ratios = _compile_report(
            before_summary, after_summary, set(cases)
        )
        before_compile = read_compile_times(before_summary)
        ratios = _case_ratio_changes(before, after)

        comparisons: list[
            tuple[str, str, float, float | None, float | None, str, float]
        ] = []
        if profile in {
            AdmissionGateProfile.T2_STRONG,
            AdmissionGateProfile.T2_CONDITIONAL,
            AdmissionGateProfile.T2_CONTAINMENT,
        }:
            name = family(cases[0])
            family_values = [
                value for (_, case), value in ratios.items() if case in cases
            ]
            point = statistics.median(family_values)
            interval = family_intervals[name]
            threshold = (
                5.0 if profile == AdmissionGateProfile.T2_CONDITIONAL else 0.0
            )
            comparisons.append(
                (
                    f"family:{name}",
                    "family_median_ratio_change_pct",
                    point,
                    interval.lower_pct,
                    interval.upper_pct,
                    ">=",
                    threshold,
                )
            )
            for key, value in sorted(ratios.items()):
                comparisons.append(
                    (
                        f"case:{key[0]}/{key[1]}",
                        "case_ratio_change_pct",
                        value,
                        None,
                        None,
                        ">=",
                        -1.0,
                    )
                )
        elif profile == AdmissionGateProfile.T3:
            comparisons.append(
                (
                    "overall",
                    "fixed_population_geomean_ratio_change_pct",
                    overall.point_pct,
                    overall.lower_pct,
                    overall.upper_pct,
                    ">=",
                    0.0,
                )
            )
            for key, value in sorted(ratios.items()):
                comparisons.append(
                    (
                        f"case:{key[0]}/{key[1]}",
                        "case_ratio_change_pct",
                        value,
                        None,
                        None,
                        ">=",
                        -1.0,
                    )
                )
        else:
            comparisons.append(
                (
                    "overall",
                    "overall_confidence_lower_pct",
                    overall.lower_pct,
                    overall.lower_pct,
                    overall.upper_pct,
                    ">",
                    0.5,
                )
            )
            for name, interval in sorted(family_intervals.items()):
                comparisons.append(
                    (
                        f"family:{name}",
                        "family_confidence_lower_pct",
                        interval.lower_pct,
                        interval.lower_pct,
                        interval.upper_pct,
                        ">=",
                        -1.0,
                    )
                )
            for key, value in sorted(ratios.items()):
                comparisons.append(
                    (
                        f"case:{key[0]}/{key[1]}",
                        "case_ratio_change_pct",
                        value,
                        None,
                        None,
                        ">",
                        -5.0,
                    )
                )
            comparisons.append(
                (
                    "compile:total",
                    "compile_ratio",
                    total_compile_ratio,
                    None,
                    None,
                    "<=",
                    5.0,
                )
            )
            for case in cases:
                if before_compile[case].elapsed_ns >= 50_000_000:
                    comparisons.append(
                        (
                            f"compile:{case}",
                            "compile_ratio",
                            compile_ratios[case],
                            None,
                            None,
                            "<=",
                            5.0,
                        )
                    )

        failed = False
        near_boundary = False
        for scope, metric, point, lower, upper, operator, threshold in comparisons:
            passed = _comparison_passes(point, operator, threshold)
            failed |= not passed
            near_boundary |= abs(point - threshold) <= 1.0 + 1e-9
            rows.append(
                _gate_row(
                    profile,
                    protocol,
                    scope,
                    metric,
                    point,
                    lower,
                    upper,
                    operator,
                    threshold,
                    "PASS" if passed else "FAIL",
                )
            )

        max_spread = max(value for value in spreads if value is not None)
        confirmation = (
            profile != AdmissionGateProfile.T4
            and protocol == "5x3"
            and (max_spread > spread_threshold + 1e-9 or near_boundary)
        )
        if (
            profile != AdmissionGateProfile.T4
            and protocol == "9x5"
            and max_spread > spread_threshold + 1e-9
        ):
            raise EvidenceError(
                f"9x5 confirmation remains noisy: spread {max_spread:.6f}%"
            )
        rows.append(
            _gate_row(
                profile,
                protocol,
                "protocol",
                "confirmation_required",
                None,
                None,
                None,
                "=",
                str(confirmation).lower(),
                "INCONCLUSIVE" if confirmation else "PASS",
                "CONFIRM_REQUIRED" if confirmation else "decisive",
            )
        )
        if profile == AdmissionGateProfile.T2_CONTAINMENT:
            rows.append(
                _gate_row(
                    profile,
                    protocol,
                    "classification",
                    "non_benefit_containment",
                    None,
                    None,
                    None,
                    "=",
                    "true",
                    "PASS",
                )
            )

        for metric, value in bindings.items():
            rows.append(
                _gate_row(
                    profile,
                    protocol,
                    "binding",
                    metric,
                    None,
                    None,
                    None,
                    "=",
                    value,
                    "PASS",
                )
            )
        _write_gate(output, rows)
        if confirmation:
            print("confidence: INCONCLUSIVE: CONFIRM_REQUIRED", file=sys.stderr)
            return 2
        return 1 if failed else 0
    except (EvidenceError, OSError, csv.Error, ValueError) as error:
        for metric, value in bindings.items():
            rows.append(
                _gate_row(
                    profile,
                    protocol,
                    "binding",
                    metric,
                    None,
                    None,
                    None,
                    "=",
                    value,
                    "INCONCLUSIVE",
                    str(error),
                )
            )
        try:
            _write_gate(output, rows)
        except (EvidenceError, OSError) as write_error:
            print(str(write_error), file=sys.stderr)
            return 2
        print(f"confidence: INCONCLUSIVE: {error}", file=sys.stderr)
        return 2


def compare(before: list[Row], after: list[Row], limit: int, allow_case_mismatch: bool) -> int:
    before_map = {(row.baseline, row.case): row for row in dedup(before)}
    after_map = {(row.baseline, row.case): row for row in dedup(after)}
    before_keys = set(before_map)
    after_keys = set(after_map)
    if before_keys != after_keys and not allow_case_mismatch:
        only_before = sorted(before_keys - after_keys)[:10]
        only_after = sorted(after_keys - before_keys)[:10]
        print("summary case sets differ; rerun with --allow-case-mismatch to compare intersection", file=sys.stderr)
        if only_before:
            print(f"only before: {only_before}", file=sys.stderr)
        if only_after:
            print(f"only after: {only_after}", file=sys.stderr)
        return 2

    keys = before_keys & after_keys
    before_rows = [before_map[key] for key in keys]
    after_rows = [after_map[key] for key in keys]

    print("# Summary Diff")
    print()
    print(f"Compared cases: {len(keys)}")
    print()

    overall_rows: list[list[str]] = []
    for baseline in sorted({key[0] for key in keys}):
        b = scored(row for row in before_rows if row.baseline == baseline)
        a = scored(row for row in after_rows if row.baseline == baseline)
        b_geo = geomean(row.score for row in b)
        a_geo = geomean(row.score for row in a)
        delta = None if b_geo is None or a_geo is None else a_geo - b_geo
        ratio = None if b_geo is None or a_geo is None else (a_geo / b_geo - 1.0) * 100.0
        overall_rows.append(
            [baseline, str(len(a)), fmt(b_geo), fmt(a_geo), fmt(delta), pct(ratio)]
        )
    print_table(
        [
            "baseline",
            "pass_cases",
            "before_geomean",
            "after_geomean",
            "delta",
            "ratio_change",
        ],
        overall_rows,
    )

    family_rows: list[list[str]] = []
    for baseline in sorted({key[0] for key in keys}):
        for fam in sorted({family(key[1]) for key in keys if key[0] == baseline}):
            b = scored(row for row in before_rows if row.baseline == baseline and family(row.case) == fam)
            a = scored(row for row in after_rows if row.baseline == baseline and family(row.case) == fam)
            b_geo = geomean(row.score for row in b)
            a_geo = geomean(row.score for row in a)
            delta = None if b_geo is None or a_geo is None else a_geo - b_geo
            ratio = None if b_geo is None or a_geo is None else (a_geo / b_geo - 1.0) * 100.0
            family_rows.append(
                [baseline, fam, str(len(a)), fmt(b_geo), fmt(a_geo), fmt(delta), pct(ratio)]
            )
    print_table(
        ["baseline", "family", "cases", "before", "after", "delta", "ratio_change"],
        family_rows,
    )

    case_rows: list[tuple[float, Row, Row]] = []
    for key in keys:
        b = before_map[key]
        a = after_map[key]
        if b.score is not None and a.score is not None:
            case_rows.append(((a.score / b.score - 1.0) * 100.0, b, a))
    case_rows.sort(key=lambda item: item[0])
    print_table(
        ["baseline", "case", "before", "after", "delta", "ratio_change", "after_spread"],
        [
            [
                a.baseline,
                a.case,
                fmt(b.score),
                fmt(a.score),
                fmt(a.score - b.score),
                pct(ratio),
                pct(a.starlight_spread_pct),
            ]
            for ratio, b, a in case_rows[:limit]
        ],
    )
    print_table(
        ["baseline", "case", "before", "after", "delta", "ratio_change", "after_spread"],
        [
            [
                a.baseline,
                a.case,
                fmt(b.score),
                fmt(a.score),
                fmt(a.score - b.score),
                pct(ratio),
                pct(a.starlight_spread_pct),
            ]
            for ratio, b, a in reversed(case_rows[-limit:])
        ],
    )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="*", type=Path, help="summary.tsv files to summarize")
    parser.add_argument("--limit", type=int, default=10, help="rows in worst/high-spread/diff tables")
    parser.add_argument("--spread-threshold", type=float, default=10.0, help="percent spread considered noisy")
    parser.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"), type=Path, help="compare two summary.tsv files")
    parser.add_argument("--allow-case-mismatch", action="store_true", help="compare only intersecting cases in --diff mode")
    parser.add_argument(
        "--cases",
        nargs="+",
        help="compare one explicit fixed case population",
    )
    parser.add_argument(
        "--require-confidence",
        action="store_true",
        help="require compatible raw batches and print bootstrap confidence",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=10_000,
        help="bootstrap samples for confidence intervals",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20_260_711,
        help="deterministic bootstrap seed",
    )
    parser.add_argument(
        "--gate-profile",
        type=AdmissionGateProfile,
        choices=list(AdmissionGateProfile),
        help="evaluate an optimization admission profile",
    )
    parser.add_argument(
        "--gate-output",
        type=Path,
        help="write immutable TSV gate evidence",
    )
    args = parser.parse_args(argv)

    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.bootstrap_resamples < 1:
        parser.error("--bootstrap-resamples must be positive")
    if (args.gate_profile is None) != (args.gate_output is None):
        parser.error("--gate-profile and --gate-output must be used together")
    if args.gate_profile is not None and args.diff is None:
        parser.error("--gate-profile requires --diff")

    if args.diff is not None:
        if args.gate_profile is not None:
            return run_gate(
                args.gate_profile,
                args.diff[0],
                args.diff[1],
                args.gate_output,
                requested_cases=args.cases,
                resamples=args.bootstrap_resamples,
                seed=args.bootstrap_seed,
                spread_threshold=args.spread_threshold,
            )
        try:
            before_all = read_summary(args.diff[0])
            after_all = read_summary(args.diff[1])
            before, after, _ = _filter_fixed_population(
                before_all,
                after_all,
                args.cases,
                args.allow_case_mismatch,
            )
            status = compare(before, after, args.limit, False)
            if status != 0 or not args.require_confidence:
                return status
            before_protocol = read_toolchain(args.diff[0])
            after_protocol = read_toolchain(args.diff[1])
            _validate_protocol_values(
                before_protocol,
                after_protocol,
                explicit_cases=bool(args.cases),
            )
            runs = int(before_protocol["runs"])
            before_raw = _validated_raw(before, runs)
            after_raw = _validated_raw(after, runs)
            _confidence_report(
                before,
                after,
                before_raw,
                after_raw,
                resamples=args.bootstrap_resamples,
                seed=args.bootstrap_seed,
            )
            _compile_report(
                args.diff[0],
                args.diff[1],
                {row.case for row in before},
            )
            return 0
        except (EvidenceError, OSError, csv.Error, ValueError) as error:
            print(f"confidence: INCONCLUSIVE: {error}", file=sys.stderr)
            return 2

    if not args.summaries:
        parser.error("at least one summary.tsv is required outside --diff mode")
    rows: list[Row] = []
    for summary in args.summaries:
        rows.extend(read_summary(summary))
    summarize("Performance Dashboard", rows, args.limit, args.spread_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
