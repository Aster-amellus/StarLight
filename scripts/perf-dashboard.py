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
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]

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
        overall_rows.append([baseline, str(len(a)), fmt(b_geo), fmt(a_geo), fmt(delta)])
    print_table(["baseline", "pass_cases", "before_geomean", "after_geomean", "delta"], overall_rows)

    family_rows: list[list[str]] = []
    for baseline in sorted({key[0] for key in keys}):
        for fam in sorted({family(key[1]) for key in keys if key[0] == baseline}):
            b = scored(row for row in before_rows if row.baseline == baseline and family(row.case) == fam)
            a = scored(row for row in after_rows if row.baseline == baseline and family(row.case) == fam)
            b_geo = geomean(row.score for row in b)
            a_geo = geomean(row.score for row in a)
            delta = None if b_geo is None or a_geo is None else a_geo - b_geo
            family_rows.append([baseline, fam, str(len(a)), fmt(b_geo), fmt(a_geo), fmt(delta)])
    print_table(["baseline", "family", "cases", "before", "after", "delta"], family_rows)

    case_rows: list[tuple[float, Row, Row]] = []
    for key in keys:
        b = before_map[key]
        a = after_map[key]
        if b.score is not None and a.score is not None:
            case_rows.append((a.score - b.score, b, a))
    case_rows.sort(key=lambda item: item[0])
    print_table(
        ["baseline", "case", "before", "after", "delta", "after_spread"],
        [[a.baseline, a.case, fmt(b.score), fmt(a.score), fmt(delta), pct(a.starlight_spread_pct)] for delta, b, a in case_rows[:limit]],
    )
    print_table(
        ["baseline", "case", "before", "after", "delta", "after_spread"],
        [[a.baseline, a.case, fmt(b.score), fmt(a.score), fmt(delta), pct(a.starlight_spread_pct)] for delta, b, a in reversed(case_rows[-limit:])],
    )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="*", type=Path, help="summary.tsv files to summarize")
    parser.add_argument("--limit", type=int, default=10, help="rows in worst/high-spread/diff tables")
    parser.add_argument("--spread-threshold", type=float, default=10.0, help="percent spread considered noisy")
    parser.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"), type=Path, help="compare two summary.tsv files")
    parser.add_argument("--allow-case-mismatch", action="store_true", help="compare only intersecting cases in --diff mode")
    args = parser.parse_args(argv)

    if args.limit < 1:
        parser.error("--limit must be positive")

    if args.diff is not None:
        before = read_summary(args.diff[0])
        after = read_summary(args.diff[1])
        return compare(before, after, args.limit, args.allow_case_mismatch)

    if not args.summaries:
        parser.error("at least one summary.tsv is required outside --diff mode")
    rows: list[Row] = []
    for summary in args.summaries:
        rows.extend(read_summary(summary))
    summarize("Performance Dashboard", rows, args.limit, args.spread_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
