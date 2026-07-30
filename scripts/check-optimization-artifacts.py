#!/usr/bin/env python3
"""Check exact code-size, work, spill, and optimization-mechanism artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


HEADER = [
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
REQUIREMENTS_HEADER = ["case", "pass", "candidate_kind", "metric", "minimum_delta"]
MECHANISM_METRICS = {
    "address_forming_ops_removed",
    "induction_arithmetic_ops_removed",
    "frame_ops_removed",
    "control_ops_removed",
    "calls_removed",
    "memory_ops_removed",
}
WORK_DIMENSIONS = (
    "ir_nodes_visited",
    "analysis_rebuilds",
    "cleanup_nodes_visited",
    "lowering_nodes",
    "ra_attempts",
)
ARTIFACT_BINDING_METRICS = (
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
)


class ArtifactError(ValueError):
    """Artifact input is missing, malformed, or ambiguous."""


@dataclass(frozen=True, order=True)
class Requirement:
    case: str
    pass_name: str
    candidate_kind: str
    metric: str
    minimum_delta: int

    def key(self) -> tuple[str, str, str, str]:
        return (self.case, self.pass_name, self.candidate_kind, self.metric)


@dataclass(frozen=True)
class FunctionRecord:
    symbol: str
    origin_symbol: str
    function_key: str
    modified: bool
    text_upper: int


@dataclass
class CaseArtifacts:
    sections: dict[str, int]
    symbols: dict[str, int]
    instructions: dict[str, list[tuple[str, str]]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_tool(command: list[str], *, description: str) -> str:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise ArtifactError(
            f"{description} failed with status {result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout


def write_exclusive(path: Path, content: str) -> None:
    try:
        with path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(content)
    except FileExistsError as error:
        raise ArtifactError(f"refusing to overwrite existing artifact: {path}") from error


def required_environment() -> dict[str, str]:
    result: dict[str, str] = {}
    for name in (
        "RISCV_GCC",
        "RISCV_BINUTILS_DIR",
        "RISCV_SIZE",
        "RISCV_NM",
        "RISCV_OBJDUMP",
        "RISCV_MARCH",
        "RISCV_MABI",
    ):
        value = os.environ.get(name)
        if not value:
            raise ArtifactError(
                f"missing {name}; source scripts/riscv-env.sh before running this checker"
            )
        result[name] = value
    directory = Path(result["RISCV_BINUTILS_DIR"])
    if not directory.is_dir():
        raise ArtifactError(f"RISCV_BINUTILS_DIR is not a directory: {directory}")
    for name in ("RISCV_GCC", "RISCV_SIZE", "RISCV_NM", "RISCV_OBJDUMP"):
        path = Path(result[name])
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ArtifactError(f"{name} is not an executable file: {path}")
    return result


def parse_sections(text: str, source: Path) -> dict[str, int]:
    sections: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("."):
            try:
                size = int(fields[1], 0)
            except ValueError as error:
                raise ArtifactError(f"malformed size output for {source}: {line}") from error
            if fields[0] in sections:
                raise ArtifactError(f"duplicate section {fields[0]} in size output for {source}")
            sections[fields[0]] = size
    for required in (".text", ".rodata"):
        if required not in sections:
            raise ArtifactError(f"missing object section {required} in {source}")
    return sections


def parse_symbols(text: str, source: Path) -> dict[str, int]:
    symbols: dict[str, int] = {}
    pattern = re.compile(r"^\s*[0-9A-Fa-f]+\s+([0-9A-Fa-f]+)\s+[TtWw]\s+(\S+)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        size = int(match.group(1), 16)
        symbol = match.group(2)
        if symbol in symbols:
            raise ArtifactError(f"duplicate text symbol {symbol} in nm output for {source}")
        symbols[symbol] = size
    return symbols


def parse_objdump(text: str) -> dict[str, list[tuple[str, str]]]:
    functions: dict[str, list[tuple[str, str]]] = {}
    current: str | None = None
    header = re.compile(r"^\s*[0-9A-Fa-f]+\s+<([^>]+)>:\s*$")
    instruction = re.compile(r"^\s*[0-9A-Fa-f]+:\s+(.*)$")
    for line in text.splitlines():
        match = header.match(line)
        if match is not None:
            current = match.group(1)
            functions.setdefault(current, [])
            continue
        match = instruction.match(line)
        if match is None or current is None:
            continue
        payload = match.group(1).strip()
        columns = [column.strip() for column in payload.split("\t") if column.strip()]
        assembly = ""
        if len(columns) >= 2 and re.fullmatch(r"(?:[0-9A-Fa-f]{4,8}\s*)+", columns[0]):
            assembly = " ".join(columns[1:])
        else:
            encoded = re.match(
                r"^(?:[0-9A-Fa-f]{4,8}\s+)+(?P<assembly>\S.*)$", payload
            )
            if encoded is not None:
                assembly = encoded.group("assembly")
        if not assembly:
            continue
        fields = assembly.split(maxsplit=1)
        opcode = fields[0]
        operands = fields[1] if len(fields) == 2 else ""
        functions[current].append((opcode, operands))
    return functions


def input_digest(directory: Path, cases: list[str]) -> str:
    digest = hashlib.sha256()
    for case in cases:
        for kind, suffix in (("assembly", ".s"), ("stats", ".stats")):
            path = directory / f"{case}{suffix}"
            if not path.is_file():
                raise ArtifactError(f"missing requested {kind} input {path}")
            content = path.read_bytes()
            digest.update(case.encode("utf-8"))
            digest.update(b"\0")
            digest.update(kind.encode("ascii"))
            digest.update(b"\0")
            digest.update(str(len(content)).encode("ascii"))
            digest.update(b"\0")
            digest.update(content)
    return digest.hexdigest()


def collect_case(directory: Path, case: str, env: dict[str, str]) -> CaseArtifacts:
    assembly = directory / f"{case}.s"
    stats = directory / f"{case}.stats"
    if not assembly.is_file():
        raise ArtifactError(f"missing requested assembly {assembly}")
    if not stats.is_file():
        raise ArtifactError(f"missing required stats {stats}")
    output = directory / f"{case}.o"
    sections_path = directory / f"{case}.sections"
    nm_path = directory / f"{case}.nm"
    objdump_path = directory / f"{case}.objdump"
    for path in (output, sections_path, nm_path, objdump_path):
        if path.exists() or path.is_symlink():
            raise ArtifactError(f"refusing to overwrite existing artifact: {path}")
    command = [
        env["RISCV_GCC"],
        "-B",
        env["RISCV_BINUTILS_DIR"].rstrip("/") + "/",
        "-c",
        f"-march={env['RISCV_MARCH']}",
        f"-mabi={env['RISCV_MABI']}",
        str(assembly),
        "-o",
        str(output),
    ]
    run_tool(command, description=f"assemble {assembly}")
    sections_text = run_tool([env["RISCV_SIZE"], "-A", str(output)], description=f"size {output}")
    nm_text = run_tool(
        [env["RISCV_NM"], "-S", "--size-sort", str(output)], description=f"nm {output}"
    )
    objdump_text = run_tool(
        [env["RISCV_OBJDUMP"], "-dr", str(output)], description=f"objdump {output}"
    )
    write_exclusive(sections_path, sections_text)
    write_exclusive(nm_path, nm_text)
    write_exclusive(objdump_path, objdump_text)
    return CaseArtifacts(
        sections=parse_sections(sections_text, output),
        symbols=parse_symbols(nm_text, output),
        instructions=parse_objdump(objdump_text),
    )


def parse_stats(path: Path) -> list[tuple[str, dict[str, str]]]:
    records: list[tuple[str, dict[str, str]]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, original in enumerate(handle, 1):
            line = original.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            values: dict[str, str] = {}
            for field_index, field in enumerate(fields[1:], 1):
                if "=" not in field:
                    if fields[0] == "machine-schedule" and field_index == 1:
                        if not field or "function" in values:
                            raise ArtifactError(
                                f"duplicate/empty scheduler function {path}:{line_number}"
                            )
                        values["function"] = field
                        continue
                    raise ArtifactError(f"malformed stats field {path}:{line_number}: {field}")
                key, value = field.split("=", 1)
                if not key or key in values:
                    raise ArtifactError(f"duplicate/empty stats key {path}:{line_number}: {key}")
                values[key] = value
            records.append((fields[0], values))
    return records


def one_record(
    records: list[tuple[str, dict[str, str]]], kind: str, path: Path, *, required: bool
) -> dict[str, str] | None:
    matches = [values for record_kind, values in records if record_kind == kind]
    if len(matches) > 1:
        raise ArtifactError(f"multiple {kind} records in {path}")
    if not matches:
        if required:
            raise ArtifactError(f"missing {kind} record in {path}")
        return None
    return matches[0]


def integer(record: dict[str, str], key: str, context: str) -> int:
    if key not in record:
        raise ArtifactError(f"missing required stable stats field {key} in {context}")
    try:
        value = int(record[key])
    except ValueError as error:
        raise ArtifactError(f"invalid integer {key}={record[key]!r} in {context}") from error
    if value < 0:
        raise ArtifactError(f"negative {key} in {context}")
    return value


def function_records(
    records: list[tuple[str, dict[str, str]]], context: str
) -> list[FunctionRecord]:
    result: list[FunctionRecord] = []
    symbols: set[str] = set()
    for kind, values in records:
        if kind != "cost-model-function":
            continue
        for field in ("symbol", "origin_symbol", "function_key", "modified", "text_upper"):
            if field not in values:
                raise ArtifactError(f"missing {field} in cost-model-function ({context})")
        symbol = values["symbol"]
        if symbol in symbols:
            raise ArtifactError(f"duplicate cost-model-function symbol {symbol} ({context})")
        symbols.add(symbol)
        if values["modified"] not in {"0", "1"}:
            raise ArtifactError(f"invalid modified={values['modified']} ({context})")
        result.append(
            FunctionRecord(
                symbol=symbol,
                origin_symbol=values["origin_symbol"],
                function_key=values["function_key"],
                modified=values["modified"] == "1",
                text_upper=integer(values, "text_upper", context),
            )
        )
    if not result:
        raise ArtifactError(f"missing cost-model-function records in {context}")
    return result


def greedy_ra(records: list[tuple[str, dict[str, str]]], context: str) -> dict[str, int]:
    matches = [values for kind, values in records if kind == "greedy-ra"]
    if len(matches) != 1:
        raise ArtifactError(f"expected exactly one greedy-ra record in {context}")
    return {key: integer(matches[0], key, context) for key in ("spills", "reloads", "stores")}


def utilization(used: int | float, limit: int | float) -> float:
    if limit == 0:
        return 0.0 if used == 0 else 100.000001
    return used / limit * 100.0


def row(
    kind: str,
    case: str,
    function: str,
    metric: str,
    baseline: str | int | float,
    candidate: str | int | float,
    used: str | int | float,
    limit: str | int | float,
    util: float,
    status: str,
    detail: str = "",
) -> list[str]:
    return [
        kind,
        case,
        function,
        metric,
        str(baseline),
        str(candidate),
        str(used),
        str(limit),
        f"{util:.6f}",
        status,
        detail,
    ]


def budget_row(
    case: str,
    function: str,
    metric: str,
    used: int,
    limit: int,
    *,
    baseline: int | str = "-",
    candidate: int | str = "-",
) -> tuple[list[str], bool]:
    passed = used <= limit if limit != 0 else used == 0
    return (
        row(
            "budget",
            case,
            function,
            metric,
            baseline,
            candidate,
            used,
            limit,
            utilization(used, limit),
            "PASS" if passed else "FAIL",
        ),
        passed,
    )


def parse_requirement(value: str) -> Requirement:
    fields = value.split(":")
    if len(fields) != 5:
        raise ArtifactError(
            "mechanism requirement must be CASE:PASS:CANDIDATE_KIND:METRIC:MINIMUM_DELTA"
        )
    case, pass_name, candidate_kind, metric, minimum = fields
    if not case or not pass_name or not candidate_kind or metric not in MECHANISM_METRICS:
        raise ArtifactError(f"invalid mechanism requirement: {value}")
    try:
        delta = int(minimum)
    except ValueError as error:
        raise ArtifactError(f"invalid mechanism minimum delta: {value}") from error
    if delta < 1:
        raise ArtifactError(f"mechanism minimum delta must be positive: {value}")
    return Requirement(case, pass_name, candidate_kind, metric, delta)


def read_requirements(path: Path) -> list[Requirement]:
    if not path.is_file():
        raise ArtifactError(f"missing requirements file {path}")
    result: list[Requirement] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != REQUIREMENTS_HEADER:
            raise ArtifactError(f"invalid requirements header in {path}")
        for line_number, values in enumerate(reader, 2):
            result.append(
                parse_requirement(
                    ":".join(
                        [
                            values["case"],
                            values["pass"],
                            values["candidate_kind"],
                            values["metric"],
                            values["minimum_delta"],
                        ]
                    )
                )
            )
    if not result:
        raise ArtifactError(f"requirements file is empty: {path}")
    return result


def write_requirements(path: Path, requirements: list[Requirement]) -> None:
    if path.exists() or path.is_symlink():
        raise ArtifactError(f"refusing to overwrite requirements file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(REQUIREMENTS_HEADER)
        for requirement in sorted(requirements):
            writer.writerow(
                [
                    requirement.case,
                    requirement.pass_name,
                    requirement.candidate_kind,
                    requirement.metric,
                    requirement.minimum_delta,
                ]
            )


def requirements_from_artifact(path: Path, cases: set[str]) -> list[Requirement]:
    if not path.is_file():
        raise ArtifactError(f"missing requirements source artifact {path}")
    result: list[Requirement] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ArtifactError(f"invalid artifact header in {path}")
        for values in reader:
            if values["kind"] != "mechanism" or values["status"] != "PASS":
                continue
            if values["case"] not in cases:
                continue
            details = values["detail"].split(":")
            if len(details) != 2:
                raise ArtifactError(f"malformed PASS mechanism detail in {path}")
            requirement = parse_requirement(
                ":".join(
                    [
                        values["case"],
                        details[0],
                        details[1],
                        values["metric"],
                        values["limit"],
                    ]
                )
            )
            result.append(requirement)
    if not result:
        raise ArtifactError(f"artifact {path} has no in-population PASS mechanism rows")
    return result


def merge_requirements(requirements: list[Requirement], cases: set[str]) -> list[Requirement]:
    result: dict[tuple[str, str, str, str], Requirement] = {}
    for requirement in requirements:
        if requirement.case not in cases:
            raise ArtifactError(f"mechanism requirement case is outside effective population: {requirement.case}")
        key = requirement.key()
        if key in result:
            raise ArtifactError(f"duplicate mechanism requirement tuple: {key}")
        result[key] = requirement
    return sorted(result.values())


LOAD_OPS = {"lb", "lbu", "lh", "lhu", "lw", "lwu", "ld", "flw", "fld"}
STORE_OPS = {"sb", "sh", "sw", "sd", "fsw", "fsd"}
CONTROL_OPS = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "j", "jr", "jal", "jalr", "ret", "tail"}
CALL_OPS = {"call", "jal", "jalr"}
ARITHMETIC_OPS = {"add", "addw", "addi", "addiw", "sub", "subw", "mul", "mulw", "slli", "slliw"}
ADDRESS_OPS = {"la", "lla", "auipc", "addi", "add", "slli", "sh1add", "sh2add", "sh3add"}


def instruction_count(instructions: list[tuple[str, str]], metric: str) -> int:
    if metric == "memory_ops_removed":
        return sum(opcode in LOAD_OPS | STORE_OPS for opcode, _ in instructions)
    if metric == "control_ops_removed":
        return sum(opcode in CONTROL_OPS for opcode, _ in instructions)
    if metric == "calls_removed":
        return sum(opcode in CALL_OPS for opcode, _ in instructions)
    if metric == "induction_arithmetic_ops_removed":
        return sum(opcode in ARITHMETIC_OPS for opcode, _ in instructions)
    if metric == "address_forming_ops_removed":
        return sum(opcode in ADDRESS_OPS for opcode, _ in instructions)
    if metric == "frame_ops_removed":
        return sum(
            opcode in LOAD_OPS | STORE_OPS | {"addi", "addiw"}
            and re.search(r"(^|[,(\s])sp([,)\s]|$)", operands) is not None
            for opcode, operands in instructions
        )
    raise ArtifactError(f"unsupported mechanism metric {metric}")


def mechanism_delta(
    requirement: Requirement,
    baseline: CaseArtifacts,
    candidate: CaseArtifacts,
    records: list[tuple[str, dict[str, str]]],
    functions: list[FunctionRecord],
) -> tuple[int, str]:
    audits = [
        values
        for kind, values in records
        if kind == "candidate-audit"
        and values.get("pass") == requirement.pass_name
        and values.get("kind") == requirement.candidate_kind
        and values.get("decision") == "accepted"
    ]
    if len(audits) != 1:
        qualifier = "missing" if not audits else "ambiguous"
        raise ArtifactError(
            f"{qualifier} accepted audit for {requirement.case}:{requirement.pass_name}:{requirement.candidate_kind}"
        )
    function_key = audits[0].get("function_key")
    if function_key is None:
        raise ArtifactError(f"accepted audit lacks function_key for {requirement.case}")
    mapped = [record for record in functions if record.function_key == function_key and record.modified]
    if not mapped:
        raise ArtifactError(f"accepted audit function_key {function_key} has no modified symbol mapping")
    origins = {record.origin_symbol for record in mapped}
    if len(origins) != 1:
        raise ArtifactError(f"ambiguous origin symbols for function_key {function_key}")
    origin = next(iter(origins))
    if origin not in baseline.instructions:
        raise ArtifactError(f"missing baseline objdump symbol {origin} for mechanism")
    baseline_count = instruction_count(baseline.instructions[origin], requirement.metric)
    candidate_count = 0
    for record in mapped:
        if record.symbol not in candidate.instructions:
            raise ArtifactError(f"missing candidate objdump symbol {record.symbol} for mechanism")
        candidate_count += instruction_count(candidate.instructions[record.symbol], requirement.metric)
    return baseline_count - candidate_count, origin


def effective_cases(args: argparse.Namespace) -> list[str]:
    if args.cases is not None:
        if len(set(args.cases)) != len(args.cases):
            raise ArtifactError("--cases contains duplicates")
        return sorted(args.cases)
    summary = args.cases_from_summary
    if not summary.is_file():
        raise ArtifactError(f"missing summary {summary}")
    with summary.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "case" not in reader.fieldnames or "status" not in reader.fieldnames:
            raise ArtifactError(f"invalid summary header in {summary}")
        pass_rows = [row["case"] for row in reader if row["status"] == "PASS"]
    if not pass_rows or len(set(pass_rows)) != len(pass_rows):
        raise ArtifactError(f"summary PASS population is empty or non-unique: {summary}")
    return sorted(pass_rows)


def tool_rows(env: dict[str, str]) -> tuple[list[list[str]], str]:
    rows: list[list[str]] = []
    normalized: list[str] = []
    for name in ("RISCV_GCC", "RISCV_SIZE", "RISCV_NM", "RISCV_OBJDUMP"):
        path = Path(env[name])
        version = run_tool([str(path), "--version"], description=f"version {path}").splitlines()
        if not version:
            raise ArtifactError(f"empty version output from {path}")
        executable_digest = sha256(path)
        normalized.append(f"{name}\0{path}\0{executable_digest}\0{version[0]}")
        rows.append(
            row(
                "tool",
                "-",
                "-",
                name.lower(),
                "-",
                "-",
                "-",
                "-",
                0.0,
                "PASS",
                f"path={path};sha256={executable_digest};version={version[0]}",
            )
        )
    normalized.extend((f"RISCV_MARCH\0{env['RISCV_MARCH']}", f"RISCV_MABI\0{env['RISCV_MABI']}"))
    return rows, hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def binding_row(metric: str, value: str) -> list[str]:
    return row("binding", "-", "-", metric, "-", "-", "-", "-", 0.0, "PASS", value)


def scheduler_containment_rows(
    case: str,
    records: list[tuple[str, dict[str, str]]],
    context: str,
) -> list[list[str]]:
    metrics = ("loads_hoisted", "loads_moved", "proposals", "rejected_speculative")
    result: list[list[str]] = []
    functions: set[str] = set()
    for kind, values in records:
        if kind != "machine-schedule":
            continue
        function = values.get("function")
        if not function:
            raise ArtifactError(f"machine-schedule lacks function in {context}")
        if function in functions:
            raise ArtifactError(f"duplicate machine-schedule function {function} in {context}")
        functions.add(function)
        for metric in metrics:
            if metric not in values:
                continue
            value = integer(values, metric, context)
            result.append(
                row(
                    "containment",
                    case,
                    function,
                    metric,
                    "-",
                    value,
                    value,
                    "N/A",
                    0.0,
                    "PASS",
                    "reported scheduler statistic",
                )
            )
    return result


def check_case(
    case: str,
    baseline_dir: Path,
    candidate_dir: Path,
    env: dict[str, str],
    requirements: list[Requirement],
    no_new_spills: bool,
) -> tuple[list[list[str]], bool]:
    baseline = collect_case(baseline_dir, case, env)
    candidate = collect_case(candidate_dir, case, env)
    baseline_stats_path = baseline_dir / f"{case}.stats"
    candidate_stats_path = candidate_dir / f"{case}.stats"
    baseline_records = parse_stats(baseline_stats_path)
    candidate_records = parse_stats(candidate_stats_path)
    program = one_record(candidate_records, "cost-model-program", candidate_stats_path, required=True)
    assert program is not None
    functions = function_records(candidate_records, str(candidate_stats_path))
    baseline_ra = greedy_ra(baseline_records, str(baseline_stats_path))
    candidate_ra = greedy_ra(candidate_records, str(candidate_stats_path))
    rows = scheduler_containment_rows(case, candidate_records, str(candidate_stats_path))
    passed = True

    baseline_text = baseline.sections[".text"]
    baseline_rodata = baseline.sections[".rodata"]
    candidate_text = candidate.sections[".text"]
    candidate_rodata = candidate.sections[".rodata"]
    section_values = {
        "program_text": (candidate_text, baseline_text * 2, baseline_text, candidate_text),
        "program_rodata": (candidate_rodata, baseline_rodata * 2, baseline_rodata, candidate_rodata),
        "program_combined": (
            candidate_text + candidate_rodata,
            (baseline_text + baseline_rodata) * 2,
            baseline_text + baseline_rodata,
            candidate_text + candidate_rodata,
        ),
    }
    for metric, (used, limit, before, after) in section_values.items():
        budget, ok = budget_row(case, "-", metric, used, limit, baseline=before, candidate=after)
        rows.append(budget)
        passed &= ok

    predicted = {
        "predicted_text": (candidate_text, integer(program, "text_upper", case)),
        "predicted_rodata": (candidate_rodata, integer(program, "rodata_upper", case)),
        "predicted_combined": (
            candidate_text + candidate_rodata,
            integer(program, "combined_upper", case),
        ),
    }
    for metric, (used, limit) in predicted.items():
        budget, ok = budget_row(case, "-", metric, used, limit)
        rows.append(budget)
        passed &= ok

    for function in sorted(functions, key=lambda item: (item.origin_symbol, item.symbol)):
        if not function.modified:
            continue
        if function.origin_symbol not in baseline.symbols:
            raise ArtifactError(
                f"missing untouched baseline symbol {function.origin_symbol} for {case}/{function.symbol}"
            )
        if function.symbol not in candidate.symbols:
            raise ArtifactError(f"missing candidate symbol {function.symbol} for {case}")
        baseline_size = baseline.symbols[function.origin_symbol]
        candidate_size = candidate.symbols[function.symbol]
        conservative = max(candidate_size, function.text_upper)
        limit = baseline_size * 8
        budget, ok = budget_row(
            case,
            function.symbol,
            "function_text_8x",
            conservative,
            limit,
            baseline=baseline_size,
            candidate=candidate_size,
        )
        budget[-1] = f"origin={function.origin_symbol};conservative={conservative}"
        rows.append(budget)
        passed &= ok

    for dimension in WORK_DIMENSIONS:
        if dimension not in program and f"{dimension}_baseline" not in program:
            continue
        used = integer(program, dimension, case)
        denominator = integer(program, f"{dimension}_baseline", case)
        budget, ok = budget_row(case, "-", dimension, used, denominator * 5, baseline=denominator, candidate=used)
        rows.append(budget)
        passed &= ok

    program_nodes = integer(program, "program_ir_nodes", case)
    cloned = integer(program, "nodes_cloned", case)
    budget, ok = budget_row(case, "-", "nodes_cloned", cloned, program_nodes * 4, baseline="N/A-candidate-only", candidate=cloned)
    rows.append(budget)
    passed &= ok

    cap_pairs = (
        ("candidate_states_evaluated", "candidate_states_limit"),
        ("descriptor_count", "descriptor_limit"),
        ("loop_descriptor_count", "loop_descriptor_limit"),
        ("function_descriptor_count", "function_descriptor_limit"),
    )
    for used_key, limit_key in cap_pairs:
        if used_key not in program and limit_key not in program:
            continue
        used = integer(program, used_key, case)
        limit = integer(program, limit_key, case)
        budget, ok = budget_row(case, "-", used_key, used, limit, baseline="N/A-candidate-only", candidate=used)
        rows.append(budget)
        passed &= ok

    for metric in ("spills", "reloads", "stores"):
        delta = candidate_ra[metric] - baseline_ra[metric]
        metric_ok = not no_new_spills or delta <= 0
        rows.append(
            row(
                "spill",
                case,
                "-",
                metric,
                baseline_ra[metric],
                candidate_ra[metric],
                max(delta, 0),
                0 if no_new_spills else "N/A",
                utilization(max(delta, 0), 0) if no_new_spills else 0.0,
                "PASS" if metric_ok else "FAIL",
                "no-new-spills" if no_new_spills else "reported-only",
            )
        )
        passed &= metric_ok

    for requirement in requirements:
        delta, origin = mechanism_delta(requirement, baseline, candidate, candidate_records, functions)
        mechanism_ok = delta >= requirement.minimum_delta
        rows.append(
            row(
                "mechanism",
                case,
                origin,
                requirement.metric,
                "-",
                "-",
                delta,
                requirement.minimum_delta,
                utilization(max(delta, 0), requirement.minimum_delta),
                "PASS" if mechanism_ok else "FAIL",
                f"{requirement.pass_name}:{requirement.candidate_kind}",
            )
        )
        passed &= mechanism_ok

    rows.append(
        row(
            "case",
            case,
            "-",
            "overall",
            baseline_text + baseline_rodata,
            candidate_text + candidate_rodata,
            "-",
            "-",
            max(float(item[8]) for item in rows if item[0] == "budget"),
            "PASS" if passed else "FAIL",
            "exact object/stats check",
        )
    )
    return rows, passed


def write_output(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("x", encoding="utf-8", newline="")
    except FileExistsError as error:
        raise ArtifactError(f"refusing to overwrite existing output: {path}") from error
    with handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(sorted(rows))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline-compiler", required=True, type=Path)
    parser.add_argument("--candidate-compiler", required=True, type=Path)
    population = parser.add_mutually_exclusive_group(required=True)
    population.add_argument("--cases", nargs="+")
    population.add_argument("--cases-from-summary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-new-spills", action="store_true")
    parser.add_argument("--require-mechanism", action="append", default=[])
    parser.add_argument("--requirements-file", type=Path)
    parser.add_argument("--requirements-from-artifact", action="append", default=[], type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        print(f"artifact error: refusing to overwrite existing output: {args.output}", file=sys.stderr)
        return 2
    try:
        cases = effective_cases(args)
        case_set = set(cases)
        for label, compiler in (
            ("baseline", args.baseline_compiler),
            ("candidate", args.candidate_compiler),
        ):
            if not compiler.is_file() or not os.access(compiler, os.X_OK):
                raise ArtifactError(f"{label} compiler is not an executable file: {compiler}")
        baseline_input_sha256 = input_digest(args.baseline, cases)
        candidate_input_sha256 = input_digest(args.candidate, cases)
        requirements = [parse_requirement(value) for value in args.require_mechanism]
        if args.requirements_file is not None:
            if args.requirements_file.exists():
                file_requirements = read_requirements(args.requirements_file)
                if requirements and sorted(requirements) != sorted(file_requirements):
                    raise ArtifactError("inline requirements do not exactly match requirements file")
                requirements.extend(file_requirements if not requirements else [])
            elif requirements:
                write_requirements(args.requirements_file, merge_requirements(requirements, case_set))
            else:
                raise ArtifactError(f"missing requirements file {args.requirements_file}")
        imported: list[Requirement] = []
        for artifact in args.requirements_from_artifact:
            imported.extend(requirements_from_artifact(artifact, case_set))
        requirements.extend(imported)
        requirements = merge_requirements(requirements, case_set)
        env = required_environment()
        tools, toolchain_sha256 = tool_rows(env)
        binding_values = {
            "population": ",".join(cases),
            "baseline_input_root": str(args.baseline),
            "candidate_input_root": str(args.candidate),
            "baseline_input_sha256": baseline_input_sha256,
            "candidate_input_sha256": candidate_input_sha256,
            "baseline_compiler_path": str(args.baseline_compiler),
            "candidate_compiler_path": str(args.candidate_compiler),
            "baseline_compiler_sha256": sha256(args.baseline_compiler),
            "candidate_compiler_sha256": sha256(args.candidate_compiler),
            "march": env["RISCV_MARCH"],
            "mabi": env["RISCV_MABI"],
            "toolchain_sha256": toolchain_sha256,
        }
        rows = [binding_row(metric, binding_values[metric]) for metric in ARTIFACT_BINDING_METRICS]
        rows.extend(tools)
        passed = True
        for case in cases:
            selected = [requirement for requirement in requirements if requirement.case == case]
            case_rows, case_ok = check_case(
                case,
                args.baseline,
                args.candidate,
                env,
                selected,
                args.no_new_spills,
            )
            rows.extend(case_rows)
            passed &= case_ok
        write_output(args.output, rows)
        return 0 if passed else 1
    except (ArtifactError, OSError) as error:
        print(f"artifact error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
