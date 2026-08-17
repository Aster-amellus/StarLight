#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMEOUT = 20.0
MANIFEST_SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_TOOLCHAIN_POLICY_BYTES = 64 * 1024
TOOLCHAIN_POLICY_SCHEMA_VERSION = 1
PREFERRED_QEMU = Path("/usr/bin/qemu-riscv64")
PREFERRED_YARPGEN = Path("/home/aster/yarpgen/build/yarpgen")
DEFAULT_TOOLCHAIN_POLICY = ROOT / "fuzz" / "toolchains" / "rv64gc-v1.json"
RV64_COMPLETION_HARNESS = ROOT / "fuzz" / "runtime" / "rv64-completion.S"
COMPLETION_MAGIC = b"STLRUN1\0"
COMPLETION_MARKER = b"COMPLETE"
COMPLETION_VERSION = 1
COMPLETION_BYTES = 40
COMPLETION_CHECKSUM_XOR = 0x9E3779B97F4A7C15
REFERENCE_MATRIX = (("gcc", False), ("gcc", True), ("clang", False), ("clang", True))
REFERENCE_SANITIZER_FLAGS = {
    "gcc": ("-fsanitize=undefined", "-fsanitize-undefined-trap-on-error"),
    "clang": ("-fsanitize=undefined", "-fsanitize-trap=undefined"),
}
EXPECTED_COMPILE_REJECT_CLASSES = frozenset(
    {
        "compile-fail",
        "invalid-source",
        "invalid-type-spec",
        "unsupported-syntax",
    }
)
SUMMARY_FIELDS = [
    "case_id",
    "bucket",
    "seed",
    "generator",
    "profile",
    "features",
    "type_features",
    "type_spec",
    "type_spec_sha256",
    "target",
    "qemu_vlen",
    "vector_policy",
    "expect",
    "expected_mode",
    "expected_class",
    "expectation",
    "mode",
    "status",
    "class",
    "artifact_dir",
]


class FuzzError(Exception):
    def __init__(self, message: str, failure_class: str = "harness-error") -> None:
        super().__init__(message)
        self.failure_class = failure_class


@dataclass(frozen=True)
class ManifestCase:
    case_id: str
    bucket: str
    stage: str
    generator: str
    case: str
    seed: str
    profile: str
    features: str
    type_features: str
    type_spec: Path | None
    type_spec_sha256: str
    reference_case: str
    target: str
    qemu_vlen: int | None
    vector_policy: str
    modes: tuple[str, ...]
    expect: str
    expected_mode: str
    expected_class: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class BucketRequirement:
    name: str
    minimum_executed: int


@dataclass(frozen=True)
class ManifestRequirements:
    minimum_cases: int
    minimum_executed: int
    buckets: tuple[BucketRequirement, ...]


@dataclass(frozen=True)
class FuzzManifest:
    schema_version: int
    lane: str
    requirements: ManifestRequirements
    cases: tuple[ManifestCase, ...]


@dataclass(frozen=True)
class CaseOutcome:
    passed: bool
    executed: bool


@dataclass(frozen=True)
class CommandResult:
    status: str
    failure_class: str
    returncode: int | None
    timed_out: bool


@dataclass(frozen=True)
class SourceBundle:
    primary: Path
    sources: tuple[Path, ...]
    include_dirs: tuple[Path, ...]
    runtime_include_required: bool = False


@dataclass(frozen=True)
class ToolchainPolicy:
    path: Path
    schema_version: int
    version_patterns: dict[str, str]


@dataclass(frozen=True)
class ToolIdentity:
    path: str | None
    version: str
    sha256: str


TOOL_CONFIGURATION = {
    "clang": ("HOST_CLANG", None),
    "riscv64-linux-gnu-gcc": ("RISCV_GCC", None),
    "qemu-riscv64": ("QEMU_RISCV64", PREFERRED_QEMU),
    "csmith": ("CSMITH", None),
    "yarpgen": ("YARPGEN", PREFERRED_YARPGEN),
    "creduce": ("CREDUCE", None),
}

TOOLCHAIN_POLICY_FIELDS = frozenset({"schema_version", "tools"})
TOOL_POLICY_FIELDS = frozenset({"version_regex"})
TOP_LEVEL_MANIFEST_FIELDS = frozenset({"schema_version", "lane", "requirements", "cases"})
REQUIREMENT_FIELDS = frozenset({"minimum_cases", "minimum_executed", "buckets"})
BUCKET_REQUIREMENT_FIELDS = frozenset({"name", "minimum_executed"})
CASE_FIELDS = frozenset(
    {
        "id",
        "bucket",
        "generator",
        "case",
        "seed",
        "profile",
        "features",
        "type_features",
        "type_spec",
        "reference_case",
        "target",
        "qemu_vlen",
        "vector_policy",
        "modes",
        "expect",
        "expected_mode",
        "expected_class",
        "options",
    }
)
ACTION_MODES = frozenset({"hir", "mir", "ssa", "lir", "asm", "run", "differential", "o1-equivalence"})
MODIFIER_MODES = frozenset({"verify-each", "reduce", "reducer-smoke"})
MANIFEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")
RVV_TARGET_PATTERN = re.compile(r"rvv10-(fixed|scalable):([1-9][0-9]*)\Z")


class DuplicateJsonField(ValueError):
    pass


def starlight_accepts_bundle(bundle: SourceBundle) -> bool:
    return len(bundle.sources) == 1 and not bundle.include_dirs and not bundle.runtime_include_required


def resolve_tool(name: str) -> str | None:
    try:
        environment, preferred = TOOL_CONFIGURATION[name]
    except KeyError as error:
        raise FuzzError(f"internal error: unknown tool {name}") from error
    if environment in os.environ:
        resolved = shutil.which(os.environ[environment])
    elif preferred is not None and preferred.is_file():
        resolved = shutil.which(str(preferred))
    else:
        resolved = shutil.which(name)
    return str(Path(resolved).resolve()) if resolved is not None else None


def repo_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError as error:
        raise FuzzError(f"path escapes repository root: {value}") from error
    return path


def repo_source_path(value: str) -> Path:
    path = repo_path(value)
    if not path.is_file():
        raise FuzzError(f"source does not exist: {path}", "missing-source")
    return path


def manifest_relative_path(manifest: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = manifest.parent / path
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise FuzzError(f"path escapes repository root: {value}") from error
    return resolved


def display_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        return resolved.relative_to(ROOT.resolve()).as_posix()
    return str(resolved)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tool_version(path: str) -> str:
    try:
        with tempfile.TemporaryDirectory(prefix="starlight-tool-version-") as temp:
            completed = subprocess.run(
                [path, "--version"],
                cwd=temp,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=5.0,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable:{type(error).__name__}"
    lines = completed.stdout.decode("utf-8", errors="replace").splitlines()
    first_line = next((line.strip() for line in lines if line.strip()), "")
    normalized = first_line.replace("\t", " ")[:4096]
    if completed.returncode != 0:
        return f"exit-{completed.returncode}:{normalized}"
    return normalized or "unknown"


def refuse_existing_output(path: Path) -> None:
    if path.exists():
        raise FuzzError(f"refusing to overwrite existing result directory: {path}")
    path.mkdir(parents=True)


def json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonField(key)
        result[key] = value
    return result


def require_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FuzzError(f"{context} must be a JSON object", "invalid-manifest")
    return value


def reject_unknown_fields(value: dict[str, object], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise FuzzError(
            f"{context} has unknown field(s): {', '.join(unknown)}",
            "invalid-manifest",
        )


def require_string(value: dict[str, object], field: str, context: str, *, allow_empty: bool = False) -> str:
    candidate = value.get(field)
    if not isinstance(candidate, str) or (not allow_empty and not candidate):
        suffix = "a string" if allow_empty else "a non-empty string"
        raise FuzzError(f"{context}.{field} must be {suffix}", "invalid-manifest")
    return candidate


def optional_string(value: dict[str, object], field: str, context: str) -> str:
    candidate = value.get(field, "")
    if not isinstance(candidate, str):
        raise FuzzError(f"{context}.{field} must be a string", "invalid-manifest")
    return candidate


def require_positive_integer(value: dict[str, object], field: str, context: str) -> int:
    candidate = value.get(field)
    if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
        raise FuzzError(f"{context}.{field} must be a positive integer", "invalid-manifest")
    return candidate


def optional_positive_integer(
    value: dict[str, object],
    field: str,
    context: str,
) -> int | None:
    candidate = value.get(field)
    if candidate is None:
        return None
    if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
        raise FuzzError(f"{context}.{field} must be a positive integer", "invalid-manifest")
    return candidate


def validate_execution_target(
    target: str,
    qemu_vlen: int | None,
    vector_policy: str,
    modes: tuple[str, ...],
    context: str,
) -> None:
    if target == "scalar-rv64gc":
        if qemu_vlen is not None:
            raise FuzzError(
                f"{context}.qemu_vlen is only valid for an RVV target",
                "invalid-manifest",
            )
        if vector_policy != "none":
            raise FuzzError(
                f"{context}.vector_policy must be 'none' for scalar-rv64gc",
                "invalid-manifest",
            )
        return

    matched = RVV_TARGET_PATTERN.fullmatch(target)
    if matched is None:
        raise FuzzError(f"{context}.target is unsupported: {target}", "invalid-manifest")
    target_kind, raw_bits = matched.groups()
    target_bits = int(raw_bits)
    if not 128 <= target_bits <= 65_536 or target_bits & (target_bits - 1):
        raise FuzzError(
            f"{context}.target vector width must be a power of two from 128 through 65536",
            "invalid-manifest",
        )
    if qemu_vlen is None:
        raise FuzzError(f"{context}.qemu_vlen is required for an RVV target", "invalid-manifest")
    if not 128 <= qemu_vlen <= 65_536 or qemu_vlen & (qemu_vlen - 1):
        raise FuzzError(
            f"{context}.qemu_vlen must be a power of two from 128 through 65536",
            "invalid-manifest",
        )
    if target_kind == "fixed" and qemu_vlen != target_bits:
        raise FuzzError(
            f"{context}.qemu_vlen must equal the fixed target width {target_bits}",
            "invalid-manifest",
        )
    if target_kind == "scalable" and qemu_vlen < target_bits:
        raise FuzzError(
            f"{context}.qemu_vlen must be at least the scalable minimum {target_bits}",
            "invalid-manifest",
        )
    if vector_policy not in {"optional", "required", "fallback"}:
        raise FuzzError(
            f"{context}.vector_policy must be 'optional', 'required', or 'fallback' for RVV",
            "invalid-manifest",
        )
    if vector_policy in {"required", "fallback"} and not {
        "differential",
        "o1-equivalence",
    }.intersection(modes):
        raise FuzzError(
            f"{context}.vector_policy {vector_policy!r} requires an O1 execution mode",
            "invalid-manifest",
        )


def string_array(
    value: dict[str, object],
    field: str,
    context: str,
    *,
    required: bool = False,
    unique: bool = True,
) -> tuple[str, ...]:
    candidate = value.get(field)
    if candidate is None and not required:
        return ()
    if not isinstance(candidate, list) or (required and not candidate):
        suffix = "a non-empty array" if required else "an array"
        raise FuzzError(f"{context}.{field} must be {suffix} of strings", "invalid-manifest")
    result = []
    for item in candidate:
        if not isinstance(item, str) or not item:
            raise FuzzError(
                f"{context}.{field} must contain non-empty strings",
                "invalid-manifest",
            )
        result.append(item)
    if unique and len(set(result)) != len(result):
        raise FuzzError(f"{context}.{field} contains duplicates", "invalid-manifest")
    return tuple(result)


def parse_manifest_requirements(value: object) -> ManifestRequirements:
    requirements = require_object(value, "manifest.requirements")
    reject_unknown_fields(requirements, REQUIREMENT_FIELDS, "manifest.requirements")
    minimum_cases = require_positive_integer(requirements, "minimum_cases", "manifest.requirements")
    minimum_executed = require_positive_integer(
        requirements,
        "minimum_executed",
        "manifest.requirements",
    )
    raw_buckets = requirements.get("buckets")
    if not isinstance(raw_buckets, list) or not raw_buckets:
        raise FuzzError(
            "manifest.requirements.buckets must be a non-empty array",
            "invalid-manifest",
        )
    buckets = []
    names = set()
    for index, raw_bucket in enumerate(raw_buckets):
        context = f"manifest.requirements.buckets[{index}]"
        bucket = require_object(raw_bucket, context)
        reject_unknown_fields(bucket, BUCKET_REQUIREMENT_FIELDS, context)
        name = require_string(bucket, "name", context)
        if not MANIFEST_ID_PATTERN.fullmatch(name):
            raise FuzzError(f"{context}.name is not a stable identifier", "invalid-manifest")
        if name in names:
            raise FuzzError(f"duplicate bucket requirement: {name}", "invalid-manifest")
        names.add(name)
        buckets.append(
            BucketRequirement(
                name=name,
                minimum_executed=require_positive_integer(bucket, "minimum_executed", context),
            )
        )
    return ManifestRequirements(
        minimum_cases=minimum_cases,
        minimum_executed=minimum_executed,
        buckets=tuple(buckets),
    )


def parse_manifest_case(
    value: object,
    *,
    manifest: Path,
    lane: str,
    index: int,
    declared_buckets: frozenset[str],
) -> ManifestCase:
    context = f"manifest.cases[{index}]"
    raw = require_object(value, context)
    reject_unknown_fields(raw, CASE_FIELDS, context)
    case_id = require_string(raw, "id", context)
    bucket = require_string(raw, "bucket", context)
    generator = require_string(raw, "generator", context)
    if not MANIFEST_ID_PATTERN.fullmatch(case_id):
        raise FuzzError(f"{context}.id is not a stable identifier", "invalid-manifest")
    if bucket not in declared_buckets:
        raise FuzzError(f"{context}.bucket is not declared: {bucket}", "invalid-manifest")
    generators = {
        "pr": frozenset({"corpus", "type-spec"}),
        "nightly": frozenset({"corpus", "manual", "csmith", "yarpgen"}),
        "weekly": frozenset({"corpus", "manual", "csmith", "yarpgen"}),
    }
    if generator not in generators[lane]:
        raise FuzzError(
            f"{context}.generator {generator!r} is not valid for lane {lane!r}",
            "invalid-manifest",
        )
    case_path = optional_string(raw, "case", context)
    seed = optional_string(raw, "seed", context)
    if generator in {"corpus", "manual", "type-spec"} and not case_path:
        raise FuzzError(f"{context}.case is required for {generator}", "invalid-manifest")
    if generator in {"csmith", "yarpgen"} and not seed:
        raise FuzzError(f"{context}.seed is required for {generator}", "invalid-manifest")
    profile = optional_string(raw, "profile", context) or "sysy2022"
    if profile not in {"sysy2022", "common-c"}:
        raise FuzzError(f"{context}.profile is unsupported: {profile}", "invalid-manifest")
    features = string_array(raw, "features", context)
    type_features = string_array(raw, "type_features", context)
    modes = string_array(raw, "modes", context, required=True)
    unknown_modes = sorted(set(modes) - ACTION_MODES - MODIFIER_MODES)
    if unknown_modes:
        raise FuzzError(
            f"{context}.modes has unknown value(s): {', '.join(unknown_modes)}",
            "invalid-manifest",
        )
    actionable = tuple(mode for mode in modes if mode in ACTION_MODES)
    if not actionable:
        raise FuzzError(f"{context}.modes has no executable mode", "invalid-manifest")
    if "reduce" in modes and lane != "weekly":
        raise FuzzError(f"{context}.modes can only reduce in the weekly lane", "invalid-manifest")
    if "reducer-smoke" in modes and (lane != "weekly" or "reduce" not in modes):
        raise FuzzError(
            f"{context}.modes reducer-smoke requires weekly reduce",
            "invalid-manifest",
        )
    expect = require_string(raw, "expect", context)
    if expect not in {"accept", "reject"}:
        raise FuzzError(f"{context}.expect must be 'accept' or 'reject'", "invalid-manifest")
    expected_mode = optional_string(raw, "expected_mode", context)
    expected_class = optional_string(raw, "expected_class", context)
    if expect == "accept" and (expected_mode or expected_class):
        raise FuzzError(
            f"{context} accept case cannot declare expected_mode/expected_class",
            "invalid-manifest",
        )
    if expect == "reject":
        if not expected_mode or not expected_class:
            raise FuzzError(
                f"{context} reject case requires expected_mode and expected_class",
                "invalid-manifest",
            )
        if expected_mode not in actionable:
            raise FuzzError(f"{context}.expected_mode is not executable by the case", "invalid-manifest")
        if len(actionable) != 1:
            raise FuzzError(
                f"{context} reject case must have exactly one executable mode",
                "invalid-manifest",
            )
        if expected_class not in EXPECTED_COMPILE_REJECT_CLASSES:
            raise FuzzError(
                f"{context}.expected_class is not an admissible compile rejection",
                "invalid-manifest",
            )
    type_spec_value = optional_string(raw, "type_spec", context)
    reference_case = optional_string(raw, "reference_case", context)
    target = optional_string(raw, "target", context) or "scalar-rv64gc"
    qemu_vlen = optional_positive_integer(raw, "qemu_vlen", context)
    vector_policy = optional_string(raw, "vector_policy", context) or "none"
    validate_execution_target(target, qemu_vlen, vector_policy, modes, context)
    return ManifestCase(
        case_id=case_id,
        bucket=bucket,
        stage=lane,
        generator=generator,
        case=case_path,
        seed=seed,
        profile=profile,
        features=",".join(features),
        type_features=",".join(type_features),
        type_spec=manifest_relative_path(manifest, type_spec_value) if type_spec_value else None,
        type_spec_sha256="",
        reference_case=reference_case,
        target=target,
        qemu_vlen=qemu_vlen,
        vector_policy=vector_policy,
        modes=modes,
        expect=expect,
        expected_mode=expected_mode,
        expected_class=expected_class,
        options=string_array(raw, "options", context, unique=False),
    )


def read_manifest(path: Path) -> FuzzManifest:
    try:
        raw_bytes = path.read_bytes()
    except OSError as error:
        raise FuzzError(f"failed to read manifest {path}: {error}", "invalid-manifest") from error
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        raise FuzzError("manifest exceeds the 1 MiB input limit", "invalid-manifest")
    try:
        document = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=json_object)
    except UnicodeDecodeError as error:
        raise FuzzError("manifest is not valid UTF-8", "invalid-manifest") from error
    except DuplicateJsonField as error:
        raise FuzzError(f"manifest has duplicate JSON field: {error}", "invalid-manifest") from error
    except json.JSONDecodeError as error:
        raise FuzzError(f"failed to parse manifest JSON: {error}", "invalid-manifest") from error
    root = require_object(document, "manifest")
    reject_unknown_fields(root, TOP_LEVEL_MANIFEST_FIELDS, "manifest")
    schema_version = root.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != MANIFEST_SCHEMA_VERSION
    ):
        raise FuzzError(
            f"manifest.schema_version must be {MANIFEST_SCHEMA_VERSION}",
            "invalid-manifest",
        )
    lane = require_string(root, "lane", "manifest")
    if lane not in {"pr", "nightly", "weekly"}:
        raise FuzzError(f"manifest.lane is unsupported: {lane}", "invalid-manifest")
    requirements = parse_manifest_requirements(root.get("requirements"))
    raw_cases = root.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise FuzzError("manifest.cases must be a non-empty array", "invalid-manifest")
    declared_buckets = frozenset(bucket.name for bucket in requirements.buckets)
    cases = tuple(
        parse_manifest_case(
            raw_case,
            manifest=path,
            lane=lane,
            index=index,
            declared_buckets=declared_buckets,
        )
        for index, raw_case in enumerate(raw_cases)
    )
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise FuzzError("manifest case ids must be unique", "invalid-manifest")
    if len(cases) < requirements.minimum_cases:
        raise FuzzError(
            "manifest case population is below requirements.minimum_cases",
            "invalid-manifest",
        )
    if requirements.minimum_executed > len(cases):
        raise FuzzError(
            "manifest requirements.minimum_executed exceeds its case population",
            "invalid-manifest",
        )
    for requirement in requirements.buckets:
        population = sum(case.bucket == requirement.name for case in cases)
        if requirement.minimum_executed > population:
            raise FuzzError(
                f"bucket {requirement.name} minimum exceeds its case population",
                "invalid-manifest",
            )
    return FuzzManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        lane=lane,
        requirements=requirements,
        cases=cases,
    )


def read_toolchain_policy(path: Path) -> ToolchainPolicy:
    failure_class = "invalid-toolchain-policy"
    try:
        raw_bytes = path.read_bytes()
    except OSError as error:
        raise FuzzError(f"failed to read toolchain policy {path}: {error}", failure_class) from error
    if len(raw_bytes) > MAX_TOOLCHAIN_POLICY_BYTES:
        raise FuzzError("toolchain policy exceeds the 64 KiB input limit", failure_class)
    try:
        document = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=json_object)
    except UnicodeDecodeError as error:
        raise FuzzError("toolchain policy is not valid UTF-8", failure_class) from error
    except DuplicateJsonField as error:
        raise FuzzError(f"toolchain policy has duplicate JSON field: {error}", failure_class) from error
    except json.JSONDecodeError as error:
        raise FuzzError(f"failed to parse toolchain policy JSON: {error}", failure_class) from error
    if not isinstance(document, dict):
        raise FuzzError("toolchain policy must be a JSON object", failure_class)
    unknown = sorted(set(document) - TOOLCHAIN_POLICY_FIELDS)
    if unknown:
        raise FuzzError(
            f"toolchain policy has unknown field(s): {', '.join(unknown)}",
            failure_class,
        )
    schema_version = document.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != TOOLCHAIN_POLICY_SCHEMA_VERSION
    ):
        raise FuzzError(
            f"toolchain policy schema_version must be {TOOLCHAIN_POLICY_SCHEMA_VERSION}",
            failure_class,
        )
    tools = document.get("tools")
    if not isinstance(tools, dict):
        raise FuzzError("toolchain policy tools must be a JSON object", failure_class)
    missing_tools = sorted(set(TOOL_CONFIGURATION) - set(tools))
    unknown_tools = sorted(set(tools) - set(TOOL_CONFIGURATION))
    if missing_tools or unknown_tools:
        details = []
        if missing_tools:
            details.append(f"missing {', '.join(missing_tools)}")
        if unknown_tools:
            details.append(f"unknown {', '.join(unknown_tools)}")
        raise FuzzError(f"toolchain policy tool set mismatch: {'; '.join(details)}", failure_class)
    patterns = {}
    for name in sorted(tools):
        context = f"toolchain policy tools.{name}"
        tool = tools[name]
        if not isinstance(tool, dict):
            raise FuzzError(f"{context} must be a JSON object", failure_class)
        unknown_fields = sorted(set(tool) - TOOL_POLICY_FIELDS)
        if unknown_fields:
            raise FuzzError(
                f"{context} has unknown field(s): {', '.join(unknown_fields)}",
                failure_class,
            )
        pattern = tool.get("version_regex")
        if not isinstance(pattern, str) or not pattern or len(pattern) > 512:
            raise FuzzError(f"{context}.version_regex must be 1..512 characters", failure_class)
        try:
            re.compile(pattern)
        except re.error as error:
            raise FuzzError(f"{context}.version_regex is invalid: {error}", failure_class) from error
        patterns[name] = pattern
    return ToolchainPolicy(
        path=path,
        schema_version=TOOLCHAIN_POLICY_SCHEMA_VERSION,
        version_patterns=patterns,
    )


def required_tools_for(manifest: FuzzManifest) -> frozenset[str]:
    required = set()
    for case in manifest.cases:
        if set(case.modes) & {"run", "o1-equivalence", "differential"}:
            required.update({"riscv64-linux-gnu-gcc", "qemu-riscv64"})
        if "differential" in case.modes:
            required.add("clang")
        if case.generator in {"csmith", "yarpgen"}:
            required.add(case.generator)
        if "reduce" in case.modes:
            required.add("creduce")
    return frozenset(required)


def collect_tool_identities() -> dict[str, ToolIdentity]:
    identities = {}
    for name in TOOL_CONFIGURATION:
        path = resolve_tool(name)
        identities[name] = ToolIdentity(
            path=path,
            version=tool_version(path) if path else "missing",
            sha256=sha256_file(Path(path)) if path else "missing",
        )
    return identities


def validate_toolchain_policy(
    policy: ToolchainPolicy,
    required: frozenset[str],
    identities: dict[str, ToolIdentity],
) -> tuple[dict[str, object], tuple[str, ...]]:
    checks = {}
    errors = []
    missing = []
    for name in sorted(TOOL_CONFIGURATION):
        identity = identities[name]
        version_matches = (
            bool(re.fullmatch(policy.version_patterns[name], identity.version))
            if identity.path is not None
            else None
        )
        is_required = name in required
        if is_required and identity.path is None:
            missing.append(name)
        elif is_required and not version_matches:
            errors.append(
                f"{name} version {identity.version!r} does not match "
                f"{policy.version_patterns[name]!r}"
            )
        checks[name] = {
            "required": is_required,
            "path": identity.path or "missing",
            "version": identity.version,
            "sha256": identity.sha256,
            "version_matches": version_matches,
        }
    if errors:
        status = "version-mismatch"
    elif missing:
        status = "required-tool-missing"
    else:
        status = "pass"
    document = {
        "schema_version": TOOLCHAIN_POLICY_SCHEMA_VERSION,
        "status": status,
        "policy": display_path(policy.path),
        "policy_sha256": sha256_file(policy.path),
        "required_tools": sorted(required),
        "missing_required_tools": missing,
        "tools": checks,
    }
    return document, tuple(errors)


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    stdout: Path,
    stderr: Path,
    timeout: float,
    stdin: Path | None = None,
) -> CommandResult:
    with stdout.open("wb") as out, stderr.open("wb") as err:
        try:
            input_handle = stdin.open("rb") if stdin is not None else subprocess.DEVNULL
            try:
                completed = subprocess.run(
                    list(argv),
                    cwd=cwd,
                    stdin=input_handle,
                    stdout=out,
                    stderr=err,
                    timeout=timeout,
                    check=False,
                )
            finally:
                if stdin is not None:
                    input_handle.close()
        except subprocess.TimeoutExpired:
            stderr.write_text(f"timeout after {timeout:.3f}s: {shlex.join(argv)}\n", encoding="utf-8")
            return CommandResult("FAIL", "timeout", None, True)
    if completed.returncode == 0:
        return CommandResult("PASS", "none", completed.returncode, False)
    stderr_text = stderr.read_text(encoding="utf-8", errors="replace")
    stderr_lower = stderr_text.lower()
    if (
        completed.returncode < 0
        or "panicked" in stderr_text
        or "compiler thread panicked" in stderr_text
        or "Traceback (most recent call last)" in stderr_text
    ):
        failure_class = "compiler-crash"
    elif "verification failed" in stderr_lower or "verifier" in stderr_lower:
        failure_class = "verifier-fail"
    elif any(
        marker in stderr_lower
        for marker in (
            "failed to read type spec",
            "failed to parse type spec",
            "failed to validate type spec",
        )
    ):
        failure_class = "invalid-type-spec"
    elif (
        "vector lowering required but no legal vector plan was produced" in stderr_lower
        or "vector lowering required but no candidates were emitted" in stderr_lower
    ):
        failure_class = "no-vector-plan"
    elif (
        "CommonC language profile" in stderr_text
        or "requires --language-profile" in stderr_text
        or "requires CommonC feature" in stderr_text
        or "requires --language-profile common-c" in stderr_text
        or "require the CommonC language profile" in stderr_text
        or "require type feature" in stderr_text
        or "cannot be lowered to the legacy scalar/array HIR" in stderr_text
    ):
        failure_class = "unsupported-syntax"
    elif (
        "duplicate case value" in stderr_text
        or "duplicate default" in stderr_text
        or "integer constant expression" in stderr_text
        or "division by zero" in stderr_text
    ):
        failure_class = "invalid-source"
    else:
        failure_class = "compile-fail"
    return CommandResult("FAIL", failure_class, completed.returncode, False)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def append_summary(summary: Path, row: dict[str, str]) -> None:
    with summary.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, delimiter="\t")
        writer.writerow(row)


def compiler_args_for(
    case: ManifestCase,
    mode: str,
    source: Path,
    output: Path,
    optimize: bool,
    *,
    force_require_vector: bool = False,
) -> list[str]:
    if mode == "hir":
        emit = "--emit-hir"
    elif mode == "mir":
        emit = "--emit-mir"
    elif mode == "ssa":
        emit = "--emit-ssa"
    elif mode == "lir":
        emit = "--emit-lir"
    elif mode in {"asm", "run"}:
        emit = "-S"
    else:
        raise FuzzError(f"internal error: unsupported compiler mode {mode}")
    args = [str(source), emit, "-o", str(output)]
    if optimize:
        args.append("-O1")
    if case.profile == "common-c":
        args.extend(["--language-profile", "common-c"])
    elif case.profile != "sysy2022":
        raise FuzzError(f"unsupported profile in manifest: {case.profile}")
    if case.features:
        args.extend(["--common-c-features", case.features])
    if case.type_features:
        args.extend(["--type-features", case.type_features])
    if case.type_spec is not None:
        args.extend(["--type-spec", str(case.type_spec)])
    if case.target != "scalar-rv64gc":
        args.extend(["--target", case.target])
    if optimize and (case.vector_policy == "required" or force_require_vector):
        args.append("--require-vector")
    if "verify-each" in case.modes:
        args.append("--verify-each")
    return args


def execution_march(case: ManifestCase) -> str:
    return "rv64gc" if case.target == "scalar-rv64gc" else "rv64gcv"


def execution_qemu_args(case: ManifestCase, qemu: str, elf: Path) -> list[str]:
    args = [qemu]
    if case.qemu_vlen is not None:
        args.extend(["-cpu", f"rv64,v=true,vlen={case.qemu_vlen},elen=64"])
    args.extend(["-L", os.environ.get("RISCV_SYSROOT", "/usr/riscv64-linux-gnu"), str(elf)])
    return args


def runtime_tools() -> tuple[str | None, str | None]:
    return resolve_tool("riscv64-linux-gnu-gcc"), resolve_tool("qemu-riscv64")


def validate_completion_record(artifact: Path, name: str) -> CommandResult:
    stdout = artifact / f"{name}.stdout"
    stderr = artifact / f"{name}.stderr"
    record = stdout.read_bytes()
    stderr_bytes = stderr.read_bytes()
    reason = ""
    if len(record) != COMPLETION_BYTES:
        reason = f"record length is {len(record)}, expected {COMPLETION_BYTES}"
    elif record[:8] != COMPLETION_MAGIC:
        reason = "completion magic mismatch"
    elif int.from_bytes(record[8:12], "little") != COMPLETION_VERSION:
        reason = "completion version mismatch"
    elif int.from_bytes(record[12:16], "little") != 0:
        reason = "completion flags are nonzero"
    elif record[32:40] != COMPLETION_MARKER:
        reason = "completion marker mismatch"
    else:
        value = int.from_bytes(record[16:24], "little")
        checksum = int.from_bytes(record[24:32], "little")
        if value >> 32:
            reason = "completion result padding is nonzero"
        elif checksum != value ^ COMPLETION_CHECKSUM_XOR:
            reason = "completion checksum mismatch"
    if not reason and stderr_bytes:
        reason = f"runtime wrote {len(stderr_bytes)} unexpected stderr byte(s)"
    if reason:
        write_text(artifact / f"{name}.completion-error.txt", reason + "\n")
        return CommandResult("FAIL", "invalid-completion", 0, False)
    unsigned_result = int.from_bytes(record[16:20], "little")
    signed_result = unsigned_result if unsigned_result < (1 << 31) else unsigned_result - (1 << 32)
    completion = {
        "schema_version": COMPLETION_VERSION,
        "result_i32": signed_result,
        "result_u32": unsigned_result,
        "record_sha256": hashlib.sha256(record).hexdigest(),
    }
    write_text(
        artifact / f"{name}.completion.json",
        json.dumps(completion, indent=2, sort_keys=True) + "\n",
    )
    return CommandResult("PASS", "none", 0, False)


def run_executable(argv: Sequence[str], artifact: Path, name: str, timeout: float) -> CommandResult:
    write_text(artifact / f"{name}.cmd", shlex.join(argv) + "\n")
    result = run_command(
        argv,
        cwd=artifact,
        stdout=artifact / f"{name}.stdout",
        stderr=artifact / f"{name}.stderr",
        timeout=timeout,
    )
    if result.status == "PASS":
        write_text(artifact / f"{name}.exit-status.txt", "0\n")
        return validate_completion_record(artifact, name)
    if result.timed_out:
        return result
    write_text(artifact / f"{name}.exit-status.txt", f"{result.returncode}\n")
    if result.failure_class == "compiler-crash":
        return CommandResult("FAIL", "runtime-crash", result.returncode, False)
    return CommandResult("FAIL", "runtime-nonzero", result.returncode, False)


def link_and_run(
    case: ManifestCase,
    asm: Path,
    artifact: Path,
    timeout: float,
) -> CommandResult:
    riscv_gcc, qemu = runtime_tools()
    if riscv_gcc is None or qemu is None:
        missing = "riscv64-linux-gnu-gcc" if riscv_gcc is None else "qemu-riscv64"
        write_text(artifact / "stderr.txt", f"missing runtime tool: {missing}\n")
        return CommandResult("SKIP", "missing-tool", None, False)
    elf = artifact / "program.elf"
    march = execution_march(case)
    mabi = "lp64d"
    link_argv = [
        riscv_gcc,
        f"-march={march}",
        f"-mabi={mabi}",
        "-nostdlib",
        "-nostartfiles",
        "-static",
        "-no-pie",
        "-Wl,-e,_start",
        "-Wl,--build-id=none",
        "-Wl,--no-relax",
        str(asm),
        str(RV64_COMPLETION_HARNESS),
        "-o",
        str(elf),
    ]
    write_text(artifact / "link.cmd", shlex.join(link_argv) + "\n")
    link = run_command(
        link_argv,
        cwd=ROOT,
        stdout=artifact / "link.stdout",
        stderr=artifact / "link.stderr",
        timeout=timeout,
    )
    if link.status != "PASS":
        failure_class = "timeout" if link.timed_out else "link-fail"
        return CommandResult("FAIL", failure_class, link.returncode, link.timed_out)
    run = run_executable(
        execution_qemu_args(case, qemu, elf),
        artifact,
        "program",
        timeout,
    )
    for source_name, target_name in [
        ("program.stdout", "stdout.txt"),
        ("program.stderr", "stderr.txt"),
        ("program.exit-status.txt", "exit-status.txt"),
        ("program.completion.json", "completion.json"),
        ("program.completion-error.txt", "completion-error.txt"),
        ("program.cmd", "run.cmd"),
    ]:
        source = artifact / source_name
        if source.exists():
            source.rename(artifact / target_name)
    return run


def compare_files(left: Path, right: Path, diff: Path) -> bool:
    left_bytes = left.read_bytes()
    right_bytes = right.read_bytes()
    if left_bytes == right_bytes:
        write_text(diff, "")
        return True
    common_length = min(len(left_bytes), len(right_bytes))
    first_difference = next(
        (index for index in range(common_length) if left_bytes[index] != right_bytes[index]),
        common_length,
    )
    window_start = max(0, first_difference - 8)
    window_end = first_difference + 9
    write_text(
        diff,
        "binary output mismatch\n"
        f"left={left} bytes={len(left_bytes)} sha256={hashlib.sha256(left_bytes).hexdigest()}\n"
        f"right={right} bytes={len(right_bytes)} sha256={hashlib.sha256(right_bytes).hexdigest()}\n"
        f"first_difference={first_difference}\n"
        f"left_hex={left_bytes[window_start:window_end].hex()}\n"
        f"right_hex={right_bytes[window_start:window_end].hex()}\n",
    )
    return False


def compare_runtime_outputs(left_dir: Path, right_dir: Path, diff: Path) -> bool:
    stdout_same = compare_files(left_dir / "stdout.txt", right_dir / "stdout.txt", diff)
    left_status = (left_dir / "exit-status.txt").read_text(encoding="utf-8")
    right_status = (right_dir / "exit-status.txt").read_text(encoding="utf-8")
    if left_status == right_status:
        return stdout_same
    with diff.open("a", encoding="utf-8") as handle:
        handle.write(
            f"\nexit status mismatch:\n--- {left_dir / 'exit-status.txt'}\n"
            f"+++ {right_dir / 'exit-status.txt'}\n-{left_status}+{right_status}"
        )
    return False


def compile_mode(
    compiler: Path,
    case: ManifestCase,
    source: Path,
    artifact: Path,
    mode: str,
    *,
    optimize: bool,
    timeout: float,
    force_require_vector: bool = False,
) -> CommandResult:
    suffix = "o1" if optimize else "o0"
    output_ext = "s" if mode in {"asm", "run"} else "out"
    output = artifact / f"{mode}.{suffix}.{output_ext}"
    stdout = artifact / f"{mode}.{suffix}.stdout"
    stderr = artifact / f"{mode}.{suffix}.stderr"
    argv = [
        str(compiler),
        *compiler_args_for(
            case,
            mode,
            source,
            output,
            optimize,
            force_require_vector=force_require_vector,
        ),
    ]
    write_text(artifact / f"{mode}.{suffix}.cmd", shlex.join(argv) + "\n")
    result = run_command(argv, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=timeout)
    if mode == "run" and result.status == "PASS":
        run_artifact = artifact / f"run.{suffix}"
        run_artifact.mkdir()
        shutil.copy2(output, run_artifact / "program.s")
        result = link_and_run(case, output, run_artifact, timeout)
    return result


def verify_expected_vector_fallback(
    compiler: Path,
    case: ManifestCase,
    source: Path,
    artifact: Path,
    timeout: float,
) -> CommandResult:
    probe = artifact / "vector-admission"
    probe.mkdir()
    result = compile_mode(
        compiler,
        case,
        source,
        probe,
        "asm",
        optimize=True,
        timeout=timeout,
        force_require_vector=True,
    )
    if result.status == "PASS":
        return CommandResult("FAIL", "unexpected-vectorization", result.returncode, False)
    if result.failure_class == "no-vector-plan":
        return CommandResult("PASS", "none", result.returncode, False)
    return result


def expected_result(case: ManifestCase, mode: str, result: CommandResult) -> tuple[str, str, str]:
    if case.expect == "reject":
        if (
            mode == case.expected_mode
            and result.status == "FAIL"
            and result.failure_class == case.expected_class
        ):
            return "PASS", result.failure_class, "expected-reject"
        if result.status == "FAIL":
            return "FAIL", result.failure_class, "unexpected-failure"
        if result.status == "SKIP":
            return "SKIP", result.failure_class, "skip"
        return "FAIL", "unexpected-accept", "unexpected-accept"
    if result.status == "FAIL":
        return "FAIL", result.failure_class, "unexpected-reject"
    if result.status == "SKIP":
        return "SKIP", result.failure_class, "skip"
    return result.status, result.failure_class, "expected-accept"


def run_pr_case(
    compiler: Path,
    case: ManifestCase,
    source: Path,
    artifact: Path,
    summary: Path,
    timeout: float,
    *,
    allow_skip: bool,
) -> CaseOutcome:
    shutil.copy2(source, artifact / "input.c")
    passed = True
    executed = True
    ran_mode = False
    if case.vector_policy == "fallback":
        ran_mode = True
        result = verify_expected_vector_fallback(compiler, case, source, artifact, timeout)
        append_summary(
            summary,
            row_for(
                case,
                "vector-admission",
                result.status,
                result.failure_class,
                artifact,
                "expected-accept" if result.status == "PASS" else "unexpected-reject",
            ),
        )
        if result.status != "PASS":
            passed = False
    runnable = [mode for mode in case.modes if mode in {"hir", "mir", "ssa", "lir", "asm", "run"}]
    for mode in runnable:
        ran_mode = True
        result = compile_mode(compiler, case, source, artifact, mode, optimize=False, timeout=timeout)
        status, failure_class, expectation = expected_result(case, mode, result)
        append_summary(
            summary,
            row_for(case, mode, status, failure_class, artifact, expectation),
        )
        if status == "FAIL" or (status == "SKIP" and not allow_skip):
            passed = False
        if status == "SKIP":
            executed = False

    if "differential" in case.modes:
        ran_mode = True
        bundle = SourceBundle(primary=source, sources=(source,), include_dirs=())
        result = run_differential(compiler, case, bundle, artifact, timeout)
        status, failure_class, expectation = expected_result(case, "differential", result)
        append_summary(
            summary,
            row_for(case, "differential", status, failure_class, artifact, expectation),
        )
        if status == "FAIL" or (status == "SKIP" and not allow_skip):
            passed = False
        if status == "SKIP":
            executed = False

    if "o1-equivalence" in case.modes:
        ran_mode = True
        o0_dir = artifact / "equiv.o0"
        o1_dir = artifact / "equiv.o1"
        o0_dir.mkdir()
        o1_dir.mkdir()
        o0 = compile_mode(compiler, case, source, o0_dir, "run", optimize=False, timeout=timeout)
        o1 = compile_mode(compiler, case, source, o1_dir, "run", optimize=True, timeout=timeout)
        if o0.status == "PASS" and o1.status == "PASS":
            same_runtime = compare_runtime_outputs(o0_dir / "run.o0", o1_dir / "run.o1", artifact / "diff.txt")
            status = "PASS" if same_runtime else "FAIL"
            failure_class = "none" if status == "PASS" else "miscompile"
        elif o0.status == "SKIP" or o1.status == "SKIP":
            status = "SKIP"
            failure_class = "missing-tool"
        else:
            status = "FAIL"
            failure_class = o0.failure_class if o0.status == "FAIL" else o1.failure_class
        expectation = "expected-accept" if status == "PASS" else "skip" if status == "SKIP" else "unexpected-reject"
        append_summary(
            summary,
            row_for(case, "o1-equivalence", status, failure_class, artifact, expectation),
        )
        if status == "FAIL" or (status == "SKIP" and not allow_skip):
            passed = False
        if status == "SKIP":
            executed = False
    return CaseOutcome(passed=passed, executed=executed and ran_mode)


def row_for(
    case: ManifestCase,
    mode: str,
    status: str,
    failure_class: str,
    artifact: Path,
    expectation: str = "not-evaluated",
) -> dict[str, str]:
    return {
        "case_id": case.case_id,
        "bucket": case.bucket,
        "seed": case.seed,
        "generator": case.generator,
        "profile": case.profile,
        "features": case.features,
        "type_features": case.type_features,
        "type_spec": display_path(case.type_spec) if case.type_spec is not None else "",
        "type_spec_sha256": case.type_spec_sha256,
        "target": case.target,
        "qemu_vlen": str(case.qemu_vlen) if case.qemu_vlen is not None else "",
        "vector_policy": case.vector_policy,
        "expect": case.expect,
        "expected_mode": case.expected_mode,
        "expected_class": case.expected_class,
        "expectation": expectation,
        "mode": mode,
        "status": status,
        "class": failure_class,
        "artifact_dir": artifact.relative_to(ROOT).as_posix()
        if artifact.is_relative_to(ROOT)
        else str(artifact),
    }


def snapshot_case_configuration(case: ManifestCase, artifact: Path) -> ManifestCase:
    source_spec = case.type_spec
    metadata = [
        f"case_id={case.case_id}",
        f"bucket={case.bucket}",
        f"profile={case.profile}",
        f"common_c_features={case.features}",
        f"type_features={case.type_features}",
        f"target={case.target}",
        f"qemu_vlen={case.qemu_vlen if case.qemu_vlen is not None else ''}",
        f"vector_policy={case.vector_policy}",
        f"expect={case.expect}",
        f"expected_mode={case.expected_mode}",
        f"expected_class={case.expected_class}",
        f"modes={','.join(case.modes)}",
        f"reference_case={case.reference_case}",
    ]
    if source_spec is None:
        metadata.extend(["type_spec_source=", "type_spec_artifact=", "type_spec_sha256="])
        write_text(artifact / "case-metadata.txt", "\n".join(metadata) + "\n")
        return case

    metadata.append(f"type_spec_source={display_path(source_spec)}")
    if not source_spec.is_file():
        metadata.extend(["type_spec_artifact=", "type_spec_sha256=missing"])
        write_text(artifact / "case-metadata.txt", "\n".join(metadata) + "\n")
        raise FuzzError(
            f"type spec does not exist: {source_spec}",
            failure_class="missing-type-spec",
        )

    snapshot = artifact / "type-spec.json"
    if source_spec.resolve() != snapshot.resolve():
        shutil.copy2(source_spec, snapshot)
    digest = sha256_file(snapshot)
    metadata.extend(
        [
            f"type_spec_artifact={display_path(snapshot)}",
            f"type_spec_sha256={digest}",
        ]
    )
    write_text(artifact / "case-metadata.txt", "\n".join(metadata) + "\n")
    return replace(case, type_spec=snapshot.resolve(), type_spec_sha256=digest)


def csmith_include_dir() -> Path | None:
    if "CSMITH_INCLUDE" in os.environ:
        candidates = [Path(os.environ["CSMITH_INCLUDE"])]
    elif "CSMITH_HOME" in os.environ:
        candidates = [Path(os.environ["CSMITH_HOME"]) / "include"]
    else:
        candidates = [
            Path("/usr/include/csmith"),
            Path("/usr/local/include/csmith"),
            Path("/usr/local/include"),
        ]
    for candidate in candidates:
        if (candidate / "csmith.h").is_file():
            return candidate
    return None


def yarpgen_bundle(gen_dir: Path) -> SourceBundle | None:
    c_sources = sorted(gen_dir.glob("*.c"))
    cxx_sources = sorted(gen_dir.glob("*.cpp"))
    sources = tuple(c_sources + cxx_sources)
    if not sources:
        return None
    driver_names = {"driver.c", "driver.cpp", "main.c", "main.cpp"}
    primary = next((source for source in sources if source.name in driver_names), sources[0])
    include_dirs = tuple(sorted({path.parent for path in gen_dir.glob("*.h")}))
    return SourceBundle(primary=primary, sources=sources, include_dirs=include_dirs)


def generate_case(case: ManifestCase, artifact: Path, timeout: float) -> tuple[SourceBundle | None, CommandResult]:
    if case.generator == "csmith":
        tool = resolve_tool("csmith")
        if tool is None:
            return None, CommandResult("SKIP", "missing-tool", None, False)
        output = artifact / "generated.c"
        argv = [tool, "--seed", case.seed, "--output", str(output), *case.options]
        write_text(artifact / "generator.cmd", shlex.join(argv) + "\n")
        result = run_command(
            argv,
            cwd=artifact,
            stdout=artifact / "generator.stdout",
            stderr=artifact / "generator.stderr",
            timeout=timeout,
        )
        if result.status != "PASS":
            return None, result
        include_dir = csmith_include_dir()
        if include_dir is None:
            write_text(artifact / "generator.stderr", "missing Csmith runtime include csmith.h\n")
            return None, CommandResult("SKIP", "missing-runtime", None, False)
        return SourceBundle(
            primary=output,
            sources=(output,),
            include_dirs=(include_dir,),
            runtime_include_required=True,
        ), result
    if case.generator == "yarpgen":
        tool = resolve_tool("yarpgen")
        if tool is None:
            return None, CommandResult("SKIP", "missing-tool", None, False)
        gen_dir = artifact / "yarpgen"
        gen_dir.mkdir()
        argv = [tool, "-o", str(gen_dir), "--seed", case.seed, *case.options]
        write_text(artifact / "generator.cmd", shlex.join(argv) + "\n")
        result = run_command(
            argv,
            cwd=artifact,
            stdout=artifact / "generator.stdout",
            stderr=artifact / "generator.stderr",
            timeout=timeout,
        )
        if result.status != "PASS":
            return None, result
        bundle = yarpgen_bundle(gen_dir)
        if bundle is None:
            write_text(artifact / "generator.stderr", "unsupported YARPGen output: no C/C++ source files\n")
            return None, CommandResult("FAIL", "unsupported-generator-version", 1, False)
        write_text(
            artifact / "yarpgen-sources.txt",
            "\n".join(str(source) for source in bundle.sources) + "\n",
        )
        return bundle, CommandResult("PASS", "none", 0, False)
    if case.generator in {"corpus", "manual"}:
        source = repo_source_path(case.case or case.seed)
        return SourceBundle(primary=source, sources=(source,), include_dirs=()), CommandResult("PASS", "none", 0, False)
    raise FuzzError(f"unsupported generator: {case.generator}")


def target_reference(
    case: ManifestCase,
    bundle: SourceBundle,
    artifact: Path,
    compiler_name: str,
    *,
    optimize: bool,
    sanitize: bool,
    timeout: float,
) -> CommandResult:
    tool_name = "riscv64-linux-gnu-gcc" if compiler_name == "gcc" else "clang"
    tool = resolve_tool(tool_name)
    if tool is None:
        return CommandResult("SKIP", "missing-tool", None, False)
    asm = artifact / "reference.s"
    include_args = []
    for include_dir in bundle.include_dirs:
        include_args.extend(["-I", str(include_dir)])
    if bundle.runtime_include_required and not any((path / "csmith.h").is_file() for path in bundle.include_dirs):
        write_text(artifact / "compile.stderr", "missing Csmith runtime include csmith.h\n")
        return CommandResult("SKIP", "missing-runtime", None, False)
    source_args = [str(source) for source in bundle.sources]
    march = "rv64gc"
    mabi = "lp64d"
    target_args = []
    if compiler_name == "clang":
        target_args = [
            "--target=riscv64-linux-gnu",
            f"--sysroot={os.environ.get('RISCV_SYSROOT', '/usr/riscv64-linux-gnu')}",
            "--gcc-toolchain=/usr",
            "-fno-addrsig",
        ]
    sanitizer_args = list(REFERENCE_SANITIZER_FLAGS[compiler_name]) if sanitize else []
    argv = [
        tool,
        *target_args,
        "-std=c11",
        "-w",
        "-S",
        "-O2" if optimize else "-O0",
        f"-march={march}",
        f"-mabi={mabi}",
        "-mno-relax",
        "-msmall-data-limit=0",
        "-fno-stack-protector",
        "-fno-pic",
        "-fno-pie",
        *sanitizer_args,
        *include_args,
        *source_args,
        "-o",
        str(asm),
    ]
    write_text(artifact / "compile.cmd", shlex.join(argv) + "\n")
    compile_result = run_command(
        argv,
        cwd=artifact,
        stdout=artifact / "compile.stdout",
        stderr=artifact / "compile.stderr",
        timeout=timeout,
    )
    if compile_result.status != "PASS":
        failure_class = "oracle-timeout" if compile_result.timed_out else "oracle-reject"
        return CommandResult("SKIP", failure_class, compile_result.returncode, compile_result.timed_out)
    result = link_and_run(case, asm, artifact, timeout)
    if result.status == "FAIL":
        if result.timed_out:
            failure_class = "oracle-timeout"
        elif sanitize and result.failure_class in {"runtime-crash", "runtime-nonzero"}:
            failure_class = "oracle-undefined-behavior"
        else:
            failure_class = "oracle-runtime-fail"
        return CommandResult("SKIP", failure_class, result.returncode, result.timed_out)
    return result


def run_differential(
    compiler: Path,
    case: ManifestCase,
    bundle: SourceBundle,
    artifact: Path,
    timeout: float,
) -> CommandResult:
    if not starlight_accepts_bundle(bundle):
        write_text(
            artifact / "unsupported-generator-shape.txt",
            "StarLight CLI accepts one self-contained source file; generated bundle requires helper files or include paths\n",
        )
        return CommandResult("SKIP", "unsupported-generator-shape", None, False)
    reference_bundle = bundle
    if case.reference_case:
        reference_source = repo_path(case.reference_case)
        if not reference_source.is_file():
            raise FuzzError(
                f"reference source does not exist: {reference_source}",
                failure_class="missing-reference-source",
            )
        reference_snapshot = artifact / "reference.c"
        shutil.copy2(reference_source, reference_snapshot)
        reference_bundle = SourceBundle(
            primary=reference_snapshot,
            sources=(reference_snapshot,),
            include_dirs=(),
        )
        write_text(
            artifact / "reference-policy.txt",
            "target compilers use the explicitly supplied, ordinary-C equivalent source\n"
            f"source={display_path(reference_source)}\n"
            f"sha256={sha256_file(reference_snapshot)}\n",
        )
    elif case.type_spec is not None:
        write_text(
            artifact / "reference-policy.txt",
            "skipped: configured aliases are not C declarations; no equivalent ordinary-C reference_case was supplied\n",
        )
        return CommandResult("SKIP", "configured-source-no-reference", None, False)
    if not case.reference_case:
        write_text(
            artifact / "reference-policy.txt",
            "RISC-V GCC and Clang compile the same source at O0 and O2 under RV64GC LP64D\n",
        )
    for compiler_name, optimize in REFERENCE_MATRIX:
        label = f"sanitizer-{compiler_name}-{'o2' if optimize else 'o0'}"
        sanitizer_dir = artifact / label
        sanitizer_dir.mkdir()
        result = target_reference(
            case,
            reference_bundle,
            sanitizer_dir,
            compiler_name,
            optimize=optimize,
            sanitize=True,
            timeout=timeout,
        )
        if result.status != "PASS":
            return result
    references = []
    for compiler_name, optimize in REFERENCE_MATRIX:
        label = f"{compiler_name}-{'o2' if optimize else 'o0'}"
        reference_dir = artifact / label
        reference_dir.mkdir()
        result = target_reference(
            case,
            reference_bundle,
            reference_dir,
            compiler_name,
            optimize=optimize,
            sanitize=False,
            timeout=timeout,
        )
        if result.status != "PASS":
            return result
        references.append((label, reference_dir))
    baseline_label, baseline_dir = references[0]
    for label, reference_dir in references[1:]:
        if not compare_runtime_outputs(
            baseline_dir,
            reference_dir,
            artifact / f"reference-{baseline_label}-vs-{label}.diff",
        ):
            return CommandResult("SKIP", "oracle-inconclusive", None, False)

    starlight_runs = []
    for optimize in [False, True]:
        label = "starlight-o1" if optimize else "starlight-o0"
        starlight_dir = artifact / label
        starlight_dir.mkdir()
        result = compile_mode(
            compiler,
            case,
            bundle.primary,
            starlight_dir,
            "run",
            optimize=optimize,
            timeout=timeout,
        )
        if result.status != "PASS":
            return result
        starlight_runs.append((label, starlight_dir / ("run.o1" if optimize else "run.o0")))
    if not compare_runtime_outputs(
        starlight_runs[0][1],
        starlight_runs[1][1],
        artifact / "starlight-o0-vs-o1.diff",
    ):
        return CommandResult("FAIL", "miscompile", 1, False)
    for label, starlight_dir in starlight_runs:
        if not compare_runtime_outputs(
            baseline_dir,
            starlight_dir,
            artifact / f"reference-{baseline_label}-vs-{label}.diff",
        ):
            return CommandResult("FAIL", "miscompile", 1, False)
    return CommandResult("PASS", "none", 0, False)


def run_nightly_or_weekly(
    compiler: Path,
    case: ManifestCase,
    artifact: Path,
    summary: Path,
    timeout: float,
    *,
    reduce_failures: bool,
    allow_skip: bool,
) -> CaseOutcome:
    bundle, generation = generate_case(case, artifact, timeout)
    if generation.status == "SKIP":
        append_summary(summary, row_for(case, "generate", "SKIP", generation.failure_class, artifact))
        return CaseOutcome(passed=allow_skip, executed=False)
    if generation.status != "PASS" or bundle is None:
        append_summary(summary, row_for(case, "generate", "FAIL", generation.failure_class, artifact))
        return CaseOutcome(passed=False, executed=False)
    shutil.copy2(bundle.primary, artifact / "input.c")

    is_reducer_smoke = "reducer-smoke" in case.modes

    if "differential" in case.modes:
        result = run_differential(compiler, case, bundle, artifact, timeout)
        mode = "differential"
    else:
        result = compile_mode(compiler, case, bundle.primary, artifact, "hir", optimize=False, timeout=timeout)
        mode = "hir"
    if (
        mode == "differential"
        and result.status == "SKIP"
        and result.failure_class == "unsupported-generator-shape"
        and case.expect == "accept"
        and case.generator in {"csmith", "yarpgen"}
    ):
        append_summary(summary, row_for(case, mode, "FAIL", result.failure_class, artifact))
        return CaseOutcome(passed=False, executed=False)
    if is_reducer_smoke:
        if result.status != "FAIL":
            append_summary(summary, row_for(case, "reducer-smoke", "FAIL", "missing-trigger", artifact))
            return CaseOutcome(passed=False, executed=False)
        write_text(
            artifact / "reducer-smoke-trigger.txt",
            f"mode={mode}\nclass={result.failure_class}\n",
        )
        if reduce_failures and "reduce" in case.modes:
            reduce_result = run_reducer(compiler, case, bundle.primary, artifact, result.failure_class, timeout)
            if reduce_result.status == "PASS":
                append_summary(summary, row_for(case, "reducer-smoke", "PASS", result.failure_class, artifact))
                return CaseOutcome(passed=True, executed=True)
            append_summary(
                summary,
                row_for(case, "reducer-smoke", reduce_result.status, reduce_result.failure_class, artifact),
            )
            return CaseOutcome(
                passed=reduce_result.status == "SKIP" and allow_skip,
                executed=False,
            )
        append_summary(summary, row_for(case, "reducer-smoke", "FAIL", "reducer-disabled", artifact))
        return CaseOutcome(passed=False, executed=False)

    status, failure_class, expectation = expected_result(case, mode, result)
    append_summary(
        summary,
        row_for(case, mode, status, failure_class, artifact, expectation),
    )
    if status == "FAIL" and reduce_failures and "reduce" in case.modes:
        reduce_result = run_reducer(compiler, case, bundle.primary, artifact, failure_class, timeout)
        append_summary(summary, row_for(case, "reduce", reduce_result.status, reduce_result.failure_class, artifact))
    return CaseOutcome(
        passed=status == "PASS" or (status == "SKIP" and allow_skip),
        executed=status != "SKIP",
    )


def run_reducer(
    compiler: Path,
    case: ManifestCase,
    source: Path,
    artifact: Path,
    failure_class: str,
    timeout: float,
) -> CommandResult:
    creduce = resolve_tool("creduce")
    if creduce is None:
        write_text(artifact / "creduce.stderr", "missing C-Reduce executable\n")
        return CommandResult("SKIP", "missing-tool", None, False)
    reduced = artifact / "reduced.c"
    shutil.copy2(source, reduced)
    predicate = artifact / "predicate.sh"
    type_spec_argument = (
        '--type-spec "$script_dir/type-spec.json" ' if case.type_spec is not None else ""
    )
    reference_argument = (
        '--reference-case "$script_dir/reference.c" ' if case.reference_case else ""
    )
    qemu_vlen_argument = (
        f"--qemu-vlen {case.qemu_vlen} " if case.qemu_vlen is not None else ""
    )
    predicate.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "script_dir=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\n"
        f"input=${{1:-{shlex.quote(reduced.name)}}}\n"
        f"exec {shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'scripts' / 'fuzz-runner.py'))} "
        f"predicate --failure-class {shlex.quote(failure_class)} "
        f"--profile {shlex.quote(case.profile)} "
        f"--features {shlex.quote(case.features)} "
        f"--type-features {shlex.quote(case.type_features)} "
        f"--target {shlex.quote(case.target)} "
        f"--vector-policy {shlex.quote(case.vector_policy)} "
        f"{qemu_vlen_argument}"
        f"{type_spec_argument}"
        f"{reference_argument}"
        f"--compiler {shlex.quote(str(compiler.resolve()))} "
        f"--timeout {timeout} "
        "--input \"$input\"\n",
        encoding="utf-8",
    )
    predicate.chmod(0o755)
    write_text(artifact / "predicate.txt", predicate.read_text(encoding="utf-8"))
    result = run_command(
        [creduce, str(predicate), str(reduced)],
        cwd=artifact,
        stdout=artifact / "creduce.stdout",
        stderr=artifact / "creduce.stderr",
        timeout=timeout * 30,
    )
    if result.status == "PASS":
        return CommandResult("PASS", "none", 0, False)
    return result


def write_coverage(
    out_root: Path,
    manifest: FuzzManifest,
    outcomes: Sequence[CaseOutcome],
) -> bool:
    executed_total = sum(outcome.executed for outcome in outcomes)
    bucket_rows = []
    requirements_met = executed_total >= manifest.requirements.minimum_executed
    for requirement in manifest.requirements.buckets:
        matching = [
            outcome
            for case, outcome in zip(manifest.cases, outcomes, strict=True)
            if case.bucket == requirement.name
        ]
        executed = sum(outcome.executed for outcome in matching)
        met = executed >= requirement.minimum_executed
        requirements_met = requirements_met and met
        bucket_rows.append(
            {
                "name": requirement.name,
                "population": len(matching),
                "executed": executed,
                "minimum_executed": requirement.minimum_executed,
                "requirement_met": met,
            }
        )
    document = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "lane": manifest.lane,
        "population": len(manifest.cases),
        "minimum_cases": manifest.requirements.minimum_cases,
        "executed": executed_total,
        "minimum_executed": manifest.requirements.minimum_executed,
        "passed": sum(outcome.passed for outcome in outcomes),
        "requirements_met": requirements_met,
        "buckets": bucket_rows,
    }
    write_text(out_root / "coverage.json", json.dumps(document, indent=2, sort_keys=True) + "\n")
    return requirements_met


def write_toolchain(
    out_root: Path,
    compiler: Path,
    manifest: Path,
    fuzz_manifest: FuzzManifest,
    policy: ToolchainPolicy,
    identities: dict[str, ToolIdentity],
) -> None:
    lines = [
        f"git_head={git_value(['rev-parse', 'HEAD'])}",
        f"git_status_short={git_status_short()}",
        f"manifest={manifest.relative_to(ROOT).as_posix() if manifest.is_relative_to(ROOT) else manifest}",
        f"manifest_sha256={sha256_file(manifest)}",
        f"manifest_schema_version={fuzz_manifest.schema_version}",
        f"manifest_lane={fuzz_manifest.lane}",
        f"compiler_path={compiler}",
        f"compiler_sha256={sha256_file(compiler) if compiler.exists() else 'missing'}",
        f"python_version={sys.version.split()[0]}",
        f"toolchain_policy={display_path(policy.path)}",
        f"toolchain_policy_sha256={sha256_file(policy.path)}",
        f"toolchain_policy_schema_version={policy.schema_version}",
        "oracle_target=riscv64-linux-gnu",
        "oracle_march=rv64gc",
        "oracle_mabi=lp64d",
        f"oracle_sysroot={os.environ.get('RISCV_SYSROOT', '/usr/riscv64-linux-gnu')}",
        "oracle_reference_matrix=gcc:o0,gcc:o2,clang:o0,clang:o2",
        "oracle_sanitizer_matrix=gcc:o0:ubsan-trap,gcc:o2:ubsan-trap,clang:o0:ubsan-trap,clang:o2:ubsan-trap",
        f"completion_harness={display_path(RV64_COMPLETION_HARNESS)}",
        f"completion_harness_sha256={sha256_file(RV64_COMPLETION_HARNESS)}",
    ]
    lines.append(
        "candidate_targets=" + ",".join(sorted({case.target for case in fuzz_manifest.cases}))
    )
    lines.append(
        "candidate_qemu_vlens="
        + ",".join(
            str(vlen)
            for vlen in sorted(
                {case.qemu_vlen for case in fuzz_manifest.cases if case.qemu_vlen is not None}
            )
        )
    )
    type_specs = sorted(
        {case.type_spec for case in fuzz_manifest.cases if case.type_spec is not None},
        key=lambda path: str(path),
    )
    lines.append(f"type_spec_count={len(type_specs)}")
    for index, type_spec in enumerate(type_specs):
        lines.append(f"type_spec_{index}_path={display_path(type_spec)}")
        lines.append(
            f"type_spec_{index}_sha256={sha256_file(type_spec) if type_spec.is_file() else 'missing'}"
        )
    for name in TOOL_CONFIGURATION:
        identity = identities[name]
        lines.append(f"{name}_path={identity.path or 'missing'}")
        lines.append(f"{name}_sha256={identity.sha256}")
        lines.append(f"{name}_version={identity.version}")
    write_text(out_root / "toolchain.txt", "\n".join(lines) + "\n")


def git_value(args: Sequence[str]) -> str:
    if args == ["rev-parse", "HEAD"]:
        override = os.environ.get("STARLIGHT_GIT_HEAD")
        if override is not None:
            if len(override) == 40 and all(character in "0123456789abcdef" for character in override):
                return override
            return "unknown"
    completed = run_git(args)
    if completed is None:
        return "unknown"
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def git_status_short() -> str:
    override = os.environ.get("STARLIGHT_GIT_STATUS_SHORT")
    if override is not None:
        return override if override in {"clean", "dirty"} else "unknown"
    completed = run_git(["status", "--short"])
    if completed is None or completed.returncode != 0:
        return "unknown"
    return "dirty" if completed.stdout.strip() else "clean"


def run_git(args: Sequence[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    except OSError as error:
        print(f"warning: unable to execute Git for fuzz metadata: {error}", file=sys.stderr)
        return None


def ensure_compiler(compiler_arg: str | None) -> Path:
    if compiler_arg:
        compiler = repo_path(compiler_arg) if not Path(compiler_arg).is_absolute() else Path(compiler_arg)
        if not compiler.is_file():
            raise FuzzError(f"compiler does not exist: {compiler}")
        return compiler
    compiler = ROOT / "target" / "release" / "compiler"
    result = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--offline", "--quiet"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise FuzzError(f"failed to build compiler:\n{result.stderr}")
    return compiler


def run_manifest(args: argparse.Namespace) -> int:
    manifest = repo_path(args.manifest)
    fuzz_manifest = read_manifest(manifest)
    policy = read_toolchain_policy(repo_path(args.toolchain_policy))
    out_root = repo_path(args.out)
    refuse_existing_output(out_root)
    compiler = ensure_compiler(args.compiler)
    identities = collect_tool_identities()
    validation, policy_errors = validate_toolchain_policy(
        policy,
        required_tools_for(fuzz_manifest),
        identities,
    )
    write_toolchain(out_root, compiler, manifest, fuzz_manifest, policy, identities)
    write_text(
        out_root / "toolchain-validation.json",
        json.dumps(validation, indent=2, sort_keys=True) + "\n",
    )
    if policy_errors:
        raise FuzzError(
            "toolchain policy mismatch: " + "; ".join(policy_errors),
            "toolchain-version-mismatch",
        )
    summary = out_root / "summary.tsv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, delimiter="\t").writeheader()
    failed = 0
    outcomes = []
    for index, case in enumerate(fuzz_manifest.cases, start=1):
        artifact = out_root / f"{index:04d}-{case.generator}-{case.case_id}"
        artifact.mkdir()
        try:
            case = snapshot_case_configuration(case, artifact)
            if case.stage == "pr" and case.generator in {"corpus", "type-spec"}:
                source = repo_source_path(case.case)
                outcome = run_pr_case(
                    compiler,
                    case,
                    source,
                    artifact,
                    summary,
                    args.timeout,
                    allow_skip=args.allow_skip,
                )
            elif case.stage in {"nightly", "weekly"}:
                outcome = run_nightly_or_weekly(
                    compiler,
                    case,
                    artifact,
                    summary,
                    args.timeout,
                    reduce_failures=case.stage == "weekly",
                    allow_skip=args.allow_skip,
                )
            else:
                raise FuzzError(f"unsupported manifest case: stage={case.stage} generator={case.generator}")
        except FuzzError as error:
            write_text(artifact / "stderr.txt", f"{error}\n")
            append_summary(
                summary,
                row_for(case, "harness", "FAIL", error.failure_class, artifact),
            )
            outcome = CaseOutcome(passed=False, executed=False)
        outcomes.append(outcome)
        if not outcome.passed:
            failed += 1
    requirements_met = write_coverage(out_root, fuzz_manifest, outcomes)
    return 1 if failed or (not requirements_met and not args.allow_skip) else 0


def predicate(args: argparse.Namespace) -> int:
    source = Path(args.input).resolve()
    if not source.is_file():
        raise FuzzError(f"predicate input does not exist: {source}")
    artifact = Path(args.artifact) if args.artifact else Path(os.environ.get("TMPDIR", "/tmp")) / f"starlight-predicate-{os.getpid()}-{time.time_ns()}"
    artifact.mkdir(parents=True, exist_ok=True)
    type_spec = Path(args.type_spec).resolve() if args.type_spec else None
    case = ManifestCase(
        case_id="predicate",
        bucket="predicate",
        stage="predicate",
        generator="manual",
        case=str(source),
        seed="",
        profile=args.profile,
        features=args.features,
        type_features=args.type_features,
        type_spec=type_spec,
        type_spec_sha256="",
        reference_case=args.reference_case,
        target=args.target,
        qemu_vlen=args.qemu_vlen,
        vector_policy=args.vector_policy,
        modes=("run", "verify-each"),
        expect="accept",
        expected_mode="",
        expected_class="",
        options=(),
    )
    case = snapshot_case_configuration(case, artifact)
    compiler = ensure_compiler(args.compiler)
    shutil.copy2(source, artifact / "input.c")
    bundle = SourceBundle(primary=source, sources=(source,), include_dirs=())
    if args.failure_class == "miscompile":
        result = run_differential(compiler, case, bundle, artifact, args.timeout)
    else:
        result = compile_mode(compiler, case, source, artifact, "run", optimize=True, timeout=args.timeout)
    write_text(
        artifact / "predicate.txt",
        f"wanted={args.failure_class}\n"
        f"observed={result.failure_class}\n"
        f"status={result.status}\n"
        f"profile={case.profile}\n"
        f"common_c_features={case.features}\n"
        f"type_features={case.type_features}\n"
        f"type_spec={display_path(case.type_spec) if case.type_spec is not None else ''}\n"
        f"type_spec_sha256={case.type_spec_sha256}\n"
        f"reference_case={case.reference_case}\n"
        f"target={case.target}\n"
        f"qemu_vlen={case.qemu_vlen if case.qemu_vlen is not None else ''}\n"
        f"vector_policy={case.vector_policy}\n",
    )
    return 0 if result.failure_class == args.failure_class else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StarLight manifest-driven compiler fuzz runner")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a fuzz manifest")
    run.add_argument("--manifest", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--compiler")
    run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    run.add_argument(
        "--toolchain-policy",
        default=str(DEFAULT_TOOLCHAIN_POLICY),
        help="strict repository-local tool version policy",
    )
    run.add_argument(
        "--allow-skip",
        action="store_true",
        help="allow explicitly reported SKIP rows for local capability probing",
    )
    pred = sub.add_parser("predicate", help="run a stable reducer predicate")
    pred.add_argument("--input", required=True)
    pred.add_argument("--failure-class", required=True)
    pred.add_argument("--profile", default="common-c")
    pred.add_argument("--features", default="")
    pred.add_argument("--type-features", default="")
    pred.add_argument("--type-spec")
    pred.add_argument("--reference-case", default="")
    pred.add_argument("--target", default="scalar-rv64gc")
    pred.add_argument("--qemu-vlen", type=int)
    pred.add_argument("--vector-policy", default="none")
    pred.add_argument("--compiler")
    pred.add_argument("--artifact")
    pred.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_manifest(args)
        if args.command == "predicate":
            return predicate(args)
    except FuzzError as error:
        print(error, file=sys.stderr)
        return 2
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
