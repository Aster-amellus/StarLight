#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMEOUT = 20.0
PREFERRED_QEMU = Path("/usr/bin/qemu-riscv64")
PREFERRED_YARPGEN = Path("/home/aster/yarpgen/build/yarpgen")
EXPECTED_COMPILE_REJECT_CLASSES = frozenset(
    {
        "compile-fail",
        "invalid-source",
        "invalid-type-spec",
        "unsupported-syntax",
    }
)
SUMMARY_FIELDS = [
    "seed",
    "generator",
    "profile",
    "features",
    "type_features",
    "type_spec",
    "type_spec_sha256",
    "expect",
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
    modes: tuple[str, ...]
    expect: str
    options: tuple[str, ...]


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


TOOL_CONFIGURATION = {
    "gcc": ("HOST_GCC", None),
    "clang": ("HOST_CLANG", None),
    "riscv64-linux-gnu-gcc": ("RISCV_GCC", None),
    "qemu-riscv64": ("QEMU_RISCV64", PREFERRED_QEMU),
    "csmith": ("CSMITH", None),
    "yarpgen": ("YARPGEN", PREFERRED_YARPGEN),
    "creduce": ("CREDUCE", None),
}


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


def refuse_existing_output(path: Path) -> None:
    if path.exists():
        raise FuzzError(f"refusing to overwrite existing result directory: {path}")
    path.mkdir(parents=True)


def read_manifest(path: Path) -> list[ManifestCase]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = []
        for index, row in enumerate(reader, start=2):
            stage = row.get("stage", "").strip()
            generator = row.get("generator", "").strip()
            if not stage or not generator:
                raise FuzzError(f"invalid manifest row {index}: stage and generator are required")
            modes = tuple(
                item.strip()
                for item in row.get("modes", "").split(",")
                if item.strip()
            )
            if not modes:
                raise FuzzError(f"invalid manifest row {index}: modes are required")
            expect = (row.get("expect") or "accept").strip()
            if expect not in {"accept", "reject"}:
                raise FuzzError(
                    f"invalid manifest row {index}: expect must be 'accept' or 'reject'"
                )
            type_spec_value = (row.get("type_spec") or "").strip()
            options = tuple(shlex.split(row.get("options") or ""))
            rows.append(
                ManifestCase(
                    stage=stage,
                    generator=generator,
                    case=row.get("case", "").strip(),
                    seed=row.get("seed", "").strip(),
                    profile=row.get("profile", "sysy2022").strip() or "sysy2022",
                    features=row.get("features", "").strip(),
                    type_features=(row.get("type_features") or "").strip(),
                    type_spec=manifest_relative_path(path, type_spec_value)
                    if type_spec_value
                    else None,
                    type_spec_sha256="",
                    reference_case=(row.get("reference_case") or "").strip(),
                    modes=modes,
                    expect=expect,
                    options=options,
                )
            )
    if not rows:
        raise FuzzError("manifest contains no cases")
    return rows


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


def compiler_args_for(case: ManifestCase, mode: str, source: Path, output: Path, optimize: bool) -> list[str]:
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
    if "verify-each" in case.modes:
        args.append("--verify-each")
    return args


def runtime_tools() -> tuple[str | None, str | None]:
    return resolve_tool("riscv64-linux-gnu-gcc"), resolve_tool("qemu-riscv64")


def run_executable(argv: Sequence[str], artifact: Path, name: str, timeout: float) -> CommandResult:
    result = run_command(
        argv,
        cwd=artifact,
        stdout=artifact / f"{name}.stdout",
        stderr=artifact / f"{name}.stderr",
        timeout=timeout,
    )
    if result.status == "PASS":
        write_text(artifact / f"{name}.exit-status.txt", "0\n")
        return result
    if result.timed_out:
        return result
    write_text(artifact / f"{name}.exit-status.txt", f"{result.returncode}\n")
    if result.failure_class == "compiler-crash":
        return CommandResult("FAIL", "runtime-crash", result.returncode, False)
    return CommandResult("PASS", "none", result.returncode, False)


def link_and_run(asm: Path, artifact: Path, timeout: float) -> CommandResult:
    riscv_gcc, qemu = runtime_tools()
    if riscv_gcc is None or qemu is None:
        missing = "riscv64-linux-gnu-gcc" if riscv_gcc is None else "qemu-riscv64"
        write_text(artifact / "stderr.txt", f"missing runtime tool: {missing}\n")
        return CommandResult("SKIP", "missing-tool", None, False)
    elf = artifact / "program.elf"
    link = run_command(
        [riscv_gcc, str(asm), "-o", str(elf)],
        cwd=ROOT,
        stdout=artifact / "link.stdout",
        stderr=artifact / "link.stderr",
        timeout=timeout,
    )
    if link.status != "PASS":
        return CommandResult("FAIL", "link-fail", link.returncode, link.timed_out)
    run = run_executable(
        [qemu, "-L", os.environ.get("RISCV_SYSROOT", "/usr/riscv64-linux-gnu"), str(elf)],
        artifact,
        "program",
        timeout,
    )
    for source_name, target_name in [
        ("program.stdout", "stdout.txt"),
        ("program.stderr", "stderr.txt"),
        ("program.exit-status.txt", "exit-status.txt"),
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


def compare_host_outputs(
    left_dir: Path,
    left_name: str,
    right_dir: Path,
    right_name: str,
    diff: Path,
) -> bool:
    stdout_same = compare_files(left_dir / f"{left_name}.stdout", right_dir / f"{right_name}.stdout", diff)
    left_status = (left_dir / f"{left_name}.exit-status.txt").read_text(encoding="utf-8")
    right_status = (right_dir / f"{right_name}.exit-status.txt").read_text(encoding="utf-8")
    if left_status == right_status:
        return stdout_same
    with diff.open("a", encoding="utf-8") as handle:
        handle.write(f"\nexit status mismatch:\n--- {left_name}\n+++ {right_name}\n-{left_status}+{right_status}")
    return False


def compare_host_to_starlight(host_dir: Path, host_name: str, starlight_dir: Path, diff: Path) -> bool:
    stdout_same = compare_files(host_dir / f"{host_name}.stdout", starlight_dir / "stdout.txt", diff)
    host_status = (host_dir / f"{host_name}.exit-status.txt").read_text(encoding="utf-8")
    starlight_status = (starlight_dir / "exit-status.txt").read_text(encoding="utf-8")
    if host_status == starlight_status:
        return stdout_same
    with diff.open("a", encoding="utf-8") as handle:
        handle.write(f"\nexit status mismatch:\n--- {host_name}\n+++ starlight\n-{host_status}+{starlight_status}")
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
) -> CommandResult:
    suffix = "o1" if optimize else "o0"
    output_ext = "s" if mode in {"asm", "run"} else "out"
    output = artifact / f"{mode}.{suffix}.{output_ext}"
    stdout = artifact / f"{mode}.{suffix}.stdout"
    stderr = artifact / f"{mode}.{suffix}.stderr"
    argv = [str(compiler), *compiler_args_for(case, mode, source, output, optimize)]
    write_text(artifact / f"{mode}.{suffix}.cmd", shlex.join(argv) + "\n")
    result = run_command(argv, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=timeout)
    if mode == "run" and result.status == "PASS":
        run_artifact = artifact / f"run.{suffix}"
        run_artifact.mkdir()
        shutil.copy2(output, run_artifact / "program.s")
        result = link_and_run(output, run_artifact, timeout)
    return result


def expected_result(case: ManifestCase, result: CommandResult) -> tuple[str, str, str]:
    if case.expect == "reject":
        if result.status == "FAIL" and result.failure_class in EXPECTED_COMPILE_REJECT_CLASSES:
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
) -> bool:
    shutil.copy2(source, artifact / "input.c")
    passed = True
    runnable = [mode for mode in case.modes if mode in {"hir", "mir", "ssa", "lir", "asm", "run"}]
    for mode in runnable:
        result = compile_mode(compiler, case, source, artifact, mode, optimize=False, timeout=timeout)
        status, failure_class, expectation = expected_result(case, result)
        append_summary(
            summary,
            row_for(case, mode, status, failure_class, artifact, expectation),
        )
        if status == "FAIL" or (status == "SKIP" and not allow_skip):
            passed = False

    if "differential" in case.modes:
        bundle = SourceBundle(primary=source, sources=(source,), include_dirs=())
        result = run_differential(compiler, case, bundle, artifact, timeout)
        status, failure_class, expectation = expected_result(case, result)
        append_summary(
            summary,
            row_for(case, "differential", status, failure_class, artifact, expectation),
        )
        if status == "FAIL" or (status == "SKIP" and not allow_skip):
            passed = False

    if "o1-equivalence" in case.modes:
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
    return passed


def row_for(
    case: ManifestCase,
    mode: str,
    status: str,
    failure_class: str,
    artifact: Path,
    expectation: str = "not-evaluated",
) -> dict[str, str]:
    return {
        "seed": case.seed,
        "generator": case.generator,
        "profile": case.profile,
        "features": case.features,
        "type_features": case.type_features,
        "type_spec": display_path(case.type_spec) if case.type_spec is not None else "",
        "type_spec_sha256": case.type_spec_sha256,
        "expect": case.expect,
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
        f"profile={case.profile}",
        f"common_c_features={case.features}",
        f"type_features={case.type_features}",
        f"expect={case.expect}",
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
        source = repo_path(case.case or case.seed)
        return SourceBundle(primary=source, sources=(source,), include_dirs=()), CommandResult("PASS", "none", 0, False)
    raise FuzzError(f"unsupported generator: {case.generator}")


def host_reference(bundle: SourceBundle, artifact: Path, compiler_name: str, timeout: float) -> CommandResult:
    tool = resolve_tool(compiler_name)
    if tool is None:
        return CommandResult("SKIP", "missing-tool", None, False)
    exe = artifact / f"{compiler_name}.exe"
    include_args = []
    for include_dir in bundle.include_dirs:
        include_args.extend(["-I", str(include_dir)])
    if bundle.runtime_include_required and not any((path / "csmith.h").is_file() for path in bundle.include_dirs):
        write_text(artifact / f"{compiler_name}.compile.stderr", "missing Csmith runtime include csmith.h\n")
        return CommandResult("SKIP", "missing-runtime", None, False)
    source_args = [str(source) for source in bundle.sources]
    compile_result = run_command(
        [tool, "-std=c11", "-w", *include_args, *source_args, "-o", str(exe)],
        cwd=artifact,
        stdout=artifact / f"{compiler_name}.compile.stdout",
        stderr=artifact / f"{compiler_name}.compile.stderr",
        timeout=timeout,
    )
    if compile_result.status != "PASS":
        return CommandResult("FAIL", "invalid-ub-filter", compile_result.returncode, compile_result.timed_out)
    return run_executable([str(exe)], artifact, compiler_name, timeout)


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
            "host compilers use the explicitly supplied, ordinary-C equivalent source\n"
            f"source={display_path(reference_source)}\n"
            f"sha256={sha256_file(reference_snapshot)}\n",
        )
    elif case.type_spec is not None:
        write_text(
            artifact / "reference-policy.txt",
            "skipped: configured aliases are not C declarations; no equivalent ordinary-C reference_case was supplied\n",
        )
        return CommandResult("SKIP", "configured-source-no-reference", None, False)
    gcc_dir = artifact / "gcc"
    clang_dir = artifact / "clang"
    star_dir = artifact / "starlight"
    gcc_dir.mkdir()
    clang_dir.mkdir()
    star_dir.mkdir()
    gcc = host_reference(reference_bundle, gcc_dir, "gcc", timeout)
    clang = host_reference(reference_bundle, clang_dir, "clang", timeout)
    if gcc.status == "SKIP" or clang.status == "SKIP":
        failure_class = "missing-runtime" if "missing-runtime" in {gcc.failure_class, clang.failure_class} else "missing-tool"
        return CommandResult("SKIP", failure_class, None, False)
    if gcc.status == "FAIL" or clang.status == "FAIL":
        return CommandResult("FAIL", "invalid-ub-filter", None, False)
    if gcc.status == "PASS" and clang.status == "PASS":
        if not compare_host_outputs(gcc_dir, "gcc", clang_dir, "clang", artifact / "reference.diff"):
            return CommandResult("FAIL", "invalid-ub-filter", None, False)

    starlight = compile_mode(compiler, case, bundle.primary, star_dir, "run", optimize=True, timeout=timeout)
    if starlight.status != "PASS":
        return starlight
    reference_dir = gcc_dir if gcc.status == "PASS" else clang_dir
    reference_name = "gcc" if gcc.status == "PASS" else "clang"
    if not compare_host_to_starlight(reference_dir, reference_name, star_dir / "run.o1", artifact / "diff.txt"):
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
) -> bool:
    bundle, generation = generate_case(case, artifact, timeout)
    if generation.status == "SKIP":
        append_summary(summary, row_for(case, "generate", "SKIP", generation.failure_class, artifact))
        return allow_skip
    if generation.status != "PASS" or bundle is None:
        append_summary(summary, row_for(case, "generate", "FAIL", generation.failure_class, artifact))
        return False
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
        return False
    if is_reducer_smoke:
        if result.status != "FAIL":
            append_summary(summary, row_for(case, "reducer-smoke", "FAIL", "missing-trigger", artifact))
            return False
        write_text(
            artifact / "reducer-smoke-trigger.txt",
            f"mode={mode}\nclass={result.failure_class}\n",
        )
        if reduce_failures and "reduce" in case.modes:
            reduce_result = run_reducer(compiler, case, bundle.primary, artifact, result.failure_class, timeout)
            if reduce_result.status == "PASS":
                append_summary(summary, row_for(case, "reducer-smoke", "PASS", result.failure_class, artifact))
                return True
            append_summary(
                summary,
                row_for(case, "reducer-smoke", reduce_result.status, reduce_result.failure_class, artifact),
            )
            return reduce_result.status == "SKIP" and allow_skip
        append_summary(summary, row_for(case, "reducer-smoke", "FAIL", "reducer-disabled", artifact))
        return False

    status, failure_class, expectation = expected_result(case, result)
    append_summary(
        summary,
        row_for(case, mode, status, failure_class, artifact, expectation),
    )
    if status == "FAIL" and reduce_failures and "reduce" in case.modes:
        reduce_result = run_reducer(compiler, case, bundle.primary, artifact, failure_class, timeout)
        append_summary(summary, row_for(case, "reduce", reduce_result.status, reduce_result.failure_class, artifact))
    return status == "PASS" or (status == "SKIP" and allow_skip)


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


def write_toolchain(
    out_root: Path,
    compiler: Path,
    manifest: Path,
    cases: Sequence[ManifestCase],
) -> None:
    lines = [
        f"git_head={git_value(['rev-parse', 'HEAD'])}",
        f"git_status_short={git_status_short()}",
        f"manifest={manifest.relative_to(ROOT).as_posix() if manifest.is_relative_to(ROOT) else manifest}",
        f"manifest_sha256={sha256_file(manifest)}",
        f"compiler_path={compiler}",
        f"compiler_sha256={sha256_file(compiler) if compiler.exists() else 'missing'}",
        f"python_version={sys.version.split()[0]}",
    ]
    type_specs = sorted(
        {case.type_spec for case in cases if case.type_spec is not None},
        key=lambda path: str(path),
    )
    lines.append(f"type_spec_count={len(type_specs)}")
    for index, type_spec in enumerate(type_specs):
        lines.append(f"type_spec_{index}_path={display_path(type_spec)}")
        lines.append(
            f"type_spec_{index}_sha256={sha256_file(type_spec) if type_spec.is_file() else 'missing'}"
        )
    for name in TOOL_CONFIGURATION:
        path = resolve_tool(name)
        lines.append(f"{name}_path={path or 'missing'}")
        if path:
            lines.append(f"{name}_sha256={sha256_file(Path(path))}")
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
    if compiler.is_file():
        return compiler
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
    out_root = repo_path(args.out)
    refuse_existing_output(out_root)
    cases = read_manifest(manifest)
    compiler = ensure_compiler(args.compiler)
    write_toolchain(out_root, compiler, manifest, cases)
    summary = out_root / "summary.tsv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, delimiter="\t").writeheader()
    failed = 0
    for index, case in enumerate(cases, start=1):
        case_name = Path(case.case or case.seed or f"case-{index}").stem
        artifact = out_root / f"{index:04d}-{case.generator}-{case_name}"
        artifact.mkdir()
        try:
            case = snapshot_case_configuration(case, artifact)
            if case.stage == "pr" and case.generator in {"corpus", "type-spec"}:
                source = repo_path(case.case)
                ok = run_pr_case(
                    compiler,
                    case,
                    source,
                    artifact,
                    summary,
                    args.timeout,
                    allow_skip=args.allow_skip,
                )
            elif case.stage in {"nightly", "weekly"}:
                ok = run_nightly_or_weekly(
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
            ok = False
        if not ok:
            failed += 1
    return 1 if failed else 0


def predicate(args: argparse.Namespace) -> int:
    source = Path(args.input).resolve()
    if not source.is_file():
        raise FuzzError(f"predicate input does not exist: {source}")
    artifact = Path(args.artifact) if args.artifact else Path(os.environ.get("TMPDIR", "/tmp")) / f"starlight-predicate-{os.getpid()}-{time.time_ns()}"
    artifact.mkdir(parents=True, exist_ok=True)
    type_spec = Path(args.type_spec).resolve() if args.type_spec else None
    case = ManifestCase(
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
        modes=("run", "verify-each"),
        expect="accept",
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
        f"reference_case={case.reference_case}\n",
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
