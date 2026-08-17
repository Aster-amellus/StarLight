#!/usr/bin/env python3
"""Verify an externally mounted SysY corpus against a checked-in file lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import Any


class CorpusError(ValueError):
    pass


def strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CorpusError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def exact_fields(
    value: object,
    required: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CorpusError(f"{context} must be an object")
    keys = set(value)
    missing = sorted(required - keys)
    unknown = sorted(keys - required)
    if missing:
        raise CorpusError(f"{context} missing fields: {', '.join(missing)}")
    if unknown:
        raise CorpusError(f"{context} has unknown fields: {', '.join(unknown)}")
    return value


def require_nonnegative_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CorpusError(f"{context} must be a non-negative integer")
    return value


def require_sha256(value: object, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise CorpusError(f"{context} must be a lowercase SHA-256 digest")
    return value


def safe_relative_path(value: object, context: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise CorpusError(f"{context} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise CorpusError(f"{context} is not a safe relative path: {value}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def collect_suite_files(root: Path, suite_names: set[str]) -> set[str]:
    try:
        root_mode = root.lstat().st_mode
    except FileNotFoundError as error:
        raise CorpusError(f"missing corpus root: {root}") from error
    if not stat.S_ISDIR(root_mode) or root.is_symlink():
        raise CorpusError(f"corpus root is not a real directory: {root}")

    root_entries = {entry.name for entry in root.iterdir()}
    undeclared_entries = sorted(root_entries - suite_names)
    if undeclared_entries:
        raise CorpusError(f"undeclared corpus root entry: {undeclared_entries[0]}")

    files: set[str] = set()
    for suite_name in sorted(suite_names):
        suite_root = root / suite_name
        try:
            suite_mode = suite_root.lstat().st_mode
        except FileNotFoundError as error:
            raise CorpusError(f"missing suite directory: {suite_name}") from error
        if not stat.S_ISDIR(suite_mode) or suite_root.is_symlink():
            raise CorpusError(f"suite path is not a real directory: {suite_name}")

        for current, directories, names in os.walk(suite_root, followlinks=False):
            current_path = Path(current)
            for directory in directories:
                path = current_path / directory
                if path.is_symlink():
                    relative = path.relative_to(root).as_posix()
                    raise CorpusError(f"symlink is not allowed in corpus: {relative}")
            for name in names:
                path = current_path / name
                relative = path.relative_to(root).as_posix()
                mode = path.lstat().st_mode
                if not stat.S_ISREG(mode) or path.is_symlink():
                    raise CorpusError(f"non-regular file in corpus: {relative}")
                files.add(relative)
    return files


def verify_manifest(root: Path, manifest_path: Path, profile: str | None) -> dict[str, Any]:
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes, object_pairs_hook=strict_object)
    except (OSError, json.JSONDecodeError) as error:
        raise CorpusError(f"cannot read corpus manifest: {error}") from error

    manifest = exact_fields(
        manifest,
        {"schema_version", "corpus_id", "suites", "files"},
        "manifest",
    )
    if manifest["schema_version"] != 1:
        raise CorpusError(f"unsupported schema_version: {manifest['schema_version']}")
    corpus_id = manifest["corpus_id"]
    if not isinstance(corpus_id, str) or not corpus_id:
        raise CorpusError("manifest.corpus_id must be a non-empty string")

    suites_raw = manifest["suites"]
    if not isinstance(suites_raw, dict) or not suites_raw:
        raise CorpusError("manifest.suites must be a non-empty object")
    suites: dict[str, dict[str, int]] = {}
    suite_fields = {"source_count", "input_count", "output_count", "file_count", "bytes"}
    for raw_name, raw_spec in suites_raw.items():
        suite_path = safe_relative_path(raw_name, "suite name")
        if len(suite_path.parts) != 1:
            raise CorpusError(f"suite name must be one path component: {raw_name}")
        spec = exact_fields(raw_spec, suite_fields, f"suite {raw_name}")
        suites[raw_name] = {
            field: require_nonnegative_int(spec[field], f"suite {raw_name}.{field}")
            for field in sorted(suite_fields)
        }

    if profile == "official-200":
        expected_sources = {"functional": 100, "h_functional": 40, "performance": 60}
        if set(suites) != set(expected_sources):
            raise CorpusError("official-200 requires functional, h_functional, and performance")
        for suite_name, expected_count in expected_sources.items():
            if suites[suite_name]["source_count"] != expected_count:
                raise CorpusError(
                    f"official-200 requires {expected_count} sources in {suite_name}"
                )

    files_raw = manifest["files"]
    if not isinstance(files_raw, list) or not files_raw:
        raise CorpusError("manifest.files must be a non-empty array")
    locked_files: dict[str, tuple[int, str]] = {}
    for index, raw_entry in enumerate(files_raw):
        entry = exact_fields(raw_entry, {"path", "bytes", "sha256"}, f"files[{index}]")
        relative = safe_relative_path(entry["path"], f"files[{index}].path")
        if relative.parts[0] not in suites:
            raise CorpusError(f"file is outside declared suites: {relative.as_posix()}")
        relative_text = relative.as_posix()
        if relative_text in locked_files:
            raise CorpusError(f"duplicate locked path: {relative_text}")
        locked_files[relative_text] = (
            require_nonnegative_int(entry["bytes"], f"files[{index}].bytes"),
            require_sha256(entry["sha256"], f"files[{index}].sha256"),
        )

    actual_files = collect_suite_files(root, set(suites))
    locked_set = set(locked_files)
    missing = sorted(locked_set - actual_files)
    extra = sorted(actual_files - locked_set)
    if missing:
        raise CorpusError(f"missing corpus file: {missing[0]}")
    if extra:
        raise CorpusError(f"unlocked corpus file: {extra[0]}")

    observed: dict[str, dict[str, int]] = {
        name: {"source_count": 0, "input_count": 0, "output_count": 0, "file_count": 0, "bytes": 0}
        for name in suites
    }
    source_paths: set[str] = set()
    output_paths: set[str] = set()
    for relative_text in sorted(locked_files):
        expected_bytes, expected_hash = locked_files[relative_text]
        path = root.joinpath(*PurePosixPath(relative_text).parts)
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise CorpusError(
                f"size mismatch for {relative_text}: expected {expected_bytes}, got {actual_bytes}"
            )
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise CorpusError(
                f"hash mismatch for {relative_text}: expected {expected_hash}, got {actual_hash}"
            )

        suite_name = PurePosixPath(relative_text).parts[0]
        suffix = PurePosixPath(relative_text).suffix
        field = {".sy": "source_count", ".in": "input_count", ".out": "output_count"}.get(suffix)
        if field is None:
            raise CorpusError(f"unsupported corpus file extension: {relative_text}")
        observed[suite_name][field] += 1
        observed[suite_name]["file_count"] += 1
        observed[suite_name]["bytes"] += actual_bytes
        stem = str(PurePosixPath(relative_text).with_suffix(""))
        if suffix == ".sy":
            source_paths.add(stem)
        elif suffix == ".out":
            output_paths.add(stem)

    for suite_name, expected in suites.items():
        if observed[suite_name] != expected:
            raise CorpusError(
                f"suite metadata mismatch for {suite_name}: expected {expected}, got {observed[suite_name]}"
            )
    missing_outputs = sorted(source_paths - output_paths)
    if missing_outputs:
        raise CorpusError(f"source has no expected output: {missing_outputs[0]}.sy")

    source_count = sum(spec["source_count"] for spec in observed.values())
    if profile == "official-200" and source_count != 200:
        raise CorpusError(f"official-200 requires 200 total sources, got {source_count}")
    return {
        "status": "PASS",
        "corpus_id": corpus_id,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "file_count": len(locked_files),
        "source_count": source_count,
        "bytes": sum(spec["bytes"] for spec in observed.values()),
        "suites": observed,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--profile", choices=("official-200",))
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        report = verify_manifest(args.root, args.manifest, args.profile)
    except (CorpusError, OSError) as error:
        print(f"corpus verification failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
