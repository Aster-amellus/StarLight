#!/usr/bin/env python3
"""Create or verify immutable source/evidence manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEADER = ["record", "path", "kind", "mode", "size", "sha256"]
ROOT_RECORDS = {"ordinary-root", "include-ignored-root"}


class ManifestError(ValueError):
    """Manifest input or state is invalid."""


@dataclass(frozen=True)
class Entry:
    record: str
    path: str
    kind: str
    mode: str
    size: str
    sha256: str

    def fields(self) -> list[str]:
        return [self.record, self.path, self.kind, self.mode, self.size, self.sha256]


def display_path(path: Path) -> str:
    absolute = path.absolute()
    try:
        return absolute.relative_to(ROOT).as_posix()
    except ValueError:
        return str(absolute)


def storage_path(value: str) -> Path:
    path = Path(value)
    return ROOT / path if not path.is_absolute() else path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mode_string(mode: int, kind: str) -> str:
    if kind == "file":
        return "100755" if mode & 0o111 else "100644"
    if kind == "symlink":
        return "120000"
    if kind == "directory":
        return f"04{stat.S_IMODE(mode):04o}"
    return "000000"


def entry_for(path: Path) -> Entry:
    shown = display_path(path)
    if path.is_symlink():
        target = os.readlink(path)
        return Entry("entry", shown, "symlink", "120000", str(len(os.fsencode(target))), sha256_bytes(os.fsencode(target)))
    if not path.exists():
        return Entry("entry", shown, "missing", "000000", "0", sha256_bytes(b""))
    metadata = path.stat(follow_symlinks=False)
    if path.is_dir():
        return Entry("entry", shown, "directory", mode_string(metadata.st_mode, "directory"), "0", sha256_bytes(b""))
    if path.is_file():
        return Entry("entry", shown, "file", mode_string(metadata.st_mode, "file"), str(metadata.st_size), file_digest(path))
    return Entry("entry", shown, "other", f"{stat.S_IMODE(metadata.st_mode):06o}", str(metadata.st_size), sha256_bytes(b""))


def root_entry(path: Path, record: str) -> Entry:
    entry = entry_for(path.absolute())
    return Entry(record, entry.path, entry.kind, entry.mode, entry.size, entry.sha256)


def is_ignored(path: Path) -> bool:
    try:
        relative = path.absolute().relative_to(ROOT)
    except ValueError:
        return False
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative.as_posix()],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def ignore_rule(path: Path) -> tuple[str, str, str] | None:
    if not is_ignored(path):
        return None
    relative = path.absolute().relative_to(ROOT).as_posix()
    result = subprocess.run(
        ["git", "check-ignore", "-v", "--no-index", "--", relative],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or "\t" not in result.stdout:
        raise ManifestError(f"cannot identify ignore rule for explicit path {path}")
    source, _, _ = result.stdout.rstrip("\n").partition("\t")
    fields = source.rsplit(":", 2)
    if len(fields) != 3 or not all(fields):
        raise ManifestError(f"malformed git check-ignore provenance for {path}: {source!r}")
    return fields[0], fields[1], fields[2]


def tracked_deletions(root: Path) -> list[Path]:
    try:
        relative = root.absolute().relative_to(ROOT)
    except ValueError:
        return []
    result = subprocess.run(
        ["git", "ls-files", "--deleted", "--", relative.as_posix()],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ManifestError(f"git ls-files failed for {root}: {result.stderr.strip()}")
    return [ROOT / line for line in result.stdout.splitlines() if line]


def collect_path(
    root: Path,
    *,
    include_ignored: bool,
    excluded: set[Path],
    admitted_ignore_rule: tuple[str, str, str] | None = None,
) -> dict[str, Entry]:
    entries: dict[str, Entry] = {}
    absolute = root.absolute()
    if absolute in excluded:
        return entries
    if not absolute.exists() and not absolute.is_symlink():
        entry = entry_for(absolute)
        entries[entry.path] = entry
        return entries
    current_ignore_rule = ignore_rule(absolute)
    if (
        not include_ignored
        and current_ignore_rule is not None
        and current_ignore_rule != admitted_ignore_rule
    ):
        return entries

    entry = entry_for(absolute)
    entries[entry.path] = entry
    if absolute.is_dir() and not absolute.is_symlink():
        for child in sorted(absolute.iterdir(), key=lambda item: os.fsencode(item.name)):
            entries.update(
                collect_path(
                    child,
                    include_ignored=include_ignored,
                    excluded=excluded,
                    admitted_ignore_rule=admitted_ignore_rule,
                )
            )
        if not include_ignored:
            for missing in tracked_deletions(absolute):
                missing_entry = entry_for(missing)
                entries[missing_entry.path] = missing_entry
    return entries


def collect(
    ordinary: list[Path], ignored: list[Path], *, exclude: Path
) -> dict[tuple[str, str], Entry]:
    result: dict[tuple[str, str], Entry] = {}
    excluded = {exclude.absolute()}
    roots: list[tuple[str, Path, bool]] = [
        *(('ordinary-root', path, False) for path in ordinary),
        *(('include-ignored-root', path, True) for path in ignored),
    ]
    seen_roots: set[tuple[str, str]] = set()
    for record, path, include_ignored in roots:
        absolute = path.absolute()
        if include_ignored:
            try:
                absolute.relative_to(ROOT / "temp_result")
            except ValueError as error:
                raise ManifestError(
                    f"--include-ignored is restricted to an explicitly named temp_result evidence root: {path}"
                ) from error
        provenance = root_entry(absolute, record)
        root_key = (record, provenance.path)
        if root_key in seen_roots:
            raise ManifestError(f"duplicate {record} argument: {provenance.path}")
        seen_roots.add(root_key)
        result[root_key] = provenance
        for entry in collect_path(
            absolute,
            include_ignored=include_ignored,
            excluded=excluded,
            admitted_ignore_rule=None if include_ignored else ignore_rule(absolute),
        ).values():
            key = (entry.record, entry.path)
            previous = result.get(key)
            if previous is not None and previous != entry:
                raise ManifestError(f"overlapping roots disagree for {entry.path}")
            result[key] = entry
    return result


def write_manifest(output: Path, entries: dict[tuple[str, str], Entry]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = output.open("x", encoding="utf-8", newline="")
    except FileExistsError as error:
        raise ManifestError(f"refusing to overwrite existing manifest: {output}") from error
    with handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        for key in sorted(entries):
            writer.writerow(entries[key].fields())


def read_manifest(path: Path) -> dict[tuple[str, str], Entry]:
    if not path.is_file():
        raise ManifestError(f"missing manifest: {path}")
    entries: dict[tuple[str, str], Entry] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ManifestError(f"invalid manifest header in {path}")
        for line_number, row in enumerate(reader, 2):
            record = row["record"]
            shown = row["path"]
            key = (record, shown)
            if record not in {"entry", *ROOT_RECORDS} or not shown or key in entries:
                raise ManifestError(f"invalid/duplicate manifest record at {path}:{line_number}")
            entries[key] = Entry(*(row[field] for field in HEADER))
    if not any(record in ROOT_RECORDS for record, _ in entries):
        raise ManifestError(f"manifest has no create-time root provenance: {path}")
    return entries


def verify_manifest(path: Path) -> int:
    expected = read_manifest(path)
    ordinary = [
        storage_path(shown) for (record, shown) in expected if record == "ordinary-root"
    ]
    ignored = [
        storage_path(shown)
        for (record, shown) in expected
        if record == "include-ignored-root"
    ]
    current = collect(ordinary, ignored, exclude=path)

    differences: list[str] = []
    for key in sorted(set(expected) | set(current)):
        old = expected.get(key)
        new = current.get(key)
        if old is None:
            differences.append(f"added: {key[0]}:{key[1]}")
            continue
        if new is None:
            differences.append(f"removed: {key[0]}:{key[1]}")
            continue
        if old.kind != new.kind:
            differences.append(f"type changed: {key[1]}: {old.kind} -> {new.kind}")
        elif old.mode != new.mode:
            differences.append(f"mode changed: {key[1]}: {old.mode} -> {new.mode}")
        elif old.size != new.size or old.sha256 != new.sha256:
            differences.append(f"content changed: {key[1]}")
    if differences:
        for difference in differences:
            print(difference, file=sys.stderr)
        return 1
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "seal"):
        create = subparsers.add_parser(command)
        create.add_argument("--output", required=True, type=Path)
        create.add_argument("--include", action="append", default=[], type=Path)
        create.add_argument("--include-ignored", action="append", default=[], type=Path)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            return verify_manifest(args.manifest)
        if not args.include and not args.include_ignored:
            raise ManifestError("at least one --include or --include-ignored is required")
        entries = collect(args.include, args.include_ignored, exclude=args.output)
        write_manifest(args.output, entries)
        return 0
    except (ManifestError, OSError) as error:
        print(f"manifest error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
