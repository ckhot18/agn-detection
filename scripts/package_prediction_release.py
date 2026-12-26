"""Package heavy prediction and model artifacts for release/external storage.

Heavy ``.parquet``, ``.pt``, ``.npy``, and similar artifacts are intentionally
untracked in Git. This script writes a SHA-256 manifest and a ZIP_STORED
archive that can be uploaded as a GitHub Release asset; summary CSV/JSON/PNG/MD
files are left in Git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HEAVY_SUFFIXES = {
    ".parquet",
    ".pt",
    ".pth",
    ".npy",
    ".npz",
    ".joblib",
    ".pkl",
    ".h5",
    ".hdf5",
}
DEFAULT_ROOTS = (
    "experiments",
    "reports",
    "archive/experiments",
    "archive/reports",
    "models",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_heavy_files(repo_root: Path, roots: tuple[str, ...] = DEFAULT_ROOTS) -> list[Path]:
    """Return sorted repo-relative heavy artifact paths present on disk."""
    found: list[Path] = []
    for root_name in roots:
        root = repo_root / root_name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in HEAVY_SUFFIXES:
                found.append(path.relative_to(repo_root))
    return sorted(found, key=lambda p: p.as_posix())


def build_manifest(repo_root: Path, files: list[Path]) -> list[dict[str, object]]:
    """Build manifest rows with relative path, byte size, and SHA-256."""
    rows: list[dict[str, object]] = []
    for relative in files:
        path = repo_root / relative
        rows.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def write_manifest(rows: list[dict[str, object]], out_path: Path) -> None:
    """Write manifest CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def write_archive(repo_root: Path, files: list[Path], archive_path: Path) -> None:
    """Write a deterministic-path ZIP_STORED archive of heavy artifacts."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for relative in files:
            zf.write(repo_root / relative, arcname=relative.as_posix())


def package_release(
    repo_root: Path = ROOT,
    roots: tuple[str, ...] = DEFAULT_ROOTS,
    output_dir: Path | None = None,
    archive_name: str = "prediction_artifacts.zip",
    manifest_name: str = "prediction_artifacts_manifest.csv",
    make_archive: bool = True,
) -> tuple[Path, Path, list[dict[str, object]]]:
    """Create manifest (and optionally ZIP archive) under ``output_dir``."""
    output_dir = output_dir if output_dir is not None else repo_root / "release"
    files = collect_heavy_files(repo_root, roots)
    rows = build_manifest(repo_root, files)
    manifest_path = output_dir / manifest_name
    write_manifest(rows, manifest_path)
    archive_path = output_dir / archive_name
    if make_archive:
        write_archive(repo_root, files, archive_path)
    return manifest_path, archive_path, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--archive-name", default="prediction_artifacts.zip")
    parser.add_argument("--manifest-name", default="prediction_artifacts_manifest.csv")
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS))
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args(argv)

    manifest_path, archive_path, rows = package_release(
        repo_root=args.repo_root,
        roots=tuple(args.roots),
        output_dir=args.output_dir,
        archive_name=args.archive_name,
        manifest_name=args.manifest_name,
        make_archive=not args.manifest_only,
    )
    total_mb = sum(int(row["bytes"]) for row in rows) / 1024 / 1024
    print(f"Manifest: {manifest_path} ({len(rows)} files, {total_mb:.2f} MB)")
    if not args.manifest_only:
        print(f"Archive:  {archive_path} ({archive_path.stat().st_size / 1024 / 1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
