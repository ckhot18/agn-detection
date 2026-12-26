"""Fetch, safely extract, and verify prediction release archive shard(s).

Examples:
    python scripts/fetch_prediction_release.py \\
        --archive release/prediction_artifacts_part01.zip release/prediction_artifacts_part02.zip \\
        --manifest release/prediction_artifacts_manifest.csv
    python scripts/fetch_prediction_release.py \\
        --archive-url https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_part01.zip https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_part02.zip \\
        --manifest-url https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path, PurePosixPath
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAG = "data-artifacts-2026-12-26"
DEFAULT_MANIFEST = "prediction_artifacts_manifest.csv"
RELEASE_BASE_URL = f"https://github.com/ckhot18/agn-detection/releases/download/{DEFAULT_TAG}/"


def _safe_relative(name: str) -> Path:
    """Validate an archive/manifest path as a non-escaping relative path."""
    normalized = name.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or not pure.parts or any(part in ("..", "") for part in pure.parts):
        raise ValueError(f"Unsafe archive/manifest path: {name!r}")
    return Path(*pure.parts)


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Load a release manifest CSV."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "bytes", "sha256"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest missing required columns {sorted(required)}: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 of a file."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_archive(archive_path: Path, dest_root: Path) -> None:
    """Extract regular archive members under ``dest_root``, rejecting traversal."""
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            relative = _safe_relative(info.filename)
            target = dest_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def verify_manifest(manifest_path: Path, dest_root: Path) -> tuple[int, list[str]]:
    """Verify every manifest path exists and matches size/SHA-256."""
    rows = load_manifest(manifest_path)
    errors: list[str] = []
    for row in rows:
        try:
            relative = _safe_relative(row["path"])
        except ValueError as exc:
            errors.append(str(exc))
            continue
        target = dest_root / relative
        if not target.exists():
            errors.append(f"Missing: {row['path']}")
            continue
        size = target.stat().st_size
        if str(size) != str(row["bytes"]):
            errors.append(f"Size mismatch: {row['path']} ({size} != {row['bytes']})")
            continue
        digest = sha256_file(target)
        if digest.lower() != str(row["sha256"]).lower():
            errors.append(f"SHA-256 mismatch: {row['path']}")
    return len(rows), errors


def download_file(url: str, destination: Path) -> Path:
    """Download a URL to a local file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)
    return destination


def _download_name(url: str, index: int) -> str:
    """Choose a safe local filename for a release asset URL."""
    parsed_name = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    if parsed_name and parsed_name not in (".", ".."):
        return parsed_name
    return f"prediction_artifacts_part{index:02d}.zip"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--archive",
        type=Path,
        nargs="+",
        help="Local prediction_artifacts*.zip shard(s)",
    )
    source.add_argument(
        "--archive-url",
        nargs="+",
        help="Release asset archive shard URL(s) to download",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Local manifest CSV")
    parser.add_argument("--manifest-url", default=None, help="Manifest URL to download")
    parser.add_argument("--dest", type=Path, default=ROOT, help="Repository root to restore into")
    parser.add_argument("--download-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    download_dir = args.download_dir if args.download_dir is not None else args.dest / "release"
    download_dir.mkdir(parents=True, exist_ok=True)

    if args.archive is not None:
        archive_paths = list(args.archive)
    else:
        archive_paths = [
            download_file(url, download_dir / _download_name(url, index))
            for index, url in enumerate(args.archive_url, start=1)
        ]

    if args.manifest is not None:
        manifest_path = args.manifest
    else:
        manifest_url = args.manifest_url or f"{RELEASE_BASE_URL}{DEFAULT_MANIFEST}"
        manifest_path = download_file(manifest_url, download_dir / DEFAULT_MANIFEST)

    for archive_path in archive_paths:
        extract_archive(archive_path, args.dest)
    count, errors = verify_manifest(manifest_path, args.dest)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(f"Verification failed: {len(errors)} error(s) across {count} manifest entries.", file=sys.stderr)
        return 1
    print(
        f"Restored and verified {count} heavy artifact(s) from "
        f"{len(archive_paths)} archive(s) under {args.dest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
