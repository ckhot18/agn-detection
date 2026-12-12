"""E1: make background-relative features from the FITS manifest."""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.features import extract_features
from lensed_agn.fits_io import BANDS, object_band_paths, read_image
from lensed_agn.manifest import load_complete_manifest
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim/manifest.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/e1_features_v2.parquet", help="Versioned output; never defaults to the v1 baseline path.")
    parser.add_argument("--report-output", type=Path, default=ROOT / "reports/e1_v2_feature_extraction.json")
    args = parser.parse_args()
    csv_output = args.output.with_suffix(".csv")
    for path in (args.output, csv_output, args.report_output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artefact: {path}")
    manifest = load_complete_manifest(args.manifest)
    records = []
    for object_id, rows in tqdm(manifest.groupby("object_id", sort=True), total=manifest.object_id.nunique(), desc="E1 features"):
        paths = object_band_paths(rows, ROOT)
        record = extract_features({band: read_image(paths[band]) for band in BANDS})
        first = rows.iloc[0]
        record.update({"object_id": object_id, "target": int(first.target), "pipeline": str(first.get("pipeline", "unknown"))})
        records.append(record)
    result = pd.DataFrame(records).sort_values("object_id")
    metadata = [column for column in ("object_id", "target", "pipeline") if column in result]
    result = result.loc[:, [*E1_FEATURE_NAMES, *metadata]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    result.to_csv(csv_output, index=False)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment_id": "E1_v2", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": None, "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "git_commit": git_commit(ROOT), "environment": environment_versions(),
        "input_dataset_manifest": str(args.manifest), "input_dataset_manifest_sha256": sha256_file(args.manifest),
        "output_features": str(args.output), "output_features_sha256": sha256_file(args.output),
        "feature_names": list(E1_FEATURE_NAMES), "feature_schema_sha256": feature_schema_hash(),
        "objects": len(result),
    }
    args.report_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {len(result)} objects and {len(result.columns) - 3} features to {args.output}")

if __name__ == "__main__":
    main()
