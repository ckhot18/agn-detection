"""Extract the five extended invariant features for complete five-band objects.

Reads ``images_v3.h5`` in batches, keeps only objects flagged complete in the
manifest, and writes one parquet row per object with the columns of
:data:`lensed_agn.lens_features_v2.EXTENDED_FEATURE_NAMES`.

Outputs (default ``data/processed_v3/lens_features_v2_extra.parquet``) are
joined to the frozen 115-feature table by ``object_id`` downstream; the frozen
schema is never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_features_v2 import (  # noqa: E402
    EXTENDED_FEATURE_NAMES,
    extract_batch_extended_features,
)

BATCH_SIZE = 256


def extract_extended_features(
    h5_path: Path,
    manifest_path: Path,
    out_path: Path,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Extract the extended features for every complete object and save them.

    Args:
        h5_path: HDF5 file with an ``images`` dataset ``(N, 5, 41, 41)`` and an
            ``object_id`` dataset aligned with it.
        manifest_path: Manifest parquet with ``object_id`` and
            ``is_complete_5band``.
        out_path: Destination parquet.
        batch_size: Objects per read batch.

    Returns:
        The written DataFrame with ``object_id`` plus the extended features.
    """
    t0 = time.perf_counter()
    manifest = pd.read_parquet(manifest_path)
    complete = set(
        manifest.loc[manifest["is_complete_5band"] == True, "object_id"].tolist()  # noqa: E712
    )
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
        keep = np.array([oid in complete for oid in h5_ids], dtype=bool)
        keep_idx = np.flatnonzero(keep)
        selected_ids = [h5_ids[i] for i in keep_idx]
        chunks: dict[str, list[np.ndarray]] = {name: [] for name in EXTENDED_FEATURE_NAMES}
        dataset = hf["images"]
        for start in range(0, len(keep_idx), batch_size):
            idx = keep_idx[start : start + batch_size]
            images = dataset[idx.tolist()].astype(np.float64)
            if not np.isfinite(images).all():
                raise ValueError(f"Non-finite pixels in batch starting at {start}")
            feats = extract_batch_extended_features(images)
            for name in EXTENDED_FEATURE_NAMES:
                chunks[name].append(feats[name])
            if start % (batch_size * 40) == 0:
                print(
                    f"[extract_v2] {start + len(idx)}/{len(keep_idx)} objects "
                    f"({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
    frame = pd.DataFrame(
        {"object_id": selected_ids, **{name: np.concatenate(chunks[name]) for name in EXTENDED_FEATURE_NAMES}}
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    print(
        f"[extract_v2] wrote {len(frame)} rows x {len(EXTENDED_FEATURE_NAMES)} features "
        f"to {out_path} in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    return frame


def main() -> None:
    """CLI entry point for the extended feature extraction."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed_v3/lens_features_v2_extra.parquet")
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    extract_extended_features(args.h5, args.manifest, args.out, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
