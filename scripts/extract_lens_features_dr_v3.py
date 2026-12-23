"""Extract the 115 physics-informed features from domain-randomised images.

The randomisation (blur, flux scale, background, noise) is defined in
:mod:`lensed_agn.domain_randomization`; lens morphology is not moved.  The
result has the same schema and object order semantics as the frozen feature
table, so it can be joined by ``object_id`` for training.

Outputs (default ``data/processed_v3/lens_features_dr_v3.parquet``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import h5py
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.domain_randomization import make_domain_randomizer  # noqa: E402
from run_image_interventions_v3 import extract_intervened_features  # noqa: E402


def extract_domain_randomized(
    h5_path: Path, manifest_path: Path, out_path: Path, seed: int = 42
) -> pd.DataFrame:
    """Extract features for every complete object from randomised images.

    Args:
        h5_path: HDF5 with ``images`` and ``object_id``.
        manifest_path: Manifest parquet with ``is_complete_5band``.
        out_path: Destination parquet.
        seed: Randomisation seed.

    Returns:
        The written DataFrame with ``object_id`` plus the 115 features.
    """
    t0 = time.perf_counter()
    manifest = pd.read_parquet(manifest_path)
    complete = set(
        manifest.loc[manifest["is_complete_5band"] == True, "object_id"].tolist()  # noqa: E712
    )
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
    h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    keep = [i for i, oid in enumerate(h5_ids) if oid in complete]
    ids = [h5_ids[i] for i in keep]
    randomizer = make_domain_randomizer(seed=seed)
    frame = extract_intervened_features(h5_path, pd.Index(keep).to_numpy(), randomizer)
    frame.insert(0, "object_id", ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    print(
        f"[extract_dr] wrote {len(frame)} rows to {out_path} in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    return frame


def main() -> None:
    """CLI entry point for domain-randomised feature extraction."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed_v3/lens_features_dr_v3.parquet"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    extract_domain_randomized(args.h5, args.manifest, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
