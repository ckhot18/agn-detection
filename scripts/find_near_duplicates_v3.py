"""Find strict near-duplicate images across the complete raw_v3 sample.

The pairing audit found a small number of near-duplicate `g`-band images whose
object IDs, pipelines, and numeric IDs are unrelated, and some of them straddle
existing splits.  This script scans the whole complete-object set to identify
them exhaustively so that splits can be made duplicate-aware.

Procedure:

1. Load the `g` band of every complete object from ``images_v3.h5``.
2. Mean-centre and L2-normalise each image, so a matrix product equals the
   Pearson correlation.
3. Compare in row chunks (upper triangle only) and keep candidate pairs with
   correlation ``>= 0.99``.
4. Re-check every candidate in float64 and require the high-pass correlation
   (after removing a Gaussian-smoothed component) to be ``>= 0.9``; this
   rejects pairs that merely share a smooth galaxy profile.
5. Merge accepted pairs into connected components with union-find.

Outputs (``reports/splits_v3``)::

    near_duplicate_pairs.csv     # accepted pairs with correlations
    duplicate_groups.csv         # object -> group id (only non-singleton groups)
    near_duplicate_summary.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
CANDIDATE_THRESHOLD = 0.99
STRICT_HIGH_PASS_THRESHOLD = 0.9
CHUNK_ROWS = 2000


def normalize_rows(images: np.ndarray) -> np.ndarray:
    """Mean-centre each image and scale to unit L2 norm (Pearson correlation basis)."""
    flat = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norms, 1e-12)


def find_candidate_pairs(
    normalized: np.ndarray, threshold: float = CANDIDATE_THRESHOLD, chunk_rows: int = CHUNK_ROWS
) -> np.ndarray:
    """Return ``(i, j)`` index pairs with ``corr >= threshold`` and ``i < j``.

    Args:
        normalized: Row-normalised image matrix ``(n, pixels)``.
        threshold: Correlation threshold.
        chunk_rows: Query rows per block to bound memory.

    Returns:
        Integer array of shape ``(n_pairs, 2)`` sorted by first index.
    """
    n = len(normalized)
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        block = normalized[start:end] @ normalized[start:].T  # (rows, n - start)
        rows, cols = np.nonzero(block >= threshold)
        for row, col in zip(rows, cols):
            i, j = start + int(row), start + int(col)
            if j > i:
                pairs.append((i, j))
    return np.array(sorted(pairs), dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)


def high_pass_correlation(image_a: np.ndarray, image_b: np.ndarray, sigma: float = 2.0) -> float:
    """Pearson correlation after removing Gaussian-smoothed structure."""
    high_a = np.asarray(image_a, dtype=np.float64) - gaussian_filter(np.asarray(image_a, dtype=np.float64), sigma)
    high_b = np.asarray(image_b, dtype=np.float64) - gaussian_filter(np.asarray(image_b, dtype=np.float64), sigma)
    if high_a.std() == 0 or high_b.std() == 0:
        return float("nan")
    return float(np.corrcoef(high_a.ravel(), high_b.ravel())[0, 1])


def pair_correlations(
    normalized: np.ndarray, pairs: np.ndarray, chunk: int = 20000
) -> np.ndarray:
    """Return the dot-product correlation for every ``(i, j)`` pair.

    Args:
        normalized: Row-normalised matrix ``(n, pixels)``.
        pairs: Integer array ``(n_pairs, 2)``.
        chunk: Pairs processed per block to bound memory.

    Returns:
        Float array of correlations, one per pair.
    """
    out = np.empty(len(pairs), dtype=np.float64)
    for start in range(0, len(pairs), chunk):
        block = pairs[start : start + chunk]
        out[start : start + chunk] = np.einsum(
            "ij,ij->i", normalized[block[:, 0]], normalized[block[:, 1]]
        )
    return out


def union_find_groups(pairs: pd.DataFrame) -> pd.Series:
    """Merge pair endpoints into connected components.

    Args:
        pairs: Frame with columns ``object_a`` and ``object_b``.

    Returns:
        Series mapping every object that appears in a pair to its group ID
        (the smallest object ID in its component).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    for a, b in zip(pairs["object_a"], pairs["object_b"]):
        union(str(a), str(b))
    return pd.Series({node: find(node) for node in parent}, dtype=object)


def scan_near_duplicates(
    h5_path: Path,
    manifest_path: Path,
    out_dir: Path,
    candidate_threshold: float = CANDIDATE_THRESHOLD,
    high_pass_threshold: float = STRICT_HIGH_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Scan all complete objects, verify candidates, and write the pair/group tables."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(manifest_path)
    complete = manifest[manifest["is_complete_5band"] == True].reset_index(drop=True)  # noqa: E712

    with h5py.File(h5_path, "r") as hf:
        raw_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["object_id"][:]]
        id_to_index = {oid: i for i, oid in enumerate(raw_ids)}
        h5_indices = np.array([id_to_index[oid] for oid in complete["object_id"]], dtype=np.int64)
        order = np.argsort(h5_indices)
        sorted_indices = h5_indices[order]
        images = hf["images"][sorted_indices.tolist(), 0]  # (n_complete, 41, 41) g band
        restored = np.empty_like(images)
        restored[order] = images
    print(f"[duplicates] loaded {len(restored):,} g-band images", flush=True)

    normalized = normalize_rows(restored)
    # High-pass version removes smooth profiles; only fine-scale shared
    # structure (scene or noise) survives.
    high_pass = restored - np.stack([gaussian_filter(img, 2.0) for img in restored])
    high_pass_normalized = normalize_rows(high_pass)
    del restored, high_pass

    candidate_pairs = find_candidate_pairs(normalized, threshold=candidate_threshold)
    print(f"[duplicates] {len(candidate_pairs)} candidate pairs at corr >= {candidate_threshold}", flush=True)

    raw_corrs = pair_correlations(normalized, candidate_pairs)
    hp_corrs = pair_correlations(high_pass_normalized, candidate_pairs)
    keep = hp_corrs >= high_pass_threshold
    rows: list[dict[str, Any]] = []
    for (i, j), raw_corr, hp_corr in zip(candidate_pairs[keep], raw_corrs[keep], hp_corrs[keep]):
        rows.append(
            {
                "object_a": complete["object_id"].iloc[i],
                "object_b": complete["object_id"].iloc[j],
                "corr": round(float(raw_corr), 5),
                "corr_high_pass": round(float(hp_corr), 5),
                "pipeline_a": complete["pipeline_code"].iloc[i],
                "pipeline_b": complete["pipeline_code"].iloc[j],
                "class_a": complete["class_code"].iloc[i],
                "class_b": complete["class_code"].iloc[j],
            }
        )
    pairs_df = pd.DataFrame(
        rows,
        columns=[
            "object_a", "object_b", "corr", "corr_high_pass",
            "pipeline_a", "pipeline_b", "class_a", "class_b",
        ],
    )
    pairs_df.to_csv(out_dir / "near_duplicate_pairs.csv", index=False)

    groups = union_find_groups(pairs_df) if len(pairs_df) else pd.Series(dtype=object)
    group_df = (
        groups.rename_axis("object_id").reset_index(name="leakage_group_id")
        if len(groups)
        else pd.DataFrame(columns=["object_id", "leakage_group_id"])
    )
    if len(group_df):
        sizes = group_df.groupby("leakage_group_id").size()
        group_df["group_size"] = group_df["leakage_group_id"].map(sizes)
    group_df.to_csv(out_dir / "duplicate_groups.csv", index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_complete": int(len(complete)),
        "candidate_threshold": candidate_threshold,
        "high_pass_threshold": high_pass_threshold,
        "n_candidate_pairs": int(len(candidate_pairs)),
        "n_accepted_pairs": int(len(pairs_df)),
        "n_objects_in_groups": int(len(group_df)),
        "n_groups": int(group_df["leakage_group_id"].nunique()) if len(group_df) else 0,
        "group_size_counts": (
            {str(k): int(v) for k, v in group_df.drop_duplicates("leakage_group_id")["group_size"].value_counts().items()}
            if len(group_df)
            else {}
        ),
        "pipeline_composition": (
            {f"{a}|{b}": int(v) for (a, b), v in pairs_df.groupby(["pipeline_a", "pipeline_b"]).size().items()}
            if len(pairs_df)
            else {}
        ),
        "n_cross_pipeline_pairs": int((pairs_df["pipeline_a"] != pairs_df["pipeline_b"]).sum()) if len(pairs_df) else 0,
        "n_cross_class_pairs": int((pairs_df["class_a"] != pairs_df["class_b"]).sum()) if len(pairs_df) else 0,
    }
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[ROOT / "scripts/find_near_duplicates_v3.py"],
        data_paths=[h5_path, manifest_path],
        config={
            "candidate_threshold": candidate_threshold,
            "high_pass_threshold": high_pass_threshold,
            "chunk_rows": CHUNK_ROWS,
            "band": "g",
        },
        seeds={"global": SEED},
        allow_dirty=True,
    )
    summary["provenance"] = provenance
    (out_dir / "near_duplicate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, indent=1))
    return summary


def main() -> None:
    """CLI entry point for the near-duplicate scan."""
    parser = argparse.ArgumentParser(description="Find near-duplicate images in raw_v3.")
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/splits_v3"))
    parser.add_argument("--candidate-threshold", type=float, default=CANDIDATE_THRESHOLD)
    parser.add_argument("--high-pass-threshold", type=float, default=STRICT_HIGH_PASS_THRESHOLD)
    args = parser.parse_args()
    scan_near_duplicates(
        h5_path=args.h5,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        candidate_threshold=args.candidate_threshold,
        high_pass_threshold=args.high_pass_threshold,
    )


if __name__ == "__main__":
    main()
