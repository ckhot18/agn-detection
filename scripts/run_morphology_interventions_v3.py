"""Morphology interventions on lensed-AGN cutouts (RQ7).

The earlier interventions changed observing properties (background, noise, PSF,
brightness).  This experiment changes the *lens morphology itself* while keeping
the pipeline rendering fixed, and adds rotation controls that a lensing-aware
model should be approximately invariant to:

- ``rot90``: rotate the cutout by 90 degrees.  The label is unchanged and the
  statistics of a randomly oriented lens population are rotation invariant, so a
  large AUC change is a non-physical sensitivity (and a TTA opportunity).
- ``peak2_scale_0.25`` / ``peak2_scale_2.0``: multiply a Gaussian-weighted patch
  around the second-brightest peak by the factor.  This changes the flux ratio
  between the multiple images, a physical property; total flux changes by design.
- ``peak_separation_0.75`` / ``peak_separation_1.25``: radial warp about the
  midpoint of the top-two peaks so their separation shrinks or grows.  This is an
  Einstein-radius proxy; the whole cutout is warped and flux is not exactly
  conserved.

The frozen ``lens_115`` HistGB model is evaluated before/after with a paired
stratified bootstrap.  Test objects are capped per setting for runtime and
sampled deterministically within pipeline x class strata.

Outputs (``reports/lens_physics_v3/morphology_interventions``)::

    morphology_summary.csv
    morphology_paired_deltas.csv
    morphology_results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd
from joblib import load
from scipy.ndimage import map_coordinates, maximum_filter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.fits_io import BANDS  # noqa: E402
from lensed_agn.lens_datasets import split_row_indices  # noqa: E402
from lensed_agn.lens_evaluation import paired_stratified_bootstrap_delta  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from run_image_interventions_v3 import extract_intervened_features  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MODEL_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/model.joblib"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
PEAK_PATCH_SIGMA = 2.0
MIN_PEAK_SNR = 3.0
PEAK_EXCLUSION = 3

Intervention = Callable[[np.ndarray], np.ndarray]


def rotate90(images: np.ndarray) -> np.ndarray:
    """Rotate every band of every object by 90 degrees (label preserving)."""
    return np.rot90(np.asarray(images, dtype=np.float64), k=1, axes=(2, 3))


def top_two_peaks(images: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Locate the two brightest peaks per object on the mean S/N image.

    The background and noise are the outer-annulus median and MAD per band, the
    same definitions as the feature extractor.  The second peak is forced to be
    at least ``PEAK_EXCLUSION`` pixels away from the first.

    Args:
        images: ``(batch, 5, H, W)`` cutouts.

    Returns:
        ``(y1, x1, y2, x2)`` integer arrays of shape ``(batch,)``.
    """
    arr = np.asarray(images, dtype=np.float64)
    batch, _, height, width = arr.shape
    yy, xx = np.mgrid[0:height, 0:width]
    yc, xc = (height - 1) / 2.0, (width - 1) / 2.0
    outer = np.hypot(yy - yc, xx - xc) >= 16.0
    background = np.median(arr[:, :, outer], axis=2)  # (B, 5)
    deviations = np.abs(arr[:, :, outer] - background[:, :, None])
    noise = np.maximum(1.4826 * np.median(deviations, axis=2), 1e-6)
    snr = (arr - background[:, :, None, None]) / noise[:, :, None, None]
    stack = snr.mean(axis=1)

    local_max = maximum_filter(stack, size=(1, 2 * PEAK_EXCLUSION + 1, 2 * PEAK_EXCLUSION + 1), mode="nearest")
    candidates = (stack == local_max) & (stack >= MIN_PEAK_SNR)
    flat = stack.reshape(batch, -1)
    cand = candidates.reshape(batch, -1)
    rows = np.arange(batch)
    masked1 = np.where(cand, flat, -np.inf)
    idx1 = masked1.argmax(axis=1)
    has1 = cand.any(axis=1)
    y1, x1 = np.divmod(idx1, width)

    cand2 = cand.copy()
    cand2[rows[has1], idx1[has1]] = False
    # Remove a square neighbourhood around the first peak.
    for dy in range(-PEAK_EXCLUSION, PEAK_EXCLUSION + 1):
        for dx in range(-PEAK_EXCLUSION, PEAK_EXCLUSION + 1):
            y = np.clip(y1 + dy, 0, height - 1)
            x = np.clip(x1 + dx, 0, width - 1)
            cand2[rows, y * width + x] = False
    masked2 = np.where(cand2, flat, -np.inf)
    idx2 = masked2.argmax(axis=1)
    has2 = cand2.any(axis=1)
    y2, x2 = np.divmod(idx2, width)
    y2 = np.where(has2, y2, y1)
    x2 = np.where(has2, x2, x1)
    return y1, x1, y2, x2


def scale_second_peak(images: np.ndarray, factor: float) -> np.ndarray:
    """Multiply a Gaussian patch around the second peak by ``factor``.

    Args:
        images: ``(batch, 5, H, W)`` cutouts.
        factor: Multiplicative amplitude; 1.0 is the identity.

    Returns:
        Transformed images of the same shape.  Total flux changes by design.
    """
    arr = np.asarray(images, dtype=np.float64)
    if factor <= 0:
        raise ValueError("factor must be positive")
    y1, x1, y2, x2 = top_two_peaks(arr)
    has2 = (y2 != y1) | (x2 != x1)
    height, width = arr.shape[2:]
    yy, xx = np.mgrid[0:height, 0:width]
    dist2 = (yy[None] - y2[:, None, None]) ** 2 + (xx[None] - x2[:, None, None]) ** 2
    weight = 1.0 + (factor - 1.0) * np.exp(-dist2 / (2.0 * PEAK_PATCH_SIGMA**2))
    weight = np.where(has2[:, None, None], weight, 1.0)
    return arr * weight[:, None, :, :]


def warp_peak_separation(images: np.ndarray, factor: float) -> np.ndarray:
    """Radially warp each cutout about the top-two-peak midpoint.

    ``factor > 1`` moves the peaks apart (larger Einstein-radius proxy),
    ``factor < 1`` moves them together.  Sampling is bilinear; total flux is not
    exactly conserved.

    Args:
        images: ``(batch, 5, H, W)`` cutouts.
        factor: Radial scale factor, must be positive.  1.0 is the identity.

    Returns:
        Warped images of the same shape.
    """
    arr = np.asarray(images, dtype=np.float64)
    if factor <= 0:
        raise ValueError("factor must be positive")
    if factor == 1.0:
        return arr.copy()
    y1, x1, y2, x2 = top_two_peaks(arr)
    my = (y1 + y2) / 2.0
    mx = (x1 + x2) / 2.0
    batch, n_bands, height, width = arr.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.empty_like(arr)
    band_index = np.repeat(np.arange(n_bands), height * width)
    for i in range(batch):
        y_warp = (my[i] + (yy - my[i]) / factor).ravel()
        x_warp = (mx[i] + (xx - mx[i]) / factor).ravel()
        coords = np.stack(
            [band_index, np.tile(y_warp, n_bands), np.tile(x_warp, n_bands)]
        )
        out[i] = map_coordinates(arr[i], coords, order=1, mode="nearest").reshape(
            n_bands, height, width
        )
    return out


def build_interventions() -> dict[str, Intervention]:
    """Return every morphology arm, including the identity control."""
    return {
        "none": lambda images: np.asarray(images, dtype=np.float64),
        "rot90": rotate90,
        "peak2_scale_0.25": lambda images: scale_second_peak(images, 0.25),
        "peak2_scale_2.0": lambda images: scale_second_peak(images, 2.0),
        "peak_separation_0.75": lambda images: warp_peak_separation(images, 0.75),
        "peak_separation_1.25": lambda images: warp_peak_separation(images, 1.25),
    }


def subsample_ids(
    meta: pd.DataFrame, max_objects: int, seed: int = SEED
) -> np.ndarray:
    """Boolean mask selecting at most ``max_objects`` rows, stratified by pipeline x class.

    Args:
        meta: Test metadata with ``pipeline_code`` and ``class_code``.
        max_objects: Cap per setting; a value <= 0 keeps everything.
        seed: Random seed for the deterministic subsample.

    Returns:
        Boolean mask aligned with ``meta``.
    """
    mask = np.zeros(len(meta), dtype=bool)
    if max_objects <= 0 or len(meta) <= max_objects:
        mask[:] = True
        return mask
    rng = np.random.default_rng(seed)
    strata = meta["pipeline_code"].astype(str) + "_" + meta["class_code"].astype(str)
    for _, positions in strata.groupby(strata).indices.items():
        positions = np.asarray(positions)
        take = max(1, int(round(max_objects * len(positions) / len(meta))))
        take = min(take, len(positions))
        mask[rng.choice(positions, size=take, replace=False)] = True
    return mask


def run_morphology(
    h5_path: Path,
    manifest_path: Path,
    splits_path: Path,
    out_dir: Path,
    model_template: str = MODEL_TEMPLATE,
    n_boot: int = 1000,
    max_objects: int = 4000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run every morphology arm on each setting and bootstrap against the control."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_parquet(manifest_path)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
    h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}

    interventions = build_interventions()
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    models: dict[str, str] = {}

    for setting in SETTINGS:
        te_ids = splits["settings"][setting]["test"]
        te_pos = split_row_indices(manifest_df, te_ids)
        meta = manifest_df.iloc[te_pos].reset_index(drop=True)
        keep = subsample_ids(meta, max_objects, seed=seed)
        meta = meta.loc[keep].reset_index(drop=True)
        ids = [oid for oid, kept in zip(te_ids, keep) if kept]
        te_idx = np.array([id_to_h5_idx[oid] for oid in ids], dtype=np.int64)
        y_test = meta["target"].to_numpy(dtype=int)
        model_path = ROOT / model_template.format(setting=setting)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing feature model: {model_path}")
        models[setting] = str(model_path)
        model = load(model_path)

        probs: dict[str, np.ndarray] = {}
        for name, intervention in interventions.items():
            X = extract_intervened_features(h5_path, te_idx, intervention)
            probs[name] = model.predict_proba(
                X[list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
            )[:, 1]
            summary_rows.append(
                {
                    "setting": setting,
                    "intervention": name,
                    "n_objects": int(len(y_test)),
                    "roc_auc": float(roc_auc_score_safe(y_test, probs[name])),
                    "average_precision": float(average_precision_safe(y_test, probs[name])),
                    "mean_prob_lens": float(probs[name][y_test == 1].mean()),
                    "mean_prob_nonlens": float(probs[name][y_test == 0].mean()),
                }
            )
            print(
                f"[morph][{setting}][{name:24s}] AUC={summary_rows[-1]['roc_auc']:.4f}",
                flush=True,
            )

        strata = (meta["pipeline_code"].astype(str) + "_" + meta["class_code"].astype(str)).to_numpy()
        for name in interventions:
            if name == "none":
                continue
            result = paired_stratified_bootstrap_delta(
                y_test,
                probs[name],
                probs["none"],
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": f"{name}_minus_none",
                        "metric": metric_name,
                        "estimate": round(float(values["estimate"]), 5),
                        "ci95_low": round(float(values["ci95_low"]), 5),
                        "ci95_high": round(float(values["ci95_high"]), 5),
                        "fraction_positive": round(float(values["fraction_positive"]), 4),
                        "n_boot": n_boot,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    summary_df.to_csv(out_dir / "morphology_summary.csv", index=False)
    delta_df.to_csv(out_dir / "morphology_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/run_morphology_interventions_v3.py",
            ROOT / "scripts/run_image_interventions_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[h5_path, manifest_path, splits_path, *(Path(p) for p in models.values())],
        config={
            "interventions": list(interventions),
            "max_objects_per_setting": max_objects,
            "n_boot": n_boot,
            "model": "lens_115 hist_gb (frozen)",
            "peak_patch_sigma": PEAK_PATCH_SIGMA,
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "morphology_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[morph] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def roc_auc_score_safe(y_true: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC or NaN for a single-class input."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else float("nan")


def average_precision_safe(y_true: np.ndarray, score: np.ndarray) -> float:
    """Average precision or NaN for a single-class input."""
    from sklearn.metrics import average_precision_score

    return (
        float(average_precision_score(y_true, score))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )


def main() -> None:
    """CLI entry point for the morphology interventions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/lens_physics_v3/morphology_interventions")
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument(
        "--max-objects",
        type=int,
        default=4000,
        help="Cap per setting (0 keeps every object).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_morphology(
        h5_path=args.h5,
        manifest_path=args.manifest,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        max_objects=args.max_objects,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
