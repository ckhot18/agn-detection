"""Controlled image interventions on raw_v3 test images (RQ7).

Background/noise features are the most pipeline-separable and among the least
transferable feature groups in this project.  This script asks the intervention
question one change at a time: if a single image property is altered while the
object list and the frozen model stay fixed, do the predictions of the
``lens_115`` HistGB model change?

Interventions (applied per band to every 41x41 cutout):

- ``none``: control.  Its AUC must reproduce the saved benchmark value.
- ``background_subtracted``: ``image - median(pixels with r >= 16)``.
- ``background_noise_normalized``: background-subtracted, then divided by the
  outer-annulus MAD.  This normalises sky and noise scale together and also
  rescales source flux, a known confound.
- ``blurred_sigma_1``: Gaussian blur with ``sigma = 1 px`` (a PSF/seeing proxy,
  not a matched PSF).
- ``brightness_scaled_0.5``: all pixels multiplied by 0.5 (intensity scaling).
- ``noise_matched``: adds Gaussian noise per band so that the outer-annulus
  noise reaches the median level of the complete sample (upward matching only,
  because noise cannot be removed without changing the signal).

The model and the object list are frozen; only test images are transformed.
Metrics and the paired stratified bootstrap are the same as in the benchmark, so
the ``none`` row doubles as an end-to-end integrity check.

Outputs (``reports/lens_physics_v3/interventions``)::

    intervention_summary.csv
    intervention_paired_deltas.csv
    intervention_results.json
    intervention_auc_comparison.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import load
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_datasets import split_row_indices  # noqa: E402
from lensed_agn.fits_io import BANDS  # noqa: E402
from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES, extract_batch_features  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
ANNULUS_RADIUS = 16.0  # same outer-annulus definition as the feature extractor
BATCH_SIZE = 256
MODEL_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/model.joblib"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")

Intervention = Callable[[np.ndarray], np.ndarray]


def outer_annulus_mask(height: int, width: int, radius: float = ANNULUS_RADIUS) -> np.ndarray:
    """Boolean mask of pixels at least ``radius`` from the cutout centre."""
    yy, xx = np.mgrid[0:height, 0:width]
    yc, xc = (height - 1) / 2.0, (width - 1) / 2.0
    return np.hypot(yy - yc, xx - xc) >= radius


def subtract_background(images: np.ndarray) -> np.ndarray:
    """Subtract each band's outer-annulus median background.

    Args:
        images: Finite array ``(batch, 5, H, W)`` in ``g, r, i, z, y`` order.

    Returns:
        Array of the same shape with the per-band sky level removed.  Central
        source morphology is preserved because only a constant is subtracted.
    """
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected (batch, bands, H, W), got {arr.shape}")
    mask = outer_annulus_mask(arr.shape[2], arr.shape[3])
    background = np.median(arr[:, :, mask], axis=2)  # (batch, bands)
    return arr - background[:, :, None, None]


INTERVENTIONS: dict[str, Intervention] = {
    "none": lambda images: np.asarray(images, dtype=np.float64),
    "background_subtracted": subtract_background,
}


def normalize_background_noise(images: np.ndarray) -> np.ndarray:
    """Subtract the sky and divide by each band's outer-annulus MAD.

    This normalises background level and noise scale together.  It also
    rescales the source flux, so a change in performance cannot be attributed
    to noise alone.
    """
    arr = subtract_background(images)
    mask = outer_annulus_mask(arr.shape[2], arr.shape[3])
    mad = 1.4826 * np.median(np.abs(arr[:, :, mask]), axis=2)
    return arr / np.maximum(mad, 1e-6)[:, :, None, None]


def gaussian_blur(images: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Smooth every band with a Gaussian kernel of ``sigma`` pixels (PSF proxy)."""
    return gaussian_filter(np.asarray(images, dtype=np.float64), sigma=(0, 0, sigma, sigma), mode="nearest")


def brightness_scaled(images: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Multiply all pixel values by ``factor`` (intensity-scaling intervention)."""
    return np.asarray(images, dtype=np.float64) * factor


def noise_target_sigmas(lens_features_path: Path) -> np.ndarray:
    """Per-band median outer-annulus noise of the complete feature sample.

    The values come from the committed ``{band}_noise`` columns, so no labels
    and no test information beyond the unlabeled images are used.
    """
    frame = pd.read_parquet(lens_features_path)
    return np.array([float(frame[f"{band}_noise"].median()) for band in BANDS])


def make_noise_matched(target_sigma: np.ndarray, seed: int = 42) -> Intervention:
    """Return an intervention that adds noise up to ``target_sigma`` per band.

    Noise can only be added, never removed without changing the signal, so
    bands already noisier than the target are left unchanged.  The random draw
    is seeded and deterministic for a fixed batch order.
    """

    def intervene(images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float64)
        mask = outer_annulus_mask(arr.shape[2], arr.shape[3])
        outer = arr[:, :, mask]
        background = np.median(outer, axis=2)
        mad = 1.4826 * np.median(np.abs(outer - background[:, :, None]), axis=2)
        extra = np.sqrt(np.maximum(target_sigma[None, :] ** 2 - mad**2, 0.0))
        rng = np.random.default_rng(seed)
        return arr + rng.normal(size=arr.shape) * extra[:, :, None, None]

    return intervene


def extract_intervened_features(
    h5_path: Path,
    h5_indices: np.ndarray,
    intervention: Intervention,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Apply ``intervention`` to images and extract the 115 lens features.

    Args:
        h5_path: ``images_v3.h5`` with an ``images`` dataset of
            ``(N, 5, 41, 41)`` cutouts.
        h5_indices: HDF5 row indices to process, in output order.
        intervention: Function mapping images to images.
        batch_size: Objects read and transformed per batch.

    Returns:
        DataFrame with one row per index and one column per feature.
    """
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in LENS_FEATURE_NAMES}
    with h5py.File(h5_path, "r") as hf:
        image_ds = hf["images"]
        for start in range(0, len(h5_indices), batch_size):
            batch_idx = np.asarray(h5_indices[start : start + batch_size], dtype=np.int64)
            # h5py requires increasing indices for fancy indexing, so read in
            # sorted order and restore the requested order afterwards.
            order = np.argsort(batch_idx)
            images = image_ds[batch_idx[order].tolist()].astype(np.float64)
            images = images[np.argsort(order)]
            if not np.isfinite(images).all():
                raise ValueError("Non-finite pixels in HDF5 batch")
            feats = extract_batch_features(intervention(images))
            for name in LENS_FEATURE_NAMES:
                values = feats[name]
                if not np.isfinite(values).all():
                    raise RuntimeError(f"Non-finite value in feature {name} after intervention")
                chunks[name].append(values)
    return pd.DataFrame({name: np.concatenate(chunks[name]) for name in LENS_FEATURE_NAMES})


def _strata(meta: pd.DataFrame) -> np.ndarray:
    """Pipeline x class strata for stratified bootstrap resampling."""
    return (meta["pipeline_code"].astype(str) + "_" + meta["class_code"].astype(str)).to_numpy()


def plot_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of test AUC per setting and intervention."""
    settings = list(dict.fromkeys(summary_df["setting"]))
    interventions = list(dict.fromkeys(summary_df["intervention"]))
    palette = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52", "#937860"]
    colors = dict(zip(interventions, palette))
    width = 0.8 / len(interventions)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(interventions):
        values = [
            summary_df[(summary_df.setting == s) & (summary_df.intervention == name)]["roc_auc"].iloc[0]
            for s in settings
        ]
        positions = np.arange(len(settings)) + (i - (len(interventions) - 1) / 2) * width
        ax.bar(positions, values, width=width, label=name, color=colors[name])
        for pos, value in zip(positions, values):
            ax.text(pos, value + 0.005, f"{value:.3f}", ha="center", fontsize=6, rotation=90)
    ax.set_xticks(np.arange(len(settings)), settings)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_ylim(0.0, 1.1)
    ax.set_title("Image interventions on frozen lens_115 HistGB (raw_v3)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_interventions(
    h5_path: Path,
    manifest_path: Path,
    splits_path: Path,
    lens_features_path: Path,
    out_dir: Path,
    model_template: str = MODEL_TEMPLATE,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the control and every single-property intervention for each setting."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_parquet(manifest_path)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
    h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}

    interventions: dict[str, Intervention] = dict(INTERVENTIONS)
    interventions["background_noise_normalized"] = normalize_background_noise
    interventions["blurred_sigma_1"] = gaussian_blur
    interventions["brightness_scaled_0.5"] = brightness_scaled
    interventions["noise_matched"] = make_noise_matched(noise_target_sigmas(lens_features_path), seed=seed)

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    models: dict[str, str] = {}

    for setting in SETTINGS:
        te_ids = splits["settings"][setting]["test"]
        te_pos = split_row_indices(manifest_df, te_ids)
        meta = manifest_df.iloc[te_pos].reset_index(drop=True)
        te_idx = np.array([id_to_h5_idx[oid] for oid in te_ids], dtype=np.int64)
        y_test = meta["target"].to_numpy(dtype=int)

        model_path = ROOT / model_template.format(setting=setting)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing feature model: {model_path}")
        models[setting] = str(model_path)
        model = load(model_path)

        probs: dict[str, np.ndarray] = {}
        for name, intervention in interventions.items():
            X = extract_intervened_features(h5_path, te_idx, intervention)
            probs[name] = model.predict_proba(X[list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64))[:, 1]
            metrics = compute_binary_metrics(y_test, probs[name])
            summary_rows.append(
                {
                    "setting": setting,
                    "intervention": name,
                    "n_objects": int(len(y_test)),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                    "brier": float(metrics["brier"]),
                    "ece_10bins": float(metrics["ece_10bins"]),
                }
            )
            print(
                f"[intervention][{setting}][{name:30s}] AUC={metrics['roc_auc']:.4f} "
                f"AP={metrics['average_precision']:.4f}",
                flush=True,
            )

        for name in interventions:
            if name == "none":
                continue
            result = paired_stratified_bootstrap_delta(
                y_test,
                probs[name],
                probs["none"],
                _strata(meta),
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
    summary_df.to_csv(out_dir / "intervention_summary.csv", index=False)
    delta_df.to_csv(out_dir / "intervention_paired_deltas.csv", index=False)
    plot_comparison(summary_df, out_dir / "intervention_auc_comparison.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/run_image_interventions_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[
            h5_path,
            manifest_path,
            splits_path,
            lens_features_path,
            *(Path(p) for p in models.values()),
        ],
        config={
            "interventions": list(interventions),
            "annulus_radius_px": ANNULUS_RADIUS,
            "batch_size": BATCH_SIZE,
            "n_boot": n_boot,
            "model": "lens_115 hist_gb (frozen)",
            "noise_matching": "upward to per-band median noise of the complete sample",
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "models": models,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "intervention_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[intervention] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the raw_v3 image interventions."""
    parser = argparse.ArgumentParser(description="Image interventions on raw_v3 test images.")
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--lens-features",
        type=Path,
        default=Path("data/processed_v3/lens_features_v3.parquet"),
        help="Used only for the per-band median noise target of the noise-matching arm.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/interventions"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_interventions(
        h5_path=args.h5,
        manifest_path=args.manifest,
        splits_path=args.splits,
        lens_features_path=args.lens_features,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
