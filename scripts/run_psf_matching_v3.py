"""Matched-PSF intervention for lensed-AGN detection (RQ7).

The earlier single-property interventions (background, noise, fixed Gaussian
blur, brightness) did not close the cross-pipeline gap.  This experiment tests
the one remaining physically motivated axis: the effective point-spread
function.

Method:

1. Estimate the effective PSF width per pipeline and band from the images
   themselves.  For every object the brightest peak on the mean S/N image is
   treated as a point-like AGN image; in a window around it the
   intensity-weighted second moment gives ``sigma``.  The per-band, per-pipeline
   estimate is the median over high-S/N objects.
2. Blur the sharper pipeline with the Gaussian kernel
   ``sigma_match = sqrt(sigma_target^2 - sigma_source^2)`` per band so that its
   effective PSF matches the broader one.  Sharpening is not attempted
   (deconvolution would be a different, stronger assumption), so a direction in
   which the target is already broader is reported as a no-op.
3. Re-extract the 115 frozen-model features and evaluate the frozen
   ``lens_115`` HistGB model before/after with a paired stratified bootstrap.
   On MIXED the pipeline probe is also re-evaluated, which tests whether PSF is
   the fingerprint axis.

Outputs (``reports/lens_physics_v3/psf_matching``)::

    psf_sigma_estimates.csv
    psf_matching_summary.csv
    psf_matching_paired_deltas.csv
    psf_matching_results.json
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
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
PIPELINES: tuple[str, ...] = ("D1", "D2")
MODEL_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/model.joblib"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
WINDOW_RADIUS = 8
MIN_PEAK_SNR = 10.0
PSF_SAMPLE = 600


def peak_psf_sigma(image: np.ndarray, center_radius: float = 12.0) -> float:
    """Estimate the PSF sigma of one band from its brightest central peak.

    The image is background-subtracted with the outer-annulus median, the
    brightest pixel inside ``center_radius`` is located, and the
    intensity-weighted second moment of a ``(2*WINDOW_RADIUS+1)^2`` window
    around it is converted to a per-axis Gaussian sigma.

    Args:
        image: Two-dimensional cutout.
        center_radius: Maximum distance of the peak from the cutout centre.

    Returns:
        Estimated sigma in pixels (NaN when the peak has no positive flux).
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got {arr.shape}")
    height, width = arr.shape
    yc, xc = (height - 1) / 2.0, (width - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width]
    outer = np.hypot(yy - yc, xx - xc) >= 16.0
    background = float(np.median(arr[outer])) if outer.any() else float(np.median(arr))
    noise = (
        1.4826 * float(np.median(np.abs(arr[outer] - background))) if outer.any() else 0.0
    )
    residual = arr - background
    inside = np.hypot(yy - yc, xx - xc) <= center_radius
    masked = np.where(inside, residual, -np.inf)
    flat = int(np.argmax(masked))
    py, px = divmod(flat, width)
    if not np.isfinite(masked[py, px]) or residual[py, px] <= 0:
        return float("nan")
    if noise > 0 and residual[py, px] < MIN_PEAK_SNR * noise:
        return float("nan")
    y0, y1 = max(py - WINDOW_RADIUS, 0), min(py + WINDOW_RADIUS + 1, height)
    x0, x1 = max(px - WINDOW_RADIUS, 0), min(px + WINDOW_RADIUS + 1, width)
    patch = np.clip(residual[y0:y1, x0:x1], 0.0, None)
    total = patch.sum()
    if total <= 0:
        return float("nan")
    wy, wx = np.mgrid[y0:y1, x0:x1]
    cy = (patch * wy).sum() / total
    cx = (patch * wx).sum() / total
    variance = (patch * ((wy - cy) ** 2 + (wx - cx) ** 2)).sum() / total / 2.0
    return float(np.sqrt(max(variance, 0.0)))


def estimate_pipeline_psf(
    h5_path: Path,
    ids: list[str],
    id_to_h5_idx: dict[str, int],
    sample: int = PSF_SAMPLE,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Median PSF sigma per band for the objects in ``ids`` (one pipeline).

    Returns:
        Dictionary mapping band name to median sigma over high-S/N objects.
    """
    rng = np.random.default_rng(seed)
    chosen = list(ids) if len(ids) <= sample else list(rng.choice(ids, size=sample, replace=False))
    indices = np.array([id_to_h5_idx[oid] for oid in chosen], dtype=np.int64)
    per_band: dict[str, list[float]] = {band: [] for band in BANDS}
    with h5py.File(h5_path, "r") as hf:
        dataset = hf["images"]
        order = np.argsort(indices)
        images = dataset[indices[order].tolist()].astype(np.float64)
        images = images[np.argsort(order)]
    for bi, band in enumerate(BANDS):
        for image in images[:, bi]:
            sigma = peak_psf_sigma(image)
            if np.isfinite(sigma) and sigma > 0:
                per_band[band].append(sigma)
    return {
        band: float(np.median(values)) if values else float("nan")
        for band, values in per_band.items()
    }


def matched_blur_sigmas(
    source_sigma: np.ndarray, target_sigma: np.ndarray
) -> np.ndarray:
    """Per-band Gaussian sigma that makes ``source`` match ``target``.

    ``sqrt(max(target^2 - source^2, 0))``.  Zero means no blur is needed (the
    source is already at least as broad as the target); sharpening is never
    attempted.
    """
    src = np.asarray(source_sigma, dtype=np.float64)
    tgt = np.asarray(target_sigma, dtype=np.float64)
    if src.shape != tgt.shape:
        raise ValueError("source_sigma and target_sigma must have the same shape")
    if not np.isfinite(src).all() or not np.isfinite(tgt).all():
        raise ValueError("PSF sigmas must be finite")
    return np.sqrt(np.maximum(tgt**2 - src**2, 0.0))


def make_psf_matching(sigma_match: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Return an intervention that Gaussian-blurs each band by ``sigma_match``."""
    sigmas = np.asarray(sigma_match, dtype=np.float64)
    if sigmas.ndim != 1 or len(sigmas) != len(BANDS):
        raise ValueError(f"sigma_match must have shape ({len(BANDS)},)")

    def intervene(images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float64)
        out = np.empty_like(arr)
        for bi, sigma in enumerate(sigmas):
            out[:, bi] = (
                gaussian_filter(arr[:, bi], sigma=(0, sigma, sigma), mode="nearest")
                if sigma > 0
                else arr[:, bi]
            )
        return out

    return intervene


def pipeline_probe_auc(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    train_ids: list[str],
    test_ids: list[str],
    seed: int = SEED,
) -> float:
    """AUC of a scaled logistic pipeline probe (D1=0, D2=1) on held-out objects."""
    X_train = features.loc[train_ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_train = (meta.loc[train_ids, "pipeline_code"] == "D2").astype(int).to_numpy()
    X_test = features.loc[test_ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_test = (meta.loc[test_ids, "pipeline_code"] == "D2").astype(int).to_numpy()
    if len(np.unique(y_test)) < 2:
        return float("nan")
    probe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=seed))]
    )
    probe.fit(X_train, y_train)
    return float(roc_auc_score(y_test, probe.predict_proba(X_test)[:, 1]))


def run_psf_matching(
    h5_path: Path,
    manifest_path: Path,
    splits_path: Path,
    out_dir: Path,
    lens_features_path: Path = Path("data/processed_v3/lens_features_v3.parquet"),
    model_template: str = MODEL_TEMPLATE,
    n_boot: int = 1000,
    psf_sample: int = PSF_SAMPLE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Estimate PSFs, run the matched-PSF arms, and evaluate the frozen model."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_parquet(manifest_path)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    original_features = pd.read_parquet(lens_features_path).set_index("object_id")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
    h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}

    # One PSF estimate per pipeline from the MIXED train split (no test data).
    mixed_train = splits["settings"]["MIXED"]["train"]
    psf_rows: list[dict[str, Any]] = []
    pipeline_sigma: dict[str, np.ndarray] = {}
    for pipeline in PIPELINES:
        ids = [oid for oid in mixed_train if manifest_df.loc[oid, "pipeline_code"] == pipeline]
        estimates = estimate_pipeline_psf(
            h5_path, ids, id_to_h5_idx, sample=psf_sample, seed=seed
        )
        pipeline_sigma[pipeline] = np.array([estimates[band] for band in BANDS])
        for band in BANDS:
            psf_rows.append(
                {"pipeline": pipeline, "band": band, "sigma_px": estimates[band]}
            )
    psf_df = pd.DataFrame(psf_rows)
    psf_df.to_csv(out_dir / "psf_sigma_estimates.csv", index=False)
    print(psf_df.pivot(index="band", columns="pipeline", values="sigma_px").to_string(), flush=True)

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    models: dict[str, str] = {}

    for setting in SETTINGS:
        te_ids = splits["settings"][setting]["test"]
        te_pos = split_row_indices(manifest_df, te_ids)
        meta = manifest_df.iloc[te_pos].reset_index(drop=True)
        te_idx = np.array([id_to_h5_idx[oid] for oid in te_ids], dtype=np.int64)
        model_path = ROOT / model_template.format(setting=setting)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing feature model: {model_path}")
        models[setting] = str(model_path)
        model = load(model_path)

        pipelines_in_test = sorted(meta["pipeline_code"].unique())
        # Match every test pipeline towards the other pipeline's PSF.
        for target_pipeline in pipelines_in_test:
            other = "D2" if target_pipeline == "D1" else "D1"
            subset = (meta["pipeline_code"] == target_pipeline).to_numpy()
            meta_sub = meta.loc[subset].reset_index(drop=True)
            idx_sub = te_idx[subset]
            y_sub = meta_sub["target"].to_numpy(dtype=int)
            sigma_match = matched_blur_sigmas(
                pipeline_sigma[target_pipeline], pipeline_sigma[other]
            )
            no_op = bool(np.allclose(sigma_match, 0.0, atol=1e-6))
            arms: dict[str, Callable[[np.ndarray], np.ndarray]] = {
                "none": lambda images: np.asarray(images, dtype=np.float64),
                f"match_{target_pipeline}_to_{other}_psf": make_psf_matching(sigma_match),
            }
            probs: dict[str, np.ndarray] = {}
            for arm_name, intervention in arms.items():
                probe_auc = float("nan")
                if no_op and arm_name != "none":
                    # Sharpening is not attempted: reuse the control instead of
                    # re-extracting identical images.
                    probs[arm_name] = probs["none"]
                else:
                    X = extract_intervened_features(h5_path, idx_sub, intervention)
                    probs[arm_name] = model.predict_proba(
                        X[list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
                    )[:, 1]
                    if setting == "MIXED":
                        # Does the intervention actually reduce separability?
                        # Only the target rows are transformed; the other
                        # pipeline keeps its original features.
                        transformed = pd.DataFrame(
                            X.to_numpy(), index=meta_sub["object_id"], columns=list(LENS_FEATURE_NAMES)
                        )
                        combined = pd.concat(
                            [original_features.drop(index=meta_sub["object_id"].tolist()), transformed]
                        )
                        probe_auc = pipeline_probe_auc(
                            combined,
                            manifest_df,
                            splits["settings"]["MIXED"]["train"],
                            te_ids,
                            seed=seed,
                        )
                auc = float(roc_auc_score(y_sub, probs[arm_name]))
                summary_rows.append(
                    {
                        "setting": setting,
                        "test_pipeline": target_pipeline,
                        "arm": arm_name,
                        "no_op": no_op,
                        "n_objects": int(subset.sum()),
                        "sigma_match": json.dumps(dict(zip(BANDS, sigma_match.round(4).tolist()))),
                        "roc_auc": auc,
                        "pipeline_probe_auc": probe_auc,
                    }
                )
                print(
                    f"[psf][{setting}][{target_pipeline}->{other}][{arm_name}] AUC={auc:.4f} "
                    f"probe={probe_auc:.4f}",
                    flush=True,
                )
            strata = (
                meta_sub["pipeline_code"].astype(str) + "_" + meta_sub["class_code"].astype(str)
            ).to_numpy()
            if no_op:
                continue
            result = paired_stratified_bootstrap_delta(
                y_sub,
                probs[f"match_{target_pipeline}_to_{other}_psf"],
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
                        "test_pipeline": target_pipeline,
                        "comparison": f"match_{target_pipeline}_to_{other}_psf_minus_none",
                        "no_op": no_op,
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
    summary_df.to_csv(out_dir / "psf_matching_summary.csv", index=False)
    delta_df.to_csv(out_dir / "psf_matching_paired_deltas.csv", index=False)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/run_psf_matching_v3.py",
            ROOT / "scripts/run_image_interventions_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[h5_path, manifest_path, splits_path, lens_features_path, *(Path(p) for p in models.values())],
        config={
            "window_radius": WINDOW_RADIUS,
            "min_peak_snr": MIN_PEAK_SNR,
            "psf_sample": psf_sample,
            "n_boot": n_boot,
            "model": "lens_115 hist_gb (frozen)",
            "matching": "Gaussian blur of the sharper pipeline only",
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "psf_sigma": {pipeline: dict(zip(BANDS, values.tolist())) for pipeline, values in pipeline_sigma.items()},
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "psf_matching_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[psf] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the matched-PSF intervention."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/psf_matching"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--psf-sample", type=int, default=PSF_SAMPLE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_psf_matching(
        h5_path=args.h5,
        manifest_path=args.manifest,
        splits_path=args.splits,
        out_dir=args.out_dir,
        lens_features_path=args.lens_features,
        n_boot=args.n_boot,
        psf_sample=args.psf_sample,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
