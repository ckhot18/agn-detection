"""Phase 8: Controlled Image-Level Interventions for Domain-Shift Reduction (raw_v2).

Implements:
  - Arm A (Control): Original unmodified 56 E1 features.
  - Arm B (background_subtraction_only): Sigma-clipped (3-sigma) median subtraction per band.
  - Arm C (background_subtraction_plus_noise_normalization): Arm B + division by sigma-clipped std.
  - Arm D (intensity_normalization): Skipped (documented: destroys uncalibrated inter-band flux ratios).

Evaluates both pipeline separability (Phase 6) and lens detection (MIXED, D1_TO_D2, D2_TO_D1)
with 1,000-resample stratified bootstrap 95% CIs and generates a visual audit montage.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from astropy.stats import sigma_clipped_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.features import extract_features  # noqa: E402
from lensed_agn.fits_io import BANDS, read_image  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import evaluate_pipeline_subset, make_pipeline_model  # noqa: E402
from run_feature_ablation_v2 import evaluate_predictions  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402


SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")
EPS = 1e-6


def estimate_sigma_clipped_bg_and_noise(image: np.ndarray) -> tuple[float, float]:
    """Estimate background median and noise std via 3-sigma clipping on finite pixels."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise ValueError("Image contains no finite pixels")
    _, median, std = sigma_clipped_stats(finite, sigma=3.0, maxiters=5)
    bg = float(median)
    noise = max(float(std), EPS)
    return bg, noise


def transform_image(image: np.ndarray, arm: str) -> tuple[np.ndarray, float, float]:
    """Apply an image-level intervention without clipping negative values.

    Args:
        image: 2D float array for one band.
        arm: 'original', 'background_subtraction_only', or
             'background_subtraction_plus_noise_normalization'.

    Returns:
        Tuple of (transformed 2D array, estimated background, estimated noise).
    """
    arr = np.asarray(image, dtype=np.float64)
    bg, noise = estimate_sigma_clipped_bg_and_noise(arr)
    if arm == "original":
        return arr.copy(), bg, noise
    sub = arr - bg
    if arm == "background_subtraction_only":
        return sub, bg, noise
    if arm == "background_subtraction_plus_noise_normalization":
        return sub / noise, bg, noise
    raise ValueError(f"Unknown intervention arm: {arm}")


def extract_transformed_features(
    manifest_df: pd.DataFrame,
    project_root: Path,
    arm: str,
) -> pd.DataFrame:
    """Apply transformation arm to all objects and extract the 56 E1 features."""
    ordered = manifest_df.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for row in ordered.itertuples(index=False):
        images: dict[str, np.ndarray] = {}
        for band in BANDS:
            raw_img = read_image(project_root / getattr(row, f"path_{band}"))
            t_img, _, _ = transform_image(raw_img, arm=arm)
            images[band] = t_img
        feats = extract_features(images)
        feats.update(
            {
                "object_id": row.object_id,
                "pipeline_code": row.pipeline_code,
                "pipeline_name": row.pipeline_name,
                "class_code": row.class_code,
                "label": int(row.label),
            }
        )
        records.append(feats)
    meta_cols = ["object_id", "pipeline_code", "pipeline_name", "class_code", "label"]
    return pd.DataFrame(records).loc[:, [*E1_FEATURE_NAMES, *meta_cols]]


def run_domain_eval(df: pd.DataFrame, splits: dict[str, Any], n_boot: int = 1000) -> dict[str, Any]:
    """Evaluate pipeline separability (D1=0 vs D2=1) using HistGradientBoosting."""
    df = df.copy()
    df["pipeline_target"] = df["pipeline_code"].map({"D1": 0, "D2": 1})
    indexed = df.set_index("object_id", drop=False)
    mixed = splits["settings"]["MIXED"]
    tr, va, te = indexed.loc[mixed["train"]], indexed.loc[mixed["val"]], indexed.loc[mixed["test"]]

    feat_cols = list(E1_FEATURE_NAMES)
    m = make_pipeline_model("hist_gb", seed=SEED)
    m.fit(tr.loc[:, feat_cols].to_numpy(dtype=np.float64), tr["pipeline_target"].to_numpy(dtype=int))
    prob = m.predict_proba(te.loc[:, feat_cols].to_numpy(dtype=np.float64))[:, 1]

    lens_mask = (te["label"] == 1).to_numpy()
    nonlens_mask = (te["label"] == 0).to_numpy()
    return {
        "overall": evaluate_pipeline_subset(te, prob, n_boot=n_boot, seed=SEED),
        "lens_only": evaluate_pipeline_subset(te[lens_mask], prob[lens_mask], n_boot=n_boot, seed=SEED),
        "non_lens_only": evaluate_pipeline_subset(te[nonlens_mask], prob[nonlens_mask], n_boot=n_boot, seed=SEED),
    }


def run_lens_eval(df: pd.DataFrame, splits: dict[str, Any], arm: str, n_boot: int = 1000) -> list[dict[str, Any]]:
    """Evaluate classical lens-detection models across MIXED, D1_TO_D2, and D2_TO_D1."""
    df = df.copy()
    df["group"] = df["pipeline_code"] + "_" + df["class_code"]
    indexed = df.set_index("object_id", drop=False)
    feat_cols = list(E1_FEATURE_NAMES)
    rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        part = splits["settings"][setting]
        tr, va, te = indexed.loc[part["train"]], indexed.loc[part["val"]], indexed.loc[part["test"]]
        X_tr = tr.loc[:, feat_cols].to_numpy(dtype=np.float64)
        y_tr = tr["label"].to_numpy(dtype=int)
        X_va = va.loc[:, feat_cols].to_numpy(dtype=np.float64)
        y_va = va["label"].to_numpy(dtype=int)
        X_te = te.loc[:, feat_cols].to_numpy(dtype=np.float64)
        strata_col = "group" if setting == "MIXED" else "label"

        best_val_auc = -1.0
        best_row: dict[str, Any] | None = None
        for model_key in MODELS:
            est, _ = make_model(model_key, seed=SEED)
            est.fit(X_tr, y_tr)
            p_va = est.predict_proba(X_va)[:, 1]
            val_auc = float(roc_auc_score(y_va, p_va))
            val_th = select_val_f1_threshold(y_va, p_va)
            p_te = est.predict_proba(X_te)[:, 1]
            ev = evaluate_predictions(te, p_te, strata_col=strata_col, val_threshold=val_th, n_boot=n_boot, seed=SEED)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_row = {"arm": arm, "setting": setting, "model": model_key, "val_roc_auc": val_auc, **ev}
        assert best_row is not None
        rows.append(best_row)
    return rows


def generate_visual_audit(manifest_df: pd.DataFrame, project_root: Path, out_path: Path) -> None:
    """Create visual audit montage (i-band) for 4 representative objects across 3 arms."""
    picks = [
        manifest_df[(manifest_df["pipeline_code"] == p) & (manifest_df["class_code"] == c)].sort_values("object_id").iloc[0]
        for p, c in (("D1", "L"), ("D1", "N"), ("D2", "L"), ("D2", "N"))
    ]
    arms = ("original", "background_subtraction_only", "background_subtraction_plus_noise_normalization")
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    for r_idx, row in enumerate(picks):
        raw = read_image(project_root / row.path_i)
        for c_idx, arm in enumerate(arms):
            t_img, _, _ = transform_image(raw, arm=arm)
            ax = axes[r_idx, c_idx]
            vmin, vmax = np.percentile(t_img, [1.0, 99.5])
            ax.imshow(t_img, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(arm.replace("_", " "), fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f"{row.pipeline_code}_{row.class_code}\n{row.object_id}", fontsize=9)
    fig.suptitle("Phase 8 Visual Audit (i-band, 1st-99.5th percentile display)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    """Run Phase 8 controlled image-level interventions."""
    parser = argparse.ArgumentParser(description="Run Phase 8 image interventions on raw_v2.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim_v2/manifest_v2.parquet")
    parser.add_argument("--orig-features", type=Path, default=ROOT / "data/processed_v2/e1_features_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    out_dir = ROOT / "experiments/image_interventions_v2"
    (out_dir / "transformed_features").mkdir(parents=True, exist_ok=True)
    (out_dir / "domain_metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "lens_detection_metrics").mkdir(parents=True, exist_ok=True)

    arms = ("original", "background_subtraction_only", "background_subtraction_plus_noise_normalization")
    domain_summary: dict[str, Any] = {}
    lens_rows: list[dict[str, Any]] = []

    for arm in arms:
        if arm == "original":
            feat_df = pd.read_parquet(args.orig_features)
        else:
            feat_df = extract_transformed_features(manifest_df, project_root=ROOT, arm=arm)
            feat_df.to_parquet(out_dir / "transformed_features" / f"{arm}.parquet", index=False)

        domain_summary[arm] = run_domain_eval(feat_df, splits, n_boot=args.n_boot)
        lens_rows.extend(run_lens_eval(feat_df, splits, arm=arm, n_boot=args.n_boot))

    (out_dir / "domain_metrics" / "domain_separability.json").write_text(
        json.dumps(domain_summary, indent=2), encoding="utf-8"
    )
    lens_df = pd.DataFrame(lens_rows)
    lens_df.to_csv(out_dir / "lens_detection_metrics" / "lens_comparison.csv", index=False)

    generate_visual_audit(manifest_df, ROOT, out_dir / "visual_audit" / "fig1_visual_audit_iband.png")

    meta = {
        "experiment_id": "PHASE8-IMAGE-INTERVENTIONS-V2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "manifest_sha256": sha256_file(args.manifest),
        "splits_sha256": sha256_file(args.splits),
        "seed": SEED,
        "arms_evaluated": list(arms),
        "arm_d_skipped_reason": "Uncalibrated pixel units; intensity normalization destroys inter-band flux ratios.",
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Domain Separability (HistGB Pipeline ROC-AUC):")
    for arm in arms:
        d = domain_summary[arm]
        print(f"  {arm}: overall={d['overall']['roc_auc']:.4f}, lens={d['lens_only']['roc_auc']:.4f}, non_lens={d['non_lens_only']['roc_auc']:.4f}")
    print("\nLens Detection (Validation-Selected Best Model ROC-AUC):")
    print(lens_df.pivot(index="arm", columns="setting", values="roc_auc")[list(SETTINGS)].round(4).to_string())


if __name__ == "__main__":
    main()
