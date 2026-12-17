"""Phase 9: Transformation Impact and Asymmetric Transfer Analysis (raw_v2).

Diagnostic analysis of why Phase 8 image-level interventions produce asymmetric
cross-pipeline lens-detection results:
  - Investigation A: Per-band estimated background & noise distributions by group.
  - Investigation B: Feature-level transformation impact (56 E1 features).
  - Investigation C: Source-train vs target-test domain mismatch & class separation.
  - Investigation D: Paired bootstrap (2,000 resamples) for AUC differences vs original.
  - Investigation E: 5-band visual audit across 4 representative objects.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

from lensed_agn.fits_io import BANDS, read_image  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import build_feature_groups, compute_cohens_d  # noqa: E402
from run_image_interventions_v2 import estimate_sigma_clipped_bg_and_noise, transform_image  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402


SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")
ARMS: tuple[str, ...] = (
    "original",
    "background_subtraction_only",
    "background_subtraction_plus_noise_normalization",
)


def compute_bg_noise_distributions(manifest_df: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    """Investigation A: Compute per-band sigma-clipped background and noise for all objects."""
    rows: list[dict[str, Any]] = []
    for row in manifest_df.itertuples(index=False):
        group = f"{row.pipeline_code}_{row.class_code}"
        for band in BANDS:
            img = read_image(project_root / getattr(row, f"path_{band}"))
            bg, noise = estimate_sigma_clipped_bg_and_noise(img)
            rows.append(
                {
                    "object_id": row.object_id,
                    "group": group,
                    "pipeline_code": row.pipeline_code,
                    "class_code": row.class_code,
                    "band": band,
                    "est_background": bg,
                    "est_noise_std": noise,
                }
            )
    raw_df = pd.DataFrame(rows)
    summary = (
        raw_df.groupby(["group", "band"])[["est_background", "est_noise_std"]]
        .agg(["count", "mean", "std", "median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
    )
    summary.columns = [
        f"{col}_{stat}" if stat not in ("<lambda_0>", "<lambda_1>") else f"{col}_{'q25' if stat == '<lambda_0>' else 'q75'}"
        for col, stat in summary.columns
    ]
    return summary.reset_index()


def compute_feature_impact(
    arm_dfs: dict[str, pd.DataFrame],
    feature_to_group: dict[str, str],
) -> pd.DataFrame:
    """Investigation B: Compare 56 E1 features across original and transformed arms."""
    orig = arm_dfs["original"].sort_values("object_id").reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for arm in ("background_subtraction_only", "background_subtraction_plus_noise_normalization"):
        trans = arm_dfs[arm].sort_values("object_id").reset_index(drop=True)
        assert (orig["object_id"] == trans["object_id"]).all()
        for feat in E1_FEATURE_NAMES:
            x0 = orig[feat].to_numpy(dtype=np.float64)
            x1 = trans[feat].to_numpy(dtype=np.float64)
            diff = x1 - x0
            rows.append(
                {
                    "arm": arm,
                    "feature": feat,
                    "group": feature_to_group[feat],
                    "orig_median": float(np.median(x0)),
                    "trans_median": float(np.median(x1)),
                    "mean_change": float(np.mean(diff)),
                    "median_change": float(np.median(diff)),
                    "abs_median_change": float(np.abs(np.median(diff))),
                    "cohens_d_trans_vs_orig": compute_cohens_d(x0, x1),
                }
            )
    return pd.DataFrame(rows)


def compute_domain_mismatch_and_separation(
    arm_dfs: dict[str, pd.DataFrame],
    splits: dict[str, Any],
    feature_to_group: dict[str, str],
) -> pd.DataFrame:
    """Investigation C: Compare D1 vs D2 feature mismatch (Cohen's d) across arms."""
    rows: list[dict[str, Any]] = []
    for arm, df in arm_dfs.items():
        d1 = df[df["pipeline_code"] == "D1"]
        d2 = df[df["pipeline_code"] == "D2"]
        for feat in E1_FEATURE_NAMES:
            d_all = compute_cohens_d(d1[feat].to_numpy(), d2[feat].to_numpy())
            d_lens = compute_cohens_d(
                d1[d1["label"] == 1][feat].to_numpy(),
                d2[d2["label"] == 1][feat].to_numpy(),
            )
            d_nonlens = compute_cohens_d(
                d1[d1["label"] == 0][feat].to_numpy(),
                d2[d2["label"] == 0][feat].to_numpy(),
            )
            rows.append(
                {
                    "arm": arm,
                    "feature": feat,
                    "group": feature_to_group[feat],
                    "cohens_d_all": d_all,
                    "abs_d_all": abs(d_all),
                    "cohens_d_lens": d_lens,
                    "cohens_d_nonlens": d_nonlens,
                }
            )
    return pd.DataFrame(rows)


def paired_bootstrap_auc_diffs(
    arm_dfs: dict[str, pd.DataFrame],
    splits: dict[str, Any],
    n_boot: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Investigation D: Paired bootstrap (2,000 resamples) for AUC and delta-AUC vs original."""
    probs_by_setting_arm: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, str]] = {}

    for setting in SETTINGS:
        part = splits["settings"][setting]
        for arm, df in arm_dfs.items():
            df_idx = df.copy()
            df_idx["group"] = df_idx["pipeline_code"] + "_" + df_idx["class_code"]
            indexed = df_idx.set_index("object_id", drop=False)
            tr, va, te = indexed.loc[part["train"]], indexed.loc[part["val"]], indexed.loc[part["test"]]
            feat_cols = list(E1_FEATURE_NAMES)
            X_tr, y_tr = tr.loc[:, feat_cols].to_numpy(dtype=np.float64), tr["label"].to_numpy(dtype=int)
            X_va, y_va = va.loc[:, feat_cols].to_numpy(dtype=np.float64), va["label"].to_numpy(dtype=int)
            X_te, y_te = te.loc[:, feat_cols].to_numpy(dtype=np.float64), te["label"].to_numpy(dtype=int)

            best_val_auc = -1.0
            best_prob = None
            best_model = ""
            for m_key in MODELS:
                est, _ = make_model(m_key, seed=SEED)
                est.fit(X_tr, y_tr)
                v_auc = float(roc_auc_score(y_va, est.predict_proba(X_va)[:, 1]))
                if v_auc > best_val_auc:
                    best_val_auc = v_auc
                    best_prob = est.predict_proba(X_te)[:, 1]
                    best_model = m_key

            strata = te["group"].to_numpy() if setting == "MIXED" else y_te
            probs_by_setting_arm[(setting, arm)] = (y_te, best_prob, strata, best_model)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        y_orig, p_orig, strata, m_orig = probs_by_setting_arm[(setting, "original")]
        unique_strata = np.unique(strata)
        strata_indices = [np.flatnonzero(strata == s) for s in unique_strata]

        # Generate identical bootstrap indices for all 3 arms in this setting
        boot_indices = [
            np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in strata_indices])
            for _ in range(n_boot)
        ]

        for arm in ARMS:
            y_arm, p_arm, _, m_arm = probs_by_setting_arm[(setting, arm)]
            assert np.array_equal(y_orig, y_arm)
            auc_point = float(roc_auc_score(y_arm, p_arm))
            delta_point = auc_point - float(roc_auc_score(y_orig, p_orig))

            aucs: list[float] = []
            deltas: list[float] = []
            for b_idx in boot_indices:
                yb = y_arm[b_idx]
                if len(np.unique(yb)) < 2:
                    continue
                a_arm = float(roc_auc_score(yb, p_arm[b_idx]))
                a_orig = float(roc_auc_score(yb, p_orig[b_idx]))
                aucs.append(a_arm)
                deltas.append(a_arm - a_orig)

            rows.append(
                {
                    "setting": setting,
                    "arm": arm,
                    "selected_model": m_arm,
                    "roc_auc": auc_point,
                    "auc_ci95_low": float(np.percentile(aucs, 2.5)),
                    "auc_ci95_high": float(np.percentile(aucs, 97.5)),
                    "delta_auc_vs_orig": delta_point,
                    "delta_ci95_low": float(np.percentile(deltas, 2.5)),
                    "delta_ci95_high": float(np.percentile(deltas, 97.5)),
                    "significant_diff_zero": bool(
                        np.percentile(deltas, 2.5) > 0.0 or np.percentile(deltas, 97.5) < 0.0
                    ) if arm != "original" else False,
                }
            )
    return pd.DataFrame(rows)


def generate_5band_visual_audit(manifest_df: pd.DataFrame, project_root: Path, out_dir: Path) -> None:
    """Investigation E: 5-band visual audit for 4 representative objects across 3 arms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = [
        manifest_df[(manifest_df["pipeline_code"] == p) & (manifest_df["class_code"] == c)].sort_values("object_id").iloc[0]
        for p, c in (("D1", "L"), ("D1", "N"), ("D2", "L"), ("D2", "N"))
    ]
    for row in picks:
        fig, axes = plt.subplots(3, len(BANDS), figsize=(12, 7.2))
        for r_idx, arm in enumerate(ARMS):
            for c_idx, band in enumerate(BANDS):
                raw = read_image(project_root / getattr(row, f"path_{band}"))
                t_img, _, _ = transform_image(raw, arm=arm)
                ax = axes[r_idx, c_idx]
                vmin, vmax = np.percentile(t_img, [1.0, 99.5])
                ax.imshow(t_img, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_idx == 0:
                    ax.set_title(f"{band}-band")
                if c_idx == 0:
                    ax.set_ylabel(arm.replace("_", "\n"), fontsize=8)
        fig.suptitle(f"5-Band Visual Audit: {row.object_id} ({row.pipeline_name} {row.class_code})", fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / f"visual_audit_{row.object_id}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    """Run Phase 9 Transformation Impact and Asymmetric Transfer Analysis."""
    parser = argparse.ArgumentParser(description="Run Phase 9 transformation impact analysis.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim_v2/manifest_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    groups = build_feature_groups(E1_FEATURE_NAMES)
    f2g = {f: g for g, fs in groups.items() for f in fs}

    arm_dfs = {
        "original": pd.read_parquet(ROOT / "data/processed_v2/e1_features_v2.parquet"),
        "background_subtraction_only": pd.read_parquet(
            ROOT / "experiments/image_interventions_v2/transformed_features/background_subtraction_only.parquet"
        ),
        "background_subtraction_plus_noise_normalization": pd.read_parquet(
            ROOT / "experiments/image_interventions_v2/transformed_features/background_subtraction_plus_noise_normalization.parquet"
        ),
    }

    out_dir = ROOT / "experiments/transformation_impact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    bg_noise_df = compute_bg_noise_distributions(manifest_df, ROOT)
    bg_noise_df.to_csv(out_dir / "bg_noise_distributions.csv", index=False)

    feat_impact_df = compute_feature_impact(arm_dfs, f2g)
    feat_impact_df.to_csv(out_dir / "feature_transformation_impact.csv", index=False)

    mismatch_df = compute_domain_mismatch_and_separation(arm_dfs, splits, f2g)
    mismatch_df.to_csv(out_dir / "domain_mismatch_comparison.csv", index=False)

    paired_df = paired_bootstrap_auc_diffs(arm_dfs, splits, n_boot=args.n_boot, seed=SEED)
    paired_df.to_csv(out_dir / "paired_bootstrap_results.csv", index=False)

    generate_5band_visual_audit(manifest_df, ROOT, out_dir / "visual_audit")

    meta = {
        "experiment_id": "PHASE9-TRANSFORMATION-IMPACT-V2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "manifest_sha256": sha256_file(args.manifest),
        "splits_sha256": sha256_file(args.splits),
        "n_boot": args.n_boot,
        "seed": SEED,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Paired Bootstrap Results (n_boot=2000):")
    print(
        paired_df[
            ["setting", "arm", "roc_auc", "auc_ci95_low", "auc_ci95_high", "delta_auc_vs_orig", "delta_ci95_low", "delta_ci95_high", "significant_diff_zero"]
        ].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
