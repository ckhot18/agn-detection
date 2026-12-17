"""Phase 7: Feature-Group Ablation for Cross-Pipeline Lens Detection (raw_v2).

Evaluates 9 feature configurations (full 56, 4 leave-one-group-out, 4 group-only)
across MIXED, D1_TO_D2, and D2_TO_D1 using LogisticRegression, ExtraTrees, and
HistGradientBoosting on the fixed splits_v2.json partitions.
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import build_feature_groups  # noqa: E402
from train_baselines_v2 import (  # noqa: E402
    make_model,
    select_val_f1_threshold,
    stratified_bootstrap_ci,
)


SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")


def build_ablation_configs(groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Build the 9 feature configurations (all, leave-one-out, group-only)."""
    all_feats = list(E1_FEATURE_NAMES)
    configs: dict[str, list[str]] = {"all_features": all_feats}
    for g_name, g_cols in groups.items():
        g_set = set(g_cols)
        configs[f"without_{g_name}"] = [f for f in all_feats if f not in g_set]
    for g_name, g_cols in groups.items():
        configs[f"only_{g_name}"] = list(g_cols)
    return configs


def evaluate_predictions(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    strata_col: str,
    val_threshold: float,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, Accuracy, Precision, Recall, F1, CM, and 95% CIs."""
    y_true = sub_df["label"].to_numpy(dtype=int)
    pred = (prob >= val_threshold).astype(int)
    pred_050 = (prob >= 0.50).astype(int)
    ci = stratified_bootstrap_ci(y_true, prob, sub_df[strata_col].to_numpy(), n_boot=n_boot, seed=seed)

    # Class-conditional accuracy (TPR for lens, TNR for non-lens) at threshold 0.50
    lens_mask = y_true == 1
    nonlens_mask = y_true == 0
    lens_acc_050 = float((pred_050[lens_mask] == 1).mean()) if lens_mask.any() else 0.0
    nonlens_acc_050 = float((pred_050[nonlens_mask] == 0).mean()) if nonlens_mask.any() else 0.0

    return {
        "n_objects": int(len(sub_df)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "roc_auc_ci95_low": ci["roc_auc"]["ci95_low"],
        "roc_auc_ci95_high": ci["roc_auc"]["ci95_high"],
        "ap": float(average_precision_score(y_true, prob)),
        "ap_ci95_low": ci["average_precision"]["ci95_low"],
        "ap_ci95_high": ci["average_precision"]["ci95_high"],
        "accuracy_050": float(accuracy_score(y_true, pred_050)),
        "precision_050": float(precision_score(y_true, pred_050, zero_division=0)),
        "recall_050": float(recall_score(y_true, pred_050, zero_division=0)),
        "f1_050": float(f1_score(y_true, pred_050, zero_division=0)),
        "cm_050": confusion_matrix(y_true, pred_050, labels=[0, 1]).tolist(),
        "lens_tpr_050": lens_acc_050,
        "nonlens_tnr_050": nonlens_acc_050,
        "val_thresh": float(val_threshold),
        "f1_val": float(f1_score(y_true, pred, zero_division=0)),
    }


def generate_ablation_plots(best_df: pd.DataFrame, plots_dir: Path) -> None:
    """Generate comparison bar plots for all 9 feature configurations."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    order = [
        "all_features",
        "without_background_noise",
        "without_brightness_intensity",
        "without_shape_morphology",
        "without_spatial_peaks",
        "only_background_noise",
        "only_brightness_intensity",
        "only_shape_morphology",
        "only_spatial_peaks",
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(order))
    width = 0.25
    colors = {"MIXED": "#1f77b4", "D1_TO_D2": "#2ca02c", "D2_TO_D1": "#d62728"}
    for idx, setting in enumerate(SETTINGS):
        sub = best_df[best_df["setting"] == setting].set_index("config").loc[order]
        vals = sub["roc_auc"].to_numpy()
        err_lo = vals - sub["roc_auc_ci95_low"].to_numpy()
        err_hi = sub["roc_auc_ci95_high"].to_numpy() - vals
        ax.bar(x + (idx - 1) * width, vals, width=width, yerr=[err_lo, err_hi], capsize=3, label=setting, color=colors[setting], alpha=0.9)

    ax.axhline(0.5, color="black", linestyle="--", alpha=0.4, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=28, ha="right")
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("Test ROC-AUC (95% stratified bootstrap CI)")
    ax.set_title("Phase 7 Feature-Group Ablation: Validation-Selected Best Model per Setting")
    ax.legend(loc="lower left", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig1_ablation_roc_auc_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    """Run Phase 7 feature-group ablation experiments."""
    parser = argparse.ArgumentParser(description="Run Phase 7 feature-group ablation on raw_v2.")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed_v2/e1_features_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    df = pd.read_parquet(args.features)
    df["group"] = df["pipeline_code"] + "_" + df["class_code"]
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    groups = build_feature_groups(E1_FEATURE_NAMES)
    ablation_configs = build_ablation_configs(groups)

    out_dir = ROOT / "experiments/feature_ablation_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    indexed = df.set_index("object_id", drop=False)

    all_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        part = splits["settings"][setting]
        tr_ids, va_ids, te_ids = part["train"], part["val"], part["test"]
        assert not (set(tr_ids) & set(va_ids)) and not (set(tr_ids) & set(te_ids)) and not (set(va_ids) & set(te_ids))

        train_df, val_df, test_df = indexed.loc[tr_ids], indexed.loc[va_ids], indexed.loc[te_ids]
        y_train = train_df["label"].to_numpy(dtype=int)
        y_val = val_df["label"].to_numpy(dtype=int)
        strata_col = "group" if setting == "MIXED" else "label"

        for cfg_name, feat_cols in ablation_configs.items():
            X_train = train_df.loc[:, feat_cols].to_numpy(dtype=np.float64)
            X_val = val_df.loc[:, feat_cols].to_numpy(dtype=np.float64)
            X_test = test_df.loc[:, feat_cols].to_numpy(dtype=np.float64)

            best_val_auc = -1.0
            best_row: dict[str, Any] | None = None

            for model_key in MODELS:
                est, _ = make_model(model_key, seed=SEED)
                est.fit(X_train, y_train)
                prob_val = est.predict_proba(X_val)[:, 1]
                val_auc = float(roc_auc_score(y_val, prob_val))
                val_thresh = select_val_f1_threshold(y_val, prob_val)
                prob_test = est.predict_proba(X_test)[:, 1]

                ev = evaluate_predictions(test_df, prob_test, strata_col=strata_col, val_threshold=val_thresh, n_boot=args.n_boot, seed=SEED)
                row = {
                    "setting": setting,
                    "config": cfg_name,
                    "n_features": len(feat_cols),
                    "model": model_key,
                    "val_roc_auc": val_auc,
                    **ev,
                }
                all_rows.append(row)

                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_row = dict(row)

            assert best_row is not None
            best_rows.append(best_row)

    all_df = pd.DataFrame(all_rows)
    best_df = pd.DataFrame(best_rows)

    # Compute delta vs all_features for each setting
    base_map = best_df[best_df["config"] == "all_features"].set_index("setting")[["roc_auc", "ap"]].to_dict("index")
    best_df["delta_auc_vs_all"] = [r["roc_auc"] - base_map[r["setting"]]["roc_auc"] for _, r in best_df.iterrows()]
    best_df["delta_ap_vs_all"] = [r["ap"] - base_map[r["setting"]]["ap"] for _, r in best_df.iterrows()]

    all_df.to_csv(out_dir / "ablation_all_models.csv", index=False)
    best_df.to_csv(out_dir / "ablation_best_per_setting.csv", index=False)

    # Pivot summary table for easy reading
    pivot = best_df.pivot(index="config", columns="setting", values="roc_auc")[list(SETTINGS)]
    pivot.to_csv(out_dir / "ablation_roc_auc_pivot.csv")

    meta = {
        "experiment_id": "PHASE7-FEATURE-ABLATION-V2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "features_sha256": sha256_file(args.features),
        "splits_sha256": sha256_file(args.splits),
        "seed": SEED,
        "feature_groups": groups,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    generate_ablation_plots(best_df, out_dir / "plots")

    print("Phase 7 Ablation Summary (Validation-Selected Best Model ROC-AUC):")
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()
