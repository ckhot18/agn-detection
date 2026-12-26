"""Phase 10: Feature-Level Domain Adaptation using CORAL (raw_v2).

Evaluates CORAL in both transfer directions (D1 -> D2 and D2 -> D1) on:
  1. Original 56 E1 features
  2. Background-subtracted 56 E1 features (from Phase 8)
Using paired bootstrap (2,000 resamples) against the original baselines,
plus feature-level covariance/mean alignment diagnostics.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.coral import CoralAligner  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import evaluate_pipeline_subset, make_pipeline_model  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402


SEED = 42
DIRECTIONS: tuple[str, ...] = ("D1_TO_D2", "D2_TO_D1")
MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")


def run_coral_direction(
    df: pd.DataFrame,
    splits: dict[str, Any],
    direction: str,
    reg: float = 1e-3,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run CORAL adaptation and paired bootstrap evaluation for one transfer direction."""
    src_code, tgt_code = ("D1", "D2") if direction == "D1_TO_D2" else ("D2", "D1")
    src_setting = direction
    tgt_train_setting = "D2_TO_D1" if direction == "D1_TO_D2" else "D1_TO_D2"

    indexed = df.set_index("object_id", drop=False)
    feat_cols = list(E1_FEATURE_NAMES)

    src_tr = indexed.loc[splits["settings"][src_setting]["train"]]
    src_va = indexed.loc[splits["settings"][src_setting]["val"]]
    tgt_tr_unlabeled = indexed.loc[splits["settings"][tgt_train_setting]["train"]]
    tgt_te = indexed.loc[splits["settings"][src_setting]["test"]]

    # Verify zero overlap between target train (unlabeled) and target test
    assert not (set(tgt_tr_unlabeled["object_id"]) & set(tgt_te["object_id"]))

    X_src_tr = src_tr.loc[:, feat_cols].to_numpy(dtype=np.float64)
    y_src_tr = src_tr["label"].to_numpy(dtype=int)
    X_src_va = src_va.loc[:, feat_cols].to_numpy(dtype=np.float64)
    y_src_va = src_va["label"].to_numpy(dtype=int)
    X_tgt_tr = tgt_tr_unlabeled.loc[:, feat_cols].to_numpy(dtype=np.float64)
    X_tgt_te = tgt_te.loc[:, feat_cols].to_numpy(dtype=np.float64)
    y_tgt_te = tgt_te["label"].to_numpy(dtype=int)

    # Standardize on source train before CORAL so covariance regularization is scale-consistent
    scaler = StandardScaler().fit(X_src_tr)
    Xs_tr_s = scaler.transform(X_src_tr)
    Xs_va_s = scaler.transform(X_src_va)
    Xt_tr_s = scaler.transform(X_tgt_tr)
    Xt_te_s = scaler.transform(X_tgt_te)

    coral = CoralAligner(reg=reg).fit(Xs_tr_s, Xt_tr_s)
    Xs_tr_coral = coral.transform(Xs_tr_s)
    Xs_va_coral = coral.transform(Xs_va_s)

    # Domain-alignment diagnostics (Frobenius norm of mean & covariance diff)
    mean_diff_before = float(np.linalg.norm(Xs_tr_s.mean(axis=0) - Xt_tr_s.mean(axis=0)))
    mean_diff_after = float(np.linalg.norm(Xs_tr_coral.mean(axis=0) - Xt_tr_s.mean(axis=0)))
    cov_diff_before = float(np.linalg.norm(np.cov(Xs_tr_s, rowvar=False) - np.cov(Xt_tr_s, rowvar=False), ord="fro"))
    cov_diff_after = float(np.linalg.norm(np.cov(Xs_tr_coral, rowvar=False) - np.cov(Xt_tr_s, rowvar=False), ord="fro"))

    # Select best model on source-validation (original vs CORAL)
    results: dict[str, Any] = {
        "diagnostics": {
            "mean_diff_before": mean_diff_before,
            "mean_diff_after": mean_diff_after,
            "cov_fro_before": cov_diff_before,
            "cov_fro_after": cov_diff_after,
        },
        "models": {},
    }

    best_orig_val, best_orig_prob, best_orig_key = -1.0, None, ""
    best_coral_val, best_coral_prob, best_coral_key = -1.0, None, ""

    for m_key in MODELS:
        # Original
        m_orig, _ = make_model(m_key, seed=SEED)
        m_orig.fit(Xs_tr_s, y_src_tr)
        v_auc_o = float(roc_auc_score(y_src_va, m_orig.predict_proba(Xs_va_s)[:, 1]))
        p_te_o = m_orig.predict_proba(Xt_te_s)[:, 1]
        if v_auc_o > best_orig_val:
            best_orig_val, best_orig_prob, best_orig_key = v_auc_o, p_te_o, m_key

        # CORAL
        m_coral, _ = make_model(m_key, seed=SEED)
        m_coral.fit(Xs_tr_coral, y_src_tr)
        v_auc_c = float(roc_auc_score(y_src_va, m_coral.predict_proba(Xs_va_coral)[:, 1]))
        p_te_c = m_coral.predict_proba(Xt_te_s)[:, 1]
        if v_auc_c > best_coral_val:
            best_coral_val, best_coral_prob, best_coral_key = v_auc_c, p_te_c, m_key

        results["models"][m_key] = {
            "orig_val_auc": v_auc_o,
            "orig_test_auc": float(roc_auc_score(y_tgt_te, p_te_o)),
            "orig_test_ap": float(average_precision_score(y_tgt_te, p_te_o)),
            "coral_val_auc": v_auc_c,
            "coral_test_auc": float(roc_auc_score(y_tgt_te, p_te_c)),
            "coral_test_ap": float(average_precision_score(y_tgt_te, p_te_c)),
        }

    # Paired bootstrap (2,000 resamples) comparing validation-selected CORAL vs Original
    rng = np.random.default_rng(SEED)
    idx_0 = np.flatnonzero(y_tgt_te == 0)
    idx_1 = np.flatnonzero(y_tgt_te == 1)
    aucs_o, aucs_c, deltas = [], [], []
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(idx_0, size=len(idx_0), replace=True), rng.choice(idx_1, size=len(idx_1), replace=True)])
        ao = float(roc_auc_score(y_tgt_te[b_idx], best_orig_prob[b_idx]))
        ac = float(roc_auc_score(y_tgt_te[b_idx], best_coral_prob[b_idx]))
        aucs_o.append(ao)
        aucs_c.append(ac)
        deltas.append(ac - ao)

    results["paired_bootstrap"] = {
        "orig_selected_model": best_orig_key,
        "orig_test_auc": float(roc_auc_score(y_tgt_te, best_orig_prob)),
        "orig_auc_ci95": [float(np.percentile(aucs_o, 2.5)), float(np.percentile(aucs_o, 97.5))],
        "coral_selected_model": best_coral_key,
        "coral_test_auc": float(roc_auc_score(y_tgt_te, best_coral_prob)),
        "coral_auc_ci95": [float(np.percentile(aucs_c, 2.5)), float(np.percentile(aucs_c, 97.5))],
        "delta_auc": float(roc_auc_score(y_tgt_te, best_coral_prob) - roc_auc_score(y_tgt_te, best_orig_prob)),
        "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "significant_diff_zero": bool(np.percentile(deltas, 2.5) > 0.0 or np.percentile(deltas, 97.5) < 0.0),
    }
    return results


def main() -> None:
    """Run Phase 10 CORAL experiments on original and background-subtracted features."""
    parser = argparse.ArgumentParser(description="Run Phase 10 CORAL domain adaptation.")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    feature_sets = {
        "original": pd.read_parquet(ROOT / "data/processed_v2/e1_features_v2.parquet"),
        "background_subtraction_only": pd.read_parquet(
            ROOT / "experiments/image_interventions_v2/transformed_features/background_subtraction_only.parquet"
        ),
    }

    out_dir = ROOT / "experiments/coral_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {}

    for fs_name, df in feature_sets.items():
        all_results[fs_name] = {}
        for direction in DIRECTIONS:
            all_results[fs_name][direction] = run_coral_direction(df, splits, direction=direction, n_boot=args.n_boot)

    (out_dir / "coral_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Summary print
    for fs_name, dirs in all_results.items():
        print(f"\n=== {fs_name} ===")
        for d_name, res in dirs.items():
            pb = res["paired_bootstrap"]
            diag = res["diagnostics"]
            print(
                f"  {d_name}: orig={pb['orig_test_auc']:.4f} ({pb['orig_selected_model']}) -> "
                f"CORAL={pb['coral_test_auc']:.4f} ({pb['coral_selected_model']}), "
                f"delta={pb['delta_auc']:+.4f} {pb['delta_ci95']}, sig={pb['significant_diff_zero']} | "
                f"cov_fro: {diag['cov_fro_before']:.2f}->{diag['cov_fro_after']:.2f}"
            )


if __name__ == "__main__":
    main()
