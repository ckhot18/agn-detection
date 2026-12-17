"""Stages 4-6: Train and evaluate the 5-band CNN baseline on raw_v2.

Trains FiveBandCNN on MIXED, D1_TO_D2, and D2_TO_D1 using the exact fixed
splits in data/interim_v2/splits_v2.json, training-only per-band channel
standardization, AdamW + BCEWithLogitsLoss, and validation-based early stopping.
Evaluates with 1,000-resample stratified bootstrap 95% CIs and compares against
the classical ML baselines.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_data import FiveBandFitsDataset, fit_channel_stats  # noqa: E402
from lensed_agn.cnn_model import FiveBandCNN  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from train_baselines_v2 import select_val_f1_threshold, stratified_bootstrap_ci  # noqa: E402


SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")


def set_deterministic(seed: int = SEED) -> None:
    """Set random seeds and deterministic flags for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    """Run inference and return (probabilities, mean BCE loss)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        total_n += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0), total_loss / max(total_n, 1)


def compute_full_metrics(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    strata_col: str,
    val_threshold: float,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, Accuracy, Precision, Recall, F1, CM, and 95% CIs."""
    y_true = sub_df["label"].to_numpy(dtype=int)
    ci = stratified_bootstrap_ci(y_true, prob, sub_df[strata_col].to_numpy(), n_boot=n_boot, seed=seed)

    def _thresh_block(th: float) -> dict[str, Any]:
        pred = (prob >= th).astype(int)
        return {
            "threshold": float(th),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        }

    return {
        "n_objects": int(len(sub_df)),
        "positive_count": int(y_true.sum()),
        "negative_count": int((1 - y_true).sum()),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "roc_auc_ci95": ci["roc_auc"],
        "average_precision": float(average_precision_score(y_true, prob)),
        "average_precision_ci95": ci["average_precision"],
        "at_threshold_0_50": _thresh_block(0.50),
        "at_val_f1_threshold": _thresh_block(val_threshold),
    }


def train_one_setting(
    setting: str,
    manifest_df: pd.DataFrame,
    splits: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    epochs: int = 40,
    patience: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_boot: int = 1000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train FiveBandCNN for one setting, save artifacts, and return metrics + history."""
    set_deterministic(SEED)
    part = splits["settings"][setting]
    indexed = manifest_df.set_index("object_id", drop=False)

    train_df = indexed.loc[part["train"]]
    val_df = indexed.loc[part["val"]]
    test_df = indexed.loc[part["test"]]

    # Fit normalization strictly on training images
    raw_train_ds = FiveBandFitsDataset(train_df, project_root=ROOT)
    ch_mean, ch_std = fit_channel_stats(raw_train_ds.images)

    train_ds = FiveBandFitsDataset(train_df, project_root=ROOT, channel_mean=ch_mean, channel_std=ch_std)
    val_ds = FiveBandFitsDataset(val_df, project_root=ROOT, channel_mean=ch_mean, channel_std=ch_std)
    test_ds = FiveBandFitsDataset(test_df, project_root=ROOT, channel_mean=ch_mean, channel_std=ch_std)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = FiveBandCNN(in_channels=5, channels=(32, 64, 128), hidden_dim=32, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = out_dir / setting
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint_best.pt"

    best_val_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(y)
            tr_n += len(y)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_prob, val_loss = predict_probs(model, val_loader, device)
        val_auc = float(roc_auc_score(val_df["label"].to_numpy(), val_prob))
        val_ap = float(average_precision_score(val_df["label"].to_numpy(), val_prob))

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "val_ap": val_ap,
            }
        )

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "channel_mean": ch_mean,
                    "channel_std": ch_std,
                    "epoch": epoch,
                    "val_roc_auc": val_auc,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    runtime_sec = time.perf_counter() - t0
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(run_dir / "history.csv", index=False)

    # Load best validation checkpoint for test evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_prob_best, _ = predict_probs(model, val_loader, device)
    test_prob, _ = predict_probs(model, test_loader, device)
    val_thresh = select_val_f1_threshold(val_df["label"].to_numpy(dtype=int), val_prob_best)

    pred_df = pd.DataFrame(
        {
            "object_id": test_df["object_id"].to_numpy(),
            "pipeline_code": test_df["pipeline_code"].to_numpy(),
            "class_code": test_df["class_code"].to_numpy(),
            "label": test_df["label"].to_numpy(dtype=int),
            "prob": test_prob,
        }
    )
    pred_df.to_csv(run_dir / "predictions.csv", index=False)

    if setting == "MIXED":
        d1_mask = (test_df["pipeline_code"] == "D1").to_numpy()
        d2_mask = (test_df["pipeline_code"] == "D2").to_numpy()
        evaluations = {
            "MIXED": compute_full_metrics(test_df, test_prob, "group", val_thresh, n_boot=n_boot, seed=SEED),
            "MIXED_D1": compute_full_metrics(test_df[d1_mask], test_prob[d1_mask], "label", val_thresh, n_boot=n_boot, seed=SEED),
            "MIXED_D2": compute_full_metrics(test_df[d2_mask], test_prob[d2_mask], "label", val_thresh, n_boot=n_boot, seed=SEED),
        }
    else:
        evaluations = {
            setting: compute_full_metrics(test_df, test_prob, "label", val_thresh, n_boot=n_boot, seed=SEED)
        }

    config = {
        "seed": SEED,
        "setting": setting,
        "architecture": "FiveBandCNN(5 -> 32 -> 64 -> 128 -> GAP -> 32 -> 1)",
        "normalization": "train-only per-band channel standardization",
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": 1e-4,
        "batch_size": batch_size,
        "max_epochs": epochs,
        "early_stopping_patience": patience,
        "device": str(device),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    record = {
        "experiment_id": f"CNN-V2-{setting}",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_auc,
        "val_f1_threshold": val_thresh,
        "runtime_seconds": round(runtime_sec, 2),
        "nonfinite_pixels_replaced": {
            "train": train_ds.nonfinite_pixels_replaced,
            "val": val_ds.nonfinite_pixels_replaced,
            "test": test_ds.nonfinite_pixels_replaced,
        },
        "evaluations": evaluations,
    }
    (run_dir / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record, history_df


def main() -> None:
    """Run Stage 4-6 CNN training, evaluation, and comparison against classical ML."""
    parser = argparse.ArgumentParser(description="Train and evaluate 5-band CNN baseline on raw_v2.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim_v2/manifest_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    manifest_df = pd.read_parquet(args.manifest)
    manifest_df["group"] = manifest_df["pipeline_code"] + "_" + manifest_df["class_code"]
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    out_dir = ROOT / "experiments/cnn_v2"
    report_dir = ROOT / "reports/cnn_v2"
    fig_dir = report_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_records: dict[str, Any] = {}
    histories: dict[str, pd.DataFrame] = {}
    cnn_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        rec, hist = train_one_setting(
            setting=setting,
            manifest_df=manifest_df,
            splits=splits,
            device=device,
            out_dir=out_dir,
            epochs=args.epochs,
            patience=args.patience,
            n_boot=args.n_boot,
        )
        all_records[setting] = rec
        histories[setting] = hist
        for slice_name, ev in rec["evaluations"].items():
            t050 = ev["at_threshold_0_50"]
            tval = ev["at_val_f1_threshold"]
            cnn_rows.append(
                {
                    "eval_slice": slice_name,
                    "model": "cnn_5band",
                    "roc_auc": ev["roc_auc"],
                    "roc_auc_ci95_low": ev["roc_auc_ci95"]["ci95_low"],
                    "roc_auc_ci95_high": ev["roc_auc_ci95"]["ci95_high"],
                    "ap": ev["average_precision"],
                    "accuracy_050": t050["accuracy"],
                    "p_050": t050["precision"],
                    "r_050": t050["recall"],
                    "f1_050": t050["f1"],
                    "val_thresh": rec["val_f1_threshold"],
                    "f1_val": tval["f1"],
                }
            )

    (report_dir / "cnn_metrics_summary.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    cnn_df = pd.DataFrame(cnn_rows)
    cnn_df.to_csv(report_dir / "cnn_metrics_table.csv", index=False)

    # Plot training curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, setting in zip(axes, SETTINGS):
        h = histories[setting]
        ax.plot(h["epoch"], h["train_loss"], label="Train Loss")
        ax.plot(h["epoch"], h["val_loss"], label="Val Loss")
        ax2 = ax.twinx()
        ax2.plot(h["epoch"], h["val_roc_auc"], color="green", linestyle="--", label="Val ROC-AUC")
        ax.set_title(setting)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE Loss")
        ax2.set_ylabel("Val ROC-AUC")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Five-Band CNN Training & Validation Curves", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig1_cnn_training_curves.png", dpi=180)
    plt.close(fig)

    # Unified comparison with classical baselines
    classical_df = pd.read_csv(ROOT / "reports/baseline_v2/baseline_metrics_table.csv")
    comp_cols = ["eval_slice", "model", "roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high", "ap", "f1_050", "f1_val"]
    unified = pd.concat([classical_df[comp_cols], cnn_df[comp_cols]], ignore_index=True)
    unified.to_csv(report_dir / "cnn_vs_classical_comparison.csv", index=False)

    print("CNN Baseline complete:")
    print(cnn_df[["eval_slice", "roc_auc", "ap", "accuracy_050", "f1_050", "f1_val"]].to_string(index=False))


if __name__ == "__main__":
    main()
