"""PART C: Lazy HDF5-backed Five-Band CNN Baselines on raw_v3.

Reproduces two established configurations without loading the full dataset into RAM:
  1. baseline: FiveBandCNN + train-fitted per-band standardization
  2. cnn4: CompactFiveBandCNN + train-fitted arcsinh + per-band standardization + dihedral

Saves checkpoints, training histories, test predictions, ROC/PR curves, and metrics
to experiments/cnn_v3/ and reports/cnn_v3/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_data import apply_dihedral_transform  # noqa: E402
from lensed_agn.cnn_model import CompactFiveBandCNN, FiveBandCNN  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from train_baselines_v2 import select_val_f1_threshold, stratified_bootstrap_ci  # noqa: E402


SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")


def set_seed(seed: int) -> None:
    """Set random seeds and deterministic flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HDF5FiveBandDataset(Dataset):
    """Lazy HDF5-backed dataset for (N, 5, 41, 41) cutouts."""

    def __init__(
        self,
        h5_path: Path,
        indices: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        arcsinh_scale: np.ndarray | None = None,
        dihedral: bool = False,
        seed: int = 42,
    ) -> None:
        self.h5_path = str(h5_path)
        self.indices = indices.astype(np.int64)
        self.labels = labels.astype(np.float32)
        self.mean = mean.astype(np.float32).reshape(5, 1, 1)
        self.std = std.astype(np.float32).reshape(5, 1, 1)
        self.arcsinh_scale = (
            arcsinh_scale.astype(np.float32).reshape(5, 1, 1)
            if arcsinh_scale is not None
            else None
        )
        self.dihedral = dihedral
        self.rng = random.Random(seed)
        self._hf: h5py.File | None = None

    def _get_file(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hf = self._get_file()
        arr = hf["images"][int(self.indices[idx])].astype(np.float32)
        if self.arcsinh_scale is not None:
            arr = np.arcsinh(arr / self.arcsinh_scale)
        arr = (arr - self.mean) / self.std
        x = torch.from_numpy(arr)
        if self.dihedral:
            k = self.rng.randint(0, 3)
            fh = self.rng.random() < 0.5
            fv = self.rng.random() < 0.5
            x = apply_dihedral_transform(x, k_rot=k, flip_h=fh, flip_v=fv)
        return x, torch.tensor(self.labels[idx], dtype=torch.float32)

    def close(self) -> None:
        if self._hf is not None:
            self._hf.close()
            self._hf = None


def fit_streaming_stats(
    h5_path: Path,
    train_indices: np.ndarray,
    use_arcsinh: bool,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fit arcsinh scale (if enabled) and per-band mean/std streaming over HDF5."""
    sorted_idx = np.sort(train_indices)
    arcsinh_scale: np.ndarray | None = None

    with h5py.File(h5_path, "r") as hf:
        img_ds = hf["images"]
        if use_arcsinh:
            # Estimate per-band median(|x|) on a deterministic 4,096-object subset
            sub_idx = sorted_idx[:: max(1, len(sorted_idx) // 4096)][:4096]
            sub_imgs = img_ds[sub_idx.tolist()]
            med_abs = np.median(np.abs(sub_imgs), axis=(0, 2, 3))
            arcsinh_scale = np.maximum(med_abs, 1e-6).astype(np.float32)

        count = 0
        sum_c = np.zeros(5, dtype=np.float64)
        sum_sq_c = np.zeros(5, dtype=np.float64)
        for start in range(0, len(sorted_idx), batch_size):
            batch_idx = sorted_idx[start : start + batch_size].tolist()
            arr = img_ds[batch_idx].astype(np.float64)
            if arcsinh_scale is not None:
                arr = np.arcsinh(arr / arcsinh_scale.reshape(1, 5, 1, 1))
            sum_c += arr.sum(axis=(0, 2, 3))
            sum_sq_c += (arr**2).sum(axis=(0, 2, 3))
            count += arr.shape[0] * arr.shape[2] * arr.shape[3]

    mean = (sum_c / count).astype(np.float32)
    var = np.maximum(sum_sq_c / count - mean.astype(np.float64) ** 2, 1e-12)
    std = np.sqrt(var).astype(np.float32)
    return mean, std, arcsinh_scale


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    """Run inference on a DataLoader and return (probabilities, mean BCE loss)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs: list[np.ndarray] = []
    loss_sum = 0.0
    n_tot = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += float(criterion(logits, y).item()) * len(y)
        n_tot += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs), loss_sum / max(n_tot, 1)


def compute_metrics(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    val_threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, balanced accuracy, precision, recall, F1, CM, and 95% CIs."""
    y_true = sub_df["target"].to_numpy(dtype=int)
    strata = (sub_df["pipeline_code"].astype(str) + "_" + sub_df["class_code"].astype(str)).to_numpy()
    ci = stratified_bootstrap_ci(y_true, prob, strata, n_boot=n_boot, seed=seed)

    def _at_thresh(th: float) -> dict[str, Any]:
        pred = (prob >= th).astype(int)
        return {
            "threshold": float(th),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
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
        "at_threshold_0_50": _at_thresh(0.50),
        "at_val_f1_threshold": _at_thresh(val_threshold),
    }


def train_and_eval_cnn(
    config_name: str,
    setting: str,
    seed: int,
    h5_path: Path,
    manifest_df: pd.DataFrame,
    id_to_h5_idx: dict[str, int],
    splits: dict[str, Any],
    exp_dir: Path,
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_boot: int = 1000,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Train and evaluate one CNN configuration on one setting and seed."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_arcsinh = config_name == "cnn4"
    use_dihedral = config_name == "cnn4"

    cfg_s = splits["settings"][setting]
    tr_ids, va_ids, te_ids = cfg_s["train"], cfg_s["val"], cfg_s["test"]

    tr_idx = np.array([id_to_h5_idx[oid] for oid in tr_ids], dtype=np.int64)
    va_idx = np.array([id_to_h5_idx[oid] for oid in va_ids], dtype=np.int64)
    te_idx = np.array([id_to_h5_idx[oid] for oid in te_ids], dtype=np.int64)

    tr_df = manifest_df.loc[tr_ids]
    va_df = manifest_df.loc[va_ids]
    te_df = manifest_df.loc[te_ids]

    mean, std, arcsinh_scale = fit_streaming_stats(h5_path, tr_idx, use_arcsinh=use_arcsinh)

    tr_ds = HDF5FiveBandDataset(
        h5_path, tr_idx, tr_df["target"].to_numpy(), mean, std, arcsinh_scale, dihedral=use_dihedral, seed=seed
    )
    va_ds = HDF5FiveBandDataset(
        h5_path, va_idx, va_df["target"].to_numpy(), mean, std, arcsinh_scale, dihedral=False, seed=seed
    )
    te_ds = HDF5FiveBandDataset(
        h5_path, te_idx, te_df["target"].to_numpy(), mean, std, arcsinh_scale, dihedral=False, seed=seed
    )

    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=device.type == "cuda"
    )
    va_loader = DataLoader(
        va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda"
    )
    te_loader = DataLoader(
        te_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda"
    )

    model: nn.Module = (
        CompactFiveBandCNN() if config_name == "cnn4" else FiveBandCNN()
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = exp_dir / config_name / setting / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pt"

    best_val_auc = -1.0
    no_improve = 0
    history: list[dict[str, float]] = []
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(y)
            tr_n += len(y)

        va_probs, va_loss = predict_loader(model, va_loader, device)
        va_auc = float(roc_auc_score(va_df["target"].to_numpy(dtype=int), va_probs))
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss_sum / max(tr_n, 1),
                "val_loss": va_loss,
                "val_roc_auc": va_auc,
            }
        )
        print(f"[{config_name}][{setting}][seed={seed}] Ep {epoch:02d}: tr_loss={history[-1]['train_loss']:.4f} val_AUC={va_auc:.4f}")

        if va_auc > best_val_auc:
            best_val_auc = va_auc
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_seconds = time.perf_counter() - t_train
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    t_inf = time.perf_counter()
    va_probs, _ = predict_loader(model, va_loader, device)
    te_probs, _ = predict_loader(model, te_loader, device)
    inf_seconds = time.perf_counter() - t_inf

    val_th = select_val_f1_threshold(va_df["target"].to_numpy(dtype=int), va_probs)
    val_metrics = compute_metrics(va_df, va_probs, val_th, n_boot=n_boot, seed=seed)
    te_metrics = compute_metrics(te_df, te_probs, val_th, n_boot=n_boot, seed=seed)

    out: dict[str, Any] = {
        "config_name": config_name,
        "setting": setting,
        "seed": seed,
        "device": str(device),
        "n_params": n_params,
        "train_seconds": round(train_seconds, 2),
        "inference_seconds": round(inf_seconds, 2),
        "epochs_run": len(history),
        "val_f1_threshold": float(val_th),
        "val": val_metrics,
        "test": te_metrics,
    }
    if setting == "MIXED":
        for pcode in ("D1", "D2"):
            mask = (te_df["pipeline_code"] == pcode).to_numpy()
            out[f"test_{pcode}"] = compute_metrics(
                te_df.iloc[mask], te_probs[mask], val_th, n_boot=n_boot, seed=seed
            )

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "object_id": te_df["object_id"].to_numpy(),
            "pipeline_code": te_df["pipeline_code"].to_numpy(),
            "class_code": te_df["class_code"].to_numpy(),
            "label": te_df["target"].to_numpy(dtype=int),
            "prob": te_probs,
            "pred_val_th": (te_probs >= val_th).astype(int),
        }
    ).to_parquet(run_dir / "test_predictions.parquet", index=False)

    tr_ds.close()
    va_ds.close()
    te_ds.close()
    return out


def main() -> None:
    """CLI entry point for raw_v3 CNN baselines."""
    parser = argparse.ArgumentParser(description="Train and evaluate raw_v3 CNN baselines.")
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("experiments/cnn_v3"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/cnn_v3"))
    parser.add_argument("--configs", nargs="+", default=["baseline", "cnn4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--settings",
        nargs="+",
        default=list(SETTINGS),
        choices=list(SETTINGS),
        help="Restrict training to these split settings.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes; HDF5 reads dominate runtime, so >0 is much faster.",
    )
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    with h5py.File(args.h5, "r") as hf:
        raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}

    args.report_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for cfg_name in args.configs:
        for setting in args.settings:
            for seed in args.seeds:
                res = train_and_eval_cnn(
                    config_name=cfg_name,
                    setting=setting,
                    seed=seed,
                    h5_path=args.h5,
                    manifest_df=manifest_df,
                    id_to_h5_idx=id_to_h5_idx,
                    splits=splits,
                    exp_dir=args.exp_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
                results.append(res)

    summary_rows = [
        {
            "config": r["config_name"],
            "setting": r["setting"],
            "seed": r["seed"],
            "val_roc_auc": round(r["val"]["roc_auc"], 4),
            "test_roc_auc": round(r["test"]["roc_auc"], 4),
            "test_ap": round(r["test"]["average_precision"], 4),
            "test_f1_val_th": round(r["test"]["at_val_f1_threshold"]["f1"], 4),
            "train_s": r["train_seconds"],
        }
        for r in results
    ]
    pd.DataFrame(summary_rows).to_csv(args.report_dir / "cnn_v3_summary.csv", index=False)
    (args.report_dir / "cnn_v3_results.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "git_commit": git_commit(ROOT),
                "environment": environment_versions(),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
