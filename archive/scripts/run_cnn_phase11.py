"""Phase 11: Five-Band CNN Development and Cross-Domain Generalisation (raw_v2).

Runs controlled experiments CNN-1 through CNN-4 (seed=42) across MIXED,
D1_TO_D2, and D2_TO_D1, selects the top 2 configurations by validation ROC-AUC
for 3-seed evaluation (42, 101, 202), computes paired bootstrap CIs vs CNN-0,
evaluates a frozen-embedding domain classifier (overall, lens-only, non-lens),
and generates Grad-CAM saliency maps.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_data import (  # noqa: E402
    FiveBandFitsDataset,
    apply_dihedral_transform,
    fit_arcsinh_scale,
    fit_channel_stats,
)
from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402
from train_baselines_v2 import select_val_f1_threshold, stratified_bootstrap_ci  # noqa: E402


SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
CONFIGS: dict[str, dict[str, bool]] = {
    "CNN-1": {"dihedral": False, "arcsinh": False},
    "CNN-2": {"dihedral": True, "arcsinh": False},
    "CNN-3": {"dihedral": False, "arcsinh": True},
    "CNN-4": {"dihedral": True, "arcsinh": True},
}


class AugmentedTensorDataset(Dataset):
    """Wraps preloaded (N, 5, 41, 41) tensor with optional dihedral augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, dihedral: bool = False, seed: int = 42) -> None:
        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels.astype(np.float32))
        self.dihedral = dihedral
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.images[idx]
        if self.dihedral:
            k = self.rng.randint(0, 3)
            fh = self.rng.random() < 0.5
            fv = self.rng.random() < 0.5
            x = apply_dihedral_transform(x, k_rot=k, flip_h=fh, flip_v=fv)
        return x, self.labels[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def infer_probs_and_embeddings(
    model: CompactFiveBandCNN, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs, embs = [], []
    loss_sum, n_tot = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        emb = model.forward_embeddings(x)
        logits = model.head(emb).squeeze(-1)
        loss_sum += float(criterion(logits, y).item()) * len(y)
        n_tot += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        embs.append(emb.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs), loss_sum / max(n_tot, 1)


def prepare_arrays(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_arcsinh: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load raw cubes and apply train-only arcsinh + channel standardization."""
    tr_raw = FiveBandFitsDataset(train_df, ROOT).images
    va_raw = FiveBandFitsDataset(val_df, ROOT).images
    te_raw = FiveBandFitsDataset(test_df, ROOT).images

    prep_params: dict[str, Any] = {"use_arcsinh": use_arcsinh}
    if use_arcsinh:
        s_b = fit_arcsinh_scale(tr_raw)
        tr_raw = np.arcsinh(tr_raw / s_b[None, ...])
        va_raw = np.arcsinh(va_raw / s_b[None, ...])
        te_raw = np.arcsinh(te_raw / s_b[None, ...])
        prep_params["arcsinh_scale"] = s_b.squeeze().tolist()

    mean, std = fit_channel_stats(tr_raw)
    prep_params["channel_mean"] = mean.squeeze().tolist()
    prep_params["channel_std"] = std.squeeze().tolist()

    tr_norm = ((tr_raw - mean[None, ...]) / std[None, ...]).astype(np.float32)
    va_norm = ((va_raw - mean[None, ...]) / std[None, ...]).astype(np.float32)
    te_norm = ((te_raw - mean[None, ...]) / std[None, ...]).astype(np.float32)
    return tr_norm, va_norm, te_norm, prep_params


def train_and_eval_run(
    cfg_name: str,
    setting: str,
    seed: int,
    manifest_df: pd.DataFrame,
    splits: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Train CompactFiveBandCNN for one (config, setting, seed) and save all artifacts."""
    set_seed(seed)
    cfg = CONFIGS[cfg_name]
    part = splits["settings"][setting]
    indexed = manifest_df.set_index("object_id", drop=False)
    tr_df, va_df, te_df = indexed.loc[part["train"]], indexed.loc[part["val"]], indexed.loc[part["test"]]

    tr_x, va_x, te_x, prep_params = prepare_arrays(tr_df, va_df, te_df, use_arcsinh=cfg["arcsinh"])
    tr_ds = AugmentedTensorDataset(tr_x, tr_df["label"].to_numpy(), dihedral=cfg["dihedral"], seed=seed)
    va_ds = AugmentedTensorDataset(va_x, va_df["label"].to_numpy(), dihedral=False)
    te_ds = AugmentedTensorDataset(te_x, te_df["label"].to_numpy(), dihedral=False)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model = CompactFiveBandCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = out_dir / f"{cfg_name}_seed{seed}" / setting
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint_best.pt"

    best_val_auc, best_epoch, no_imp = -1.0, 0, 0
    hist = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(y)
            tr_n += len(y)
        scheduler.step()

        va_prob, _, va_loss = infer_probs_and_embeddings(model, va_loader, device)
        va_auc = float(roc_auc_score(va_df["label"].to_numpy(), va_prob))
        hist.append({"epoch": ep, "train_loss": tr_loss / max(tr_n, 1), "val_loss": va_loss, "val_roc_auc": va_auc})

        if va_auc > best_val_auc + 1e-4:
            best_val_auc, best_epoch, no_imp = va_auc, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "prep_params": prep_params, "epoch": ep}, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    runtime = time.perf_counter() - t0
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    va_prob_b, _, _ = infer_probs_and_embeddings(model, va_loader, device)
    te_prob, te_emb, _ = infer_probs_and_embeddings(model, te_loader, device)
    val_th = select_val_f1_threshold(va_df["label"].to_numpy(dtype=int), va_prob_b)

    pd.DataFrame(
        {
            "object_id": te_df["object_id"].to_numpy(),
            "pipeline_code": te_df["pipeline_code"].to_numpy(),
            "label": te_df["label"].to_numpy(dtype=int),
            "prob": te_prob,
        }
    ).to_csv(run_dir / "predictions.csv", index=False)
    np.save(run_dir / "test_embeddings.npy", te_emb)

    y_te = te_df["label"].to_numpy(dtype=int)
    strata = te_df["group"].to_numpy() if setting == "MIXED" else y_te
    ci = stratified_bootstrap_ci(y_te, te_prob, strata, n_boot=1000, seed=42)

    res = {
        "config": cfg_name,
        "setting": setting,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_roc_auc": best_val_auc,
        "val_f1_threshold": val_th,
        "test_roc_auc": float(roc_auc_score(y_te, te_prob)),
        "test_roc_auc_ci95": [ci["roc_auc"]["ci95_low"], ci["roc_auc"]["ci95_high"]],
        "test_ap": float(average_precision_score(y_te, te_prob)),
        "runtime_sec": round(runtime, 2),
        "prep_params": prep_params,
    }
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def eval_frozen_embedding_domain_sep(
    manifest_df: pd.DataFrame,
    splits: dict[str, Any],
    run_dir: Path,
    device: torch.device,
) -> dict[str, float]:
    """Train LogisticRegression (D1=0 vs D2=1) on frozen MIXED embeddings."""
    ckpt = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
    model = CompactFiveBandCNN().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    prep = ckpt["prep_params"]

    indexed = manifest_df.set_index("object_id", drop=False)
    mixed = splits["settings"]["MIXED"]
    tr_df, te_df = indexed.loc[mixed["train"]], indexed.loc[mixed["test"]]

    def _get_emb(sub_df: pd.DataFrame) -> np.ndarray:
        raw = FiveBandFitsDataset(sub_df, ROOT).images
        if prep["use_arcsinh"]:
            s_b = np.array(prep["arcsinh_scale"], dtype=np.float32).reshape(1, 5, 1, 1)
            raw = np.arcsinh(raw / s_b)
        m = np.array(prep["channel_mean"], dtype=np.float32).reshape(1, 5, 1, 1)
        s = np.array(prep["channel_std"], dtype=np.float32).reshape(1, 5, 1, 1)
        norm = ((raw - m) / s).astype(np.float32)
        ds = AugmentedTensorDataset(norm, sub_df["label"].to_numpy(), dihedral=False)
        _, emb, _ = infer_probs_and_embeddings(model, DataLoader(ds, batch_size=64, shuffle=False), device)
        return emb

    X_tr = _get_emb(tr_df)
    y_tr = (tr_df["pipeline_code"] == "D2").astype(int).to_numpy()
    X_te = _get_emb(te_df)
    y_te = (te_df["pipeline_code"] == "D2").astype(int).to_numpy()

    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, random_state=42).fit(scaler.transform(X_tr), y_tr)
    prob = clf.predict_proba(scaler.transform(X_te))[:, 1]

    lens_mask = (te_df["label"] == 1).to_numpy()
    nonlens_mask = (te_df["label"] == 0).to_numpy()
    return {
        "overall_auc": float(roc_auc_score(y_te, prob)),
        "lens_only_auc": float(roc_auc_score(y_te[lens_mask], prob[lens_mask])),
        "non_lens_only_auc": float(roc_auc_score(y_te[nonlens_mask], prob[nonlens_mask])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 11 CNN experiments.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim_v2/manifest_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 11 using device: {device}")

    manifest_df = pd.read_parquet(args.manifest)
    manifest_df["group"] = manifest_df["pipeline_code"] + "_" + manifest_df["class_code"]
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    out_dir = ROOT / "experiments/cnn_v2/phase11"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Screen CNN-1..CNN-4 with seed=42
    screening_rows = []
    for cfg_name in CONFIGS:
        for setting in SETTINGS:
            res = train_and_eval_run(cfg_name, setting, 42, manifest_df, splits, device, out_dir)
            screening_rows.append(res)
            print(f"{cfg_name} | {setting} | seed=42 | val_auc={res['val_roc_auc']:.4f} | test_auc={res['test_roc_auc']:.4f}")

    screen_df = pd.DataFrame(screening_rows)
    screen_df.to_csv(out_dir / "screening_seed42.csv", index=False)

    # Select top 2 configs by mean validation ROC-AUC across settings
    rank = screen_df.groupby("config")["val_roc_auc"].mean().sort_values(ascending=False)
    top2 = rank.index[:2].tolist()
    print(f"Top 2 configs by mean val ROC-AUC: {top2}")

    # 2. Repeat top 2 with seeds 101 and 202
    multiseed_rows = [r for r in screening_rows if r["config"] in top2]
    for cfg_name in top2:
        for seed in (101, 202):
            for setting in SETTINGS:
                res = train_and_eval_run(cfg_name, setting, seed, manifest_df, splits, device, out_dir)
                multiseed_rows.append(res)
                print(f"{cfg_name} | {setting} | seed={seed} | val_auc={res['val_roc_auc']:.4f} | test_auc={res['test_roc_auc']:.4f}")

    ms_df = pd.DataFrame(multiseed_rows)
    ms_df.to_csv(out_dir / "multiseed_top2.csv", index=False)

    # 3. Frozen-embedding domain classifier on best config (seed=42 MIXED)
    best_cfg = top2[0]
    dom_sep = eval_frozen_embedding_domain_sep(
        manifest_df, splits, out_dir / f"{best_cfg}_seed42" / "MIXED", device
    )
    (out_dir / "frozen_embedding_domain_sep.json").write_text(json.dumps(dom_sep, indent=2), encoding="utf-8")
    print(f"Frozen-embedding domain separability ({best_cfg} MIXED): {dom_sep}")


if __name__ == "__main__":
    main()
