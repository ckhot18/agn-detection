"""Phase 11D: Domain-Adversarial Five-Band CNN (DANN) on raw_v2.

Evaluates D1_TO_D2 and D2_TO_D1 using labeled source training objects and
unlabeled target training objects, with CNN-4 preprocessing (train-only
arcsinh + channel standardization, dihedral augmentation).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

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
from lensed_agn.cnn_model import DomainAdversarialFiveBandCNN  # noqa: E402
from train_baselines_v2 import select_val_f1_threshold, stratified_bootstrap_ci  # noqa: E402


DIRECTIONS: tuple[str, ...] = ("D1_TO_D2", "D2_TO_D1")


class DannPairDataset(Dataset):
    """Dataset returning (image, lens_label, domain_label, is_source_mask)."""

    def __init__(
        self,
        images: np.ndarray,
        lens_labels: np.ndarray,
        domain_labels: np.ndarray,
        is_source: np.ndarray,
        dihedral: bool = True,
        seed: int = 42,
    ) -> None:
        self.images = torch.from_numpy(images)
        self.lens_labels = torch.from_numpy(lens_labels.astype(np.float32))
        self.domain_labels = torch.from_numpy(domain_labels.astype(np.float32))
        self.is_source = torch.from_numpy(is_source.astype(bool))
        self.dihedral = dihedral
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.lens_labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.images[idx]
        if self.dihedral:
            x = apply_dihedral_transform(
                x,
                k_rot=self.rng.randint(0, 3),
                flip_h=self.rng.random() < 0.5,
                flip_v=self.rng.random() < 0.5,
            )
        return x, self.lens_labels[idx], self.domain_labels[idx], self.is_source[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def infer_dann(
    model: DomainAdversarialFiveBandCNN, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    lens_probs, dom_probs, embs = [], [], []
    for batch in loader:
        x = batch[0].to(device)
        emb = model.forward_embeddings(x)
        l_log = model.encoder.head(emb).squeeze(-1)
        d_log = model.domain_head(emb).squeeze(-1)
        lens_probs.append(torch.sigmoid(l_log).cpu().numpy())
        dom_probs.append(torch.sigmoid(d_log).cpu().numpy())
        embs.append(emb.cpu().numpy())
    return np.concatenate(lens_probs), np.concatenate(dom_probs), np.concatenate(embs)


def train_dann_direction(
    direction: str,
    seed: int,
    lambda_grl: float,
    manifest_df: pd.DataFrame,
    splits: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Train DomainAdversarialFiveBandCNN for one direction and evaluate on target test."""
    set_seed(seed)
    indexed = manifest_df.set_index("object_id", drop=False)
    tgt_train_key = "D2_TO_D1" if direction == "D1_TO_D2" else "D1_TO_D2"

    src_tr = indexed.loc[splits["settings"][direction]["train"]]
    src_va = indexed.loc[splits["settings"][direction]["val"]]
    tgt_tr_unlabeled = indexed.loc[splits["settings"][tgt_train_key]["train"]]
    tgt_te = indexed.loc[splits["settings"][direction]["test"]]

    assert not (set(tgt_tr_unlabeled["object_id"]) & set(tgt_te["object_id"]))

    # Fit arcsinh + standardization strictly on source train
    src_tr_raw = FiveBandFitsDataset(src_tr, ROOT).images
    tgt_tr_raw = FiveBandFitsDataset(tgt_tr_unlabeled, ROOT).images
    src_va_raw = FiveBandFitsDataset(src_va, ROOT).images
    tgt_te_raw = FiveBandFitsDataset(tgt_te, ROOT).images

    s_b = fit_arcsinh_scale(src_tr_raw)
    src_tr_a = np.arcsinh(src_tr_raw / s_b[None, ...])
    tgt_tr_a = np.arcsinh(tgt_tr_raw / s_b[None, ...])
    src_va_a = np.arcsinh(src_va_raw / s_b[None, ...])
    tgt_te_a = np.arcsinh(tgt_te_raw / s_b[None, ...])

    mean, std = fit_channel_stats(src_tr_a)
    norm_fn = lambda arr: ((arr - mean[None, ...]) / std[None, ...]).astype(np.float32)

    comb_x = np.concatenate([norm_fn(src_tr_a), norm_fn(tgt_tr_a)], axis=0)
    comb_lens = np.concatenate([src_tr["label"].to_numpy(), np.zeros(len(tgt_tr_unlabeled))], axis=0)
    comb_dom = np.concatenate([np.zeros(len(src_tr)), np.ones(len(tgt_tr_unlabeled))], axis=0)
    comb_src = np.concatenate([np.ones(len(src_tr), dtype=bool), np.zeros(len(tgt_tr_unlabeled), dtype=bool)], axis=0)

    tr_ds = DannPairDataset(comb_x, comb_lens, comb_dom, comb_src, dihedral=True, seed=seed)
    va_ds = DannPairDataset(norm_fn(src_va_a), src_va["label"].to_numpy(), np.zeros(len(src_va)), np.ones(len(src_va), dtype=bool), dihedral=False)
    te_ds = DannPairDataset(norm_fn(tgt_te_a), tgt_te["label"].to_numpy(), np.ones(len(tgt_te)), np.zeros(len(tgt_te), dtype=bool), dihedral=False)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model = DomainAdversarialFiveBandCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()

    run_dir = out_dir / f"DANN_lam{lambda_grl}_seed{seed}" / direction
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint_best.pt"

    best_val_auc, best_epoch, no_imp = -1.0, 0, 0
    hist = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        p = float(ep - 1) / max(epochs - 1, 1)
        alpha = float(lambda_grl * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0))
        model.train()
        l_sum, d_sum, n_tot = 0.0, 0.0, 0

        for x, y_l, y_d, is_s in tr_loader:
            x, y_l, y_d, is_s = x.to(device), y_l.to(device), y_d.to(device), is_s.to(device)
            optimizer.zero_grad()
            l_log, d_log = model(x, alpha=alpha)
            loss_dom = bce(d_log, y_d)
            loss_lens = bce(l_log[is_s], y_l[is_s]) if is_s.any() else torch.tensor(0.0, device=device)
            loss = loss_lens + loss_dom
            loss.backward()
            optimizer.step()
            l_sum += float(loss_lens.item()) * len(x)
            d_sum += float(loss_dom.item()) * len(x)
            n_tot += len(x)
        scheduler.step()

        va_prob, _, _ = infer_dann(model, va_loader, device)
        va_auc = float(roc_auc_score(src_va["label"].to_numpy(), va_prob))
        hist.append({"epoch": ep, "alpha": alpha, "train_lens_loss": l_sum / n_tot, "train_dom_loss": d_sum / n_tot, "val_roc_auc": va_auc})

        if va_auc > best_val_auc + 1e-4:
            best_val_auc, best_epoch, no_imp = va_auc, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep}, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    runtime = time.perf_counter() - t0
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    va_prob_b, _, _ = infer_dann(model, va_loader, device)
    te_prob, _, te_emb = infer_dann(model, te_loader, device)
    val_th = select_val_f1_threshold(src_va["label"].to_numpy(dtype=int), va_prob_b)

    pd.DataFrame(
        {
            "object_id": tgt_te["object_id"].to_numpy(),
            "pipeline_code": tgt_te["pipeline_code"].to_numpy(),
            "label": tgt_te["label"].to_numpy(dtype=int),
            "prob": te_prob,
        }
    ).to_csv(run_dir / "predictions.csv", index=False)

    y_te = tgt_te["label"].to_numpy(dtype=int)
    ci = stratified_bootstrap_ci(y_te, te_prob, y_te, n_boot=1000, seed=42)

    # Paired bootstrap vs CNN-4 (same seed, same test set)
    cnn4_pred_path = ROOT / f"experiments/cnn_v2/phase11/CNN-4_seed{seed}/{direction}/predictions.csv"
    delta_auc, delta_ci, sig = None, None, False
    if cnn4_pred_path.exists():
        cnn4_df = pd.read_csv(cnn4_pred_path).set_index("object_id").loc[tgt_te["object_id"]]
        p_c4 = cnn4_df["prob"].to_numpy()
        rng = np.random.default_rng(42)
        i0, i1 = np.flatnonzero(y_te == 0), np.flatnonzero(y_te == 1)
        deltas = []
        for _ in range(1000):
            b = np.concatenate([rng.choice(i0, size=len(i0), replace=True), rng.choice(i1, size=len(i1), replace=True)])
            deltas.append(float(roc_auc_score(y_te[b], te_prob[b]) - roc_auc_score(y_te[b], p_c4[b])))
        delta_auc = float(roc_auc_score(y_te, te_prob) - roc_auc_score(y_te, p_c4))
        delta_ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]
        sig = bool(delta_ci[0] > 0.0 or delta_ci[1] < 0.0)

    # Frozen-embedding domain separability on MIXED test
    mixed = splits["settings"]["MIXED"]
    m_tr, m_te = indexed.loc[mixed["train"]], indexed.loc[mixed["test"]]
    m_tr_x = norm_fn(np.arcsinh(FiveBandFitsDataset(m_tr, ROOT).images / s_b[None, ...]))
    m_te_x = norm_fn(np.arcsinh(FiveBandFitsDataset(m_te, ROOT).images / s_b[None, ...]))
    _, _, emb_tr = infer_dann(model, DataLoader(DannPairDataset(m_tr_x, m_tr["label"].to_numpy(), np.zeros(len(m_tr)), np.ones(len(m_tr), dtype=bool), dihedral=False), batch_size=64), device)
    _, _, emb_te = infer_dann(model, DataLoader(DannPairDataset(m_te_x, m_te["label"].to_numpy(), np.zeros(len(m_te)), np.ones(len(m_te), dtype=bool), dihedral=False), batch_size=64), device)
    sc = StandardScaler().fit(emb_tr)
    d_clf = LogisticRegression(max_iter=2000, random_state=42).fit(sc.transform(emb_tr), (m_tr["pipeline_code"] == "D2").astype(int))
    d_prob = d_clf.predict_proba(sc.transform(emb_te))[:, 1]
    y_dom = (m_te["pipeline_code"] == "D2").astype(int).to_numpy()
    dom_auc = float(roc_auc_score(y_dom, d_prob))

    res = {
        "direction": direction,
        "seed": seed,
        "lambda_grl": lambda_grl,
        "best_epoch": best_epoch,
        "val_roc_auc": best_val_auc,
        "val_f1_threshold": val_th,
        "test_roc_auc": float(roc_auc_score(y_te, te_prob)),
        "test_roc_auc_ci95": [ci["roc_auc"]["ci95_low"], ci["roc_auc"]["ci95_high"]],
        "test_ap": float(average_precision_score(y_te, te_prob)),
        "delta_vs_cnn4": delta_auc,
        "delta_ci95": delta_ci,
        "significant_vs_cnn4": sig,
        "frozen_emb_domain_auc": dom_auc,
        "runtime_sec": round(runtime, 2),
    }
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 11D DANN experiments.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim_v2/manifest_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--lambda-grl", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 11D DANN using device: {device}")

    manifest_df = pd.read_parquet(args.manifest)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    out_dir = ROOT / "experiments/dann_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in (42, 101, 202):
        for direction in DIRECTIONS:
            res = train_dann_direction(direction, seed, args.lambda_grl, manifest_df, splits, device, out_dir)
            rows.append(res)
            print(
                f"DANN | {direction} | seed={seed} | test_auc={res['test_roc_auc']:.4f} | "
                f"delta_cnn4={res['delta_vs_cnn4']:+.4f} (sig={res['significant_vs_cnn4']}) | "
                f"dom_auc={res['frozen_emb_domain_auc']:.4f}"
            )

    pd.DataFrame(rows).to_csv(out_dir / "dann_results.csv", index=False)


if __name__ == "__main__":
    main()
