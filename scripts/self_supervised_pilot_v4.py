"""Small-scope masked-band self-supervised CNN pilot (v4).

The full research goal is masked self-supervised pretraining across all
199,996 objects (including incomplete-band raw FITS) followed by fine-tuning.
This script is a deliberately small pilot on the complete-object HDF5:

* One seed (42) by default; a deterministic stratified subset of each setting's
  training objects; fixed short schedules (no early stopping or epoch-wise
  validation sweep).
* Pretext task: two independently dihedral-transformed and randomly
  band-masked views of the same cutout, trained with symmetric InfoNCE
  (SimCLR-style) loss on an untrained ``CompactFiveBandCNN`` encoder.
* Fine-tune two arms with identical data, budget, and optimizer settings:
  ``scratch`` (random encoder) vs ``pretrained`` (SSL encoder initialized).
* Pretraining uses only unlabeled images from the setting's source training
  split; no validation/test images or labels are used for pretext learning.

This pilot is exploratory and cannot establish that full-data masked SSL helps.
The report records its seed, subset size, schedule, and incomplete-data gap.

Outputs (``reports/self_supervised_v4``)::

    pilot_summary.csv
    pilot_paired_bootstrap.csv
    pilot_results.json
    REPORT.md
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
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402
from lensed_agn.lens_evaluation import (  # noqa: E402
    paired_stratified_bootstrap_delta,
    retrieval_metrics_summary,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from lensed_agn.self_supervised import (  # noqa: E402
    nt_xent_loss,
    random_band_mask,
    random_dihedral,
    stratified_train_subset,
)
from train_cnn_v3 import (  # noqa: E402
    HDF5FiveBandDataset,
    fit_streaming_stats,
    set_seed,
)

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
ARMS: tuple[str, ...] = ("scratch", "pretrained")
PAIRED_METRICS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "recall_at_fpr_0p1pct",
    "recall_at_fpr_1pct",
    "precision_at_top_1pct",
)


def build_projection_head(
    in_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64
) -> nn.Module:
    """Projection MLP used only during contrastive pretraining."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def pretrain_encoder(
    train_indices: np.ndarray,
    h5_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    arcsinh_scale: np.ndarray | None,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    mask_prob: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Contrastive masked-band pretraining; returns conv_blocks state and history."""
    set_seed(seed)
    dataset = HDF5FiveBandDataset(
        h5_path,
        train_indices,
        np.zeros(len(train_indices), dtype=np.float32),
        mean,
        std,
        arcsinh_scale,
        dihedral=False,
        seed=seed,
    )
    if len(dataset) < batch_size:
        raise ValueError("Pretraining subset must contain at least one full batch")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    encoder = CompactFiveBandCNN().to(device)
    head = build_projection_head().to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.conv_blocks.parameters()) + list(head.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    generator = torch.Generator().manual_seed(seed)
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    encoder.train()
    head.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        n_batches = 0
        for x, _ in loader:
            view1 = random_band_mask(
                random_dihedral(x, generator), generator, mask_prob=mask_prob
            )
            view2 = random_band_mask(
                random_dihedral(x, generator), generator, mask_prob=mask_prob
            )
            view1 = view1.to(device)
            view2 = view2.to(device)
            z1 = head(encoder.forward_embeddings(view1))
            z2 = head(encoder.forward_embeddings(view2))
            loss = nt_xent_loss(z1, z2, temperature=temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        mean_loss = total_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "ssl_loss": mean_loss})
        print(
            f"[ssl-pilot][pretrain][seed {seed}] epoch {epoch}/{epochs} "
            f"loss={mean_loss:.4f}",
            flush=True,
        )
    dataset.close()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "conv_blocks": encoder.conv_blocks.state_dict(),
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "temperature": temperature,
                "mask_prob": mask_prob,
                "seed": seed,
                "n_train_objects": int(len(train_indices)),
            },
        },
        ckpt_path,
    )
    info = {
        "n_objects": int(len(train_indices)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "temperature": temperature,
        "mask_prob": mask_prob,
        "seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str(ckpt_path),
    }
    return info, history


def finetune_arm(
    arm: str,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    train_meta: pd.DataFrame,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    h5_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    arcsinh_scale: np.ndarray | None,
    ssl_checkpoint: Path | None,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, float]]]:
    """Fine-tune one arm (scratch or pretrained) and save val/test predictions."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    set_seed(seed)
    model = CompactFiveBandCNN().to(device)
    if arm == "pretrained":
        if ssl_checkpoint is None or not ssl_checkpoint.is_file():
            raise FileNotFoundError(f"Missing SSL checkpoint for pretrained arm: {ssl_checkpoint}")
        state = torch.load(ssl_checkpoint, map_location=device, weights_only=True)
        model.conv_blocks.load_state_dict(state["conv_blocks"])
    train_ds = HDF5FiveBandDataset(
        h5_path,
        train_indices,
        train_meta["target"].to_numpy(dtype=np.float32),
        mean,
        std,
        arcsinh_scale,
        dihedral=True,
        seed=seed,
    )
    val_ds = HDF5FiveBandDataset(
        h5_path,
        val_indices,
        val_meta["target"].to_numpy(dtype=np.float32),
        mean,
        std,
        arcsinh_scale,
        dihedral=False,
        seed=seed,
    )
    test_ds = HDF5FiveBandDataset(
        h5_path,
        test_indices,
        test_meta["target"].to_numpy(dtype=np.float32),
        mean,
        std,
        arcsinh_scale,
        dihedral=False,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)
            n += len(y)
        mean_loss = loss_sum / max(n, 1)
        history.append({"epoch": epoch, "train_loss": mean_loss})
        print(
            f"[ssl-pilot][{arm}][seed {seed}] epoch {epoch}/{epochs} "
            f"train_loss={mean_loss:.4f}",
            flush=True,
        )
    train_seconds = time.perf_counter() - t0

    def predict(loader: DataLoader) -> np.ndarray:
        model.eval()
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for x, _ in loader:
                logits = model(x.to(device))
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs).astype(np.float64)

    t_inf = time.perf_counter()
    val_prob = predict(val_loader)
    test_prob = predict(test_loader)
    inference_seconds = time.perf_counter() - t_inf
    train_ds.close()
    val_ds.close()
    test_ds.close()

    run_dir.mkdir(parents=True, exist_ok=True)
    for name, meta, prob in (
        ("val", val_meta, val_prob),
        ("test", test_meta, test_prob),
    ):
        pd.DataFrame(
            {
                "object_id": meta["object_id"].astype(str).to_numpy(),
                "pipeline_code": meta["pipeline_code"].astype(str).to_numpy(),
                "class_code": meta["class_code"].astype(str).to_numpy(),
                "label": meta["target"].to_numpy(dtype=int),
                "prob": prob,
            }
        ).to_parquet(run_dir / f"{name}_predictions.parquet", index=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    info = {
        "arm": arm,
        "train_seconds": round(train_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "n_train_objects": int(len(train_indices)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "val_roc_auc": float(
            retrieval_metrics_summary(
                val_meta["target"].to_numpy(dtype=int), val_prob
            )["roc_auc"]
        ),
    }
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return (
        info,
        {
            "val_prob": val_prob,
            "test_prob": test_prob,
            "val_labels": val_meta["target"].to_numpy(dtype=int),
            "test_labels": test_meta["target"].to_numpy(dtype=int),
        },
        history,
    )


def write_report(
    out_dir: Path,
    summary_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    provenance: dict[str, Any],
    config: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Small-Scope Masked-Band Self-Supervised CNN Pilot")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).date().isoformat()} "
        f"(provenance commit `{provenance.get('git_commit', 'NA')}`)"
    )
    lines.append("")
    lines.append(
        "**Scope:** exploratory one-seed pilot on complete-object HDF5 cutouts "
        f"(seed {config['seed']}); deterministic stratified training subset of "
        f"at most {config['max_train']} objects per setting; "
        f"{config['pretrain_epochs']} contrastive epochs then "
        f"{config['finetune_epochs']} supervised epochs per arm. Pretraining "
        "uses only unlabeled source-training images (no validation/test images "
        "or labels). This is not the full 199,996-object masked pretraining run."
    )
    lines.append("")
    lines.append("## 1. Test retrieval metrics (single seed)")
    lines.append("")
    lines.append(
        "| Setting | Arm | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | "
        "P@top0.1% | P@top1% | R@top1% | Val AUC |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        for arm in ARMS:
            sub = summary_df[
                (summary_df["setting"] == setting) & (summary_df["arm"] == arm)
            ]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"| {setting} | {arm} | {int(r['n_objects'])} | "
                f"{r['roc_auc']:.4f} | {r['average_precision']:.4f} | "
                f"{r['recall_at_fpr_0p1pct']:.4f} | "
                f"{r['recall_at_fpr_1pct']:.4f} | "
                f"{r['precision_at_top_0p1pct']:.4f} | "
                f"{r['precision_at_top_1pct']:.4f} | "
                f"{r['recall_at_top_1pct']:.4f} | {r['val_roc_auc']:.4f} |"
            )
    lines.append("")
    lines.append("## 2. Paired bootstrap: pretrained - scratch (seed 42)")
    lines.append("")
    if bootstrap_df.empty:
        lines.append("Paired bootstrap skipped (`--n-boot 0`).")
    else:
        lines.append("| Setting | Metric | Δ | 95% CI | frac > 0 |")
        lines.append("|---|---|---|---|---|")
        for _, r in bootstrap_df.iterrows():
            lines.append(
                f"| {r['setting']} | {r['metric']} | "
                f"{r['estimate']:+.4f} | "
                f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['fraction_positive']:.3f} |"
            )
    lines.append("")
    lines.append("## 3. Caveats and interpretation")
    lines.append("")
    lines.append(
        "- This is a feasibility pilot, not a powered comparison: one seed, a "
        "capped training subset, and a few epochs. Differences may be noise and "
        "do not estimate full-data SSL performance."
    )
    lines.append(
        "- Pretraining uses only complete-object source-training cutouts; the "
        "80,947 raw_v3 incomplete-band objects were not included, so the full "
        "masked all-object pretraining bet remains untested."
    )
    lines.append(
        "- The InfoNCE pretext combines dihedral invariance with random band "
        "masking. It is label-free but not a reconstruction objective; the "
        "band mask may act as a simple augmentation rather than a strong "
        "masked-modeling signal."
    )
    lines.append(
        "- Test splits are complete-object balanced (~50% lenses), matching "
        "other repo reports; threshold/prevalence-dependent conclusions are "
        "not made here."
    )
    lines.append(
        "- No target-side adaptation or target labels are used; all models "
        "train on the source-training split of each setting."
    )
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Small-scope masked-band SSL CNN pilot.")
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet")
    )
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--exp-dir", type=Path, default=Path("experiments/self_supervised_v4")
    )
    parser.add_argument("--report-dir", type=Path, default=Path("reports/self_supervised_v4"))
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=8000)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=4)
    parser.add_argument("--pretrain-batch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--mask-prob", type=float, default=0.5)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.pretrain_epochs < 1 or args.finetune_epochs < 1:
        raise ValueError("Epoch counts must be positive")
    if args.max_train < 4:
        raise ValueError("max_train must be at least 4")
    t0 = time.perf_counter()
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ssl-pilot] device={device} settings={args.settings}", flush=True)

    manifest_df = pd.read_parquet(args.manifest)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index(  # noqa: E712
        "object_id", drop=False
    )
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    with h5py.File(args.h5, "r") as hf:
        raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: i for i, oid in enumerate(h5_ids)}

    summary_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    paths_used: list[Path] = [args.h5, args.manifest, args.splits]

    for setting in args.settings:
        cfg = splits["settings"][setting]
        train_ids_all = [oid for oid in cfg["train"] if oid in manifest_df.index]
        train_pool = manifest_df.loc[train_ids_all].reset_index(drop=True)
        pilot_train_ids = stratified_train_subset(
            train_pool, max_objects=args.max_train, seed=args.seed
        )
        train_meta = (
            train_pool.set_index("object_id")
            .loc[pilot_train_ids]
            .reset_index()
        )
        val_meta = manifest_df.loc[cfg["val"]].reset_index(drop=True)
        test_meta = manifest_df.loc[cfg["test"]].reset_index(drop=True)
        train_idx = np.array([id_to_h5_idx[oid] for oid in pilot_train_ids], dtype=np.int64)
        val_idx = np.array([id_to_h5_idx[oid] for oid in val_meta["object_id"]], dtype=np.int64)
        test_idx = np.array([id_to_h5_idx[oid] for oid in test_meta["object_id"]], dtype=np.int64)

        mean, std, arcsinh_scale = fit_streaming_stats(
            args.h5, train_idx, use_arcsinh=True
        )
        print(
            f"[ssl-pilot][{setting}] pilot_train={len(train_idx)} "
            f"val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )
        setting_dir = args.exp_dir / setting / f"seed_{args.seed}"
        ssl_info, ssl_history = pretrain_encoder(
            train_idx,
            args.h5,
            mean,
            std,
            arcsinh_scale,
            epochs=args.pretrain_epochs,
            batch_size=args.pretrain_batch_size,
            lr=args.lr,
            temperature=args.temperature,
            mask_prob=args.mask_prob,
            seed=args.seed,
            device=device,
            ckpt_path=setting_dir / "pretrained_encoder.pt",
        )
        arm_probs: dict[str, np.ndarray] = {}
        for arm in ARMS:
            run_dir = setting_dir / arm
            info, arrays, history = finetune_arm(
                arm,
                train_idx,
                val_idx,
                test_idx,
                train_meta,
                val_meta,
                test_meta,
                args.h5,
                mean,
                std,
                arcsinh_scale,
                setting_dir / "pretrained_encoder.pt" if arm == "pretrained" else None,
                epochs=args.finetune_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                device=device,
                run_dir=run_dir,
            )
            arm_probs[arm] = arrays["test_prob"]
            val_metrics = retrieval_metrics_summary(
                arrays["val_labels"], arrays["val_prob"]
            )
            test_metrics = retrieval_metrics_summary(
                arrays["test_labels"], arrays["test_prob"]
            )
            row = {
                "setting": setting,
                "arm": arm,
                "seed": args.seed,
                "n_objects": int(test_metrics["n_objects"]),
                "roc_auc": float(test_metrics["roc_auc"]),
                "average_precision": float(test_metrics["average_precision"]),
                "recall_at_fpr_0p1pct": float(
                    test_metrics["recall_at_fpr_0p1pct"]
                ),
                "recall_at_fpr_1pct": float(test_metrics["recall_at_fpr_1pct"]),
                "precision_at_top_0p1pct": float(
                    test_metrics["precision_at_top_0p1pct"]
                ),
                "precision_at_top_1pct": float(
                    test_metrics["precision_at_top_1pct"]
                ),
                "recall_at_top_0p1pct": float(
                    test_metrics["recall_at_top_0p1pct"]
                ),
                "recall_at_top_1pct": float(test_metrics["recall_at_top_1pct"]),
                "val_roc_auc": float(val_metrics["roc_auc"]),
                "train_seconds": info["train_seconds"],
                "inference_seconds": info["inference_seconds"],
            }
            summary_rows.append(row)
            run_records.append(
                {
                    "setting": setting,
                    "arm": arm,
                    "seed": args.seed,
                    "ssl": ssl_info if arm == "pretrained" else None,
                    "finetune": info,
                    "history": history,
                }
            )
            print(
                f"[ssl-pilot][{setting}][{arm}] "
                f"AUC={row['roc_auc']:.4f} "
                f"R@1%FPR={row['recall_at_fpr_1pct']:.4f} "
                f"val_AUC={row['val_roc_auc']:.4f}",
                flush=True,
            )

        if args.n_boot > 0:
            y_test = test_meta["target"].to_numpy(dtype=int)
            strata = (
                test_meta["pipeline_code"].astype(str)
                + "_"
                + test_meta["class_code"].astype(str)
            ).to_numpy()
            result = paired_stratified_bootstrap_delta(
                y_test,
                arm_probs["pretrained"],
                arm_probs["scratch"],
                strata,
                n_boot=args.n_boot,
                seed=42,
                metrics=PAIRED_METRICS,
            )
            for metric, values in result.items():
                bootstrap_rows.append(
                    {
                        "setting": setting,
                        "comparison": "pretrained_minus_scratch",
                        "metric": metric,
                        "estimate": round(float(values["estimate"]), 5),
                        "ci95_low": round(float(values["ci95_low"]), 5),
                        "ci95_high": round(float(values["ci95_high"]), 5),
                        "fraction_positive": round(
                            float(values["fraction_positive"]), 4
                        ),
                        "n_boot": args.n_boot,
                    }
                )
            print(
                f"[ssl-pilot][{setting}] paired dAUC="
                f"{result['roc_auc']['estimate']:+.4f} "
                f"({result['roc_auc']['ci95_low']:+.4f}, "
                f"{result['roc_auc']['ci95_high']:+.4f})",
                flush=True,
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.report_dir / "pilot_summary.csv", index=False)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(
        args.report_dir / "pilot_paired_bootstrap.csv", index=False
    )
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/cnn_model.py",
            ROOT / "src/lensed_agn/cnn_data.py",
            ROOT / "src/lensed_agn/self_supervised.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "scripts/self_supervised_pilot_v4.py",
            ROOT / "scripts/train_cnn_v3.py",
        ],
        data_paths=paths_used,
        config={
            "settings": args.settings,
            "seed": args.seed,
            "max_train": args.max_train,
            "pretrain_epochs": args.pretrain_epochs,
            "finetune_epochs": args.finetune_epochs,
            "pretrain_batch_size": args.pretrain_batch_size,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "temperature": args.temperature,
            "mask_prob": args.mask_prob,
            "precision": "fp32",
            "device": str(device),
            "paired_metrics": list(PAIRED_METRICS),
            "n_boot": args.n_boot,
            "bootstrap_seed": 42,
        },
        seeds={"ssl_and_finetune": args.seed, "bootstrap": 42},
    )
    config = {
        "seed": args.seed,
        "max_train": args.max_train,
        "pretrain_epochs": args.pretrain_epochs,
        "finetune_epochs": args.finetune_epochs,
    }
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "config": config,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_bootstrap": bootstrap_rows,
        "runs": run_records,
    }
    (args.report_dir / "pilot_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_report(args.report_dir, summary_df, bootstrap_df, provenance, config)
    print(
        f"[ssl-pilot] finished in {time.perf_counter() - t0:.1f}s -> {args.report_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
