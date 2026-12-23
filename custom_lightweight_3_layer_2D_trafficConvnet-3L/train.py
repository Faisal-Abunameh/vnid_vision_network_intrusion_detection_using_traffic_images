"""Training orchestration for TrafficConvNet-3L across all VNID experiment variants."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

try:
    from .dataset import (
        DEFAULT_MANIFEST_PATH,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        export_splits,
        get_class_names,
        load_split_df,
    )
    from .evaluate import evaluate_model
    from .model import TrafficConvNet3L
except ImportError:
    from dataset import (
        DEFAULT_MANIFEST_PATH,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        export_splits,
        get_class_names,
        load_split_df,
    )
    from evaluate import evaluate_model
    from model import TrafficConvNet3L

DEFAULT_OUTPUTS_DIR: Path = PACKAGE_DIR / "outputs"
DEFAULT_RUNS_DIR: Path = DEFAULT_OUTPUTS_DIR / "runs"
MODEL_NAME: str = "TrafficConvNet-3L-GELU-0.62M"
ARCHITECTURE_VARIANT: str = (
    "3-layer 2D CNN (48-128-256 + GELU + AdaptiveAvgPool 2x2 + FC 1024-256-C)"
)


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_hardware_info(device: torch.device) -> Dict[str, Any]:
    """Collect framework and hardware metadata."""
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(device)
        props = torch.cuda.get_device_properties(device)
        info["gpu_vram_gb"] = round(props.total_memory / (1024.0 ** 3), 2)
        info["cuda_version"] = torch.version.cuda
    return info


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_pred.append(preds)
        all_true.append(y.detach().cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=1).cpu().numpy()
        all_pred.append(preds)
        all_true.append(y.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def run_experiment(
    run_name: str,
    task: str = "multiclass",
    variant: str = "clahe",
    seed: int = 42,
    epochs: Optional[int] = None,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 6,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    preloaded_datasets: Optional[Tuple[TrafficImageDataset, TrafficImageDataset, TrafficImageDataset]] = None,
) -> Dict[str, Any]:
    """Train, early-stop, evaluate, and save all artifacts for one experiment run."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if epochs is None:
        epochs = 25 if device.type == "cuda" else 15

    set_deterministic_seed(seed)
    hw_info = get_hardware_info(device)

    run_dir = Path(runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split_df("train", splits_dir=splits_dir)
    val_df = load_split_df("val", splits_dir=splits_dir)
    test_df = load_split_df("test", splits_dir=splits_dir)
    class_names = get_class_names(train_df, task=task)
    num_classes = len(class_names)

    if preloaded_datasets is not None:
        train_ds, val_ds, test_ds = preloaded_datasets
    else:
        print(f"[{run_name}] Preloading {variant} images ({task}) into RAM...")
        train_ds = TrafficImageDataset(train_df, task=task, variant=variant, class_names=class_names, preload=True)
        val_ds = TrafficImageDataset(val_df, task=task, variant=variant, class_names=class_names, preload=True)
        test_ds = TrafficImageDataset(test_df, task=task, variant=variant, class_names=class_names, preload=True)

    pin_mem = device.type == "cuda"
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_mem,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )

    model = TrafficConvNet3L(
        num_classes=num_classes,
        in_channels=1,
        dropout=dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    config_snapshot: Dict[str, Any] = {
        "run_name": run_name,
        "model_name": MODEL_NAME,
        "architecture_variant": ARCHITECTURE_VARIANT,
        "task": task,
        "num_classes": num_classes,
        "class_names": class_names,
        "input_representation": {
            "image_size": 64,
            "channels": 1,
            "header_sanitization": True,
            "clahe_enabled": variant == "clahe",
            "variant": variant,
            "normalization": "uint8_to_float32_div_255",
        },
        "dataset": {
            "name": "USTC-TFC2016",
            "split_strategy": "stratified_70_15_15_sha256_deduplicated",
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
        },
        "hyperparameters": {
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "CosineAnnealingLR",
            "eta_min": 1e-5,
            "loss": "CrossEntropyLoss",
            "batch_size": batch_size,
            "max_epochs": epochs,
            "dropout": dropout,
            "early_stopping_metric": "val_macro_f1",
            "early_stopping_patience": patience,
        },
        "seed": seed,
        "hardware": hw_info,
    }
    with open(run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    best_ckpt_path = run_dir / "best_model.pt"
    history_rows: List[Dict[str, Any]] = []

    print(
        f"[{run_name}] Training on {hw_info.get('gpu_name', hw_info['device'])} "
        f"for up to {epochs} epochs (patience={patience}, bs={batch_size}, lr={lr})..."
    )
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss, tr_acc, tr_f1 = _train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        va_loss, va_acc, va_f1 = _validate_one_epoch(
            model, val_loader, criterion, device
        )
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(va_loss, 6),
                "train_acc": round(tr_acc, 6),
                "val_acc": round(va_acc, 6),
                "train_macro_f1": round(tr_f1, 6),
                "val_macro_f1": round(va_f1, 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                "epoch_sec": round(ep_sec, 4),
            }
        )

        improved = va_f1 > best_val_f1 + 1e-5
        if improved:
            best_val_f1 = va_f1
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "val_macro_f1": va_f1,
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "config": config_snapshot,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        marker = " *" if improved else ""
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | "
            f"tr_f1={tr_f1:.4f} va_f1={va_f1:.4f} | "
            f"{ep_sec:.2f}s{marker}"
        )

        if epochs_without_improve >= patience:
            print(
                f"[{run_name}] Early stopping at epoch {epoch} "
                f"(best epoch {best_epoch}, best val_macro_f1={best_val_f1:.4f})."
            )
            break

    total_train_time_sec = time.perf_counter() - train_start
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(run_dir / "history.csv", index=False)

    # Load best checkpoint for test evaluation
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    experiment_meta = {
        "run_name": run_name,
        "model_name": MODEL_NAME,
        "architecture_variant": ARCHITECTURE_VARIANT,
        "task": task,
        "variant": variant,
        "num_classes": num_classes,
        "seed": seed,
        "device": hw_info.get("gpu_name", hw_info["device"]),
        "torch_version": hw_info["torch_version"],
    }

    print(f"[{run_name}] Running full test evaluation & Grad-CAM...")
    metrics_summary = evaluate_model(
        model=model,
        test_dataset=test_ds,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
        run_dir=run_dir,
        checkpoint_path=best_ckpt_path,
        history_df=history_df,
        best_epoch=best_epoch,
        total_train_time_sec=total_train_time_sec,
        experiment_meta=experiment_meta,
    )
    print(
        f"[{run_name}] DONE | test_acc={metrics_summary['core_metrics']['accuracy']:.4f} | "
        f"macro_f1={metrics_summary['core_metrics']['f1_macro']:.4f} | "
        f"roc_auc={metrics_summary['nids_metrics']['roc_auc_macro']:.4f} | "
        f"tpr@1%fpr={metrics_summary['nids_metrics']['tpr_at_1pct_fpr']:.4f}"
    )
    return metrics_summary


def write_comparison_summary(
    summaries: List[Dict[str, Any]],
    output_path: Path = DEFAULT_OUTPUTS_DIR / "comparison_summary.csv",
) -> pd.DataFrame:
    """Build and save a flat side-by-side comparison table across all runs."""
    rows: List[Dict[str, Any]] = []
    for s in summaries:
        exp = s["experiment"]
        core = s["core_metrics"]
        nids = s["nids_metrics"]
        eff = s["efficiency_metrics"]
        rows.append(
            {
                "run_name": exp["run_name"],
                "model_name": exp["model_name"],
                "task": exp["task"],
                "variant": exp["variant"],
                "num_classes": exp["num_classes"],
                "seed": exp["seed"],
                "accuracy": core["accuracy"],
                "balanced_accuracy": core["balanced_accuracy"],
                "precision_macro": core["precision_macro"],
                "recall_macro": core["recall_macro"],
                "f1_macro": core["f1_macro"],
                "f1_weighted": core["f1_weighted"],
                "mcc": core["mcc"],
                "cohens_kappa": core["cohens_kappa"],
                "overall_fpr": nids["overall_fpr"],
                "overall_fnr": nids["overall_fnr"],
                "roc_auc_macro": nids["roc_auc_macro"],
                "pr_auc_macro": nids["pr_auc_macro"],
                "tpr_at_1pct_fpr": nids["tpr_at_1pct_fpr"],
                "tpr_at_0_1pct_fpr": nids["tpr_at_0_1pct_fpr"],
                "ece": nids["ece"],
                "brier_score": nids["brier_score"],
                "total_params": eff["total_params"],
                "trainable_params": eff["trainable_params"],
                "macs": eff["macs"],
                "flops": eff["flops"],
                "model_size_mb": eff["model_size_mb"],
                "peak_memory_mb": eff["peak_memory_mb"],
                "batch1_latency_mean_ms": eff["batch1_latency_ms"]["mean"],
                "batch1_latency_p95_ms": eff["batch1_latency_ms"]["p95"],
                "batch1_latency_p99_ms": eff["batch1_latency_ms"]["p99"],
                "throughput_flows_per_sec": eff["throughput_flows_per_sec"],
                "total_train_time_sec": eff["total_train_time_sec"],
                "avg_epoch_time_sec": eff["avg_epoch_time_sec"],
                "epochs_trained": eff["epochs_trained"],
                "best_epoch": eff["best_epoch"],
            }
        )
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def collect_all_run_summaries(
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> List[Dict[str, Any]]:
    """Load metrics_summary.json from every completed run directory under runs_dir."""
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return []

    preferred_order = [
        "trafficconvnet3l_multiclass_clahe",
        "trafficconvnet3l_multiclass_sanitized",
        "trafficconvnet3l_binary_clahe",
        "trafficconvnet3l_gelu_multiclass_clahe",
        "trafficconvnet3l_gelu_multiclass_sanitized",
        "trafficconvnet3l_gelu_binary_clahe",
    ]
    order_rank = {name: idx for idx, name in enumerate(preferred_order)}

    summary_files = sorted(
        runs_path.glob("*/metrics_summary.json"),
        key=lambda p: (order_rank.get(p.parent.name, len(preferred_order)), p.parent.name),
    )
    summaries: List[Dict[str, Any]] = []
    for path in summary_files:
        with open(path, "r", encoding="utf-8") as f:
            summaries.append(json.load(f))
    return summaries


def run_all_experiments(
    seed: int = 42,
    epochs: Optional[int] = None,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> pd.DataFrame:
    """Export verified splits and execute all 3 required TrafficConvNet-3L GELU runs."""
    print("Step 1: Verifying and exporting splits...")
    split_summary = export_splits(DEFAULT_MANIFEST_PATH, DEFAULT_SPLITS_DIR)
    print(
        f"Splits exported: {split_summary['split_counts']} | "
        f"SHA-256 overlaps: {split_summary['sha256_overlap']}"
    )

    runs_spec = [
        ("trafficconvnet3l_gelu_multiclass_clahe", "multiclass", "clahe"),
        ("trafficconvnet3l_gelu_multiclass_sanitized", "multiclass", "sanitized"),
        ("trafficconvnet3l_gelu_binary_clahe", "binary", "clahe"),
    ]

    for run_name, task, variant in runs_spec:
        run_experiment(
            run_name=run_name,
            task=task,
            variant=variant,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )

    all_summaries = collect_all_run_summaries(DEFAULT_RUNS_DIR)
    comp_df = write_comparison_summary(all_summaries)
    print("\nCombined comparison summary saved to:", DEFAULT_OUTPUTS_DIR / "comparison_summary.csv")
    print(comp_df[["run_name", "model_name", "accuracy", "f1_macro", "roc_auc_macro", "tpr_at_1pct_fpr", "overall_fpr"]].to_string(index=False))
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate TrafficConvNet-3L.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_all_experiments(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
