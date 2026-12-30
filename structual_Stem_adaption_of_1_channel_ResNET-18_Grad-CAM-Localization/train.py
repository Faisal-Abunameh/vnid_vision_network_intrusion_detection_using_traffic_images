"""Training & evaluation orchestration for 1-Channel Stem-Adapted ResNet-18."""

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
import torchvision
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

try:
    from .dataset import (
        SHARED_SPLITS_DIR,
        TrafficImageDataset,
        get_class_names,
        load_split_df,
        verify_splits,
    )
    from .evaluate import evaluate_model
    from .model import ResNet18Traffic1Ch
except ImportError:
    from dataset import (
        SHARED_SPLITS_DIR,
        TrafficImageDataset,
        get_class_names,
        load_split_df,
        verify_splits,
    )
    from evaluate import evaluate_model
    from model import ResNet18Traffic1Ch

DEFAULT_OUTPUTS_DIR: Path = PACKAGE_DIR / "outputs"
DEFAULT_RUNS_DIR: Path = DEFAULT_OUTPUTS_DIR / "runs"
TRAFFICCONVNET_COMPARISON_CSV: Path = (
    PROJECT_ROOT
    / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
    / "outputs"
    / "comparison_summary.csv"
)

MODEL_NAME: str = "ResNet18-Traffic-1Ch"
ARCHITECTURE_VARIANT: str = (
    "1-ch Stem-Adapted ResNet-18 (3x3 stride-1 conv1, Identity maxpool, "
    "layer4 8x8 grid, Dropout 0.3 + Linear 512->C)"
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
        "torchvision_version": torchvision.__version__,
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
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.train()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.detach().argmax(dim=1).cpu().numpy()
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
    use_amp = device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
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
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 5,
    pretrained: bool = True,
    splits_dir: Path = SHARED_SPLITS_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    preloaded_datasets: Optional[
        Tuple[TrafficImageDataset, TrafficImageDataset, TrafficImageDataset]
    ] = None,
) -> Dict[str, Any]:
    """Fine-tune, early-stop, evaluate, and save all artifacts for one ResNet-18 run."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        train_ds = TrafficImageDataset(
            train_df, task=task, variant=variant, class_names=class_names, preload=True
        )
        val_ds = TrafficImageDataset(
            val_df, task=task, variant=variant, class_names=class_names, preload=True
        )
        test_ds = TrafficImageDataset(
            test_df, task=task, variant=variant, class_names=class_names, preload=True
        )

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

    model = ResNet18Traffic1Ch(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config_snapshot: Dict[str, Any] = {
        "run_name": run_name,
        "model_name": MODEL_NAME,
        "architecture_variant": ARCHITECTURE_VARIANT,
        "pretrained_requested": bool(pretrained),
        "pretrained_loaded": bool(model.pretrained_loaded),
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
            "split_strategy": "shared_stratified_70_15_15_sha256_deduplicated",
            "splits_dir": str(Path(splits_dir).as_posix()),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
        },
        "hyperparameters": {
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "CosineAnnealingLR",
            "eta_min": 1e-6,
            "loss": "CrossEntropyLoss",
            "amp_enabled": device.type == "cuda",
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
        f"(pretrained_loaded={model.pretrained_loaded}, amp={device.type == 'cuda'}) "
        f"for up to {epochs} epochs (patience={patience}, bs={batch_size}, lr={lr})..."
    )
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss, tr_acc, tr_f1 = _train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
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
                    "pretrained_loaded": bool(model.pretrained_loaded),
                    "dropout": dropout,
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
            f"{ep_sec:.2f}s{marker}",
            flush=True,
        )

        if epochs_without_improve >= patience:
            print(
                f"[{run_name}] Early stopping at epoch {epoch} "
                f"(best epoch {best_epoch}, best val_macro_f1={best_val_f1:.4f}).",
                flush=True,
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
        "pretrained_loaded": bool(model.pretrained_loaded),
        "task": task,
        "variant": variant,
        "num_classes": num_classes,
        "seed": seed,
        "device": hw_info.get("gpu_name", hw_info["device"]),
        "torch_version": hw_info["torch_version"],
        "torchvision_version": hw_info["torchvision_version"],
    }

    print(f"[{run_name}] Running full test evaluation & efficiency benchmarking...", flush=True)
    metrics_summary = evaluate_model(
        model=model,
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
        f"tpr@1%fpr={metrics_summary['nids_metrics']['tpr_at_1pct_fpr']:.4f}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return metrics_summary


def _summary_to_flat_row(s: Dict[str, Any]) -> Dict[str, Any]:
    exp = s["experiment"]
    core = s["core_metrics"]
    nids = s["nids_metrics"]
    eff = s["efficiency_metrics"]
    return {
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


def write_unified_comparison_summary(
    resnet_summaries: List[Dict[str, Any]],
    output_path: Path = DEFAULT_OUTPUTS_DIR / "comparison_summary.csv",
    trafficconvnet_csv: Path = TRAFFICCONVNET_COMPARISON_CSV,
) -> pd.DataFrame:
    """Combine ResNet-18 runs with TrafficConvNet-3L runs into a unified 9-run comparison CSV."""
    resnet_df = pd.DataFrame([_summary_to_flat_row(s) for s in resnet_summaries])
    if trafficconvnet_csv.exists():
        tcn_df = pd.read_csv(trafficconvnet_csv)
        # Align columns cleanly
        combined_df = pd.concat([tcn_df, resnet_df], ignore_index=True)
    else:
        combined_df = resnet_df

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_path, index=False)
    return combined_df


def collect_resnet_run_summaries(
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> List[Dict[str, Any]]:
    """Load metrics_summary.json from all completed ResNet-18 run directories."""
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return []

    preferred_order = [
        "resnet18_1ch_multiclass_clahe",
        "resnet18_1ch_multiclass_sanitized",
        "resnet18_1ch_binary_clahe",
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
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 5,
    pretrained: bool = True,
) -> pd.DataFrame:
    """Verify shared leakage-free splits and execute all 3 ResNet-18 experiments."""
    print("Step 1: Verifying shared leakage-free 70/15/15 splits...", flush=True)
    split_summary = verify_splits(SHARED_SPLITS_DIR)
    print(
        f"Splits verified: {split_summary['split_counts']} | "
        f"SHA-256 overlaps: {split_summary['sha256_overlap']}",
        flush=True,
    )

    runs_spec = [
        ("resnet18_1ch_multiclass_clahe", "multiclass", "clahe"),
        ("resnet18_1ch_multiclass_sanitized", "multiclass", "sanitized"),
        ("resnet18_1ch_binary_clahe", "binary", "clahe"),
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
            weight_decay=weight_decay,
            dropout=dropout,
            patience=patience,
            pretrained=pretrained,
        )

    resnet_summaries = collect_resnet_run_summaries(DEFAULT_RUNS_DIR)
    comp_df = write_unified_comparison_summary(resnet_summaries)
    print(
        "\nUnified cross-architecture comparison summary saved to:",
        DEFAULT_OUTPUTS_DIR / "comparison_summary.csv",
    )
    cols = [
        "run_name",
        "model_name",
        "accuracy",
        "f1_macro",
        "roc_auc_macro",
        "tpr_at_1pct_fpr",
        "overall_fpr",
    ]
    print(comp_df[cols].to_string(index=False), flush=True)
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate 1-Channel Stem-Adapted ResNet-18."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    run_all_experiments(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
