"""Comprehensive NIDS evaluation, efficiency benchmarking, Grad-CAM, and plotting."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

try:
    from .model import compute_macs_flops, count_parameters
except ImportError:
    from model import compute_macs_flops, count_parameters


class GradCAM:
    """Grad-CAM visual attribution for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer
            if target_layer is not None
            else (
                model.get_gradcam_target_layer()
                if hasattr(model, "get_gradcam_target_layer")
                else model.conv3
            )
        )
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module: nn.Module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input,
        grad_output: Tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Compute a normalized (H, W) Grad-CAM heatmap in [0, 1] for a single sample.

        Args:
            input_tensor: Tensor of shape ``(1, C, H, W)`` or ``(C, H, W)``.
            target_class: Class index to backpropagate. Uses argmax logit if None.

        Returns:
            2D float32 numpy array of shape ``(H, W)`` with finite values in ``[0, 1]``.
        """
        was_training = self.model.training
        self.model.eval()

        if input_tensor.ndim == 3:
            x = input_tensor.unsqueeze(0)
        else:
            x = input_tensor

        device = next(self.model.parameters()).device
        x = x.to(device).clone().detach().requires_grad_(True)
        _, _, h_in, w_in = x.shape

        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        # weights: global average pooling of gradients -> (1, C, 1, 1)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(h_in, w_in), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        if was_training:
            self.model.train()

        return cam_np


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) using uniform confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    """Compute Brier score (standard binary for 2-class, multiclass sum-of-squares for >2)."""
    if num_classes == 2:
        p_pos = probs[:, 1]
        return float(np.mean((p_pos - y_true) ** 2))
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def tpr_at_fpr_threshold(y_binary: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Return the highest TPR achievable with FPR <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_binary, scores)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred, probs)."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(probs_arr, axis=1)
    return y_true, y_pred, probs_arr


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, int, int] = (1, 64, 64),
    batch_size_throughput: int = 64,
    warmup_iters: int = 30,
    latency_iters: int = 200,
    throughput_iters: int = 50,
) -> Dict[str, Any]:
    """Benchmark batch-1 latency (mean/p50/p95/p99 ms), batch-64 throughput, and peak memory."""
    model.eval()
    is_cuda = device.type == "cuda"

    # Batch-1 latency
    x1 = torch.randn((1, *input_shape), device=device)
    for _ in range(warmup_iters):
        _ = model(x1)
    if is_cuda:
        torch.cuda.synchronize()

    latencies_ms: List[float] = []
    for _ in range(latency_iters):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x1)
        if is_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(latencies_ms, dtype=np.float64)

    # Batch-64 throughput & peak memory
    xb = torch.randn((batch_size_throughput, *input_shape), device=device)
    for _ in range(10):
        _ = model(xb)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    else:
        tracemalloc.start()

    t0 = time.perf_counter()
    for _ in range(throughput_iters):
        _ = model(xb)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    throughput = (batch_size_throughput * throughput_iters) / max(elapsed, 1e-9)

    if is_cuda:
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        mem_device = "cuda"
    else:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = peak_bytes / (1024.0 * 1024.0)
        mem_device = "cpu_tracemalloc"

    return {
        "batch1_latency_ms": {
            "mean": round(float(lat_arr.mean()), 4),
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "p99": round(float(np.percentile(lat_arr, 99)), 4),
        },
        "throughput_batch_size": int(batch_size_throughput),
        "throughput_flows_per_sec": round(float(throughput), 2),
        "peak_memory_mb": round(float(peak_mem_mb), 4),
        "memory_device": mem_device,
    }


def _plot_confusion_matrices(
    cm_raw: np.ndarray,
    cm_norm: np.ndarray,
    class_names: Sequence[str],
    title_prefix: str,
    save_path: Path,
) -> None:
    n_classes = len(class_names)
    if n_classes <= 4:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
        annot_kws = {"size": 11, "weight": "bold"}
        tick_size = 10
        rot = 0
    else:
        fig, axes = plt.subplots(1, 2, figsize=(23.0, 9.8), dpi=220)
        annot_kws = {"size": 7}
        tick_size = 8.5
        rot = 45

    sns.heatmap(
        cm_raw,
        ax=axes[0],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws=annot_kws,
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Raw Counts", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].set_xlabel("Predicted Class", fontsize=10)
    axes[0].set_ylabel("True Class", fontsize=10)
    axes[0].tick_params(axis="x", labelsize=tick_size, rotation=rot)
    axes[0].tick_params(axis="y", labelsize=tick_size, rotation=0)
    if rot > 0:
        for lbl in axes[0].get_xticklabels():
            lbl.set_ha("right")

    sns.heatmap(
        cm_norm * 100.0,
        ax=axes[1],
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws=annot_kws,
        cbar_kws={"shrink": 0.8, "label": "% of True Class"},
    )
    axes[1].set_title("Row-Normalized (%)", fontsize=11.5, fontweight="bold", pad=10)
    axes[1].set_xlabel("Predicted Class", fontsize=10)
    axes[1].set_ylabel("True Class", fontsize=10)
    axes[1].tick_params(axis="x", labelsize=tick_size, rotation=rot)
    axes[1].tick_params(axis="y", labelsize=tick_size, rotation=0)
    if rot > 0:
        for lbl in axes[1].get_xticklabels():
            lbl.set_ha("right")

    fig.suptitle(title_prefix, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_pr_curves(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    roc_auc_macro: float,
    pr_auc_macro: float,
    per_class_roc: Dict[str, float],
    per_class_pr: Dict[str, float],
    title_prefix: str,
    save_path: Path,
) -> None:
    n_classes = len(class_names)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=220)

    if n_classes == 2:
        y_bin = (y_true == 1).astype(int)
        scores = probs[:, 1]
        fpr, tpr, _ = roc_curve(y_bin, scores)
        prec, rec, _ = precision_recall_curve(y_bin, scores)

        axes[0].plot(fpr, tpr, lw=2.2, color="#1f77b4", label=f"Malware ROC (AUC = {roc_auc_macro:.4f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Random")
        axes[0].axvline(0.01, color="#d62728", ls=":", lw=1.2, label="1% FPR")
        axes[0].axvline(0.001, color="#ff7f0e", ls="-.", lw=1.2, label="0.1% FPR")

        axes[1].plot(rec, prec, lw=2.2, color="#2ca02c", label=f"Malware PR (AP = {pr_auc_macro:.4f})")
        baseline = float(y_bin.mean())
        axes[1].axhline(baseline, color="k", ls="--", lw=1.0, alpha=0.6, label=f"Baseline ({baseline:.2f})")
    else:
        y_oh = label_binarize(y_true, classes=list(range(n_classes)))
        mean_fpr = np.linspace(0.0, 1.0, 500)
        tprs = []
        mean_rec = np.linspace(0.0, 1.0, 500)
        precs = []

        # Sort classes by ROC-AUC and PR-AUC to highlight hardest 4 classes without clutter
        hardest_roc = sorted(range(n_classes), key=lambda i: per_class_roc[class_names[i]])[:4]
        hardest_pr = sorted(range(n_classes), key=lambda i: per_class_pr[class_names[i]])[:4]

        for i in range(n_classes):
            fpr_i, tpr_i, _ = roc_curve(y_oh[:, i], probs[:, i])
            tprs.append(np.interp(mean_fpr, fpr_i, tpr_i))
            tprs[-1][0] = 0.0

            prec_i, rec_i, _ = precision_recall_curve(y_oh[:, i], probs[:, i])
            # Reverse for monotonic increasing recall interpolation
            precs.append(np.interp(mean_rec, rec_i[::-1], prec_i[::-1]))

            if i not in hardest_roc:
                axes[0].plot(fpr_i, tpr_i, lw=0.8, alpha=0.22, color="steelblue")
            if i not in hardest_pr:
                axes[1].plot(rec_i, prec_i, lw=0.8, alpha=0.22, color="seagreen")

        palette = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
        for color, i in zip(palette, hardest_roc):
            fpr_i, tpr_i, _ = roc_curve(y_oh[:, i], probs[:, i])
            axes[0].plot(
                fpr_i,
                tpr_i,
                lw=1.5,
                color=color,
                label=f"{class_names[i]} (AUC={per_class_roc[class_names[i]]:.4f})",
            )
        for color, i in zip(palette, hardest_pr):
            prec_i, rec_i, _ = precision_recall_curve(y_oh[:, i], probs[:, i])
            axes[1].plot(
                rec_i,
                prec_i,
                lw=1.5,
                color=color,
                label=f"{class_names[i]} (AP={per_class_pr[class_names[i]]:.4f})",
            )

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        axes[0].plot(
            mean_fpr,
            mean_tpr,
            color="navy",
            lw=2.5,
            label=f"Macro-Avg OvR (AUC={roc_auc_macro:.4f})",
        )
        axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
        axes[0].axvline(0.01, color="gray", ls=":", lw=1.1, label="1% FPR")

        mean_prec = np.mean(precs, axis=0)
        axes[1].plot(
            mean_rec,
            mean_prec,
            color="darkgreen",
            lw=2.5,
            label=f"Macro-Avg PR (AP={pr_auc_macro:.4f})",
        )

    axes[0].set_title(f"{title_prefix} — ROC Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)", fontsize=10)
    axes[0].set_ylabel("True Positive Rate (TPR)", fontsize=10)
    axes[0].set_xlim(-0.01, 1.01)
    axes[0].set_ylim(-0.01, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    axes[1].set_title(f"{title_prefix} — Precision-Recall Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall (Detection Rate)", fontsize=10)
    axes[1].set_ylabel("Precision", fontsize=10)
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(-0.01, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    title_prefix: str,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
    epochs = history_df["epoch"].values

    # Loss
    axes[0].plot(epochs, history_df["train_loss"], marker="o", ms=3.5, lw=1.8, label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", ms=3.5, lw=1.8, label="Val Loss")
    axes[0].axvline(best_epoch, color="#d62728", ls="--", lw=1.2, label=f"Best Ep {best_epoch}")
    axes[0].set_title("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Macro-F1
    axes[1].plot(epochs, history_df["train_macro_f1"], marker="o", ms=3.5, lw=1.8, label="Train Macro-F1")
    axes[1].plot(epochs, history_df["val_macro_f1"], marker="s", ms=3.5, lw=1.8, label="Val Macro-F1")
    axes[1].axvline(best_epoch, color="#d62728", ls="--", lw=1.2, label=f"Best Ep {best_epoch}")
    axes[1].set_title("Macro-F1 Score", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    # Accuracy
    axes[2].plot(epochs, history_df["train_acc"], marker="o", ms=3.5, lw=1.8, label="Train Accuracy")
    axes[2].plot(epochs, history_df["val_acc"], marker="s", ms=3.5, lw=1.8, label="Val Accuracy")
    axes[2].axvline(best_epoch, color="#d62728", ls="--", lw=1.2, label=f"Best Ep {best_epoch}")
    axes[2].set_title("Accuracy", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"{title_prefix} — Training & Validation Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _generate_gradcam_grid_and_attribution(
    model: nn.Module,
    dataset,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    binary_labels: Optional[Sequence[str]],
    title_prefix: str,
    save_path: Path,
    n_cols: int = 4,
) -> Dict[str, Any]:
    """Generate Grad-CAM grid for TPs, FPs, and FNs + spatial attribution check."""
    n_classes = len(class_names)
    confidences = probs[np.arange(len(y_pred)), y_pred]

    # Identify attack indices
    if n_classes == 2:
        is_attack_true = y_true == 1
        is_attack_pred = y_pred == 1
        tp_indices = np.where((y_true == 1) & (y_pred == 1))[0]
        fp_indices = np.where((y_true == 0) & (y_pred == 1))[0]
        fn_indices = np.where((y_true == 1) & (y_pred == 0))[0]
    else:
        if binary_labels is not None:
            is_attack_true = np.array([lbl == "Malware" for lbl in binary_labels])
        else:
            is_attack_true = np.ones(len(y_true), dtype=bool)
        # TP: correctly classified attacks (prefer diverse attack classes)
        tp_indices = np.where((y_true == y_pred) & is_attack_true)[0]
        # FP: misclassified where predicted class != true class, prioritizing Benign -> Malware FPs
        benign_to_attack = np.where((~is_attack_true) & (y_true != y_pred))[0]
        any_wrong = np.where(y_true != y_pred)[0]
        fp_indices = benign_to_attack if len(benign_to_attack) >= n_cols else any_wrong
        # FN: attack samples misclassified as another class
        fn_indices = np.where(is_attack_true & (y_true != y_pred))[0]

    def _pick_diverse(indices: np.ndarray, k: int, highest_conf: bool = True) -> List[int]:
        if len(indices) == 0:
            return []
        order = np.argsort(confidences[indices])
        if highest_conf:
            order = order[::-1]
        sorted_idx = indices[order]
        picked: List[int] = []
        seen_classes = set()
        for idx in sorted_idx:
            cls = int(y_true[idx])
            if cls not in seen_classes:
                picked.append(int(idx))
                seen_classes.add(cls)
            if len(picked) == k:
                return picked
        for idx in sorted_idx:
            if int(idx) not in picked:
                picked.append(int(idx))
            if len(picked) == k:
                break
        return picked

    tp_pick = _pick_diverse(tp_indices, n_cols, highest_conf=True)
    fp_pick = _pick_diverse(fp_indices, n_cols, highest_conf=True)
    # Avoid duplicating exact same indices in FP and FN rows if multiclass fallback occurred
    fn_candidates = np.array([i for i in fn_indices if i not in set(fp_pick)], dtype=int)
    if len(fn_candidates) == 0:
        fn_candidates = fn_indices
    fn_pick = _pick_diverse(fn_candidates, n_cols, highest_conf=True)

    gradcam = GradCAM(model)
    rows_spec = [
        ("True Positives\n(Correct Attacks)", tp_pick),
        ("False Positives\n(False Alarms)", fp_pick),
        ("False Negatives\n(Missed Attacks)", fn_pick),
    ]

    # Also compute spatial attribution over up to 40 TPs (top 16 rows vs payload rows 16..63)
    attr_indices = tp_indices[:40] if len(tp_indices) > 0 else np.arange(min(40, len(y_true)))
    header_energies: List[float] = []
    payload_energies: List[float] = []

    fig, axes = plt.subplots(3, n_cols, figsize=(14.0, 10.5), dpi=220)
    try:
        for idx in attr_indices:
            img_t, _ = dataset[int(idx)]
            cam = gradcam.generate(img_t, target_class=int(y_pred[int(idx)]))
            header_energies.append(float(cam[:16, :].mean()))
            payload_energies.append(float(cam[16:, :].mean()))

        for r, (row_label, picks) in enumerate(rows_spec):
            for c in range(n_cols):
                ax = axes[r, c]
                if c < len(picks):
                    idx = picks[c]
                    img_t, _ = dataset[idx]
                    img_np = img_t.squeeze(0).numpy()
                    cam = gradcam.generate(img_t, target_class=int(y_pred[idx]))
                    ax.imshow(img_np, cmap="gray", vmin=0.0, vmax=1.0)
                    ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
                    t_name = class_names[int(y_true[idx])]
                    p_name = class_names[int(y_pred[idx])]
                    p_conf = float(confidences[idx])
                    ax.set_title(
                        f"T: {t_name}\nP: {p_name} ({p_conf:.2f})",
                        fontsize=8.5,
                        pad=4,
                    )
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "No additional\nsamples",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="gray",
                    )
                    ax.set_facecolor("#f5f5f5")
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold", labelpad=8)
    finally:
        gradcam.remove_hooks()

    fig.suptitle(
        f"{title_prefix} — Grad-CAM Spatial Attribution (conv3)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    mean_header = float(np.mean(header_energies)) if header_energies else 0.0
    mean_payload = float(np.mean(payload_energies)) if payload_energies else 0.0
    return {
        "samples_analyzed": int(len(attr_indices)),
        "mean_header_region_cam_rows_0_15": round(mean_header, 4),
        "mean_payload_region_cam_rows_16_63": round(mean_payload, 4),
        "payload_to_header_ratio": round(mean_payload / max(mean_header, 1e-6), 4),
    }


def evaluate_model(
    model: nn.Module,
    test_dataset,
    test_loader: DataLoader,
    class_names: Sequence[str],
    device: torch.device,
    run_dir: Union[str, Path],
    checkpoint_path: Union[str, Path],
    history_df: pd.DataFrame,
    best_epoch: int,
    total_train_time_sec: float,
    experiment_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full NIDS evaluation, efficiency benchmarking, Grad-CAM, and save all artifacts."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(checkpoint_path)

    n_classes = len(class_names)
    y_true, y_pred, probs = predict_dataset(model, test_loader, device)

    # Core classification metrics
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    prec_pc, rec_pc, f1_pc, support_pc = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    # Confusion matrices
    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        np.maximum(row_sums, 1),
    )

    # Per-class & overall FPR / FNR
    total_samples = int(cm_raw.sum())
    per_class_fpr: Dict[str, float] = {}
    per_class_fnr: Dict[str, float] = {}
    for i, cname in enumerate(class_names):
        tp = int(cm_raw[i, i])
        fn = int(cm_raw[i, :].sum() - tp)
        fp = int(cm_raw[:, i].sum() - tp)
        tn = int(total_samples - tp - fn - fp)
        per_class_fpr[cname] = float(fp / max(fp + tn, 1))
        per_class_fnr[cname] = float(fn / max(fn + tp, 1))

    if n_classes == 2:
        overall_fpr = per_class_fpr[class_names[1]]
        overall_fnr = per_class_fnr[class_names[1]]
    else:
        overall_fpr = float(np.mean(list(per_class_fpr.values())))
        overall_fnr = float(np.mean(list(per_class_fnr.values())))

    # ROC-AUC, PR-AUC, TPR @ 1% FPR, TPR @ 0.1% FPR
    per_class_roc: Dict[str, float] = {}
    per_class_pr: Dict[str, float] = {}
    per_class_tpr_1pct: Dict[str, float] = {}
    per_class_tpr_0_1pct: Dict[str, float] = {}

    if n_classes == 2:
        for i, cname in enumerate(class_names):
            y_bin = (y_true == i).astype(int)
            scores = probs[:, i]
            per_class_roc[cname] = float(roc_auc_score(y_bin, scores))
            per_class_pr[cname] = float(average_precision_score(y_bin, scores))
            per_class_tpr_1pct[cname] = tpr_at_fpr_threshold(y_bin, scores, 0.01)
            per_class_tpr_0_1pct[cname] = tpr_at_fpr_threshold(y_bin, scores, 0.001)
        roc_auc_macro = per_class_roc[class_names[1]]
        pr_auc_macro = per_class_pr[class_names[1]]
        tpr_1pct_macro = per_class_tpr_1pct[class_names[1]]
        tpr_0_1pct_macro = per_class_tpr_0_1pct[class_names[1]]
    else:
        y_oh = label_binarize(y_true, classes=list(range(n_classes)))
        for i, cname in enumerate(class_names):
            y_bin = y_oh[:, i]
            scores = probs[:, i]
            per_class_roc[cname] = float(roc_auc_score(y_bin, scores))
            per_class_pr[cname] = float(average_precision_score(y_bin, scores))
            per_class_tpr_1pct[cname] = tpr_at_fpr_threshold(y_bin, scores, 0.01)
            per_class_tpr_0_1pct[cname] = tpr_at_fpr_threshold(y_bin, scores, 0.001)
        roc_auc_macro = float(np.mean(list(per_class_roc.values())))
        pr_auc_macro = float(np.mean(list(per_class_pr.values())))
        tpr_1pct_macro = float(np.mean(list(per_class_tpr_1pct.values())))
        tpr_0_1pct_macro = float(np.mean(list(per_class_tpr_0_1pct.values())))

    # Calibration
    ece = compute_ece(probs, y_true, n_bins=15)
    brier = compute_brier_score(probs, y_true, num_classes=n_classes)

    # Top-k confused class pairs
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(n_classes):
        row_total = int(cm_raw[i, :].sum())
        for j in range(n_classes):
            if i != j and cm_raw[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_class": class_names[i],
                        "pred_class": class_names[j],
                        "count": int(cm_raw[i, j]),
                        "rate_of_true": round(float(cm_raw[i, j] / max(row_total, 1)), 6),
                    }
                )
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)
    top_confused_pairs = confused_pairs[:10]

    # Save per_class_report.csv
    per_class_rows = []
    for i, cname in enumerate(class_names):
        per_class_rows.append(
            {
                "class_name": cname,
                "support": int(support_pc[i]),
                "precision": round(float(prec_pc[i]), 6),
                "recall": round(float(rec_pc[i]), 6),
                "f1_score": round(float(f1_pc[i]), 6),
                "fpr": round(per_class_fpr[cname], 6),
                "fnr": round(per_class_fnr[cname], 6),
                "roc_auc": round(per_class_roc[cname], 6),
                "pr_auc": round(per_class_pr[cname], 6),
                "tpr_at_1pct_fpr": round(per_class_tpr_1pct[cname], 6),
                "tpr_at_0_1pct_fpr": round(per_class_tpr_0_1pct[cname], 6),
            }
        )
    pd.DataFrame(per_class_rows).to_csv(run_dir / "per_class_report.csv", index=False)

    # Efficiency & Deployment Metrics
    param_info = count_parameters(model)
    macs_info = compute_macs_flops(model, input_shape=(1, 1, 64, 64))
    model_size_mb = (
        checkpoint_path.stat().st_size / (1024.0 * 1024.0)
        if checkpoint_path.exists()
        else 0.0
    )
    bench = benchmark_inference(model, device=device, input_shape=(1, 64, 64))

    epochs_trained = int(len(history_df))
    avg_epoch_sec = (
        float(history_df["epoch_sec"].mean()) if epochs_trained > 0 else 0.0
    )

    # Plots & Grad-CAM
    model_title = experiment_meta.get("model_name", "TrafficConvNet-3L")
    title_prefix = (
        f"{model_title} ({experiment_meta.get('task', '')}, "
        f"{experiment_meta.get('variant', '').upper()})"
    )
    _plot_confusion_matrices(
        cm_raw, cm_norm, class_names, title_prefix, run_dir / "confusion_matrix.png"
    )
    _plot_roc_pr_curves(
        y_true,
        probs,
        class_names,
        roc_auc_macro,
        pr_auc_macro,
        per_class_roc,
        per_class_pr,
        title_prefix,
        run_dir / "roc_pr_curves.png",
    )
    _plot_learning_curves(
        history_df, best_epoch, title_prefix, run_dir / "learning_curves.png"
    )

    binary_labels = (
        test_dataset.df["binary_label"].astype(str).tolist()
        if hasattr(test_dataset, "df") and "binary_label" in test_dataset.df.columns
        else None
    )
    spatial_attr = _generate_gradcam_grid_and_attribution(
        model=model,
        dataset=test_dataset,
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        class_names=class_names,
        binary_labels=binary_labels,
        title_prefix=title_prefix,
        save_path=run_dir / "gradcam_grid.png",
    )

    metrics_summary: Dict[str, Any] = {
        "experiment": experiment_meta,
        "core_metrics": {
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "precision_macro": round(float(prec_macro), 6),
            "precision_weighted": round(float(prec_weighted), 6),
            "recall_macro": round(float(rec_macro), 6),
            "recall_weighted": round(float(rec_weighted), 6),
            "f1_macro": round(float(f1_macro), 6),
            "f1_weighted": round(float(f1_weighted), 6),
            "mcc": round(mcc, 6),
            "cohens_kappa": round(kappa, 6),
        },
        "nids_metrics": {
            "overall_fpr": round(overall_fpr, 6),
            "overall_fnr": round(overall_fnr, 6),
            "roc_auc_macro": round(roc_auc_macro, 6),
            "pr_auc_macro": round(pr_auc_macro, 6),
            "tpr_at_1pct_fpr": round(tpr_1pct_macro, 6),
            "tpr_at_0_1pct_fpr": round(tpr_0_1pct_macro, 6),
            "ece": round(ece, 6),
            "brier_score": round(brier, 6),
            "per_class_fpr": {k: round(v, 6) for k, v in per_class_fpr.items()},
            "per_class_fnr": {k: round(v, 6) for k, v in per_class_fnr.items()},
            "per_class_roc_auc": {k: round(v, 6) for k, v in per_class_roc.items()},
            "per_class_pr_auc": {k: round(v, 6) for k, v in per_class_pr.items()},
            "per_class_tpr_at_1pct_fpr": {
                k: round(v, 6) for k, v in per_class_tpr_1pct.items()
            },
            "per_class_tpr_at_0_1pct_fpr": {
                k: round(v, 6) for k, v in per_class_tpr_0_1pct.items()
            },
        },
        "efficiency_metrics": {
            "total_params": param_info["total_params"],
            "trainable_params": param_info["trainable_params"],
            "macs": macs_info["macs"],
            "flops": macs_info["flops"],
            "mmacs": macs_info["mmacs"],
            "mflops": macs_info["mflops"],
            "model_size_mb": round(float(model_size_mb), 4),
            "peak_memory_mb": bench["peak_memory_mb"],
            "memory_device": bench["memory_device"],
            "batch1_latency_ms": bench["batch1_latency_ms"],
            "throughput_batch_size": bench["throughput_batch_size"],
            "throughput_flows_per_sec": bench["throughput_flows_per_sec"],
            "total_train_time_sec": round(float(total_train_time_sec), 3),
            "avg_epoch_time_sec": round(float(avg_epoch_sec), 3),
            "epochs_trained": epochs_trained,
            "best_epoch": int(best_epoch),
        },
        "explainability_and_errors": {
            "gradcam_target_layer": "conv3",
            "spatial_attribution": spatial_attr,
            "top_confused_pairs": top_confused_pairs,
        },
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
        "class_names": list(class_names),
    }

    with open(run_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary
