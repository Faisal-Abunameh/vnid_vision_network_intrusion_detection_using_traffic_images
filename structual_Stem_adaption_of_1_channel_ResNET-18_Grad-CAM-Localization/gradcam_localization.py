"""Grad-CAM malicious byte-offset localization for 1-Channel ResNet-18 (CV Technique 3).

Maps 8x8 Grad-CAM spatial attributions from ``ResNet18Traffic1Ch.get_gradcam_target_layer()``
(``backbone.layer4[-1]``) bilinearly upsampled to 64x64 back to exact session byte offsets
``byte_offset = row * 64 + col`` (0..4095).

Supports:
    - Single run: ``python gradcam_localization.py --run-dir outputs/runs/resnet18_1ch_multiclass_clahe``
    - All 3 ResNet-18 runs: ``python gradcam_localization.py --all-runs``

Artifacts written per run:
    - ``<run_dir>/gradcam_grid.png``: 220-DPI Grad-CAM overlay grid for representative
      True Positives, False Positives, and False Negatives with true/pred label,
      confidence, and exact peak byte offset annotated on every tile.
    - ``<run_dir>/gradcam_localization/byte_offset_localization.json``: finite, clean
      JSON with Benign vs. Malware 64-row profiles, protocol region summaries,
      ``payload_to_header_ratio``, Top-10 64-byte windows, per-malware-family byte-offset
      profiles, and representative TP/FP/FN metadata.
    - ``<run_dir>/gradcam_localization/malicious_byte_offset_profile.png``: 220-DPI
      2-panel figure showing (top) 1D Benign vs. Malware byte-offset attribution curve
      with shaded protocol regions and (bottom) per-malware-family 64-row heatmap.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PACKAGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_DIR.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

DEFAULT_SPLITS_DIR: Path = (
    PROJECT_ROOT
    / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
    / "outputs"
    / "splits"
)
DEFAULT_RUNS_DIR: Path = PACKAGE_DIR / "outputs" / "runs"
DEFAULT_RESNET_RUNS: Tuple[str, ...] = (
    "resnet18_1ch_multiclass_clahe",
    "resnet18_1ch_multiclass_sanitized",
    "resnet18_1ch_binary_clahe",
)

BINARY_CLASSES: Tuple[str, str] = ("Benign", "Malware")
IMAGE_SIZE: int = 64
NUM_ROWS: int = 64
BYTES_PER_ROW: int = 64
TOTAL_BYTES: int = NUM_ROWS * BYTES_PER_ROW  # 4096

# Protocol region boundaries (row indices, inclusive-exclusive)
PROTOCOL_REGIONS: Tuple[Tuple[str, str, int, int], ...] = (
    ("l3_l4_header_bytes_0_63", "L3/L4 Header (0–63 B)", 0, 1),
    ("early_handshake_bytes_64_511", "Early Handshake (64–511 B)", 1, 8),
    ("mid_header_early_payload_bytes_512_1023", "Mid-Header / Early Payload (512–1023 B)", 8, 16),
    ("deeper_payload_bytes_1024_4095", "Deeper Payload (1024–4095 B)", 16, 64),
)


def byte_offset_to_region_label(byte_offset: int) -> str:
    """Return human-readable protocol region name for a byte offset in [0, 4095]."""
    if byte_offset < 64:
        return "L3/L4 Header (0-63 B)"
    if byte_offset < 512:
        return "Early Handshake (64-511 B)"
    if byte_offset < 1024:
        return "Mid-Header/Early Payload (512-1023 B)"
    return "Deeper Payload (1024-4095 B)"


def row_to_byte_window(row: int) -> str:
    """Format row index (0..63) as exact 64-byte offset window string."""
    start = int(row) * BYTES_PER_ROW
    end = start + BYTES_PER_ROW - 1
    return f"{start}-{end}"


def _clean_float(val: float, ndigits: int = 6) -> float:
    f = float(val)
    if not math.isfinite(f):
        return 0.0
    return round(f, ndigits)


def _import_resnet_model():
    try:
        from .model import ResNet18Traffic1Ch
    except ImportError:
        from model import ResNet18Traffic1Ch
    return ResNet18Traffic1Ch


class _FallbackTrafficDataset(Dataset):
    """Lightweight fallback dataset if ``dataset.py`` is not directly importable."""

    def __init__(
        self,
        df: pd.DataFrame,
        task: str,
        variant: str,
        class_names: Sequence[str],
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.task = task
        self.variant = variant
        self.image_size = int(image_size)
        self.class_names = list(class_names)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        path_col = "clahe_path" if variant == "clahe" else "sanitized_path"
        label_col = "binary_label" if task == "binary" else "class_name"
        self.paths = self.df[path_col].astype(str).tolist()
        self.labels = np.array(
            [self.class_to_idx[lbl] for lbl in self.df[label_col].astype(str)],
            dtype=np.int64,
        )
        self.session_ids = self.df["session_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = cv2.imread(self.paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read grayscale image: {self.paths[idx]}")
        if img.shape != (self.image_size, self.image_size):
            img = cv2.resize(
                img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
            )
        tensor = torch.from_numpy(img.copy()).unsqueeze(0).float().div_(255.0)
        return tensor, int(self.labels[idx])


def _build_test_dataset(
    test_df: pd.DataFrame,
    task: str,
    variant: str,
    class_names: Sequence[str],
    image_size: int = IMAGE_SIZE,
) -> Dataset:
    """Build test dataset via ``dataset.TrafficImageDataset`` with safe fallback."""
    try:
        try:
            from .dataset import TrafficImageDataset
        except ImportError:
            from dataset import TrafficImageDataset
        return TrafficImageDataset(
            test_df,
            task=task,
            variant=variant,
            class_names=class_names,
            image_size=image_size,
            preload=True,
        )
    except Exception:
        return _FallbackTrafficDataset(
            test_df,
            task=task,
            variant=variant,
            class_names=class_names,
            image_size=image_size,
        )


class GradCAM:
    """Grad-CAM visual attribution for ``ResNet18Traffic1Ch.get_gradcam_target_layer()``."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
    ) -> None:
        self.model = model
        self.target_layer = (
            target_layer
            if target_layer is not None
            else model.get_gradcam_target_layer()
        )
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(
        self,
        _module: nn.Module,
        _inp: Any,
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input: Any,
        grad_output: Tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Compute normalized (H, W) Grad-CAM heatmap in [0, 1] for a single sample."""
        was_training = self.model.training
        self.model.eval()

        x = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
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

    def generate_batch(
        self,
        batch_tensor: torch.Tensor,
        target_classes: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Compute normalized (B, H, W) Grad-CAM heatmaps for a batch in eval mode.

        Returns:
            Tuple of ``(cams_np, raw_grid_hw)`` where ``cams_np`` has shape ``(B, H, W)``
            with float32 values in ``[0, 1]`` and ``raw_grid_hw`` is the spatial grid
            of the target layer (e.g., ``(8, 8)`` for ``layer4[-1]``).
        """
        was_training = self.model.training
        self.model.eval()

        device = next(self.model.parameters()).device
        x = batch_tensor.to(device).clone().detach().requires_grad_(True)
        bsz, _, h_in, w_in = x.shape

        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if target_classes is None:
            cls_idx = logits.argmax(dim=1)
        else:
            cls_idx = torch.as_tensor(target_classes, dtype=torch.long, device=device)

        scores = logits[torch.arange(bsz, device=device), cls_idx].sum()
        scores.backward()

        assert self._activations is not None and self._gradients is not None
        raw_grid_hw = (int(self._activations.shape[2]), int(self._activations.shape[3]))
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cams = (weights * self._activations).sum(dim=1, keepdim=True)
        cams = F.relu(cams)
        cams = F.interpolate(cams, size=(h_in, w_in), mode="bilinear", align_corners=False)
        cams_np = cams.squeeze(1).detach().cpu().numpy().astype(np.float32)

        for i in range(bsz):
            c_min = float(cams_np[i].min())
            c_max = float(cams_np[i].max())
            if c_max - c_min > 1e-8:
                cams_np[i] = (cams_np[i] - c_min) / (c_max - c_min)
            else:
                cams_np[i].fill(0.0)

        if was_training:
            self.model.train()
        return cams_np, raw_grid_hw


def _infer_task_and_variant(
    config: Dict[str, Any],
    run_dir: Path,
    num_classes: int,
) -> Tuple[str, str]:
    """Robustly infer (task, variant) from config_snapshot.json and run directory name."""
    run_name = run_dir.name.lower()

    task = config.get("task")
    if task not in ("binary", "multiclass"):
        task = config.get("experiment", {}).get("task")
    if task not in ("binary", "multiclass"):
        task = "binary" if num_classes == 2 else "multiclass"

    variant = config.get("variant")
    if variant not in ("clahe", "sanitized"):
        variant = config.get("input_representation", {}).get("preprocessing_variant")
    if variant not in ("clahe", "sanitized"):
        variant = config.get("input_representation", {}).get("variant")
    if variant not in ("clahe", "sanitized"):
        clahe_flag = config.get("input_representation", {}).get("clahe")
        if isinstance(clahe_flag, bool):
            variant = "clahe" if clahe_flag else "sanitized"
    if variant not in ("clahe", "sanitized"):
        variant = "sanitized" if "sanitized" in run_name else "clahe"

    return str(task), str(variant)


def _load_model_and_config(
    run_dir: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any], List[str], str, str]:
    """Load trained ResNet18Traffic1Ch checkpoint and config_snapshot.json."""
    ckpt_path = run_dir / "best_model.pt"
    cfg_path = run_dir / "config_snapshot.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config snapshot not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    class_names_raw = (
        ckpt.get("class_names") if isinstance(ckpt, dict) else None
    ) or config.get("class_names")
    num_classes = int(
        (ckpt.get("num_classes") if isinstance(ckpt, dict) else None)
        or config.get("num_classes")
        or (len(class_names_raw) if class_names_raw else 20)
    )
    task, variant = _infer_task_and_variant(config, run_dir, num_classes)
    if class_names_raw:
        class_names = list(class_names_raw)
    elif task == "binary":
        class_names = list(BINARY_CLASSES)
    else:
        class_names = []

    dropout = float(
        config.get("hyperparameters", {}).get("dropout", config.get("dropout", 0.3))
    )

    ResNet18Traffic1Ch = _import_resnet_model()
    sig = inspect.signature(ResNet18Traffic1Ch.__init__)
    kwargs: Dict[str, Any] = {"num_classes": num_classes}
    if "pretrained" in sig.parameters:
        kwargs["pretrained"] = False
    if "dropout" in sig.parameters:
        kwargs["dropout"] = dropout

    model = ResNet18Traffic1Ch(**kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config, class_names, task, variant


@torch.no_grad()
def _predict_full_test_set(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run eval inference over the entire test set to identify TPs, FPs, and FNs."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    y_trues: List[np.ndarray] = []
    probs_list: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
        y_trues.append(y.numpy())

    y_true = np.concatenate(y_trues, axis=0)
    probs_arr = np.concatenate(probs_list, axis=0)
    y_pred = np.argmax(probs_arr, axis=1)
    return y_true, y_pred, probs_arr


def _select_stratified_indices(
    test_df: pd.DataFrame,
    samples_per_family: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Select stratified test indices across all 20 traffic families.

    Sampling ``20`` sessions per family across the 10 Benign + 10 Malware families
    produces 400 total samples = 20/class for 20-class AND 200 Benign + 200 Malware
    for binary runs, enabling apples-to-apples per-family localization on every run.
    """
    rng = np.random.default_rng(seed)
    families = sorted(test_df["class_name"].unique().tolist())
    selected: List[int] = []
    for fam in families:
        fam_idx = np.where(test_df["class_name"].values == fam)[0]
        k = min(samples_per_family, len(fam_idx))
        chosen = rng.choice(fam_idx, size=k, replace=False)
        selected.extend(sorted(int(i) for i in chosen))
    return np.array(selected, dtype=np.int64)


def _compute_region_summary(row_profile_64: np.ndarray) -> Dict[str, float]:
    """Summarize 64-row CAM profile into protocol byte windows and payload/header ratio."""
    arr = np.asarray(row_profile_64, dtype=np.float64)
    summary: Dict[str, float] = {}
    for key, _label, r_start, r_end in PROTOCOL_REGIONS:
        summary[key] = _clean_float(float(arr[r_start:r_end].mean()), 6)
    header_0_15 = float(arr[0:16].mean())
    payload_16_63 = float(arr[16:64].mean())
    summary["header_rows_0_15_mean"] = _clean_float(header_0_15, 6)
    summary["payload_rows_16_63_mean"] = _clean_float(payload_16_63, 6)
    summary["payload_to_header_ratio"] = _clean_float(
        payload_16_63 / max(header_0_15, 1e-8), 4
    )
    return summary


def _top_k_windows(row_profile_64: np.ndarray, k: int = 10) -> List[Dict[str, Any]]:
    """Return top-k highest-CAM 64-byte windows from a 64-row profile."""
    arr = np.asarray(row_profile_64, dtype=np.float64)
    order = np.argsort(arr)[::-1][:k]
    results: List[Dict[str, Any]] = []
    for rank, row in enumerate(order, start=1):
        r = int(row)
        start_b = r * BYTES_PER_ROW
        end_b = start_b + BYTES_PER_ROW - 1
        results.append(
            {
                "rank": rank,
                "row": r,
                "byte_range": f"{start_b}-{end_b}",
                "start_byte": start_b,
                "end_byte": end_b,
                "region": byte_offset_to_region_label(start_b),
                "mean_cam": _clean_float(float(arr[r]), 6),
            }
        )
    return results


def _select_tp_fp_fn_indices(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    task: str,
    n_cols: int = 4,
) -> Tuple[List[int], List[int], List[int]]:
    """Select diverse, high-confidence TP, FP, and FN indices for gradcam_grid.png."""
    confidences = probs[np.arange(len(y_pred)), y_pred]
    binary_labels = test_df["binary_label"].astype(str).values
    family_names = test_df["class_name"].astype(str).values
    is_malware_true = binary_labels == "Malware"

    if task == "binary":
        tp_pool = np.where((y_true == 1) & (y_pred == 1))[0]
        fp_pool = np.where((y_true == 0) & (y_pred == 1))[0]
        fn_pool = np.where((y_true == 1) & (y_pred == 0))[0]
    else:
        tp_pool = np.where((y_true == y_pred) & is_malware_true)[0]
        benign_wrong = np.where((~is_malware_true) & (y_true != y_pred))[0]
        any_wrong = np.where(y_true != y_pred)[0]
        fp_pool = benign_wrong if len(benign_wrong) >= n_cols else any_wrong
        fn_pool = np.where(is_malware_true & (y_true != y_pred))[0]

    def _pick_diverse(pool: np.ndarray, k: int, exclude: Optional[set] = None) -> List[int]:
        if exclude:
            pool = np.array([i for i in pool if int(i) not in exclude], dtype=np.int64)
        if len(pool) == 0:
            return []
        order = np.argsort(confidences[pool])[::-1]
        sorted_idx = pool[order]
        picked: List[int] = []
        seen_fams = set()
        for idx in sorted_idx:
            fam = family_names[int(idx)]
            if fam not in seen_fams:
                picked.append(int(idx))
                seen_fams.add(fam)
            if len(picked) == k:
                return picked
        for idx in sorted_idx:
            if int(idx) not in picked:
                picked.append(int(idx))
            if len(picked) == k:
                break
        return picked

    tp_picks = _pick_diverse(tp_pool, n_cols)
    fp_picks = _pick_diverse(fp_pool, n_cols)
    fn_picks = _pick_diverse(fn_pool, n_cols, exclude=set(fp_picks))
    if len(fn_picks) == 0 and len(fn_pool) > 0:
        fn_picks = _pick_diverse(fn_pool, n_cols)
    return tp_picks, fp_picks, fn_picks


def _plot_gradcam_grid(
    gradcam: GradCAM,
    dataset: Dataset,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    tp_picks: Sequence[int],
    fp_picks: Sequence[int],
    fn_picks: Sequence[int],
    run_title: str,
    save_path: Path,
    n_cols: int = 4,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate 220-DPI Grad-CAM overlay grid for TPs, FPs, and FNs with peak byte offsets."""
    confidences = probs[np.arange(len(y_pred)), y_pred]
    rows_spec = [
        ("tp", "True Positives\n(Correct Attacks)", tp_picks),
        ("fp", "False Positives\n(False Alarms)", fp_picks),
        ("fn", "False Negatives\n(Missed Attacks)", fn_picks),
    ]

    fig = plt.figure(figsize=(15.2, 11.4), dpi=220)
    gs = gridspec.GridSpec(
        3,
        n_cols + 1,
        width_ratios=[1.0] * n_cols + [0.06],
        wspace=0.14,
        hspace=0.34,
    )

    rep_records: Dict[str, List[Dict[str, Any]]] = {"tp": [], "fp": [], "fn": []}
    last_overlay = None

    for r, (key, row_label, picks) in enumerate(rows_spec):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r, c])
            if c < len(picks):
                idx = int(picks[c])
                img_t, _ = dataset[idx]
                img_np = img_t.squeeze(0).numpy()
                pred_cls = int(y_pred[idx])
                true_cls = int(y_true[idx])
                cam = gradcam.generate(img_t, target_class=pred_cls)

                peak_flat = int(np.argmax(cam))
                peak_row, peak_col = divmod(peak_flat, BYTES_PER_ROW)
                peak_byte = peak_row * BYTES_PER_ROW + peak_col

                ax.imshow(img_np, cmap="gray", vmin=0.0, vmax=1.0)
                last_overlay = ax.imshow(cam, cmap="jet", alpha=0.46, vmin=0.0, vmax=1.0)
                # Subtle dashed payload boundary at row 16 (byte 1024)
                ax.axhline(15.5, color="white", linestyle="--", linewidth=0.8, alpha=0.75)
                # Crisp crosshair marker at peak byte offset
                ax.scatter(
                    [peak_col],
                    [peak_row],
                    marker="+",
                    s=65,
                    c="white",
                    linewidths=1.4,
                    zorder=5,
                )
                ax.scatter(
                    [peak_col],
                    [peak_row],
                    marker="o",
                    s=36,
                    facecolors="none",
                    edgecolors="#00ffff",
                    linewidths=1.1,
                    zorder=6,
                )

                t_name = class_names[true_cls]
                p_name = class_names[pred_cls]
                p_conf = float(confidences[idx])
                fam_true = str(test_df.iloc[idx]["class_name"])
                title_line1 = (
                    f"T: {t_name} ({fam_true})"
                    if len(class_names) == 2
                    else f"T: {t_name}"
                )
                ax.set_title(
                    f"{title_line1}\nP: {p_name} ({p_conf:.2f}) | Peak: B{peak_byte}",
                    fontsize=8.3,
                    fontweight="semibold",
                    pad=5,
                )

                rep_records[key].append(
                    {
                        "test_idx": idx,
                        "session_id": str(test_df.iloc[idx]["session_id"]),
                        "true_class": t_name,
                        "pred_class": p_name,
                        "true_family": fam_true,
                        "true_binary": str(test_df.iloc[idx]["binary_label"]),
                        "confidence": _clean_float(p_conf, 6),
                        "peak_byte_offset": int(peak_byte),
                        "peak_row": int(peak_row),
                        "peak_col": int(peak_col),
                        "peak_byte_window": row_to_byte_window(peak_row),
                        "peak_region": byte_offset_to_region_label(peak_byte),
                    }
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No additional\nsamples in split",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#555555",
                )
                ax.set_facecolor("#f3f4f6")

            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9.8, fontweight="bold", labelpad=8)

    cax = fig.add_subplot(gs[:, n_cols])
    if last_overlay is not None:
        cbar = fig.colorbar(last_overlay, cax=cax)
        cbar.set_label("Normalized Grad-CAM Attribution [0, 1]", fontsize=9.5, labelpad=8)
        cbar.ax.tick_params(labelsize=8.5)
    else:
        cax.axis("off")

    fig.suptitle(
        f"{run_title} — Grad-CAM Byte-Offset Localization (layer4[-1], 8×8 → 64×64)\n"
        "Dashed white line: Byte 1024 (Header/Payload boundary)  |  Cyan marker: Peak malicious byte offset",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.90, bottom=0.03, left=0.07, right=0.94)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return rep_records


def _plot_byte_offset_profile(
    benign_row_matrix: np.ndarray,
    malware_row_matrix: np.ndarray,
    per_malware_family: Dict[str, Dict[str, Any]],
    malware_region_summary: Dict[str, float],
    top10_malware: Sequence[Dict[str, Any]],
    run_title: str,
    save_path: Path,
) -> None:
    """Generate 220-DPI 2-panel malicious byte-offset profile & per-family heatmap."""
    row_centers = np.arange(NUM_ROWS) * BYTES_PER_ROW + (BYTES_PER_ROW // 2)  # 32, 96, ..., 4064

    ben_mean = benign_row_matrix.mean(axis=0)
    ben_sem = benign_row_matrix.std(axis=0, ddof=1) / max(math.sqrt(len(benign_row_matrix)), 1.0)
    mal_mean = malware_row_matrix.mean(axis=0)
    mal_sem = malware_row_matrix.std(axis=0, ddof=1) / max(math.sqrt(len(malware_row_matrix)), 1.0)

    fig = plt.figure(figsize=(16.8, 11.2), dpi=220)
    gs = gridspec.GridSpec(
        2,
        3,
        height_ratios=[1.05, 1.25],
        width_ratios=[1.0, 0.18, 0.025],
        hspace=0.34,
        wspace=0.04,
    )

    # ── Top Panel: 1D Byte-Offset Attribution Curve ──────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    region_styles = [
        (0, 64, "#fde68a", 0.45, "L3/L4\n0–63 B"),
        (64, 512, "#bfdbfe", 0.35, "Early Handshake\n64–511 B"),
        (512, 1024, "#ddd6fe", 0.30, "Mid-Header / Early Payload\n512–1023 B"),
        (1024, 4096, "#dcfce7", 0.22, "Deeper Payload Region (1024–4095 B)"),
    ]
    y_max = max(float((mal_mean + mal_sem).max()), float((ben_mean + ben_sem).max()), 0.25)
    y_top = min(1.05, y_max * 1.28)

    for x0, x1, color, alpha, lbl in region_styles:
        ax1.axvspan(x0, x1, color=color, alpha=alpha, zorder=0)
    for x_div in (64, 512, 1024):
        ax1.axvline(x_div, color="#475569", linestyle="--", linewidth=0.95, alpha=0.75, zorder=1)

    ax1.plot(
        row_centers,
        mal_mean,
        color="#dc2626",
        linewidth=2.1,
        marker="o",
        markersize=3.2,
        label=f"Malware Mean (n={len(malware_row_matrix)})",
        zorder=4,
    )
    ax1.fill_between(
        row_centers,
        np.clip(mal_mean - mal_sem, 0.0, 1.0),
        np.clip(mal_mean + mal_sem, 0.0, 1.0),
        color="#dc2626",
        alpha=0.16,
        zorder=3,
    )
    ax1.plot(
        row_centers,
        ben_mean,
        color="#1d4ed8",
        linewidth=2.0,
        marker="s",
        markersize=3.0,
        linestyle="-.",
        label=f"Benign Mean (n={len(benign_row_matrix)})",
        zorder=4,
    )
    ax1.fill_between(
        row_centers,
        np.clip(ben_mean - ben_sem, 0.0, 1.0),
        np.clip(ben_mean + ben_sem, 0.0, 1.0),
        color="#1d4ed8",
        alpha=0.14,
        zorder=3,
    )

    # Region labels cleanly placed along the top band
    label_y = y_top * 0.945
    ax1.text(8, label_y, "L3/L4", ha="left", va="top", fontsize=7.0, fontweight="bold", color="#92400e")
    ax1.text(288, label_y, "Handshake\n(64–511 B)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    ax1.text(768, label_y, "Early Payload\n(512–1023 B)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#5b21b6")
    ax1.text(2560, label_y, "Deeper Payload Region (1024–4095 B)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#166534")

    # Highlight overall Malware peak byte window
    if top10_malware:
        top1 = top10_malware[0]
        pk_x = top1["start_byte"] + BYTES_PER_ROW // 2
        pk_y = top1["mean_cam"]
        ax1.scatter([pk_x], [pk_y], color="#991b1b", s=65, zorder=6, edgecolors="white", linewidths=1.0)
        text_x = pk_x + 260 if pk_x < 3100 else pk_x - 820
        ax1.annotate(
            f"Malware Peak: {top1['byte_range']} B ({pk_y:.3f})",
            xy=(pk_x, pk_y),
            xytext=(text_x, min(y_top * 0.80, pk_y + 0.06)),
            fontsize=8.5,
            fontweight="bold",
            color="#991b1b",
            arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.1},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#fca5a5", "alpha": 0.92},
            zorder=7,
        )

    # Compact summary stats box in lower-right or upper-right
    p2h = malware_region_summary["payload_to_header_ratio"]
    stats_text = (
        f"Malware Payload/Header Ratio: {p2h:.3f}\n"
        f"  L3/L4 (0–63 B): {malware_region_summary['l3_l4_header_bytes_0_63']:.3f}\n"
        f"  Handshake (64–511 B): {malware_region_summary['early_handshake_bytes_64_511']:.3f}\n"
        f"  Early Payload (512–1023 B): {malware_region_summary['mid_header_early_payload_bytes_512_1023']:.3f}\n"
        f"  Deeper Payload (1024–4095 B): {malware_region_summary['deeper_payload_bytes_1024_4095']:.3f}"
    )
    ax1.text(
        0.99,
        0.05,
        stats_text,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
        zorder=7,
    )

    ax1.set_xlim(0, TOTAL_BYTES)
    ax1.set_ylim(0.0, y_top)
    ax1.set_xticks(np.arange(0, TOTAL_BYTES + 1, 512))
    ax1.set_xlabel("Session Byte Offset (0–4095 bytes; 64 bytes per image row)", fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("Mean Grad-CAM Attribution (±1 SEM)", fontsize=10.0, fontweight="bold")
    ax1.set_title(
        "1D Malicious vs. Benign Byte-Offset Attribution Profile",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax1.grid(True, linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.84), fontsize=9.0, framealpha=0.92)

    # ── Bottom Panel: Per-Malware-Family 64-Row Heatmap ──────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    mal_families = sorted(per_malware_family.keys())
    heat_matrix = np.array(
        [per_malware_family[f]["mean_row_profile"] for f in mal_families],
        dtype=np.float64,
    )
    im = ax2.imshow(
        heat_matrix,
        aspect="auto",
        cmap="inferno",
        interpolation="nearest",
        extent=[0, TOTAL_BYTES, len(mal_families) - 0.5, -0.5],
        vmin=0.0,
        vmax=max(float(heat_matrix.max()), 0.1),
    )

    # Protocol region boundary dividers
    for x_div in (64, 512, 1024):
        ax2.axvline(x_div, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.9)

    # Mark each family's peak 64-byte window
    for row_idx, fam in enumerate(mal_families):
        pk_row = int(per_malware_family[fam]["peak_row"])
        pk_x = pk_row * BYTES_PER_ROW + (BYTES_PER_ROW // 2)
        ax2.scatter(
            [pk_x],
            [row_idx],
            marker="*",
            s=85,
            color="#22d3ee",
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
        )

    ax2.set_yticks(np.arange(len(mal_families)))
    ax2.set_yticklabels(mal_families, fontsize=9.2, fontweight="semibold")
    ax2.set_xticks(np.arange(0, TOTAL_BYTES + 1, 512))
    ax2.set_xlim(0, TOTAL_BYTES)
    ax2.set_xlabel("Session Byte Offset (0–4095 bytes; 64-byte windows)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Malware Family", fontsize=10.0, fontweight="bold")
    ax2.set_title(
        "Per-Malware-Family Grad-CAM Attribution Across All 64 Byte-Offset Windows (★ = Family Peak Window)",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )

    # Right-hand secondary axis showing exact peak byte window per family
    ax2_right = ax2.twinx()
    ax2_right.set_ylim(ax2.get_ylim())
    ax2_right.set_yticks(np.arange(len(mal_families)))
    ax2_right.set_yticklabels(
        [
            f"Peak: {per_malware_family[f]['peak_byte_window']} B ({per_malware_family[f]['peak_cam']:.2f})"
            for f in mal_families
        ],
        fontsize=8.3,
        family="monospace",
        color="#1e293b",
    )
    ax2_right.tick_params(axis="y", length=0, pad=6)

    cax = fig.add_subplot(gs[1, 2])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mean Row Grad-CAM Attribution", fontsize=9.2, labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    fig.suptitle(
        f"{run_title} — Malicious Byte-Offset Localization (ResNet-18 1-Ch, layer4[-1])",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.92, bottom=0.06, left=0.08, right=0.95)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_localization_for_run(
    run_dir: Path,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    samples_per_family: int = 20,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run full Grad-CAM byte-offset localization for one trained ResNet-18 run."""
    run_dir = Path(run_dir).resolve()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_csv = Path(splits_dir) / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"Test split CSV not found: {test_csv}")
    test_df = pd.read_csv(test_csv)

    model, config, class_names, task, variant = _load_model_and_config(run_dir, device)
    if not class_names:
        class_names = (
            list(BINARY_CLASSES)
            if task == "binary"
            else sorted(test_df["class_name"].unique().tolist())
        )

    dataset = _build_test_dataset(
        test_df=test_df,
        task=task,
        variant=variant,
        class_names=class_names,
        image_size=IMAGE_SIZE,
    )

    # Full test set predictions for accurate TP / FP / FN discovery
    y_true, y_pred, probs = _predict_full_test_set(model, dataset, device)

    # Stratified sample across all 20 families (400 samples = 20/family = 200 Benign + 200 Malware)
    strat_indices = _select_stratified_indices(
        test_df, samples_per_family=samples_per_family, seed=seed
    )

    out_dir = run_dir / "gradcam_localization"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_title = f"ResNet-18 1-Ch ({task.capitalize()}, {variant.upper()})"

    # Compute Grad-CAM for all stratified samples in mini-batches
    cams_list: List[np.ndarray] = []
    raw_grid_hw: Tuple[int, int] = (8, 8)
    batch_size = 32
    with GradCAM(model) as gradcam:
        for start in range(0, len(strat_indices), batch_size):
            batch_idx = strat_indices[start : start + batch_size]
            xs = torch.stack([dataset[int(i)][0] for i in batch_idx], dim=0)
            target_cls = [int(y_pred[int(i)]) for i in batch_idx]
            cams_batch, raw_grid_hw = gradcam.generate_batch(xs, target_classes=target_cls)
            cams_list.append(cams_batch)

        # Representative TP, FP, FN Grad-CAM overlay grid saved in run root
        tp_picks, fp_picks, fn_picks = _select_tp_fp_fn_indices(
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            probs=probs,
            task=task,
            n_cols=4,
        )
        rep_cases = _plot_gradcam_grid(
            gradcam=gradcam,
            dataset=dataset,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            probs=probs,
            class_names=class_names,
            tp_picks=tp_picks,
            fp_picks=fp_picks,
            fn_picks=fn_picks,
            run_title=run_title,
            save_path=run_dir / "gradcam_grid.png",
            n_cols=4,
        )

    cams_all = np.concatenate(cams_list, axis=0)  # (N, 64, 64)
    row_profiles = cams_all.mean(axis=2)  # (N, 64) — mean attribution per 64-byte row
    peak_offsets = np.argmax(cams_all.reshape(len(cams_all), -1), axis=1)  # (N,) in 0..4095

    strat_df = test_df.iloc[strat_indices].reset_index(drop=True)
    is_malware = strat_df["binary_label"].astype(str).values == "Malware"
    is_benign = ~is_malware

    benign_rows = row_profiles[is_benign]
    malware_rows = row_profiles[is_malware]
    benign_mean_profile = benign_rows.mean(axis=0)
    malware_mean_profile = malware_rows.mean(axis=0)
    all_mean_profile = row_profiles.mean(axis=0)

    benign_region = _compute_region_summary(benign_mean_profile)
    malware_region = _compute_region_summary(malware_mean_profile)
    all_region = _compute_region_summary(all_mean_profile)

    top10_malware = _top_k_windows(malware_mean_profile, k=10)
    top10_benign = _top_k_windows(benign_mean_profile, k=10)

    # Per-family summaries (Malware & Benign)
    per_malware_family: Dict[str, Dict[str, Any]] = {}
    per_benign_family: Dict[str, Dict[str, Any]] = {}
    for fam in sorted(strat_df["class_name"].unique().tolist()):
        fam_mask = strat_df["class_name"].astype(str).values == fam
        fam_rows = row_profiles[fam_mask]
        fam_mean = fam_rows.mean(axis=0)
        fam_peaks = peak_offsets[fam_mask]
        peak_row = int(np.argmax(fam_mean))
        entry = {
            "n_samples": int(fam_mask.sum()),
            "peak_row": peak_row,
            "peak_byte_window": row_to_byte_window(peak_row),
            "peak_region": byte_offset_to_region_label(peak_row * BYTES_PER_ROW),
            "peak_cam": _clean_float(float(fam_mean[peak_row]), 6),
            "mean_peak_byte_offset": _clean_float(float(fam_peaks.mean()), 2),
            "median_peak_byte_offset": _clean_float(float(np.median(fam_peaks)), 2),
            "region_summary": _compute_region_summary(fam_mean),
            "mean_row_profile": [_clean_float(v, 6) for v in fam_mean.tolist()],
        }
        fam_binary = str(strat_df.loc[fam_mask, "binary_label"].iloc[0])
        if fam_binary == "Malware":
            per_malware_family[fam] = entry
        else:
            per_benign_family[fam] = entry

    # Plot 2-panel malicious byte-offset profile + per-malware-family heatmap
    _plot_byte_offset_profile(
        benign_row_matrix=benign_rows,
        malware_row_matrix=malware_rows,
        per_malware_family=per_malware_family,
        malware_region_summary=malware_region,
        top10_malware=top10_malware,
        run_title=run_title,
        save_path=out_dir / "malicious_byte_offset_profile.png",
    )

    # Save finite, clean JSON summary
    localization_summary: Dict[str, Any] = {
        "run_name": run_dir.name,
        "task": task,
        "variant": variant,
        "target_layer": "backbone.layer4[-1]",
        "cam_grid_size": [int(raw_grid_hw[0]), int(raw_grid_hw[1])],
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "bytes_per_row": BYTES_PER_ROW,
        "total_bytes_mapped": TOTAL_BYTES,
        "seed": int(seed),
        "stratified_samples_analyzed": int(len(strat_indices)),
        "benign_samples": int(is_benign.sum()),
        "malware_samples": int(is_malware.sum()),
        "mean_row_profile": {
            "byte_windows": [row_to_byte_window(r) for r in range(NUM_ROWS)],
            "row_start_bytes": [r * BYTES_PER_ROW for r in range(NUM_ROWS)],
            "benign": [_clean_float(v, 6) for v in benign_mean_profile.tolist()],
            "malware": [_clean_float(v, 6) for v in malware_mean_profile.tolist()],
            "malware_minus_benign": [
                _clean_float(m - b, 6)
                for m, b in zip(malware_mean_profile.tolist(), benign_mean_profile.tolist())
            ],
        },
        "region_summary": {
            "malware": malware_region,
            "benign": benign_region,
            "all": all_region,
        },
        "top10_windows_malware": top10_malware,
        "top10_windows_benign": top10_benign,
        "per_malware_family": per_malware_family,
        "per_benign_family": per_benign_family,
        "representative_cases": rep_cases,
    }

    json_path = out_dir / "byte_offset_localization.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(localization_summary, f, indent=2, allow_nan=False)

    print(
        f"[Grad-CAM] {run_dir.name} | grid={raw_grid_hw} | "
        f"Malware P/H={malware_region['payload_to_header_ratio']:.4f} | "
        f"Top Malware window={top10_malware[0]['byte_range']} B ({top10_malware[0]['mean_cam']:.4f}) | "
        f"Saved -> {out_dir}"
    )
    return localization_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grad-CAM malicious byte-offset localization for 1-Channel ResNet-18."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run-dir",
        type=str,
        help="Path to a single trained ResNet-18 run directory.",
    )
    group.add_argument(
        "--all-runs",
        action="store_true",
        help="Run localization across all 3 standard ResNet-18 runs.",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=str(DEFAULT_SPLITS_DIR),
        help="Directory containing test.csv.",
    )
    parser.add_argument(
        "--samples-per-family",
        type=int,
        default=20,
        help="Stratified samples per traffic family (20 * 20 families = 400 total).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified sampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Compute device.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    splits_dir = Path(args.splits_dir)
    if args.all_runs:
        run_dirs = [DEFAULT_RUNS_DIR / name for name in DEFAULT_RESNET_RUNS]
    else:
        run_dirs = [Path(args.run_dir)]

    for run_dir in run_dirs:
        run_localization_for_run(
            run_dir=run_dir,
            splits_dir=splits_dir,
            samples_per_family=args.samples_per_family,
            seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
