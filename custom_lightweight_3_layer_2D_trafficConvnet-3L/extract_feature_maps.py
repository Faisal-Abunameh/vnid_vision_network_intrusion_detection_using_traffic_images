"""3-stage feature-map extraction, quantitative analysis, and visualization for TrafficConvNet-3L.

Supports:
    - Single run: ``python extract_feature_maps.py --run-dir outputs/runs/trafficconvnet3l_gelu_multiclass_clahe``
    - All GELU runs: ``python extract_feature_maps.py --all-gelu-runs``

Artifacts written to ``<run_dir>/feature_maps/``:
    - ``test_embeddings.npz``: 256-d penultimate embeddings for all 6,000 test flows.
    - ``sample_feature_maps.npz``: float16 3-stage spatial feature maps for 40 stratified test flows.
    - ``feature_map_stats.json``: per-stage activation stats, channel entropy, Benign vs. Malware
      spatial divergence, and 256-d embedding silhouette / centroid metrics.
    - ``stage_feature_maps_grid.png``: representative Benign vs. Malware Input + top-6 channels/stage.
    - ``benign_vs_malware_stage_activations.png``: mean Benign/Malware spatial energy & signed diff.
    - ``embedding_tsne.png``: 2D t-SNE of 256-d test embeddings (Binary & 20-class side-by-side).
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

try:
    from .dataset import (
        BINARY_CLASSES,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        get_class_names,
        load_split_df,
    )
    from .model import TrafficConvNet3L
except ImportError:
    from dataset import (
        BINARY_CLASSES,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        get_class_names,
        load_split_df,
    )
    from model import TrafficConvNet3L

DEFAULT_RUNS_DIR: Path = PACKAGE_DIR / "outputs" / "runs"
DEFAULT_GELU_RUNS: Tuple[str, ...] = (
    "trafficconvnet3l_gelu_multiclass_clahe",
    "trafficconvnet3l_gelu_multiclass_sanitized",
    "trafficconvnet3l_gelu_binary_clahe",
)
STAGES: Tuple[str, ...] = ("stage1", "stage2", "stage3")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def _l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64).ravel() - np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(diff))


def _load_model_and_config(
    run_dir: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any], List[str]]:
    ckpt_path = run_dir / "best_model.pt"
    cfg_path = run_dir / "config_snapshot.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config snapshot not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = int(ckpt.get("num_classes", config["num_classes"]))
    class_names = list(ckpt.get("class_names", config["class_names"]))
    in_channels = int(config.get("input_representation", {}).get("channels", 1))
    dropout = float(config.get("hyperparameters", {}).get("dropout", 0.3))

    sig = inspect.signature(TrafficConvNet3L.__init__)
    kwargs: Dict[str, Any] = {
        "num_classes": num_classes,
        "in_channels": in_channels,
        "dropout": dropout,
    }
    # Forward optional architecture kwargs if present in config & accepted by __init__
    for key in ("activation", "channels", "embedding_dim", "pool_size"):
        if key in sig.parameters:
            if key in config:
                kwargs[key] = config[key]
            elif key in config.get("hyperparameters", {}):
                kwargs[key] = config["hyperparameters"][key]

    model = TrafficConvNet3L(**kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    if not hasattr(model, "extract_feature_maps"):
        raise AttributeError(
            "TrafficConvNet3L does not implement extract_feature_maps(x). "
            "Ensure model.py is updated to the GELU 3-stage architecture."
        )
    return model, config, class_names


def _select_stratified_indices(
    test_df: pd.DataFrame,
    task: str,
    total_samples: int = 40,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically select a stratified subset of test indices.

    For 20-class data (both multiclass and binary tasks on USTC-TFC2016), picking 2 per
    fine-grained ``class_name`` yields 40 samples (20 Benign + 20 Malware) covering every
    traffic family. Falls back to stratifying by ``binary_label`` if needed.
    """
    rng = np.random.default_rng(seed)
    unique_classes = sorted(test_df["class_name"].astype(str).unique().tolist())

    if len(unique_classes) > 0 and total_samples % len(unique_classes) == 0:
        per_class = total_samples // len(unique_classes)
        selected: List[int] = []
        for cname in unique_classes:
            idxs = np.where(test_df["class_name"].astype(str).values == cname)[0]
            take = min(per_class, len(idxs))
            chosen = rng.choice(idxs, size=take, replace=False)
            selected.extend(sorted(int(i) for i in chosen))
        return np.array(selected, dtype=np.int64)

    # General fallback by task label
    label_col = "binary_label" if task == "binary" else "class_name"
    groups = sorted(test_df[label_col].astype(str).unique().tolist())
    per_group = max(1, total_samples // max(len(groups), 1))
    selected = []
    for g in groups:
        idxs = np.where(test_df[label_col].astype(str).values == g)[0]
        take = min(per_group, len(idxs))
        chosen = rng.choice(idxs, size=take, replace=False)
        selected.extend(sorted(int(i) for i in chosen))
    return np.array(selected[:total_samples], dtype=np.int64)


@torch.no_grad()
def _run_streaming_extraction(
    model: nn.Module,
    test_ds: TrafficImageDataset,
    test_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, Dict[str, Any]],
    Dict[str, Dict[str, np.ndarray]],
]:
    """Run single-pass streaming inference over the entire test set.

    Returns:
        embeddings: (N, D) float32 array of penultimate embeddings.
        y_true: (N,) int64 array of task ground-truth labels.
        y_pred: (N,) int64 array of predicted task labels.
        stage_stats: per-stage quantitative statistics dictionary.
        stage_energy_maps: per-stage Benign/Malware mean spatial energy maps (H, W).
    """
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    binary_arr = test_df["binary_label"].astype(str).values
    is_malware_all = binary_arr == "Malware"
    is_benign_all = binary_arr == "Benign"

    embeddings_list: List[np.ndarray] = []
    y_true_list: List[np.ndarray] = []
    y_pred_list: List[np.ndarray] = []

    # Streaming accumulators per stage (double precision on CPU)
    stage_shape: Dict[str, Tuple[int, int, int]] = {}
    stage_sum: Dict[str, float] = {s: 0.0 for s in STAGES}
    stage_sq_sum: Dict[str, float] = {s: 0.0 for s in STAGES}
    stage_pos_count: Dict[str, int] = {s: 0 for s in STAGES}
    stage_elem_count: Dict[str, int] = {s: 0 for s in STAGES}
    stage_chan_energy_sum: Dict[str, np.ndarray] = {}
    stage_benign_energy_sum: Dict[str, np.ndarray] = {}
    stage_malware_energy_sum: Dict[str, np.ndarray] = {}
    stage_benign_tensor_sum: Dict[str, np.ndarray] = {}
    stage_malware_tensor_sum: Dict[str, np.ndarray] = {}

    n_benign_seen = 0
    n_malware_seen = 0
    offset = 0

    for x, y in loader:
        bs = int(y.size(0))
        batch_is_benign = is_benign_all[offset : offset + bs]
        batch_is_malware = is_malware_all[offset : offset + bs]
        offset += bs

        b_mask_t = torch.from_numpy(batch_is_benign).to(device)
        m_mask_t = torch.from_numpy(batch_is_malware).to(device)
        nb = int(batch_is_benign.sum())
        nm = int(batch_is_malware.sum())
        n_benign_seen += nb
        n_malware_seen += nm

        x = x.to(device, non_blocking=True)
        fmaps = model.extract_feature_maps(x)

        emb = fmaps["embedding"].detach().cpu().numpy().astype(np.float32)
        logits = fmaps["logits"].detach()
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.int64)

        embeddings_list.append(emb)
        y_true_list.append(y.numpy().astype(np.int64))
        y_pred_list.append(preds)

        for s in STAGES:
            feat = fmaps[s].detach()  # (B, C, H, W)
            _, c, h, w = feat.shape
            if s not in stage_shape:
                stage_shape[s] = (int(c), int(h), int(w))
                stage_chan_energy_sum[s] = np.zeros(c, dtype=np.float64)
                stage_benign_energy_sum[s] = np.zeros((h, w), dtype=np.float64)
                stage_malware_energy_sum[s] = np.zeros((h, w), dtype=np.float64)
                stage_benign_tensor_sum[s] = np.zeros((c, h, w), dtype=np.float64)
                stage_malware_tensor_sum[s] = np.zeros((c, h, w), dtype=np.float64)

            feat_f64 = feat.to(torch.float64)
            stage_sum[s] += float(feat_f64.sum().item())
            stage_sq_sum[s] += float((feat_f64 * feat_f64).sum().item())
            stage_pos_count[s] += int((feat > 0).sum().item())
            stage_elem_count[s] += int(feat.numel())

            # Per-channel mean absolute activation summed over batch
            abs_feat = feat_f64.abs()
            stage_chan_energy_sum[s] += abs_feat.mean(dim=(2, 3)).sum(dim=0).cpu().numpy()

            # Spatial activation energy: mean |act| across channels -> (B, H, W)
            spatial_energy = abs_feat.mean(dim=1)
            if nb > 0:
                stage_benign_energy_sum[s] += spatial_energy[b_mask_t].sum(dim=0).cpu().numpy()
                stage_benign_tensor_sum[s] += feat_f64[b_mask_t].sum(dim=0).cpu().numpy()
            if nm > 0:
                stage_malware_energy_sum[s] += spatial_energy[m_mask_t].sum(dim=0).cpu().numpy()
                stage_malware_tensor_sum[s] += feat_f64[m_mask_t].sum(dim=0).cpu().numpy()

    embeddings = np.concatenate(embeddings_list, axis=0)
    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    n_total = len(y_true)
    stage_stats: Dict[str, Dict[str, Any]] = {}
    stage_energy_maps: Dict[str, Dict[str, np.ndarray]] = {}

    for s in STAGES:
        c, h, w = stage_shape[s]
        n_elem = max(stage_elem_count[s], 1)
        mean_act = stage_sum[s] / n_elem
        var_act = max(stage_sq_sum[s] / n_elem - mean_act * mean_act, 0.0)
        std_act = float(np.sqrt(var_act))
        pos_frac = stage_pos_count[s] / n_elem

        # Channel-wise activation entropy (Shannon entropy over normalized channel energy)
        chan_energy = stage_chan_energy_sum[s] / max(n_total, 1)
        chan_sum = float(chan_energy.sum())
        if chan_sum > 1e-12:
            p_c = chan_energy / chan_sum
            p_nz = p_c[p_c > 0]
            entropy = float(-np.sum(p_nz * np.log(p_nz)))
        else:
            entropy = 0.0
        max_entropy = float(np.log(c)) if c > 1 else 1.0
        entropy_norm = entropy / max_entropy

        mean_benign_energy = stage_benign_energy_sum[s] / max(n_benign_seen, 1)
        mean_malware_energy = stage_malware_energy_sum[s] / max(n_malware_seen, 1)
        mean_benign_tensor = stage_benign_tensor_sum[s] / max(n_benign_seen, 1)
        mean_malware_tensor = stage_malware_tensor_sum[s] / max(n_malware_seen, 1)

        # Header (top 25% rows) vs Payload (bottom 75% rows)
        hdr_rows = max(1, h // 4)
        benign_hdr = float(mean_benign_energy[:hdr_rows, :].mean())
        benign_pay = float(mean_benign_energy[hdr_rows:, :].mean())
        malware_hdr = float(mean_malware_energy[:hdr_rows, :].mean())
        malware_pay = float(mean_malware_energy[hdr_rows:, :].mean())

        stage_stats[s] = {
            "shape": [c, h, w],
            "mean_activation": round(float(mean_act), 6),
            "std_activation": round(float(std_act), 6),
            "positive_fraction": round(float(pos_frac), 6),
            "channel_activation_entropy": round(float(entropy), 6),
            "channel_activation_entropy_normalized": round(float(entropy_norm), 6),
            "benign_vs_malware_spatial_l2": round(
                _l2_distance(mean_benign_energy, mean_malware_energy), 6
            ),
            "benign_vs_malware_spatial_cosine": round(
                _cosine_similarity(mean_benign_energy, mean_malware_energy), 6
            ),
            "benign_vs_malware_tensor_l2": round(
                _l2_distance(mean_benign_tensor, mean_malware_tensor), 6
            ),
            "benign_vs_malware_tensor_cosine": round(
                _cosine_similarity(mean_benign_tensor, mean_malware_tensor), 6
            ),
            "benign_mean_header_energy": round(benign_hdr, 6),
            "benign_mean_payload_energy": round(benign_pay, 6),
            "malware_mean_header_energy": round(malware_hdr, 6),
            "malware_mean_payload_energy": round(malware_pay, 6),
        }
        stage_energy_maps[s] = {
            "benign": mean_benign_energy.astype(np.float32),
            "malware": mean_malware_energy.astype(np.float32),
            "diff": (mean_malware_energy - mean_benign_energy).astype(np.float32),
        }

    return embeddings, y_true, y_pred, stage_stats, stage_energy_maps


@torch.no_grad()
def _extract_stratified_sample_fmaps(
    model: nn.Module,
    test_ds: TrafficImageDataset,
    test_df: pd.DataFrame,
    sample_indices: np.ndarray,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract float16 3-stage spatial feature maps for the 40 stratified test sessions."""
    imgs = []
    for idx in sample_indices:
        img_t, _ = test_ds[int(idx)]
        imgs.append(img_t)
    batch_x = torch.stack(imgs, dim=0).to(device)
    fmaps = model.extract_feature_maps(batch_x)

    return {
        "sample_indices": sample_indices.astype(np.int64),
        "input_image": batch_x.squeeze(1).cpu().numpy().astype(np.float16),
        "stage1": fmaps["stage1"].cpu().numpy().astype(np.float16),
        "stage2": fmaps["stage2"].cpu().numpy().astype(np.float16),
        "stage3": fmaps["stage3"].cpu().numpy().astype(np.float16),
        "y_true": y_true_all[sample_indices].astype(np.int64),
        "y_pred": y_pred_all[sample_indices].astype(np.int64),
        "class_name": test_df["class_name"].astype(str).values[sample_indices],
        "binary_label": test_df["binary_label"].astype(str).values[sample_indices],
    }


def _compute_embedding_stats(
    embeddings: np.ndarray,
    binary_labels: np.ndarray,
    class_names_per_sample: np.ndarray,
) -> Dict[str, Any]:
    """Compute silhouette scores and Benign vs. Malware centroid separation on 256-d embeddings."""
    bin_int = (binary_labels == "Malware").astype(np.int64)
    unique_mc = sorted(np.unique(class_names_per_sample).tolist())
    mc_map = {c: i for i, c in enumerate(unique_mc)}
    mc_int = np.array([mc_map[c] for c in class_names_per_sample], dtype=np.int64)

    sil_binary = float(silhouette_score(embeddings, bin_int, metric="euclidean"))
    sil_multiclass = float(silhouette_score(embeddings, mc_int, metric="euclidean"))
    sil_binary_cos = float(silhouette_score(embeddings, bin_int, metric="cosine"))
    sil_multiclass_cos = float(silhouette_score(embeddings, mc_int, metric="cosine"))

    benign_centroid = embeddings[bin_int == 0].mean(axis=0)
    malware_centroid = embeddings[bin_int == 1].mean(axis=0)

    return {
        "embedding_dim": int(embeddings.shape[1]),
        "num_samples": int(embeddings.shape[0]),
        "silhouette_binary_euclidean": round(sil_binary, 6),
        "silhouette_multiclass_euclidean": round(sil_multiclass, 6),
        "silhouette_binary_cosine": round(sil_binary_cos, 6),
        "silhouette_multiclass_cosine": round(sil_multiclass_cos, 6),
        "benign_vs_malware_centroid_l2": round(
            _l2_distance(benign_centroid, malware_centroid), 6
        ),
        "benign_vs_malware_centroid_cosine": round(
            _cosine_similarity(benign_centroid, malware_centroid), 6
        ),
    }


def _pick_representative_pair(sample_data: Dict[str, np.ndarray]) -> Tuple[int, int]:
    """Select one representative Benign sample and one Malware sample (preferring correct & energetic)."""
    bin_labels = sample_data["binary_label"]
    y_true = sample_data["y_true"]
    y_pred = sample_data["y_pred"]
    inputs = sample_data["input_image"].astype(np.float32)

    def _pick(target_bin: str) -> int:
        candidates = np.where((bin_labels == target_bin) & (y_true == y_pred))[0]
        if len(candidates) == 0:
            candidates = np.where(bin_labels == target_bin)[0]
        # Pick the sample with median-to-high visual contrast (std of input pixels) for clear illustration
        stds = np.array([float(inputs[i].std()) for i in candidates])
        order = np.argsort(stds)
        return int(candidates[order[int(0.75 * (len(order) - 1))]])

    return _pick("Benign"), _pick("Malware")


def _plot_stage_feature_maps_grid(
    sample_data: Dict[str, np.ndarray],
    task_class_names: Sequence[str],
    title_prefix: str,
    save_path: Path,
) -> None:
    """Plot Input (64x64) + top-6 most energetic channels from Stage 1, 2, 3 for Benign vs. Malware."""
    benign_idx, malware_idx = _pick_representative_pair(sample_data)
    pair_specs = [
        ("Representative Benign Flow", benign_idx, "#1f77b4"),
        ("Representative Malware Flow", malware_idx, "#d62728"),
    ]
    stage_meta = [
        ("stage1", "Stage 1\n(48×32×32)"),
        ("stage2", "Stage 2\n(128×16×16)"),
        ("stage3", "Stage 3\n(256×16×16)"),
    ]

    fig = plt.figure(figsize=(16.8, 11.4), dpi=220)
    outer_gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22, figure=fig)

    for block_idx, (block_title, s_idx, accent_color) in enumerate(pair_specs):
        sub_gs = gridspec.GridSpecFromSubplotSpec(
            3,
            7,
            subplot_spec=outer_gs[block_idx],
            width_ratios=[1.45, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            wspace=0.14,
            hspace=0.32,
        )

        # Input image spanning all 3 stage rows on the left
        ax_in = fig.add_subplot(sub_gs[:, 0])
        img_np = sample_data["input_image"][s_idx].astype(np.float32)
        ax_in.imshow(img_np, cmap="gray", vmin=0.0, vmax=1.0)
        ax_in.axhline(15.5, color="#00e5ff", ls="--", lw=1.1, alpha=0.85)
        ax_in.text(
            2.0,
            13.5,
            "Header (0–15)",
            color="#00e5ff",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.2),
        )
        cls_true = str(sample_data["class_name"][s_idx])
        pred_lbl = task_class_names[int(sample_data["y_pred"][s_idx])]
        ax_in.set_title(
            f"{block_title}\nInput 64×64 | Family: {cls_true}\nPred: {pred_lbl}",
            fontsize=9.5,
            fontweight="bold",
            color=accent_color,
            pad=8,
        )
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for spine in ax_in.spines.values():
            spine.set_edgecolor(accent_color)
            spine.set_linewidth(1.8)

        # Top-6 most energetic channels per stage
        for row_i, (s_key, s_label) in enumerate(stage_meta):
            fmap = sample_data[s_key][s_idx].astype(np.float32)  # (C, H, W)
            energies = np.mean(np.abs(fmap), axis=(1, 2))
            top6 = np.argsort(energies)[::-1][:6]

            for col_i, ch_idx in enumerate(top6):
                ax = fig.add_subplot(sub_gs[row_i, col_i + 1])
                ch_map = fmap[int(ch_idx)]
                vmin = float(np.percentile(ch_map, 1))
                vmax = float(np.percentile(ch_map, 99))
                if vmax - vmin < 1e-6:
                    vmax = vmin + 1e-6
                ax.imshow(ch_map, cmap="viridis", vmin=vmin, vmax=vmax)
                ax.set_title(
                    f"Ch {int(ch_idx)} (E={energies[int(ch_idx)]:.2f})",
                    fontsize=8.0,
                    pad=3,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if col_i == 0:
                    ax.set_ylabel(
                        s_label,
                        fontsize=8.8,
                        fontweight="bold",
                        labelpad=6,
                    )

    fig.suptitle(
        f"{title_prefix} — 3-Stage Top-6 Energetic Feature Maps (Benign vs. Malware)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.03, right=0.985, top=0.91, bottom=0.03)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_benign_vs_malware_stage_activations(
    stage_energy_maps: Dict[str, Dict[str, np.ndarray]],
    stage_stats: Dict[str, Dict[str, Any]],
    title_prefix: str,
    save_path: Path,
) -> None:
    """Plot mean spatial activation energy (Benign, Malware, Malware - Benign) across 3 stages."""
    stage_titles = [
        ("stage1", "Stage 1 (48×32×32)"),
        ("stage2", "Stage 2 (128×16×16)"),
        ("stage3", "Stage 3 (256×16×16)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13.8, 11.4), dpi=220)
    col_headers = [
        "Mean Benign Spatial Energy",
        "Mean Malware Spatial Energy",
        "Signed Difference (Malware − Benign)",
    ]

    for r, (s_key, s_label) in enumerate(stage_titles):
        b_map = stage_energy_maps[s_key]["benign"]
        m_map = stage_energy_maps[s_key]["malware"]
        d_map = stage_energy_maps[s_key]["diff"]
        h = b_map.shape[0]
        hdr_boundary = h / 4.0 - 0.5

        vmax_shared = float(max(np.percentile(b_map, 99.5), np.percentile(m_map, 99.5), 1e-6))
        vmin_shared = float(min(b_map.min(), m_map.min()))
        vabs_diff = float(max(np.max(np.abs(d_map)), 1e-6))

        im0 = axes[r, 0].imshow(b_map, cmap="inferno", vmin=vmin_shared, vmax=vmax_shared)
        im1 = axes[r, 1].imshow(m_map, cmap="inferno", vmin=vmin_shared, vmax=vmax_shared)
        im2 = axes[r, 2].imshow(d_map, cmap="RdBu_r", vmin=-vabs_diff, vmax=vabs_diff)

        for c, im in enumerate((im0, im1, im2)):
            ax = axes[r, c]
            line_color = "#00e5ff" if c < 2 else "#111111"
            ax.axhline(hdr_boundary, color=line_color, ls="--", lw=1.2, alpha=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_headers[c], fontsize=10.5, fontweight="bold", pad=8)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
            cbar.ax.tick_params(labelsize=8)

        st = stage_stats[s_key]
        axes[r, 0].set_ylabel(
            f"{s_label}\nL2={st['benign_vs_malware_spatial_l2']:.3f} | "
            f"Cos={st['benign_vs_malware_spatial_cosine']:.4f}",
            fontsize=9.2,
            fontweight="bold",
            labelpad=8,
        )

    fig.suptitle(
        f"{title_prefix} — Mean Spatial Activation Energy & Divergence (Dashed Line = Header/Payload Split)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_embedding_tsne(
    embeddings: np.ndarray,
    binary_labels: np.ndarray,
    class_names_per_sample: np.ndarray,
    emb_stats: Dict[str, Any],
    title_prefix: str,
    save_path: Path,
    max_points: int = 2000,
    seed: int = 42,
) -> None:
    """Compute 2D t-SNE on a stratified 2,000-sample subset and plot Binary & 20-class panels."""
    rng = np.random.default_rng(seed)
    unique_classes = sorted(np.unique(class_names_per_sample).tolist())
    n_classes = len(unique_classes)
    per_class = max(1, max_points // max(n_classes, 1))

    sub_indices: List[int] = []
    for cname in unique_classes:
        idxs = np.where(class_names_per_sample == cname)[0]
        take = min(per_class, len(idxs))
        chosen = rng.choice(idxs, size=take, replace=False)
        sub_indices.extend(chosen.tolist())
    sub_idx = np.array(sorted(sub_indices), dtype=np.int64)

    emb_sub = embeddings[sub_idx]
    bin_sub = binary_labels[sub_idx]
    cls_sub = class_names_per_sample[sub_idx]

    tsne_sig = inspect.signature(TSNE.__init__)
    tsne_kwargs: Dict[str, Any] = {
        "n_components": 2,
        "perplexity": 30.0,
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed,
    }
    if "max_iter" in tsne_sig.parameters:
        tsne_kwargs["max_iter"] = 1000
    else:
        tsne_kwargs["n_iter"] = 1000

    coords = TSNE(**tsne_kwargs).fit_transform(emb_sub)

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 7.0), dpi=220)

    # Panel 1: Binary (Benign vs Malware)
    for lbl, color, marker in (("Benign", "#1f77b4", "o"), ("Malware", "#d62728", "^")):
        mask = bin_sub == lbl
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.68,
            c=color,
            marker=marker,
            edgecolors="none",
            label=f"{lbl} (n={int(mask.sum())})",
        )
    axes[0].set_title(
        f"Binary Separation (Silhouette={emb_stats['silhouette_binary_euclidean']:.4f} | "
        f"Centroid Cos={emb_stats['benign_vs_malware_centroid_cosine']:.4f})",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[0].set_xlabel("t-SNE Dimension 1", fontsize=9.5)
    axes[0].set_ylabel("t-SNE Dimension 2", fontsize=9.5)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=9.0, framealpha=0.92, markerscale=1.6)

    # Panel 2: 20-Class labels
    cmap = plt.get_cmap("tab20")
    for i, cname in enumerate(unique_classes):
        mask = cls_sub == cname
        is_mal = bool(np.any(bin_sub[mask] == "Malware"))
        marker = "^" if is_mal else "o"
        tag = "M" if is_mal else "B"
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=15,
            alpha=0.72,
            color=cmap(i % 20),
            marker=marker,
            edgecolors="none",
            label=f"[{tag}] {cname}",
        )
    axes[1].set_title(
        f"20-Class Family Separation (Silhouette={emb_stats['silhouette_multiclass_euclidean']:.4f} | "
        f"n={len(sub_idx)} stratified)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[1].set_xlabel("t-SNE Dimension 1", fontsize=9.5)
    axes[1].set_ylabel("t-SNE Dimension 2", fontsize=9.5)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8.0,
        ncol=1,
        framealpha=0.95,
        markerscale=1.5,
        title="Traffic Family ([B]=Benign, [M]=Malware)",
        title_fontsize=8.2,
    )

    fig.suptitle(
        f"{title_prefix} — 256-d Penultimate Embedding t-SNE Projection",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 0.99, 0.945])
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze_run(
    run_dir: Path,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    batch_size: int = 128,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run full 3-stage feature-map extraction, stats, and figure generation for one run."""
    run_dir = Path(run_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, config, class_names = _load_model_and_config(run_dir, device)
    task = str(config["task"])
    variant = str(config["input_representation"]["variant"])
    run_name = str(config.get("run_name", run_dir.name))

    test_df = load_split_df("test", splits_dir=splits_dir)
    test_ds = TrafficImageDataset(
        test_df,
        task=task,
        variant=variant,
        class_names=class_names,
        preload=True,
    )

    out_dir = run_dir / "feature_maps"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{run_name}] Extracting 3-stage feature maps & 256-d embeddings on {device}...")
    embeddings, y_true, y_pred, stage_stats, stage_energy_maps = _run_streaming_extraction(
        model=model,
        test_ds=test_ds,
        test_df=test_df,
        device=device,
        batch_size=batch_size,
    )

    binary_labels = test_df["binary_label"].astype(str).values
    class_names_per_sample = test_df["class_name"].astype(str).values

    # a) Save all 6,000 256-d test embeddings
    np.savez_compressed(
        out_dir / "test_embeddings.npz",
        embeddings=embeddings.astype(np.float32),
        y_true=y_true.astype(np.int64),
        y_pred=y_pred.astype(np.int64),
        binary_label=binary_labels,
        class_name=class_names_per_sample,
        task_class_names=np.array(class_names),
    )

    # b) Save 40 stratified test sessions with full 3-stage spatial feature maps (float16)
    sample_indices = _select_stratified_indices(test_df, task=task, total_samples=40, seed=seed)
    sample_data = _extract_stratified_sample_fmaps(
        model=model,
        test_ds=test_ds,
        test_df=test_df,
        sample_indices=sample_indices,
        y_true_all=y_true,
        y_pred_all=y_pred,
        device=device,
    )
    np.savez_compressed(out_dir / "sample_feature_maps.npz", **sample_data)

    # c) Compute embedding separability stats and save feature_map_stats.json
    emb_stats = _compute_embedding_stats(embeddings, binary_labels, class_names_per_sample)
    full_stats: Dict[str, Any] = {
        "run_name": run_name,
        "task": task,
        "variant": variant,
        "num_test_samples": int(len(test_df)),
        "stratified_fmap_samples": int(len(sample_indices)),
        "stages": stage_stats,
        "embeddings": emb_stats,
    }
    with open(out_dir / "feature_map_stats.json", "w", encoding="utf-8") as f:
        json.dump(full_stats, f, indent=2)

    # d) Generate 3 publication-ready figures (220 DPI)
    title_prefix = f"TrafficConvNet-3L GELU ({task}, {variant.upper()})"
    _plot_stage_feature_maps_grid(
        sample_data=sample_data,
        task_class_names=class_names,
        title_prefix=title_prefix,
        save_path=out_dir / "stage_feature_maps_grid.png",
    )
    _plot_benign_vs_malware_stage_activations(
        stage_energy_maps=stage_energy_maps,
        stage_stats=stage_stats,
        title_prefix=title_prefix,
        save_path=out_dir / "benign_vs_malware_stage_activations.png",
    )
    _plot_embedding_tsne(
        embeddings=embeddings,
        binary_labels=binary_labels,
        class_names_per_sample=class_names_per_sample,
        emb_stats=emb_stats,
        title_prefix=title_prefix,
        save_path=out_dir / "embedding_tsne.png",
        max_points=2000,
        seed=seed,
    )

    print(
        f"[{run_name}] Feature-map analysis complete | "
        f"sil_bin={emb_stats['silhouette_binary_euclidean']:.4f} | "
        f"sil_mc={emb_stats['silhouette_multiclass_euclidean']:.4f} | "
        f"saved -> {out_dir}"
    )
    return full_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 3-stage feature maps, statistics, and plots for TrafficConvNet-3L."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run-dir",
        type=str,
        help="Path to a single trained run directory (containing best_model.pt).",
    )
    group.add_argument(
        "--all-gelu-runs",
        action="store_true",
        help="Process all 3 trafficconvnet3l_gelu_* runs under outputs/runs/.",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=str(DEFAULT_SPLITS_DIR),
        help="Directory containing exported test.csv.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(args.splits_dir)

    if args.all_gelu_runs:
        for run_name in DEFAULT_GELU_RUNS:
            run_path = DEFAULT_RUNS_DIR / run_name
            analyze_run(
                run_dir=run_path,
                splits_dir=splits_dir,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
            )
    else:
        run_path = Path(args.run_dir)
        if not run_path.is_absolute():
            candidate = PACKAGE_DIR / run_path
            if candidate.exists():
                run_path = candidate
        analyze_run(
            run_dir=run_path,
            splits_dir=splits_dir,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
