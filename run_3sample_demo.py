"""End-to-End 3-Sample Inference & Explainability Demo across all 3 VNID CV Techniques.

Runs 3 held-out test-set sessions (1 Benign, 2 Malware) through:
  - CV Technique 1: Header-Sanitized 64x64 Byte-to-Image Encoding, CLAHE & GLCM Texture Analysis
  - CV Technique 2: TrafficConvNet-3L (0.62M GELU) Multiclass & Binary Inference + 3-Stage Feature Maps
  - CV Technique 3: 1-Channel Stem-Adapted ResNet-18 Multiclass & Binary Inference + Grad-CAM Byte-Offset Localization

Outputs all visual figures, JSON, and CSV summaries under `<repo_root>/results/`
and prints a complete structured report to the terminal.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.feature import graycomatrix, graycoprops


REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
TEST_SPLIT_CSV = (
    REPO_ROOT
    / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
    / "outputs"
    / "splits"
    / "test.csv"
)

CV2_DIR = REPO_ROOT / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
CV3_DIR = REPO_ROOT / "structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization"

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_DISTANCES = [1, 2]
GLCM_ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_LEVELS = 64


def load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_glcm_features(img_uint8: np.ndarray) -> Dict[str, float]:
    quantized = (img_uint8.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    out: Dict[str, float] = {}
    for prop in GLCM_PROPS:
        out[prop] = float(np.mean(graycoprops(glcm, prop)))
    return out


def select_three_test_samples(test_df: pd.DataFrame) -> pd.DataFrame:
    """Pick 3 diverse held-out test samples: 1 Benign (MySQL), 1 clean Malware (Zeus), 1 hard Malware (Virut)."""
    targets = [
        ("Benign", "MySQL"),
        ("Malware", "Zeus"),
        ("Malware", "Virut"),
    ]
    rows = []
    for binary_lbl, cls_name in targets:
        sub = test_df[
            (test_df["binary_label"] == binary_lbl) & (test_df["class_name"] == cls_name)
        ].copy()
        if sub.empty:
            raise ValueError(f"No test samples found for ({binary_lbl}, {cls_name})")
        # Pick a representative non-trivial sample (median nonzero_ratio)
        sub = sub.sort_values("nonzero_ratio", ascending=True).reset_index(drop=True)
        chosen = sub.iloc[len(sub) // 2]
        rows.append(chosen)
    return pd.DataFrame(rows).reset_index(drop=True)


def load_model_checkpoint(model_cls, run_dir: Path, device: torch.device, is_resnet: bool = False):
    cfg_path = run_dir / "config_snapshot.json"
    ckpt_path = run_dir / "best_model.pt"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    class_names: List[str] = cfg["class_names"]
    num_classes = len(class_names)
    dropout = float(cfg.get("hyperparameters", {}).get("dropout", 0.3))
    if is_resnet:
        model = model_cls(num_classes=num_classes, pretrained=False, dropout=dropout)
    else:
        model = model_cls(num_classes=num_classes, in_channels=1, dropout=dropout)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, class_names, cfg


def benchmark_single_inference(model: torch.nn.Module, x: torch.Tensor, device: torch.device, reps: int = 10) -> Tuple[torch.Tensor, float]:
    """Warm up and return (logits, mean_latency_ms)."""
    with torch.no_grad():
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = None
        for _ in range(reps):
            logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / reps
    return logits, float(elapsed_ms)


def compute_gradcam_resnet(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute layer4[-1] (8x8 -> 64x64) Grad-CAM heatmap normalized to [0, 1]."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    target_layer = model.get_gradcam_target_layer()

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, target_class]
        score.backward()

        act = activations[0]  # (1, 512, 8, 8)
        grad = gradients[0]   # (1, 512, 8, 8)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        if cmax - cmin > 1e-8:
            cam_np = (cam_np - cmin) / (cmax - cmin)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)


def analyze_byte_offsets(cam: np.ndarray) -> Dict[str, Any]:
    """Map 64x64 Grad-CAM heatmap to exact session byte offsets (0..4095)."""
    row_means = cam.mean(axis=1)  # 64 rows, each row = 64 bytes
    peak_idx = int(np.argmax(cam))
    peak_row, peak_col = divmod(peak_idx, 64)
    peak_byte_offset = peak_row * 64 + peak_col

    top3_rows = np.argsort(row_means)[::-1][:3]
    top3_windows = [
        {
            "row": int(r),
            "byte_range": f"{int(r)*64}-{int(r)*64 + 63} B",
            "mean_cam": round(float(row_means[r]), 4),
        }
        for r in top3_rows
    ]

    l3_l4_hdr = float(row_means[0])              # 0..63 B
    handshake = float(row_means[1:8].mean())     # 64..511 B
    mid_hdr_pay = float(row_means[8:16].mean())  # 512..1023 B
    deep_payload = float(row_means[16:64].mean())  # 1024..4095 B
    hdr_0_15 = float(row_means[0:16].mean())
    p2h_ratio = deep_payload / (hdr_0_15 + 1e-8)

    return {
        "peak_row": int(peak_row),
        "peak_col": int(peak_col),
        "peak_byte_offset": int(peak_byte_offset),
        "peak_cam_value": round(float(cam[peak_row, peak_col]), 4),
        "top3_64byte_windows": top3_windows,
        "region_mean_cam": {
            "l3_l4_header_0_63B": round(l3_l4_hdr, 4),
            "handshake_64_511B": round(handshake, 4),
            "mid_header_early_payload_512_1023B": round(mid_hdr_pay, 4),
            "deeper_payload_1024_4095B": round(deep_payload, 4),
        },
        "payload_to_header_ratio": round(float(p2h_ratio), 4),
        "row_profile": [round(float(v), 4) for v in row_means],
    }


def save_technique1_figure(samples_data: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.5), dpi=220)
    fig.suptitle(
        "CV Technique 1 — Spatial Byte-to-Image Encoding, Header Sanitization, CLAHE & GLCM (3 Held-Out Test Samples)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for idx, item in enumerate(samples_data):
        san = item["_san_img"]
        cla = item["_cla_img"]
        meta = item["sample_metadata"]
        glcm_s = item["technique1_cv1"]["glcm_sanitized"]
        glcm_c = item["technique1_cv1"]["glcm_clahe"]

        ax0, ax1, ax2 = axes[idx]
        ax0.imshow(san, cmap="gray", vmin=0, vmax=255)
        ax0.set_title(
            f"Sample {idx+1}: {meta['class_name']} ({meta['binary_label']})\nSanitized 64×64 (Pre-CLAHE)",
            fontsize=10,
            fontweight="bold",
        )
        ax0.set_xlabel("Byte col (0..63)")
        ax0.set_ylabel("Row (×64 B)")

        ax1.imshow(cla, cmap="gray", vmin=0, vmax=255)
        ax1.set_title(
            f"CLAHE Enhanced (clip=2.0, 8×8)\nOrig len={meta['orig_byte_len']} B | Active={meta['nonzero_ratio']*100:.1f}%",
            fontsize=10,
        )
        ax1.set_xlabel("Byte col (0..63)")
        ax1.set_yticks([])

        # GLCM normalized comparison bar chart
        props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
        # Plot raw values for [0,1] props + scaled contrast/dissimilarity on dual labels
        s_vals = [glcm_s[p] for p in props]
        c_vals = [glcm_c[p] for p in props]
        x_pos = np.arange(len(props))
        # Normalize each pair by max for visual comparability while annotating exact values
        max_v = [max(abs(a), abs(b), 1e-6) for a, b in zip(s_vals, c_vals)]
        s_norm = [a / m for a, m in zip(s_vals, max_v)]
        c_norm = [b / m for b, m in zip(c_vals, max_v)]

        w = 0.36
        ax2.bar(x_pos - w / 2, s_norm, width=w, label="Sanitized", color="#4C78A8")
        ax2.bar(x_pos + w / 2, c_norm, width=w, label="CLAHE", color="#F58518")
        for i, (sv, cv_v) in enumerate(zip(s_vals, c_vals)):
            fmt = "{:.1f}" if props[i] in ("contrast", "dissimilarity") else "{:.2f}"
            ax2.text(i - w / 2, s_norm[i] + 0.03, fmt.format(sv), ha="center", va="bottom", fontsize=7.5, rotation=90)
            ax2.text(i + w / 2, c_norm[i] + 0.03, fmt.format(cv_v), ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(["Contr", "Dissim", "Homog", "Energy", "Corr", "ASM"], fontsize=8.5)
        ax2.set_ylim(0, 1.38)
        ax2.set_ylabel("Relative Scale (exact annotated)")
        ax2.set_title("GLCM Haralick Features (Pre vs. Post CLAHE)", fontsize=9.5)
        if idx == 0:
            ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_technique2_figure(samples_data: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.5), dpi=220)
    fig.suptitle(
        "CV Technique 2 — TrafficConvNet-3L (0.62M GELU) Predictions & 3-Stage Mean Spatial Feature Maps",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for idx, item in enumerate(samples_data):
        meta = item["sample_metadata"]
        t2 = item["technique2_cv2"]
        fmaps = item["_cv2_stage_maps"]

        ax0, ax1, ax2, ax3 = axes[idx]
        ax0.imshow(item["_cla_img"], cmap="gray", vmin=0, vmax=255)
        status = "OK" if t2["multiclass_correct"] else "ERR"
        ax0.set_title(
            f"Sample {idx+1}: True={meta['class_name']}\nPred={t2['multiclass_pred']} ({t2['multiclass_conf']*100:.1f}%) [{status}]",
            fontsize=9.5,
            fontweight="bold",
            color="#1b7837" if t2["multiclass_correct"] else "#d73027",
        )
        ax0.set_xticks([])
        ax0.set_yticks([])

        for ax, st_key, title in [
            (ax1, "stage1", f"Stage 1 Mean |Act|\n(48 ch, 32×32) | pos={t2['stage_stats']['stage1']['pos_frac']*100:.0f}%"),
            (ax2, "stage2", f"Stage 2 Mean |Act|\n(128 ch, 16×16) | pos={t2['stage_stats']['stage2']['pos_frac']*100:.0f}%"),
            (ax3, "stage3", f"Stage 3 Mean |Act|\n(256 ch, 16×16) | pos={t2['stage_stats']['stage3']['pos_frac']*100:.0f}%"),
        ]:
            im = ax.imshow(fmaps[st_key], cmap="inferno")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_technique3_figure(samples_data: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 11.2), dpi=220)
    fig.suptitle(
        "CV Technique 3 — 1-Channel Stem-Adapted ResNet-18 + layer4 Grad-CAM Malicious Byte-Offset Localization",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    byte_x = np.arange(64) * 64 + 32  # mid-point of each 64-byte row

    for idx, item in enumerate(samples_data):
        meta = item["sample_metadata"]
        t3 = item["technique3_cv3"]
        loc = t3["gradcam_byte_localization"]
        cam = item["_cv3_cam"]
        cla = item["_cla_img"]

        ax0, ax1, ax2 = axes[idx]
        ax0.imshow(cla, cmap="gray", vmin=0, vmax=255)
        status = "OK" if t3["multiclass_correct"] else "ERR"
        ax0.set_title(
            f"Sample {idx+1}: True={meta['class_name']} ({meta['binary_label']})\n"
            f"ResNet-18 Pred={t3['multiclass_pred']} ({t3['multiclass_conf']*100:.1f}%) [{status}]",
            fontsize=9.5,
            fontweight="bold",
            color="#1b7837" if t3["multiclass_correct"] else "#d73027",
        )
        ax0.set_xlabel("Byte col (0..63)")
        ax0.set_ylabel("Row (×64 B)")

        ax1.imshow(cla, cmap="gray", vmin=0, vmax=255)
        ax1.imshow(cam, cmap="jet", alpha=0.52, vmin=0.0, vmax=1.0)
        ax1.scatter([loc["peak_col"]], [loc["peak_row"]], c="cyan", s=70, marker="+", linewidths=2.0)
        ax1.set_title(
            f"Grad-CAM (layer4 8×8 → 64×64)\nPeak: byte {loc['peak_byte_offset']} (row {loc['peak_row']}, col {loc['peak_col']}) | P/H={loc['payload_to_header_ratio']:.2f}",
            fontsize=9.2,
        )
        ax1.set_xlabel("Byte col (0..63)")
        ax1.set_yticks([])

        profile = np.array(loc["row_profile"])
        ax2.axvspan(0, 64, color="#d73027", alpha=0.12, label="L3/L4 Hdr (0-63B)")
        ax2.axvspan(64, 512, color="#fc8d59", alpha=0.12, label="Handshake (64-511B)")
        ax2.axvspan(512, 1024, color="#fee090", alpha=0.18, label="Early Payload (512-1023B)")
        ax2.axvspan(1024, 4096, color="#91bfdb", alpha=0.10, label="Deeper Payload (1024-4095B)")
        ax2.plot(byte_x, profile, color="#2b4c7e", linewidth=2.0)
        ax2.fill_between(byte_x, 0, profile, color="#2b4c7e", alpha=0.18)
        ax2.axvline(loc["peak_byte_offset"], color="#d73027", linestyle="--", linewidth=1.2)
        ax2.set_xlim(0, 4096)
        ax2.set_ylim(0, 1.05)
        ax2.set_xlabel("Session Byte Offset (0..4095 B)")
        ax2.set_ylabel("Mean Row CAM")
        top_w = loc["top3_64byte_windows"][0]["byte_range"]
        ax2.set_title(f"1D Byte-Offset Attribution (Top Window: {top_w})", fontsize=9.2)
        ax2.grid(alpha=0.25)
        if idx == 0:
            ax2.legend(loc="upper right", fontsize=7.2, framealpha=0.88)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_summary_dashboard(samples_data: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.0), dpi=220)
    fig.suptitle(
        "VNID End-to-End 3-Sample Dashboard — CV1 (Sanitized + CLAHE) → CV2 (TrafficConvNet-3L Stage3) → CV3 (ResNet-18 Grad-CAM)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    for idx, item in enumerate(samples_data):
        meta = item["sample_metadata"]
        t1 = item["technique1_cv1"]
        t2 = item["technique2_cv2"]
        t3 = item["technique3_cv3"]
        loc = t3["gradcam_byte_localization"]

        ax0, ax1, ax2, ax3 = axes[idx]
        ax0.imshow(item["_san_img"], cmap="gray", vmin=0, vmax=255)
        ax0.set_title(
            f"Sample {idx+1}: {meta['class_name']} ({meta['binary_label']})\nCV1 Sanitized | len={meta['orig_byte_len']}B",
            fontsize=9.2,
            fontweight="bold",
        )
        ax0.set_xticks([])
        ax0.set_yticks([])

        ax1.imshow(item["_cla_img"], cmap="gray", vmin=0, vmax=255)
        ax1.set_title(
            f"CV1 CLAHE | GLCM Contr={t1['glcm_clahe']['contrast']:.1f}\nHomog={t1['glcm_clahe']['homogeneity']:.2f}, Energy={t1['glcm_clahe']['energy']:.2f}",
            fontsize=9.0,
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

        ax2.imshow(item["_cv2_stage_maps"]["stage3"], cmap="inferno")
        ax2.set_title(
            f"CV2 TrafficConvNet-3L (Stage 3)\nPred={t2['multiclass_pred']} ({t2['multiclass_conf']*100:.1f}%) | {t2['multiclass_latency_ms']:.2f}ms",
            fontsize=9.0,
            color="#1b7837" if t2["multiclass_correct"] else "#d73027",
        )
        ax2.set_xticks([])
        ax2.set_yticks([])

        ax3.imshow(item["_cla_img"], cmap="gray", vmin=0, vmax=255)
        ax3.imshow(item["_cv3_cam"], cmap="jet", alpha=0.52, vmin=0.0, vmax=1.0)
        ax3.scatter([loc["peak_col"]], [loc["peak_row"]], c="cyan", s=65, marker="+", linewidths=2.0)
        ax3.set_title(
            f"CV3 ResNet-18 Grad-CAM (Peak {loc['peak_byte_offset']}B)\nPred={t3['multiclass_pred']} ({t3['multiclass_conf']*100:.1f}%) | {t3['multiclass_latency_ms']:.2f}ms",
            fontsize=9.0,
            color="#1b7837" if t3["multiclass_correct"] else "#d73027",
        )
        ax3.set_xticks([])
        ax3.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 92)
    print("VNID — END-TO-END SAMPLE ACROSS THE DIFFERENT TECHNIQUES THAT WERE USED THROUGHOUT THE COURSE")
    print("=" * 92)
    print(f"Device       : {device} ({device_name})")
    print(f"Test Split   : {TEST_SPLIT_CSV}")
    print(f"Output Dir   : {RESULTS_DIR}")
    print()

    # Load held-out test split and select 3 diverse samples
    test_df = pd.read_csv(TEST_SPLIT_CSV)
    selected_df = select_three_test_samples(test_df)

    # Dynamically load model classes from CV2 and CV3 directories
    cv2_mod = load_module_from_path("cv2_model", CV2_DIR / "model.py")
    cv3_mod = load_module_from_path("cv3_model", CV3_DIR / "model.py")

    # Load trained models (both Multiclass CLAHE and Binary CLAHE for CV2 & CV3)
    cv2_mc_model, mc_classes, _ = load_model_checkpoint(
        cv2_mod.TrafficConvNet3L,
        CV2_DIR / "outputs" / "runs" / "trafficconvnet3l_gelu_multiclass_clahe",
        device,
        is_resnet=False,
    )
    cv2_bin_model, bin_classes, _ = load_model_checkpoint(
        cv2_mod.TrafficConvNet3L,
        CV2_DIR / "outputs" / "runs" / "trafficconvnet3l_gelu_binary_clahe",
        device,
        is_resnet=False,
    )
    cv3_mc_model, _, _ = load_model_checkpoint(
        cv3_mod.ResNet18Traffic1Ch,
        CV3_DIR / "outputs" / "runs" / "resnet18_1ch_multiclass_clahe",
        device,
        is_resnet=True,
    )
    cv3_bin_model, _, _ = load_model_checkpoint(
        cv3_mod.ResNet18Traffic1Ch,
        CV3_DIR / "outputs" / "runs" / "resnet18_1ch_binary_clahe",
        device,
        is_resnet=True,
    )

    samples_output: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for idx, row in selected_df.iterrows():
        san_path = Path(row["sanitized_path"])
        cla_path = Path(row["clahe_path"])
        san_img = cv2.imread(str(san_path), cv2.IMREAD_GRAYSCALE)
        cla_img = cv2.imread(str(cla_path), cv2.IMREAD_GRAYSCALE)
        if san_img is None or cla_img is None:
            raise FileNotFoundError(f"Could not read sample images: {san_path} | {cla_path}")

        # Save copies of the 3 sample images into results/samples/
        sample_dir = RESULTS_DIR / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sample_dir / f"sample{idx+1}_{row['class_name']}_sanitized.png"), san_img)
        cv2.imwrite(str(sample_dir / f"sample{idx+1}_{row['class_name']}_clahe.png"), cla_img)

        # ---- CV TECHNIQUE 1: Sanitized + CLAHE + GLCM ----
        glcm_san = compute_glcm_features(san_img)
        glcm_cla = compute_glcm_features(cla_img)

        # Prepare (1, 1, 64, 64) float32 tensor in [0, 1]
        x_tensor = torch.from_numpy(cla_img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)

        # ---- CV TECHNIQUE 2: TrafficConvNet-3L (0.62M GELU) + 3-Stage Feature Maps ----
        cv2_mc_logits, cv2_mc_ms = benchmark_single_inference(cv2_mc_model, x_tensor, device)
        cv2_bin_logits, cv2_bin_ms = benchmark_single_inference(cv2_bin_model, x_tensor, device)
        cv2_mc_probs = F.softmax(cv2_mc_logits, dim=1)[0].cpu().numpy()
        cv2_bin_probs = F.softmax(cv2_bin_logits, dim=1)[0].cpu().numpy()

        cv2_mc_top3_idx = np.argsort(cv2_mc_probs)[::-1][:3]
        cv2_mc_pred = mc_classes[int(cv2_mc_top3_idx[0])]
        cv2_mc_conf = float(cv2_mc_probs[int(cv2_mc_top3_idx[0])])
        cv2_bin_pred = bin_classes[int(np.argmax(cv2_bin_probs))]
        cv2_bin_conf = float(np.max(cv2_bin_probs))

        with torch.no_grad():
            fmap_dict = cv2_mc_model.extract_feature_maps(x_tensor)
        stage_stats: Dict[str, Dict[str, Any]] = {}
        stage_maps_2d: Dict[str, np.ndarray] = {}
        for st_key in ["stage1", "stage2", "stage3"]:
            t_np = fmap_dict[st_key][0].cpu().numpy()  # (C, H, W)
            stage_stats[st_key] = {
                "shape": list(t_np.shape),
                "mean_act": round(float(t_np.mean()), 4),
                "std_act": round(float(t_np.std()), 4),
                "pos_frac": round(float((t_np > 0).mean()), 4),
                "max_act": round(float(t_np.max()), 4),
            }
            stage_maps_2d[st_key] = np.abs(t_np).mean(axis=0)
        emb_np = fmap_dict["embedding"][0].cpu().numpy()
        emb_l2_norm = round(float(np.linalg.norm(emb_np)), 4)

        # ---- CV TECHNIQUE 3: 1-Ch ResNet-18 + layer4 Grad-CAM Byte-Offset Localization ----
        cv3_mc_logits, cv3_mc_ms = benchmark_single_inference(cv3_mc_model, x_tensor, device)
        cv3_bin_logits, cv3_bin_ms = benchmark_single_inference(cv3_bin_model, x_tensor, device)
        cv3_mc_probs = F.softmax(cv3_mc_logits, dim=1)[0].cpu().numpy()
        cv3_bin_probs = F.softmax(cv3_bin_logits, dim=1)[0].cpu().numpy()

        cv3_mc_top3_idx = np.argsort(cv3_mc_probs)[::-1][:3]
        cv3_mc_pred = mc_classes[int(cv3_mc_top3_idx[0])]
        cv3_mc_conf = float(cv3_mc_probs[int(cv3_mc_top3_idx[0])])
        cv3_bin_pred = bin_classes[int(np.argmax(cv3_bin_probs))]
        cv3_bin_conf = float(np.max(cv3_bin_probs))

        cam_64 = compute_gradcam_resnet(cv3_mc_model, x_tensor, int(cv3_mc_top3_idx[0]))
        byte_loc = analyze_byte_offsets(cam_64)

        sample_record = {
            "sample_index": idx + 1,
            "sample_metadata": {
                "session_id": str(row["session_id"]),
                "binary_label": str(row["binary_label"]),
                "class_name": str(row["class_name"]),
                "split": str(row["split"]),
                "sha256": str(row["sha256"]),
                "orig_byte_len": int(row["orig_byte_len"]),
                "nonzero_ratio": round(float(row["nonzero_ratio"]), 4),
                "image_size": int(row["image_size"]),
            },
            "technique1_cv1": {
                "sanitized_intensity": {
                    "mean": round(float(san_img.mean()), 2),
                    "std": round(float(san_img.std()), 2),
                },
                "clahe_intensity": {
                    "mean": round(float(cla_img.mean()), 2),
                    "std": round(float(cla_img.std()), 2),
                },
                "glcm_sanitized": {k: round(v, 4) for k, v in glcm_san.items()},
                "glcm_clahe": {k: round(v, 4) for k, v in glcm_cla.items()},
            },
            "technique2_cv2": {
                "model": "TrafficConvNet-3L-GELU-0.62M",
                "multiclass_pred": cv2_mc_pred,
                "multiclass_conf": round(cv2_mc_conf, 6),
                "multiclass_correct": bool(cv2_mc_pred == str(row["class_name"])),
                "multiclass_top3": [
                    {"class": mc_classes[int(i)], "prob": round(float(cv2_mc_probs[int(i)]), 6)}
                    for i in cv2_mc_top3_idx
                ],
                "multiclass_latency_ms": round(cv2_mc_ms, 3),
                "binary_pred": cv2_bin_pred,
                "binary_conf": round(cv2_bin_conf, 6),
                "binary_correct": bool(cv2_bin_pred == str(row["binary_label"])),
                "binary_latency_ms": round(cv2_bin_ms, 3),
                "stage_stats": stage_stats,
                "embedding_256d_l2_norm": emb_l2_norm,
            },
            "technique3_cv3": {
                "model": "ResNet18-Traffic-1Ch",
                "multiclass_pred": cv3_mc_pred,
                "multiclass_conf": round(cv3_mc_conf, 6),
                "multiclass_correct": bool(cv3_mc_pred == str(row["class_name"])),
                "multiclass_top3": [
                    {"class": mc_classes[int(i)], "prob": round(float(cv3_mc_probs[int(i)]), 6)}
                    for i in cv3_mc_top3_idx
                ],
                "multiclass_latency_ms": round(cv3_mc_ms, 3),
                "binary_pred": cv3_bin_pred,
                "binary_conf": round(cv3_bin_conf, 6),
                "binary_correct": bool(cv3_bin_pred == str(row["binary_label"])),
                "binary_latency_ms": round(cv3_bin_ms, 3),
                "gradcam_byte_localization": byte_loc,
            },
            # Private arrays for plotting (stripped before JSON dump)
            "_san_img": san_img,
            "_cla_img": cla_img,
            "_cv2_stage_maps": stage_maps_2d,
            "_cv3_cam": cam_64,
        }
        samples_output.append(sample_record)

        summary_rows.append(
            {
                "sample_index": idx + 1,
                "session_id": str(row["session_id"]),
                "true_binary": str(row["binary_label"]),
                "true_class": str(row["class_name"]),
                "orig_byte_len": int(row["orig_byte_len"]),
                "nonzero_ratio": round(float(row["nonzero_ratio"]), 4),
                "cv1_glcm_clahe_contrast": round(glcm_cla["contrast"], 4),
                "cv1_glcm_clahe_homogeneity": round(glcm_cla["homogeneity"], 4),
                "cv1_glcm_clahe_energy": round(glcm_cla["energy"], 4),
                "cv2_mc_pred": cv2_mc_pred,
                "cv2_mc_conf": round(cv2_mc_conf, 6),
                "cv2_mc_correct": bool(cv2_mc_pred == str(row["class_name"])),
                "cv2_bin_pred": cv2_bin_pred,
                "cv2_latency_ms": round(cv2_mc_ms, 3),
                "cv3_mc_pred": cv3_mc_pred,
                "cv3_mc_conf": round(cv3_mc_conf, 6),
                "cv3_mc_correct": bool(cv3_mc_pred == str(row["class_name"])),
                "cv3_bin_pred": cv3_bin_pred,
                "cv3_latency_ms": round(cv3_mc_ms, 3),
                "cv3_peak_byte_offset": byte_loc["peak_byte_offset"],
                "cv3_top_64B_window": byte_loc["top3_64byte_windows"][0]["byte_range"],
                "cv3_payload_to_header_ratio": byte_loc["payload_to_header_ratio"],
            }
        )

        # ---- PRINT FULL PER-SAMPLE TERMINAL REPORT ----
        print("-" * 92)
        print(
            f"SAMPLE {idx+1} | Class: {row['class_name']} ({row['binary_label']}) | "
            f"Split: {row['split']} | Orig Bytes: {row['orig_byte_len']} B | Active Pixels: {row['nonzero_ratio']*100:.1f}%"
        )
        print(f"  Session ID : {row['session_id']}")
        print(f"  SHA-256    : {row['sha256'][:32]}...")
        print()
        print("  [CV Technique 1 — Header Sanitization + 64x64 CLAHE + GLCM Texture]")
        print(
            f"    Pixel Mean±Std : Sanitized={san_img.mean():.2f}±{san_img.std():.2f} | "
            f"CLAHE={cla_img.mean():.2f}±{cla_img.std():.2f}"
        )
        print(
            f"    GLCM Sanitized : Contr={glcm_san['contrast']:.2f}, Dissim={glcm_san['dissimilarity']:.3f}, "
            f"Homog={glcm_san['homogeneity']:.3f}, Energy={glcm_san['energy']:.3f}, "
            f"Corr={glcm_san['correlation']:.3f}, ASM={glcm_san['ASM']:.3f}"
        )
        print(
            f"    GLCM CLAHE     : Contr={glcm_cla['contrast']:.2f}, Dissim={glcm_cla['dissimilarity']:.3f}, "
            f"Homog={glcm_cla['homogeneity']:.3f}, Energy={glcm_cla['energy']:.3f}, "
            f"Corr={glcm_cla['correlation']:.3f}, ASM={glcm_cla['ASM']:.3f}"
        )
        print()
        print("  [CV Technique 2 — TrafficConvNet-3L (0.62M GELU) + 3-Stage Feature Maps]")
        t2_top3_str = ", ".join(
            f"{d['class']}={d['prob']*100:.2f}%" for d in sample_record["technique2_cv2"]["multiclass_top3"]
        )
        print(
            f"    20-Class Pred  : {cv2_mc_pred} ({cv2_mc_conf*100:.2f}%) [{'CORRECT' if cv2_mc_pred == row['class_name'] else 'WRONG'}] | "
            f"Latency: {cv2_mc_ms:.3f} ms"
        )
        print(f"    20-Class Top-3 : {t2_top3_str}")
        print(
            f"    Binary Pred    : {cv2_bin_pred} ({cv2_bin_conf*100:.2f}%) [{'CORRECT' if cv2_bin_pred == row['binary_label'] else 'WRONG'}] | "
            f"Latency: {cv2_bin_ms:.3f} ms"
        )
        for st_key in ["stage1", "stage2", "stage3"]:
            st = stage_stats[st_key]
            print(
                f"    {st_key.upper()} {str(st['shape']):<14}: mean={st['mean_act']:+.4f}, std={st['std_act']:.4f}, "
                f"active(>0)={st['pos_frac']*100:.1f}%, max={st['max_act']:.3f}"
            )
        print(f"    Penultimate 256-d Embedding L2 Norm: {emb_l2_norm:.4f}")
        print()
        print("  [CV Technique 3 — 1-Ch Stem-Adapted ResNet-18 + Grad-CAM Byte-Offset Localization]")
        t3_top3_str = ", ".join(
            f"{d['class']}={d['prob']*100:.2f}%" for d in sample_record["technique3_cv3"]["multiclass_top3"]
        )
        print(
            f"    20-Class Pred  : {cv3_mc_pred} ({cv3_mc_conf*100:.2f}%) [{'CORRECT' if cv3_mc_pred == row['class_name'] else 'WRONG'}] | "
            f"Latency: {cv3_mc_ms:.3f} ms"
        )
        print(f"    20-Class Top-3 : {t3_top3_str}")
        print(
            f"    Binary Pred    : {cv3_bin_pred} ({cv3_bin_conf*100:.2f}%) [{'CORRECT' if cv3_bin_pred == row['binary_label'] else 'WRONG'}] | "
            f"Latency: {cv3_bin_ms:.3f} ms"
        )
        print(
            f"    Grad-CAM Peak  : byte offset {byte_loc['peak_byte_offset']} (row {byte_loc['peak_row']}, col {byte_loc['peak_col']}) | "
            f"Payload/Header Ratio: {byte_loc['payload_to_header_ratio']:.4f}"
        )
        reg = byte_loc["region_mean_cam"]
        print(
            f"    Region CAM     : L3/L4(0-63B)={reg['l3_l4_header_0_63B']:.4f} | "
            f"Handshake(64-511B)={reg['handshake_64_511B']:.4f} | "
            f"EarlyPay(512-1023B)={reg['mid_header_early_payload_512_1023B']:.4f} | "
            f"DeepPay(1024-4095B)={reg['deeper_payload_1024_4095B']:.4f}"
        )
        top_win_str = ", ".join(f"{w['byte_range']} ({w['mean_cam']:.3f})" for w in byte_loc["top3_64byte_windows"])
        print(f"    Top-3 64B Wins : {top_win_str}")

    # Save figures
    fig1_path = RESULTS_DIR / "technique1_sanitized_clahe_glcm.png"
    fig2_path = RESULTS_DIR / "technique2_trafficconvnet3l_feature_maps.png"
    fig3_path = RESULTS_DIR / "technique3_resnet18_gradcam_localization.png"
    dash_path = RESULTS_DIR / "summary_dashboard.png"

    save_technique1_figure(samples_output, fig1_path)
    save_technique2_figure(samples_output, fig2_path)
    save_technique3_figure(samples_output, fig3_path)
    save_summary_dashboard(samples_output, dash_path)

    # Strip private plotting arrays and save JSON + CSV
    clean_json = [
        {k: v for k, v in rec.items() if not k.startswith("_")}
        for rec in samples_output
    ]
    json_path = RESULTS_DIR / "3sample_results.json"
    csv_path = RESULTS_DIR / "3sample_summary.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": f"{device} ({device_name})",
                "num_samples": len(clean_json),
                "samples": clean_json,
            },
            f,
            indent=2,
        )
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    print("=" * 92)
    print("SIDE-BY-SIDE 3-SAMPLE SUMMARY TABLE")
    print("=" * 92)
    summary_df = pd.DataFrame(summary_rows)
    cols = [
        "sample_index",
        "true_class",
        "true_binary",
        "cv1_glcm_clahe_contrast",
        "cv2_mc_pred",
        "cv2_latency_ms",
        "cv3_mc_pred",
        "cv3_latency_ms",
        "cv3_peak_byte_offset",
    ]
    print(summary_df[cols].to_string(index=False))
    print()
    print("SAVED ARTIFACTS UNDER results/:")
    for p in [dash_path, fig1_path, fig2_path, fig3_path, json_path, csv_path]:
        print(f"  - {p}")
    print("=" * 92)


if __name__ == "__main__":
    main()
