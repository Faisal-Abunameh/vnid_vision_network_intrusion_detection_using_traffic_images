"""Independent verification suite for CV Technique 3:
1-Channel Stem-Adapted ResNet-18 + Grad-CAM Malicious Byte-Offset Localization.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

TESTS_DIR = Path(__file__).resolve().parent
RESNET_ROOT = TESTS_DIR.parent
PROJECT_ROOT = RESNET_ROOT.parent
TCN_RUNS_DIR = (
    PROJECT_ROOT
    / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
    / "outputs"
    / "runs"
)
RESNET_RUNS_DIR = RESNET_ROOT / "outputs" / "runs"
COMPARISON_CSV = RESNET_ROOT / "outputs" / "comparison_summary.csv"
README_PATH = RESNET_ROOT / "readme.md"

if str(RESNET_ROOT) not in sys.path:
    sys.path.insert(0, str(RESNET_ROOT))

from gradcam_localization import GradCAM  # noqa: E402
from model import (  # noqa: E402
    ResNet18Traffic1Ch,
    compute_macs_flops,
    count_parameters,
)

RESNET_RUNS: Dict[str, Dict[str, Any]] = {
    "resnet18_1ch_multiclass_clahe": {
        "task": "multiclass",
        "variant": "clahe",
        "num_classes": 20,
    },
    "resnet18_1ch_multiclass_sanitized": {
        "task": "multiclass",
        "variant": "sanitized",
        "num_classes": 20,
    },
    "resnet18_1ch_binary_clahe": {
        "task": "binary",
        "variant": "clahe",
        "num_classes": 2,
    },
}

TCN_RUN_NAMES: List[str] = [
    "trafficconvnet3l_multiclass_clahe",
    "trafficconvnet3l_multiclass_sanitized",
    "trafficconvnet3l_binary_clahe",
    "trafficconvnet3l_gelu_multiclass_clahe",
    "trafficconvnet3l_gelu_multiclass_sanitized",
    "trafficconvnet3l_gelu_binary_clahe",
]

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _iter_numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_numbers(v)


def _assert_all_finite(obj: Any, context: str) -> None:
    for val in _iter_numbers(obj):
        assert math.isfinite(val), f"Non-finite numeric value ({val}) in {context}"


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Missing PNG artifact: {path}"
    data = path.read_bytes()
    assert len(data) > 1024, f"PNG artifact suspiciously small ({len(data)} bytes): {path}"
    assert data[:8] == PNG_MAGIC, f"Invalid PNG magic header: {path}"


# ---------------------------------------------------------------------------
# 1. Structural Stem Adaptation Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_classes", [2, 20])
def test_structural_stem_adaptation_architecture(num_classes: int) -> None:
    model = ResNet18Traffic1Ch(num_classes=num_classes, pretrained=False)
    conv1 = model.backbone.conv1
    assert isinstance(conv1, nn.Conv2d)
    assert conv1.in_channels == 1
    assert conv1.out_channels == 64
    assert conv1.kernel_size == (3, 3)
    assert conv1.stride == (1, 1)
    assert conv1.padding == (1, 1)
    assert conv1.bias is None

    assert isinstance(model.backbone.maxpool, nn.Identity)
    assert model.get_gradcam_target_layer() is model.backbone.layer4[-1]


@pytest.mark.parametrize("num_classes", [2, 20])
def test_forward_and_extract_features_shapes(num_classes: int) -> None:
    torch.manual_seed(0)
    model = ResNet18Traffic1Ch(num_classes=num_classes, pretrained=False)
    model.eval()
    x = torch.randn(2, 1, 64, 64)

    with torch.no_grad():
        feats = model.extract_features(x)
        logits = model(x)

    assert feats["layer1"].shape == (2, 64, 64, 64)
    assert feats["layer2"].shape == (2, 128, 32, 32)
    assert feats["layer3"].shape == (2, 256, 16, 16)
    assert feats["layer4"].shape == (2, 512, 8, 8)
    assert feats["embedding"].shape == (2, 512)
    assert feats["logits"].shape == (2, num_classes)
    assert logits.shape == (2, num_classes)
    assert torch.allclose(logits, feats["logits"], atol=1e-6)
    assert torch.isfinite(logits).all()


def test_parameter_count_and_macs_flops() -> None:
    model = ResNet18Traffic1Ch(num_classes=20, pretrained=False)
    counts = count_parameters(model)
    assert counts["total_params"] == counts["trainable_params"]
    assert 11_100_000 <= counts["total_params"] <= 11_250_000

    ops = compute_macs_flops(model, input_shape=(1, 1, 64, 64))
    assert ops["flops"] == 2 * ops["macs"]
    assert ops["macs"] > 2_000_000_000
    assert math.isfinite(ops["mmacs"]) and math.isfinite(ops["mflops"])


# ---------------------------------------------------------------------------
# 2. Backward Pass & Grad-CAM on layer4[-1]
# ---------------------------------------------------------------------------


def test_backward_pass_and_gradcam_on_layer4() -> None:
    torch.manual_seed(42)
    model = ResNet18Traffic1Ch(num_classes=20, pretrained=False)
    model.eval()
    x = torch.rand(2, 1, 64, 64)

    # Verify gradients flow through adapted stem and layer4[-1]
    logits = model(x)
    loss = logits.sum()
    loss.backward()
    assert model.backbone.conv1.weight.grad is not None
    assert torch.isfinite(model.backbone.conv1.weight.grad).all()
    assert float(model.backbone.conv1.weight.grad.abs().sum()) > 0.0

    target_layer = model.get_gradcam_target_layer()
    layer4_grads = [p.grad for p in target_layer.parameters() if p.grad is not None]
    assert len(layer4_grads) > 0
    assert all(torch.isfinite(g).all() for g in layer4_grads)

    # Verify Grad-CAM single & batch generation produce finite, non-trivial (64, 64) maps
    with GradCAM(model, target_layer=target_layer) as gcam:
        cam_single = gcam.generate(x[0], target_class=3)
        assert cam_single.shape == (64, 64)
        assert np.isfinite(cam_single).all()
        assert float(cam_single.min()) >= 0.0
        assert float(cam_single.max()) <= 1.0 + 1e-6
        assert float(cam_single.std()) > 1e-4

        cams_batch, raw_grid_hw = gcam.generate_batch(x, target_classes=[3, 7])
        assert raw_grid_hw == (8, 8)
        assert cams_batch.shape == (2, 64, 64)
        assert np.isfinite(cams_batch).all()
        for i in range(2):
            assert float(cams_batch[i].min()) >= 0.0
            assert float(cams_batch[i].max()) <= 1.0 + 1e-6
            assert float(cams_batch[i].std()) > 1e-4


# ---------------------------------------------------------------------------
# 3. Trained Run Artifacts, Checkpoints, Metrics & Grad-CAM Localization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run_name", list(RESNET_RUNS.keys()))
def test_resnet_run_artifacts_and_checkpoint_loadable(run_name: str) -> None:
    meta = RESNET_RUNS[run_name]
    run_dir = RESNET_RUNS_DIR / run_name
    assert run_dir.is_dir(), f"Missing run directory: {run_dir}"

    # Required files
    required_files = [
        run_dir / "best_model.pt",
        run_dir / "metrics_summary.json",
        run_dir / "per_class_report.csv",
        run_dir / "config_snapshot.json",
        run_dir / "history.csv",
        run_dir / "gradcam_localization" / "byte_offset_localization.json",
    ]
    for path in required_files:
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"

    required_pngs = [
        run_dir / "confusion_matrix.png",
        run_dir / "roc_pr_curves.png",
        run_dir / "learning_curves.png",
        run_dir / "gradcam_grid.png",
        run_dir / "gradcam_localization" / "malicious_byte_offset_profile.png",
    ]
    for png_path in required_pngs:
        _assert_valid_png(png_path)

    # Load checkpoint and verify inference
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = ResNet18Traffic1Ch(num_classes=meta["num_classes"], pretrained=False)
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 1, 64, 64))
    assert out.shape == (2, meta["num_classes"])
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("run_name", list(RESNET_RUNS.keys()))
def test_resnet_metrics_summary_complete_and_finite(run_name: str) -> None:
    meta = RESNET_RUNS[run_name]
    run_dir = RESNET_RUNS_DIR / run_name
    metrics = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    _assert_all_finite(metrics, f"{run_name}/metrics_summary.json")

    # Experiment metadata
    exp = metrics["experiment"]
    assert exp["run_name"] == run_name
    assert exp["task"] == meta["task"]
    assert exp["variant"] == meta["variant"]
    assert exp["num_classes"] == meta["num_classes"]
    for k in ("model_name", "architecture_variant", "seed", "device", "torch_version"):
        assert k in exp and exp[k] is not None

    # Core classification metrics
    core = metrics["core_metrics"]
    for k in (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "f1_macro",
        "f1_weighted",
        "mcc",
        "cohens_kappa",
    ):
        assert k in core, f"Missing core metric {k}"
        assert -1.0 <= float(core[k]) <= 1.0 + 1e-6

    # Intrusion-detection & threshold metrics
    nids = metrics["nids_metrics"]
    for k in (
        "overall_fpr",
        "overall_fnr",
        "roc_auc_macro",
        "pr_auc_macro",
        "tpr_at_1pct_fpr",
        "tpr_at_0_1pct_fpr",
        "ece",
        "brier_score",
    ):
        assert k in nids, f"Missing NIDS metric {k}"
    for per_cls_key in (
        "per_class_fpr",
        "per_class_fnr",
        "per_class_roc_auc",
        "per_class_pr_auc",
        "per_class_tpr_at_1pct_fpr",
        "per_class_tpr_at_0_1pct_fpr",
    ):
        assert per_cls_key in nids
        assert len(nids[per_cls_key]) == meta["num_classes"]

    # Efficiency & deployment metrics
    eff = metrics["efficiency_metrics"]
    for k in (
        "total_params",
        "trainable_params",
        "macs",
        "flops",
        "model_size_mb",
        "peak_memory_mb",
        "batch1_latency_ms",
        "throughput_flows_per_sec",
        "total_train_time_sec",
        "avg_epoch_time_sec",
        "epochs_trained",
        "best_epoch",
    ):
        assert k in eff, f"Missing efficiency metric {k}"
    for lat_k in ("mean", "p50", "p95", "p99"):
        assert lat_k in eff["batch1_latency_ms"]
        assert float(eff["batch1_latency_ms"][lat_k]) > 0.0

    # Explainability & confusion matrices
    assert metrics["explainability_and_errors"]["gradcam_target_layer"] == "backbone.layer4[-1]"
    assert metrics["explainability_and_errors"]["gradcam_spatial_grid"] == "8x8"
    assert "top_confused_pairs" in metrics["explainability_and_errors"]

    cm_raw = np.asarray(metrics["confusion_matrix_raw"])
    cm_norm = np.asarray(metrics["confusion_matrix_normalized"])
    c = meta["num_classes"]
    assert cm_raw.shape == (c, c)
    assert cm_norm.shape == (c, c)
    assert int(cm_raw.sum()) == 6000
    assert np.allclose(cm_norm.sum(axis=1), np.ones(c), atol=1e-3)

    # Check per_class_report.csv, config_snapshot.json, history.csv
    pcr = pd.read_csv(run_dir / "per_class_report.csv")
    assert len(pcr) == c
    for col in ("precision", "recall", "f1_score", "fpr", "fnr", "roc_auc", "pr_auc"):
        assert col in pcr.columns
        assert np.isfinite(pcr[col].to_numpy(dtype=float)).all()

    cfg = json.loads((run_dir / "config_snapshot.json").read_text(encoding="utf-8"))
    for k in ("run_name", "model_name", "input_representation", "dataset", "hyperparameters", "seed", "hardware"):
        assert k in cfg

    hist = pd.read_csv(run_dir / "history.csv")
    assert len(hist) == int(eff["epochs_trained"])
    assert not hist.isna().any().any()


@pytest.mark.parametrize("run_name", list(RESNET_RUNS.keys()))
def test_byte_offset_localization_json_valid(run_name: str) -> None:
    loc_path = (
        RESNET_RUNS_DIR
        / run_name
        / "gradcam_localization"
        / "byte_offset_localization.json"
    )
    loc = json.loads(loc_path.read_text(encoding="utf-8"))
    _assert_all_finite(loc, f"{run_name}/byte_offset_localization.json")

    assert loc["run_name"] == run_name
    assert loc["target_layer"] == "backbone.layer4[-1]"
    assert loc["cam_grid_size"] == [8, 8]
    assert loc["input_size"] == [64, 64]
    assert loc["bytes_per_row"] == 64
    assert loc["total_bytes_mapped"] == 4096
    assert loc["stratified_samples_analyzed"] == 400
    assert loc["benign_samples"] == 200
    assert loc["malware_samples"] == 200

    profile = loc["mean_row_profile"]
    assert len(profile["byte_windows"]) == 64
    assert len(profile["benign"]) == 64
    assert len(profile["malware"]) == 64
    assert max(profile["malware"]) > 0.0
    assert max(profile["benign"]) > 0.0

    # Protocol region summaries & payload-to-header ratio
    assert "region_summary" in loc
    for grp in ("benign", "malware"):
        reg = loc["region_summary"][grp]
        for key in (
            "l3_l4_header_bytes_0_63",
            "early_handshake_bytes_64_511",
            "mid_header_early_payload_bytes_512_1023",
            "deeper_payload_bytes_1024_4095",
            "payload_to_header_ratio",
        ):
            assert key in reg
            assert float(reg[key]) >= 0.0

    assert len(loc["top10_windows_malware"]) == 10
    assert len(loc["top10_windows_benign"]) == 10
    assert len(loc["per_malware_family"]) == 10


# ---------------------------------------------------------------------------
# 4. Unified 9-Run Comparison Table & README Numeric Consistency
# ---------------------------------------------------------------------------


def test_comparison_summary_csv_matches_all_9_runs() -> None:
    assert COMPARISON_CSV.exists(), f"Missing {COMPARISON_CSV}"
    df = pd.read_csv(COMPARISON_CSV)
    expected_runs = set(RESNET_RUNS.keys()) | set(TCN_RUN_NAMES)
    assert len(df) == 9
    assert set(df["run_name"].tolist()) == expected_runs
    assert not df.isna().any().any()

    # Cross-check every row in comparison_summary.csv against its on-disk metrics_summary.json
    for _, row in df.iterrows():
        rname = str(row["run_name"])
        if rname in RESNET_RUNS:
            mpath = RESNET_RUNS_DIR / rname / "metrics_summary.json"
        else:
            mpath = TCN_RUNS_DIR / rname / "metrics_summary.json"
        assert mpath.exists(), f"Missing source metrics_summary.json for {rname}: {mpath}"
        m = json.loads(mpath.read_text(encoding="utf-8"))

        checks = {
            "accuracy": m["core_metrics"]["accuracy"],
            "balanced_accuracy": m["core_metrics"]["balanced_accuracy"],
            "precision_macro": m["core_metrics"]["precision_macro"],
            "recall_macro": m["core_metrics"]["recall_macro"],
            "f1_macro": m["core_metrics"]["f1_macro"],
            "f1_weighted": m["core_metrics"]["f1_weighted"],
            "mcc": m["core_metrics"]["mcc"],
            "cohens_kappa": m["core_metrics"]["cohens_kappa"],
            "overall_fpr": m["nids_metrics"]["overall_fpr"],
            "overall_fnr": m["nids_metrics"]["overall_fnr"],
            "roc_auc_macro": m["nids_metrics"]["roc_auc_macro"],
            "pr_auc_macro": m["nids_metrics"]["pr_auc_macro"],
            "tpr_at_1pct_fpr": m["nids_metrics"]["tpr_at_1pct_fpr"],
            "tpr_at_0_1pct_fpr": m["nids_metrics"]["tpr_at_0_1pct_fpr"],
            "ece": m["nids_metrics"]["ece"],
            "brier_score": m["nids_metrics"]["brier_score"],
            "total_params": m["efficiency_metrics"]["total_params"],
            "trainable_params": m["efficiency_metrics"]["trainable_params"],
            "macs": m["efficiency_metrics"]["macs"],
            "flops": m["efficiency_metrics"]["flops"],
            "model_size_mb": m["efficiency_metrics"]["model_size_mb"],
            "peak_memory_mb": m["efficiency_metrics"]["peak_memory_mb"],
            "batch1_latency_mean_ms": m["efficiency_metrics"]["batch1_latency_ms"]["mean"],
            "batch1_latency_p95_ms": m["efficiency_metrics"]["batch1_latency_ms"]["p95"],
            "batch1_latency_p99_ms": m["efficiency_metrics"]["batch1_latency_ms"]["p99"],
            "throughput_flows_per_sec": m["efficiency_metrics"]["throughput_flows_per_sec"],
            "total_train_time_sec": m["efficiency_metrics"]["total_train_time_sec"],
            "avg_epoch_time_sec": m["efficiency_metrics"]["avg_epoch_time_sec"],
            "epochs_trained": m["efficiency_metrics"]["epochs_trained"],
            "best_epoch": m["efficiency_metrics"]["best_epoch"],
        }
        for col, expected_val in checks.items():
            assert float(row[col]) == pytest.approx(float(expected_val), rel=1e-5, abs=1e-6), (
                f"Mismatch for {rname}.{col}: csv={row[col]} vs json={expected_val}"
            )


def test_readme_numbers_match_disk_artifacts() -> None:
    assert README_PATH.exists(), f"Missing {README_PATH}"
    text = README_PATH.read_text(encoding="utf-8")

    # Verify key ResNet-18 numbers from metrics_summary.json appear in readme.md
    for run_name in RESNET_RUNS:
        m = json.loads((RESNET_RUNS_DIR / run_name / "metrics_summary.json").read_text(encoding="utf-8"))
        assert f"{m['core_metrics']['f1_macro']:.6f}" in text
        assert f"{m['core_metrics']['mcc']:.6f}" in text
        assert f"{m['nids_metrics']['overall_fpr']:.6f}" in text
        assert f"{m['nids_metrics']['tpr_at_0_1pct_fpr']:.6f}" in text
        assert f"{m['efficiency_metrics']['total_params']:,}" in text
        assert f"{m['efficiency_metrics']['model_size_mb']:.4f}" in text

        loc = json.loads(
            (
                RESNET_RUNS_DIR
                / run_name
                / "gradcam_localization"
                / "byte_offset_localization.json"
            ).read_text(encoding="utf-8")
        )
        mal_ph = loc["region_summary"]["malware"]["payload_to_header_ratio"]
        ben_ph = loc["region_summary"]["benign"]["payload_to_header_ratio"]
        assert f"{mal_ph:.4f}" in text
        assert f"{ben_ph:.4f}" in text
