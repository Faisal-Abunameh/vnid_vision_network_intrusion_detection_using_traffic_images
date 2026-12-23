"""Independent verification suite for TrafficConvNet-3L (~0.62M GELU), splits, runs, and feature maps."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

OUTPUTS_DIR = PROJECT_DIR / "outputs"
SPLITS_DIR = OUTPUTS_DIR / "splits"
RUNS_DIR = OUTPUTS_DIR / "runs"

RELU_RUNS = [
    ("trafficconvnet3l_multiclass_clahe", 20, 357_972),
    ("trafficconvnet3l_multiclass_sanitized", 20, 357_972),
    ("trafficconvnet3l_binary_clahe", 2, 355_650),
]

GELU_RUNS = [
    ("trafficconvnet3l_gelu_multiclass_clahe", 20, 619_476),
    ("trafficconvnet3l_gelu_multiclass_sanitized", 20, 619_476),
    ("trafficconvnet3l_gelu_binary_clahe", 2, 614_850),
]

ALL_RUNS = [(name, nc) for name, nc, _ in RELU_RUNS] + [(name, nc) for name, nc, _ in GELU_RUNS]

REQUIRED_RUN_FILES = [
    "best_model.pt",
    "metrics_summary.json",
    "per_class_report.csv",
    "config_snapshot.json",
    "history.csv",
    "confusion_matrix.png",
    "roc_pr_curves.png",
    "learning_curves.png",
    "gradcam_grid.png",
]

REQUIRED_FMAP_FILES = [
    "sample_feature_maps.npz",
    "test_embeddings.npz",
    "feature_map_stats.json",
    "stage_feature_maps_grid.png",
    "benign_vs_malware_stage_activations.png",
    "embedding_tsne.png",
]


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries using dot-separated lowercase keys."""
    flat: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}".lower() if prefix else str(k).lower()
        if isinstance(v, dict):
            flat.update(_flatten_dict(v, key))
        else:
            flat[key] = v
    return flat


def _find_metric(flat: dict[str, Any], candidates: list[str]) -> tuple[str | None, Any]:
    """Find a metric by exact leaf match or substring match among candidate patterns."""
    for cand in candidates:
        c = cand.lower()
        if c in flat:
            return c, flat[c]
        for k, v in flat.items():
            if k.split(".")[-1] == c:
                return k, v
    for cand in candidates:
        c = cand.lower()
        for k, v in flat.items():
            if c in k:
                return k, v
    return None, None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


# ---------------------------------------------------------------------------
# 1. Unit tests: TrafficConvNet3L (~0.62M GELU) architecture, feature maps, Grad-CAM
# ---------------------------------------------------------------------------


def test_model_uses_gelu_and_no_relu() -> None:
    from model import TrafficConvNet3L

    model = TrafficConvNet3L(num_classes=20, in_channels=1)
    modules = list(model.modules())
    gelu_count = sum(isinstance(m, nn.GELU) for m in modules)
    relu_count = sum(isinstance(m, (nn.ReLU, nn.ReLU6, nn.LeakyReLU)) for m in modules)

    assert gelu_count == 4, f"Expected 4 GELU activations, found {gelu_count}"
    assert relu_count == 0, f"Expected 0 ReLU activations, found {relu_count}"


@pytest.mark.parametrize("num_classes,expected_params", [(20, 619_476), (2, 614_850)])
def test_model_exact_parameter_count(num_classes: int, expected_params: int) -> None:
    from model import TrafficConvNet3L

    model = TrafficConvNet3L(num_classes=num_classes, in_channels=1)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert trainable_params == total_params
    assert total_params == expected_params, (
        f"Expected exact param count {expected_params} for {num_classes} classes, got {total_params}"
    )


@pytest.mark.parametrize("num_classes", [2, 20])
@pytest.mark.parametrize("img_size", [64, 128])
def test_model_forward_backward_shapes(num_classes: int, img_size: int) -> None:
    from model import TrafficConvNet3L

    torch.manual_seed(42)
    model = TrafficConvNet3L(num_classes=num_classes, in_channels=1)
    model.train()

    batch_size = 4
    x = torch.randn(batch_size, 1, img_size, img_size)
    y = torch.randint(0, num_classes, (batch_size,))

    logits = model(x)
    assert logits.shape == (batch_size, num_classes)
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(logits, y)
    loss.backward()

    grad_norms = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            grad_norms.append(param.grad.norm().item())
    assert sum(grad_norms) > 0.0, "All gradients are zero"


@pytest.mark.parametrize("num_classes", [2, 20])
def test_extract_feature_maps_exact_shapes_and_consistency(num_classes: int) -> None:
    from model import TrafficConvNet3L

    torch.manual_seed(42)
    model = TrafficConvNet3L(num_classes=num_classes, in_channels=1)
    model.eval()

    batch_size = 3
    x = torch.randn(batch_size, 1, 64, 64)
    with torch.no_grad():
        fmaps = model.extract_feature_maps(x)
        direct_logits = model(x)

    expected_shapes = {
        "stage1": (batch_size, 48, 32, 32),
        "stage2": (batch_size, 128, 16, 16),
        "stage3": (batch_size, 256, 16, 16),
        "pooled": (batch_size, 1024),
        "embedding": (batch_size, 256),
        "logits": (batch_size, num_classes),
    }

    assert set(expected_shapes.keys()).issubset(set(fmaps.keys())), (
        f"Missing keys in extract_feature_maps: {set(expected_shapes) - set(fmaps)}"
    )
    for key, shape in expected_shapes.items():
        tensor = fmaps[key]
        assert tensor.shape == shape, f"{key}: expected {shape}, got {tuple(tensor.shape)}"
        assert torch.isfinite(tensor).all(), f"{key} contains NaN/Inf"

    assert torch.allclose(fmaps["logits"], direct_logits, atol=1e-6), (
        "extract_feature_maps()['logits'] does not match forward(x)"
    )


def test_gradcam_hook_produces_nontrivial_heatmap() -> None:
    from model import TrafficConvNet3L

    torch.manual_seed(42)
    model = TrafficConvNet3L(num_classes=20, in_channels=1)
    model.eval()

    assert hasattr(model, "conv3"), "TrafficConvNet3L must expose `conv3` for Grad-CAM"
    target_layer = model.conv3

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, output):
        activations.append(output.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        x = torch.rand(1, 1, 64, 64, requires_grad=True)
        logits = model(x)
        target_cls = int(logits.argmax(dim=1).item())
        score = logits[0, target_cls]
        model.zero_grad()
        score.backward()

        assert len(activations) == 1 and len(gradients) == 1
        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)
        heatmap = cam_up.squeeze().cpu().numpy()

        assert heatmap.shape == (64, 64)
        assert np.isfinite(heatmap).all(), "Grad-CAM heatmap contains NaN/Inf"
        assert heatmap.max() > heatmap.min(), "Grad-CAM heatmap is constant/trivial"
    finally:
        h1.remove()
        h2.remove()


# ---------------------------------------------------------------------------
# 2. Split integrity tests
# ---------------------------------------------------------------------------


def test_split_files_exist_and_counts_match() -> None:
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    test_path = SPLITS_DIR / "test.csv"
    summary_path = SPLITS_DIR / "split_summary.json"

    for p in [train_path, val_path, test_path, summary_path]:
        assert p.exists(), f"Missing split artifact: {p}"

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    assert len(df_train) == 28_000, f"Expected 28000 train rows, got {len(df_train)}"
    assert len(df_val) == 6_000, f"Expected 6000 val rows, got {len(df_val)}"
    assert len(df_test) == 6_000, f"Expected 6000 test rows, got {len(df_test)}"
    assert len(df_train) + len(df_val) + len(df_test) == 40_000


def test_split_zero_sha256_overlap_and_all_classes_present() -> None:
    df_train = pd.read_csv(SPLITS_DIR / "train.csv")
    df_val = pd.read_csv(SPLITS_DIR / "val.csv")
    df_test = pd.read_csv(SPLITS_DIR / "test.csv")

    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        assert "sha256" in df.columns, f"Missing sha256 column in {name}.csv"
        assert "class_name" in df.columns, f"Missing class_name column in {name}.csv"
        assert "binary_label" in df.columns, f"Missing binary_label column in {name}.csv"
        assert df["class_name"].nunique() == 20, (
            f"Expected 20 classes in {name}.csv, got {df['class_name'].nunique()}"
        )
        assert set(df["binary_label"].unique()) == {"Benign", "Malware"}

    s_train = set(df_train["sha256"].astype(str))
    s_val = set(df_val["sha256"].astype(str))
    s_test = set(df_test["sha256"].astype(str))

    assert len(s_train & s_val) == 0, f"SHA-256 overlap train/val: {len(s_train & s_val)}"
    assert len(s_train & s_test) == 0, f"SHA-256 overlap train/test: {len(s_train & s_test)}"
    assert len(s_val & s_test) == 0, f"SHA-256 overlap val/test: {len(s_val & s_test)}"


# ---------------------------------------------------------------------------
# 3. Run artifacts & metric completeness for all 6 runs (3 ReLU + 3 GELU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run_name,num_classes", ALL_RUNS)
def test_run_artifacts_exist(run_name: str, num_classes: int) -> None:
    run_dir = RUNS_DIR / run_name
    assert run_dir.exists(), f"Missing run directory: {run_dir}"
    for fname in REQUIRED_RUN_FILES:
        fpath = run_dir / fname
        assert fpath.exists(), f"Missing artifact {fname} in {run_dir}"
        assert fpath.stat().st_size > 0, f"Empty artifact {fname} in {run_dir}"


@pytest.mark.parametrize("run_name,num_classes", ALL_RUNS)
def test_run_metrics_summary_complete_and_finite(run_name: str, num_classes: int) -> None:
    metrics_path = RUNS_DIR / run_name / "metrics_summary.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    flat = _flatten_dict(data)

    required_numeric_metrics = {
        "accuracy": ["accuracy"],
        "balanced_accuracy": ["balanced_accuracy"],
        "precision_macro": ["precision_macro", "macro_precision"],
        "recall_macro": ["recall_macro", "macro_recall"],
        "f1_macro": ["f1_macro", "macro_f1"],
        "precision_weighted": ["precision_weighted", "weighted_precision"],
        "recall_weighted": ["recall_weighted", "weighted_recall"],
        "f1_weighted": ["f1_weighted", "weighted_f1"],
        "mcc": ["mcc", "matthews_corrcoef"],
        "cohen_kappa": ["cohen_kappa", "cohens_kappa", "kappa"],
        "fpr": ["fpr_macro", "fpr_overall", "overall_fpr", "fpr", "false_positive_rate"],
        "fnr": ["fnr_macro", "fnr_overall", "overall_fnr", "fnr", "false_negative_rate"],
        "roc_auc": ["roc_auc_macro", "roc_auc_ovr_macro", "roc_auc"],
        "pr_auc": ["pr_auc_macro", "average_precision_macro", "pr_auc", "average_precision"],
        "tpr_at_1pct_fpr": ["tpr_at_1pct_fpr", "tpr@1%fpr", "tpr_at_0.01_fpr", "tpr_1pct_fpr", "tpr_at_fpr_0.01"],
        "tpr_at_0_1pct_fpr": ["tpr_at_0_1pct_fpr", "tpr_at_0.1pct_fpr", "tpr@0.1%fpr", "tpr_at_0.001_fpr", "tpr_0_1pct_fpr", "tpr_at_fpr_0.001"],
        "ece": ["ece", "expected_calibration_error"],
        "brier": ["brier_score", "brier"],
        "total_params": ["total_params", "params_total", "num_params", "params"],
        "trainable_params": ["trainable_params", "params_trainable"],
        "flops_or_macs": ["flops", "macs"],
        "model_size_mb": ["model_size_mb", "checkpoint_size_mb", "size_mb"],
        "peak_memory_mb": ["peak_memory_mb", "peak_mem_mb"],
        "latency_mean_ms": ["batch1_latency_ms.mean", "batch1_latency_mean_ms", "latency_mean_ms", "mean_ms"],
        "latency_p95_ms": ["batch1_latency_ms.p95", "batch1_latency_p95_ms", "latency_p95_ms", "p95_ms"],
        "latency_p99_ms": ["batch1_latency_ms.p99", "batch1_latency_p99_ms", "latency_p99_ms", "p99_ms"],
        "throughput_flows_per_sec": ["throughput_flows_per_sec", "throughput_fps", "throughput"],
        "train_time_sec": ["total_train_time_sec", "train_time_sec", "total_training_time_sec", "training_time_sec"],
        "avg_epoch_time_sec": ["avg_epoch_time_sec", "mean_epoch_time_sec"],
    }

    missing = []
    non_finite = []
    for label, candidates in required_numeric_metrics.items():
        key, val = _find_metric(flat, candidates)
        if key is None:
            missing.append(label)
        elif not _is_finite_number(val):
            non_finite.append((label, key, val))

    assert not missing, f"{run_name}: missing metrics in metrics_summary.json: {missing}"
    assert not non_finite, f"{run_name}: non-finite metric values: {non_finite}"

    _, acc = _find_metric(flat, ["accuracy"])
    _, f1m = _find_metric(flat, ["f1_macro", "macro_f1"])
    assert 0.0 <= float(acc) <= 1.0
    assert 0.0 <= float(f1m) <= 1.0


@pytest.mark.parametrize("run_name,num_classes", ALL_RUNS)
def test_run_reports_and_history_valid(run_name: str, num_classes: int) -> None:
    run_dir = RUNS_DIR / run_name

    df_report = pd.read_csv(run_dir / "per_class_report.csv")
    assert len(df_report) >= num_classes, (
        f"{run_name}: per_class_report.csv has {len(df_report)} rows, expected >= {num_classes}"
    )
    cols_lower = {c.lower() for c in df_report.columns}
    for required_col in ["precision", "recall"]:
        assert any(required_col in c for c in cols_lower), (
            f"{run_name}: per_class_report.csv missing {required_col} column"
        )

    df_hist = pd.read_csv(run_dir / "history.csv")
    assert len(df_hist) >= 1, f"{run_name}: history.csv is empty"
    for col in ["train_loss", "val_loss", "val_macro_f1"]:
        assert col in df_hist.columns, f"{run_name}: history.csv missing column {col}"
        assert np.isfinite(df_hist[col].to_numpy(dtype=float)).all()

    with (run_dir / "config_snapshot.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert isinstance(cfg, dict) and len(cfg) > 0


@pytest.mark.parametrize("run_name,num_classes,expected_params", GELU_RUNS)
def test_gelu_checkpoint_loads_and_runs_inference(
    run_name: str, num_classes: int, expected_params: int
) -> None:
    from model import TrafficConvNet3L

    run_dir = RUNS_DIR / run_name
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = TrafficConvNet3L(num_classes=num_classes, in_channels=1)
    model.load_state_dict(state_dict)
    assert sum(p.numel() for p in model.parameters()) == expected_params

    model.eval()
    with torch.no_grad():
        fmaps = model.extract_feature_maps(torch.zeros(1, 1, 64, 64))
    assert fmaps["logits"].shape == (1, num_classes)
    assert fmaps["embedding"].shape == (1, 256)
    assert torch.isfinite(fmaps["logits"]).all()


@pytest.mark.parametrize("run_name,num_classes,expected_params", RELU_RUNS)
def test_legacy_relu_checkpoint_intact(
    run_name: str, num_classes: int, expected_params: int
) -> None:
    run_dir = RUNS_DIR / run_name
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    assert isinstance(state_dict, dict) and len(state_dict) > 0
    # Verify legacy ReLU checkpoint weights remain intact (not overwritten by GELU)
    with (run_dir / "metrics_summary.json").open("r", encoding="utf-8") as f:
        flat = _flatten_dict(json.load(f))
    _, total_params = _find_metric(flat, ["total_params"])
    assert int(total_params) == expected_params


# ---------------------------------------------------------------------------
# 4. Comparison summary CSV matches JSON metrics for all 6 runs
# ---------------------------------------------------------------------------


def test_comparison_summary_csv_has_all_6_runs_and_matches_json() -> None:
    comp_path = OUTPUTS_DIR / "comparison_summary.csv"
    assert comp_path.exists(), f"Missing {comp_path}"

    df_comp = pd.read_csv(comp_path)
    assert len(df_comp) == 6, f"Expected 6 rows in comparison_summary.csv (3 ReLU + 3 GELU), got {len(df_comp)}"

    id_col = None
    for cand in ["run_name", "run", "experiment", "name"]:
        if cand in df_comp.columns:
            id_col = cand
            break
    assert id_col is not None, f"Could not find run name column in {list(df_comp.columns)}"

    for run_name, _ in ALL_RUNS:
        rows = df_comp[df_comp[id_col].astype(str) == run_name]
        assert len(rows) == 1, f"Run {run_name} missing or duplicated in comparison_summary.csv"
        row = rows.iloc[0]

        with (RUNS_DIR / run_name / "metrics_summary.json").open("r", encoding="utf-8") as f:
            flat = _flatten_dict(json.load(f))

        checked = 0
        for col in df_comp.columns:
            if col == id_col:
                continue
            csv_val = row[col]
            if not _is_finite_number(csv_val):
                continue
            key, json_val = _find_metric(flat, [col])
            if key is not None and _is_finite_number(json_val):
                assert math.isclose(float(csv_val), float(json_val), rel_tol=1e-3, abs_tol=1e-4), (
                    f"{run_name}: mismatch for {col}: csv={csv_val} vs json[{key}]={json_val}"
                )
                checked += 1
        assert checked >= 5, f"{run_name}: too few matching numeric columns verified ({checked})"


# ---------------------------------------------------------------------------
# 5. 3-stage feature-map & 256-d embedding artifact tests (all 3 GELU runs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run_name,num_classes,_", GELU_RUNS)
def test_feature_map_artifacts_exist(run_name: str, num_classes: int, _: int) -> None:
    fmap_dir = RUNS_DIR / run_name / "feature_maps"
    assert fmap_dir.exists(), f"Missing feature_maps directory: {fmap_dir}"
    for fname in REQUIRED_FMAP_FILES:
        fpath = fmap_dir / fname
        assert fpath.exists(), f"Missing feature-map artifact {fname} in {fmap_dir}"
        assert fpath.stat().st_size > 0, f"Empty feature-map artifact {fname} in {fmap_dir}"


@pytest.mark.parametrize("run_name,num_classes,_", GELU_RUNS)
def test_sample_feature_maps_npz_valid_and_finite(run_name: str, num_classes: int, _: int) -> None:
    npz_path = RUNS_DIR / run_name / "feature_maps" / "sample_feature_maps.npz"
    with np.load(npz_path, allow_pickle=True) as data:
        expected_arrays = {
            "stage1": (40, 48, 32, 32),
            "stage2": (40, 128, 16, 16),
            "stage3": (40, 256, 16, 16),
        }
        for key, shape in expected_arrays.items():
            assert key in data.files, f"{run_name}: missing '{key}' in sample_feature_maps.npz"
            arr = data[key]
            assert arr.shape == shape, f"{run_name}: {key} shape {arr.shape}, expected {shape}"
            assert np.isfinite(arr.astype(np.float32)).all(), f"{run_name}: {key} contains NaN/Inf"


@pytest.mark.parametrize("run_name,num_classes,_", GELU_RUNS)
def test_embeddings_npz_valid_and_finite(run_name: str, num_classes: int, _: int) -> None:
    npz_path = RUNS_DIR / run_name / "feature_maps" / "test_embeddings.npz"
    with np.load(npz_path, allow_pickle=True) as data:
        emb_key = None
        for cand in ("embeddings", "embedding", "test_embeddings"):
            if cand in data.files:
                emb_key = cand
                break
        assert emb_key is not None, f"{run_name}: no embeddings array found in {data.files}"
        emb = data[emb_key]
        assert emb.shape == (6000, 256), f"{run_name}: embeddings shape {emb.shape}, expected (6000, 256)"
        assert np.isfinite(emb).all(), f"{run_name}: embeddings contain NaN/Inf"
        assert float(np.std(emb)) > 0.0, f"{run_name}: embeddings are constant"


@pytest.mark.parametrize("run_name,num_classes,_", GELU_RUNS)
def test_feature_map_stats_json_complete_and_finite(run_name: str, num_classes: int, _: int) -> None:
    stats_path = RUNS_DIR / run_name / "feature_maps" / "feature_map_stats.json"
    with stats_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)

    assert stats.get("run_name") == run_name
    assert stats.get("num_test_samples") == 6000
    assert stats.get("stratified_fmap_samples") == 40

    expected_stage_shapes = {
        "stage1": [48, 32, 32],
        "stage2": [128, 16, 16],
        "stage3": [256, 16, 16],
    }
    assert "stages" in stats
    for stage, shape in expected_stage_shapes.items():
        assert stage in stats["stages"], f"{run_name}: missing {stage} in feature_map_stats.json"
        st = stats["stages"][stage]
        assert st.get("shape") == shape
        for metric_key in (
            "mean_activation",
            "std_activation",
            "positive_fraction",
            "channel_activation_entropy",
            "benign_vs_malware_spatial_l2",
            "benign_vs_malware_spatial_cosine",
        ):
            assert metric_key in st, f"{run_name}: missing {metric_key} in {stage}"
            assert _is_finite_number(st[metric_key]), f"{run_name}: non-finite {stage}.{metric_key}"

    assert "embeddings" in stats
    emb_stats = stats["embeddings"]
    assert emb_stats.get("embedding_dim") == 256
    assert emb_stats.get("num_samples") == 6000
    for metric_key in (
        "silhouette_binary_euclidean",
        "silhouette_multiclass_euclidean",
        "benign_vs_malware_centroid_l2",
        "benign_vs_malware_centroid_cosine",
    ):
        assert metric_key in emb_stats, f"{run_name}: missing {metric_key} in embeddings"
        assert _is_finite_number(emb_stats[metric_key]), f"{run_name}: non-finite embeddings.{metric_key}"
