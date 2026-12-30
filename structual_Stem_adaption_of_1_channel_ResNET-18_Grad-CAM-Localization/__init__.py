"""Structural Stem Adaptation of 1-Channel ResNet-18 for Visual Network Intrusion Detection."""

from pathlib import Path
import sys

_PKG_DIR = str(Path(__file__).resolve().parent)

try:
    from .dataset import (
        BINARY_CLASSES,
        SHARED_SPLITS_DIR,
        TrafficImageDataset,
        VALID_TASKS,
        VALID_VARIANTS,
        get_class_names,
        load_split_df,
        verify_splits,
    )
    from .evaluate import benchmark_inference, evaluate_model, predict_dataset
    from .model import ResNet18Traffic1Ch, compute_macs_flops, count_parameters
    from .train import run_all_experiments, run_experiment
except ImportError:
    if _PKG_DIR not in sys.path:
        sys.path.insert(0, _PKG_DIR)
    from dataset import (
        BINARY_CLASSES,
        SHARED_SPLITS_DIR,
        TrafficImageDataset,
        VALID_TASKS,
        VALID_VARIANTS,
        get_class_names,
        load_split_df,
        verify_splits,
    )
    from evaluate import benchmark_inference, evaluate_model, predict_dataset
    from model import ResNet18Traffic1Ch, compute_macs_flops, count_parameters
    from train import run_all_experiments, run_experiment

__all__ = [
    "BINARY_CLASSES",
    "SHARED_SPLITS_DIR",
    "VALID_TASKS",
    "VALID_VARIANTS",
    "TrafficImageDataset",
    "get_class_names",
    "load_split_df",
    "verify_splits",
    "ResNet18Traffic1Ch",
    "count_parameters",
    "compute_macs_flops",
    "benchmark_inference",
    "predict_dataset",
    "evaluate_model",
    "run_experiment",
    "run_all_experiments",
]
