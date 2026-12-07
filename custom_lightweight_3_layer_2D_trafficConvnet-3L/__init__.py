"""Custom lightweight 3-layer 2D CNN (TrafficConvNet-3L) for VNID."""

try:
    from .dataset import (
        BINARY_CLASSES,
        DEFAULT_MANIFEST_PATH,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        export_splits,
        get_class_names,
        load_split_df,
    )
    from .evaluate import GradCAM, evaluate_model
    from .model import TrafficConvNet3L, compute_macs_flops, count_parameters
    from .train import run_all_experiments, run_experiment
except ImportError:
    from dataset import (
        BINARY_CLASSES,
        DEFAULT_MANIFEST_PATH,
        DEFAULT_SPLITS_DIR,
        TrafficImageDataset,
        export_splits,
        get_class_names,
        load_split_df,
    )
    from evaluate import GradCAM, evaluate_model
    from model import TrafficConvNet3L, compute_macs_flops, count_parameters
    from train import run_all_experiments, run_experiment

__all__ = [
    "BINARY_CLASSES",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_SPLITS_DIR",
    "TrafficImageDataset",
    "export_splits",
    "get_class_names",
    "load_split_df",
    "TrafficConvNet3L",
    "count_parameters",
    "compute_macs_flops",
    "GradCAM",
    "evaluate_model",
    "run_experiment",
    "run_all_experiments",
]
