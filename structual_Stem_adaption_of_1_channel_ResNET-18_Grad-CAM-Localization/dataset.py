"""Leakage-free shared split verification and PyTorch Dataset for 1-channel ResNet-18."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PACKAGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_DIR.parent
SHARED_SPLITS_DIR: Path = (
    PROJECT_ROOT
    / "custom_lightweight_3_layer_2D_trafficConvnet-3L"
    / "outputs"
    / "splits"
)

BINARY_CLASSES: List[str] = ["Benign", "Malware"]
VALID_TASKS = ("binary", "multiclass")
VALID_VARIANTS = ("clahe", "sanitized")


def get_class_names(
    df: Optional[pd.DataFrame] = None,
    task: str = "multiclass",
) -> List[str]:
    """Return deterministic ordered class names for the given task."""
    if task not in VALID_TASKS:
        raise ValueError(f"Unsupported task '{task}'. Expected one of {VALID_TASKS}.")
    if task == "binary":
        return list(BINARY_CLASSES)
    if df is None:
        raise ValueError("DataFrame is required to infer multiclass class names.")
    return sorted(df["class_name"].unique().tolist())


def load_split_df(
    split_name: str,
    splits_dir: Union[str, Path] = SHARED_SPLITS_DIR,
) -> pd.DataFrame:
    """Load a shared leakage-free split CSV ('train', 'val', or 'test')."""
    csv_path = Path(splits_dir) / f"{split_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Shared split CSV not found at {csv_path}. "
            "Expected TrafficConvNet-3L exported splits."
        )
    return pd.read_csv(csv_path)


def verify_splits(
    splits_dir: Union[str, Path] = SHARED_SPLITS_DIR,
) -> Dict[str, object]:
    """Verify the shared 70/15/15 splits exist and have zero SHA-256 leakage across splits."""
    splits_dir = Path(splits_dir)
    split_dfs: Dict[str, pd.DataFrame] = {}
    sha_sets: Dict[str, set] = {}

    for split_name in ("train", "val", "test"):
        df = load_split_df(split_name, splits_dir=splits_dir)
        required_cols = {
            "session_id",
            "binary_label",
            "class_name",
            "sanitized_path",
            "clahe_path",
            "sha256",
        }
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Split '{split_name}' missing required columns: {sorted(missing)}"
            )
        if len(df) == 0:
            raise ValueError(f"Split '{split_name}' has 0 rows.")
        split_dfs[split_name] = df
        sha_sets[split_name] = set(df["sha256"].astype(str).tolist())

    overlap_train_val = len(sha_sets["train"] & sha_sets["val"])
    overlap_train_test = len(sha_sets["train"] & sha_sets["test"])
    overlap_val_test = len(sha_sets["val"] & sha_sets["test"])

    assert overlap_train_val == 0, f"SHA-256 leakage train/val: {overlap_train_val}"
    assert overlap_train_test == 0, f"SHA-256 leakage train/test: {overlap_train_test}"
    assert overlap_val_test == 0, f"SHA-256 leakage val/test: {overlap_val_test}"

    total = sum(len(df) for df in split_dfs.values())
    class_names = sorted(split_dfs["train"]["class_name"].unique().tolist())

    return {
        "splits_dir": str(splits_dir.as_posix()),
        "total_sessions": int(total),
        "split_counts": {k: int(len(v)) for k, v in split_dfs.items()},
        "split_ratios": {k: round(len(v) / total, 6) for k, v in split_dfs.items()},
        "sha256_overlap": {
            "train_val": overlap_train_val,
            "train_test": overlap_train_test,
            "val_test": overlap_val_test,
        },
        "num_classes": len(class_names),
        "class_names": class_names,
    }


def _read_gray_image(path: str, image_size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read grayscale image: {path}")
    if img.shape != (image_size, image_size):
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return img


class TrafficImageDataset(Dataset):
    """Fast PyTorch Dataset for 1-channel 64x64 uint8 traffic images.

    Supports:
        - ``task="binary"`` (Benign=0, Malware=1) or ``task="multiclass"`` (20 classes)
        - ``variant="clahe"`` or ``variant="sanitized"``
        - Optional RAM preloading of uint8 arrays for zero-I/O GPU training epochs.
    """

    def __init__(
        self,
        source: Union[str, Path, pd.DataFrame],
        task: str = "multiclass",
        variant: str = "clahe",
        class_names: Optional[Sequence[str]] = None,
        image_size: int = 64,
        preload: bool = True,
        preload_workers: int = 8,
    ) -> None:
        if task not in VALID_TASKS:
            raise ValueError(f"Unsupported task '{task}'. Expected one of {VALID_TASKS}.")
        if variant not in VALID_VARIANTS:
            raise ValueError(
                f"Unsupported variant '{variant}'. Expected one of {VALID_VARIANTS}."
            )

        self.df = (
            source.reset_index(drop=True)
            if isinstance(source, pd.DataFrame)
            else pd.read_csv(source)
        )
        self.task = task
        self.variant = variant
        self.image_size = int(image_size)
        self.preload = preload

        self.class_names: List[str] = (
            list(class_names)
            if class_names is not None
            else get_class_names(self.df, task=task)
        )
        self.class_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.class_names)
        }

        path_col = "clahe_path" if variant == "clahe" else "sanitized_path"
        label_col = "binary_label" if task == "binary" else "class_name"

        self.paths: List[str] = self.df[path_col].astype(str).tolist()
        self.labels: np.ndarray = np.array(
            [self.class_to_idx[lbl] for lbl in self.df[label_col].astype(str)],
            dtype=np.int64,
        )
        self.session_ids: List[str] = self.df["session_id"].astype(str).tolist()

        self._images: Optional[np.ndarray] = None
        if preload:
            self._images = self._preload_all(preload_workers)

    def _preload_all(self, max_workers: int) -> np.ndarray:
        n = len(self.paths)
        arr = np.empty((n, self.image_size, self.image_size), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, img in enumerate(
                pool.map(lambda p: _read_gray_image(p, self.image_size), self.paths)
            ):
                arr[idx] = img
        return arr

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self._images is not None:
            img = self._images[idx]
        else:
            img = _read_gray_image(self.paths[idx], self.image_size)
        tensor = torch.from_numpy(img.copy()).unsqueeze(0).float().div_(255.0)
        return tensor, int(self.labels[idx])
