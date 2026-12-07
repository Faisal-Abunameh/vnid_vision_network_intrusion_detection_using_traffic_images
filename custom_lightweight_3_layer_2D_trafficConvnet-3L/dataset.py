"""Dataset split verification, export, and PyTorch Dataset for VNID traffic images."""

from __future__ import annotations

import json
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
DEFAULT_MANIFEST_PATH: Path = (
    PROJECT_ROOT
    / "spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement"
    / "outputs"
    / "manifest.csv"
)
DEFAULT_SPLITS_DIR: Path = PACKAGE_DIR / "outputs" / "splits"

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


def export_splits(
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    splits_dir: Union[str, Path] = DEFAULT_SPLITS_DIR,
) -> Dict[str, object]:
    """Verify zero cross-split SHA-256 leakage and export train/val/test CSVs.

    Writes:
        - ``<splits_dir>/train.csv``
        - ``<splits_dir>/val.csv``
        - ``<splits_dir>/test.csv``
        - ``<splits_dir>/split_summary.json``
    """
    manifest_path = Path(manifest_path)
    splits_dir = Path(splits_dir)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")

    df = pd.read_csv(manifest_path)
    required_cols = {
        "session_id",
        "binary_label",
        "class_name",
        "split",
        "sanitized_path",
        "clahe_path",
        "sha256",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    split_dfs: Dict[str, pd.DataFrame] = {}
    sha_sets: Dict[str, set] = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        if len(sub) == 0:
            raise ValueError(f"Split '{split_name}' has 0 rows in manifest.")
        split_dfs[split_name] = sub
        sha_sets[split_name] = set(sub["sha256"].astype(str).tolist())

    overlap_train_val = len(sha_sets["train"] & sha_sets["val"])
    overlap_train_test = len(sha_sets["train"] & sha_sets["test"])
    overlap_val_test = len(sha_sets["val"] & sha_sets["test"])
    assert overlap_train_val == 0, f"SHA-256 leakage between train and val: {overlap_train_val}"
    assert overlap_train_test == 0, f"SHA-256 leakage between train and test: {overlap_train_test}"
    assert overlap_val_test == 0, f"SHA-256 leakage between val and test: {overlap_val_test}"

    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name, sub in split_dfs.items():
        sub.to_csv(splits_dir / f"{split_name}.csv", index=False)

    class_names = sorted(df["class_name"].unique().tolist())
    split_counts = {k: int(len(v)) for k, v in split_dfs.items()}
    binary_counts_per_split = {
        split_name: {
            lbl: int((sub["binary_label"] == lbl).sum()) for lbl in BINARY_CLASSES
        }
        for split_name, sub in split_dfs.items()
    }
    class_counts_per_split = {
        split_name: {
            cls: int((sub["class_name"] == cls).sum()) for cls in class_names
        }
        for split_name, sub in split_dfs.items()
    }

    summary: Dict[str, object] = {
        "manifest_path": str(manifest_path.as_posix()),
        "total_sessions": int(len(df)),
        "split_counts": split_counts,
        "split_ratios": {
            k: round(len(v) / len(df), 6) for k, v in split_dfs.items()
        },
        "sha256_overlap": {
            "train_val": overlap_train_val,
            "train_test": overlap_train_test,
            "val_test": overlap_val_test,
        },
        "num_classes": len(class_names),
        "class_names": class_names,
        "binary_classes": list(BINARY_CLASSES),
        "binary_counts_per_split": binary_counts_per_split,
        "class_counts_per_split": class_counts_per_split,
    }

    with open(splits_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def load_split_df(
    split_name: str,
    splits_dir: Union[str, Path] = DEFAULT_SPLITS_DIR,
) -> pd.DataFrame:
    """Load an exported split CSV ('train', 'val', or 'test')."""
    csv_path = Path(splits_dir) / f"{split_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split CSV not found at {csv_path}. Run export_splits() first."
        )
    return pd.read_csv(csv_path)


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
        - Optional RAM preloading of uint8 arrays (28k x 64 x 64 ~= 114 MB) for
          zero-I/O training epochs.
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
