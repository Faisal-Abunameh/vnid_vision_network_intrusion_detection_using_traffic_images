"""Central configuration for CV Technique 1 (VNID Traffic Image Pipeline)."""

from pathlib import Path

# Root paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent
TECHNIQUE1_DIR: Path = (
    PROJECT_ROOT
    / "spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement"
)

# Read-only source dataset (never modify files inside DeepTraffic)
DATASET_ROOT: Path = Path(
    r"E:\Programming\DeepTraffic\1.malware_traffic_classification\1.DataSet(USTC-TFC2016)"
)

# Working & output directories
DATA_DIR: Path = TECHNIQUE1_DIR / "data"
EXTRACTED_PCAPS_DIR: Path = DATA_DIR / "extracted_pcaps"

OUTPUTS_DIR: Path = TECHNIQUE1_DIR / "outputs"
IMAGES_DIR: Path = OUTPUTS_DIR / "images"
SANITIZED_IMAGES_DIR: Path = IMAGES_DIR / "sanitized"
CLAHE_IMAGES_DIR: Path = IMAGES_DIR / "clahe"
RAW_IMAGES_DIR: Path = IMAGES_DIR / "raw"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
MANIFEST_PATH: Path = OUTPUTS_DIR / "manifest.csv"

# Dataset labels
BINARY_LABELS: tuple[str, str] = ("Benign", "Malware")

# Encoding & CLAHE defaults
DEFAULT_IMAGE_SIZE: int = 64
DEFAULT_CLAHE_CLIP_LIMIT: float = 2.0
DEFAULT_CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)

# Sampling & split defaults
DEFAULT_MAX_SESSIONS_PER_CLASS: int = 2000
DEFAULT_SEED: int = 42
DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

# Manifest schema
MANIFEST_COLUMNS: list[str] = [
    "session_id",
    "binary_label",
    "class_name",
    "split",
    "sanitized_path",
    "clahe_path",
    "raw_path",
    "sha256",
    "orig_byte_len",
    "nonzero_ratio",
    "image_size",
]
