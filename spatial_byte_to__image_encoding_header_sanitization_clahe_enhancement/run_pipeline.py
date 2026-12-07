"""End-to-end PCAP extraction, header sanitization, spatial byte-to-image encoding,
CLAHE enhancement, leakage-safe deduplication, stratified splitting, and manifest generation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement.extract_archives import (
    ClassPcapSource,
    prepare_dataset_pcaps,
)
from spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement.sanitize_and_encode import (
    apply_clahe,
    bytes_to_image,
    reconstruct_sessions_from_pcap,
)

logger = logging.getLogger(__name__)


@dataclass
class EncodedSession:
    """Deduplicated fixed-size session payload ready for sampling and image writing."""

    binary_label: str
    class_name: str
    sha256: str
    sanitized_padded: bytes
    orig_byte_len: int
    raw_padded: bytes | None = None


@dataclass
class ClassExtractionResult:
    """Per-class parsing and within-class deduplication result."""

    binary_label: str
    class_name: str
    total_sessions_raw: int
    sessions: list[EncodedSession]


def _pad_or_truncate(data: bytes, target_len: int) -> bytes:
    if len(data) >= target_len:
        return data[:target_len]
    return data + b"\x00" * (target_len - len(data))


def _extract_class_sessions(
    binary_label: str,
    class_name: str,
    pcap_paths: tuple[str, ...],
    image_size: int,
    save_raw: bool,
) -> ClassExtractionResult:
    """Worker function: parse all PCAPs for one class and deduplicate within-class."""
    target_len = image_size * image_size
    seen_hashes: set[str] = set()
    unique_sessions: list[EncodedSession] = []
    total_raw = 0

    for pcap_str in pcap_paths:
        records = reconstruct_sessions_from_pcap(
            pcap_str, target_bytes=target_len, keep_raw=save_raw
        )
        total_raw += len(records)
        for rec in records:
            padded = _pad_or_truncate(rec.sanitized_bytes, target_len)
            digest = hashlib.sha256(padded).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            raw_padded = (
                _pad_or_truncate(rec.raw_bytes, target_len)
                if (save_raw and rec.raw_bytes is not None)
                else None
            )
            unique_sessions.append(
                EncodedSession(
                    binary_label=binary_label,
                    class_name=class_name,
                    sha256=digest,
                    sanitized_padded=padded,
                    orig_byte_len=rec.orig_byte_len,
                    raw_padded=raw_padded,
                )
            )

    return ClassExtractionResult(
        binary_label=binary_label,
        class_name=class_name,
        total_sessions_raw=total_raw,
        sessions=unique_sessions,
    )


def _assign_splits(
    n_items: int,
    ratios: tuple[float, float, float] = config.DEFAULT_SPLIT_RATIOS,
    rng: np.random.Generator | None = None,
) -> list[str]:
    """Return a shuffled list of 'train'/'val'/'test' split labels of length n_items."""
    if n_items == 0:
        return []
    if n_items == 1:
        return ["train"]
    if n_items == 2:
        return ["train", "test"]

    train_r, val_r, _ = ratios
    n_train = max(1, int(round(n_items * train_r)))
    n_val = max(1, int(round(n_items * val_r)))
    if n_train + n_val >= n_items:
        n_train = max(1, n_items - 2)
        n_val = 1
    n_test = n_items - n_train - n_val

    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    if rng is not None:
        perm = rng.permutation(n_items)
        labels = [labels[int(i)] for i in perm]
    return labels


def _write_class_images(
    binary_label: str,
    class_name: str,
    sessions: list[EncodedSession],
    splits: list[str],
    output_dir: Path,
    image_size: int,
    clahe_clip_limit: float,
    clahe_tile_grid: tuple[int, int],
    save_raw: bool,
) -> list[dict[str, object]]:
    """Render and write PNGs for a single class and return manifest rows."""
    san_dir = output_dir / "images" / "sanitized" / binary_label / class_name
    clahe_dir = output_dir / "images" / "clahe" / binary_label / class_name
    san_dir.mkdir(parents=True, exist_ok=True)
    clahe_dir.mkdir(parents=True, exist_ok=True)

    raw_dir: Path | None = None
    if save_raw:
        raw_dir = output_dir / "images" / "raw" / binary_label / class_name
        raw_dir.mkdir(parents=True, exist_ok=True)

    clahe = cv2.createCLAHE(
        clipLimit=float(clahe_clip_limit),
        tileGridSize=(int(clahe_tile_grid[0]), int(clahe_tile_grid[1])),
    )

    rows: list[dict[str, object]] = []
    for idx, (sess, split_name) in enumerate(zip(sessions, splits), start=1):
        session_id = f"{binary_label}_{class_name}_{idx:06d}"
        san_img = bytes_to_image(sess.sanitized_padded, image_size=image_size)
        clahe_img = clahe.apply(san_img)

        san_path = san_dir / f"{session_id}.png"
        clahe_path = clahe_dir / f"{session_id}.png"

        if not cv2.imwrite(str(san_path), san_img):
            raise OSError(f"Failed to write sanitized PNG: {san_path}")
        if not cv2.imwrite(str(clahe_path), clahe_img):
            raise OSError(f"Failed to write CLAHE PNG: {clahe_path}")

        raw_path_str = ""
        if save_raw and raw_dir is not None and sess.raw_padded is not None:
            raw_img = bytes_to_image(sess.raw_padded, image_size=image_size)
            raw_path = raw_dir / f"{session_id}.png"
            if not cv2.imwrite(str(raw_path), raw_img):
                raise OSError(f"Failed to write raw PNG: {raw_path}")
            raw_path_str = raw_path.resolve().as_posix()

        nonzero_ratio = round(float(np.count_nonzero(san_img)) / float(san_img.size), 6)

        rows.append(
            {
                "session_id": session_id,
                "binary_label": binary_label,
                "class_name": class_name,
                "split": split_name,
                "sanitized_path": san_path.resolve().as_posix(),
                "clahe_path": clahe_path.resolve().as_posix(),
                "raw_path": raw_path_str,
                "sha256": sess.sha256,
                "orig_byte_len": sess.orig_byte_len,
                "nonzero_ratio": nonzero_ratio,
                "image_size": image_size,
            }
        )
    return rows


def run_pipeline(
    dataset_root: Path = config.DATASET_ROOT,
    extracted_dir: Path = config.EXTRACTED_PCAPS_DIR,
    output_dir: Path = config.OUTPUTS_DIR,
    image_size: int = config.DEFAULT_IMAGE_SIZE,
    clahe_clip_limit: float = config.DEFAULT_CLAHE_CLIP_LIMIT,
    clahe_tile_grid: tuple[int, int] = config.DEFAULT_CLAHE_TILE_GRID_SIZE,
    max_sessions_per_class: int | None = config.DEFAULT_MAX_SESSIONS_PER_CLASS,
    seed: int = config.DEFAULT_SEED,
    save_raw: bool = False,
    workers: int | None = None,
    force_extract: bool = False,
) -> Path:
    """Execute the full CV Technique 1 PCAP -> Traffic Image pipeline."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract .7z archives non-destructively & discover all 20 classes
    sources: list[ClassPcapSource] = prepare_dataset_pcaps(
        dataset_root=dataset_root,
        extracted_dir=extracted_dir,
        force=force_extract,
    )
    if not sources:
        raise RuntimeError(f"No PCAP sources discovered under {dataset_root}")

    n_workers = workers if workers and workers > 0 else min(8, os.cpu_count() or 4)
    logger.info(
        "Parsing %d classes with %d worker(s) (image_size=%dx%d, max_per_class=%s)...",
        len(sources),
        n_workers,
        image_size,
        image_size,
        max_sessions_per_class if max_sessions_per_class else "ALL",
    )

    # 2. Parse PCAPs & reconstruct deduplicated sessions per class in parallel
    results_map: dict[tuple[str, str], ClassExtractionResult] = {}
    if n_workers == 1:
        for src in sources:
            res = _extract_class_sessions(
                src.binary_label,
                src.class_name,
                tuple(str(p) for p in src.pcap_paths),
                image_size,
                save_raw,
            )
            results_map[(src.binary_label, src.class_name)] = res
            logger.info(
                "  Parsed %s/%s: %d raw -> %d unique sessions",
                res.binary_label,
                res.class_name,
                res.total_sessions_raw,
                len(res.sessions),
            )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_src = {
                pool.submit(
                    _extract_class_sessions,
                    src.binary_label,
                    src.class_name,
                    tuple(str(p) for p in src.pcap_paths),
                    image_size,
                    save_raw,
                ): src
                for src in sources
            }
            for fut in as_completed(future_to_src):
                res = fut.result()
                results_map[(res.binary_label, res.class_name)] = res
                logger.info(
                    "  Parsed %s/%s: %d raw -> %d unique sessions",
                    res.binary_label,
                    res.class_name,
                    res.total_sessions_raw,
                    len(res.sessions),
                )

    # 3. Global cross-class SHA-256 deduplication in deterministic sorted order
    global_seen: set[str] = set()
    cross_class_dups = 0
    ordered_keys = [(s.binary_label, s.class_name) for s in sources]

    prepared_classes: list[tuple[str, str, list[EncodedSession], list[str]]] = []
    cap = max_sessions_per_class if (max_sessions_per_class and max_sessions_per_class > 0) else None

    for class_idx, key in enumerate(ordered_keys):
        res = results_map[key]
        deduped: list[EncodedSession] = []
        for sess in res.sessions:
            if sess.sha256 in global_seen:
                cross_class_dups += 1
                continue
            global_seen.add(sess.sha256)
            deduped.append(sess)

        # Deterministic sampling if over cap
        rng = np.random.default_rng(seed + class_idx * 1009)
        if cap is not None and len(deduped) > cap:
            chosen_idx = np.sort(rng.choice(len(deduped), size=cap, replace=False))
            deduped = [deduped[int(i)] for i in chosen_idx]

        splits = _assign_splits(len(deduped), config.DEFAULT_SPLIT_RATIOS, rng=rng)
        prepared_classes.append((res.binary_label, res.class_name, deduped, splits))

    if cross_class_dups > 0:
        logger.info(
            "Removed %d cross-class duplicate SHA-256 sessions to guarantee zero split leakage.",
            cross_class_dups,
        )

    # 4. Write PNG images (sanitized + CLAHE [+ optional raw]) in parallel threads
    logger.info("Writing PNG images to %s ...", output_dir / "images")
    manifest_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, n_workers))) as tpool:
        futures = [
            tpool.submit(
                _write_class_images,
                binary_label,
                class_name,
                sessions,
                splits,
                output_dir,
                image_size,
                clahe_clip_limit,
                clahe_tile_grid,
                save_raw,
            )
            for (binary_label, class_name, sessions, splits) in prepared_classes
        ]
        for fut in futures:
            manifest_rows.extend(fut.result())

    # 5. Write manifest.csv
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=config.MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Pipeline complete in %.1fs: %d total sessions across %d classes -> %s",
        elapsed,
        len(manifest_rows),
        len(prepared_classes),
        manifest_path,
    )
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CV Technique 1 PCAP-to-Traffic-Image pipeline."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=config.DATASET_ROOT,
        help="Read-only USTC-TFC2016 dataset root.",
    )
    parser.add_argument(
        "--extracted-dir",
        type=Path,
        default=config.EXTRACTED_PCAPS_DIR,
        help="Directory for extracted .7z PCAPs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUTS_DIR,
        help="Output root for images/ and manifest.csv.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=config.DEFAULT_IMAGE_SIZE,
        help="Square output image size in pixels (default: 64 -> 4096 bytes; e.g. 128 -> 16384 bytes).",
    )
    parser.add_argument(
        "--clahe-clip-limit",
        type=float,
        default=config.DEFAULT_CLAHE_CLIP_LIMIT,
        help="OpenCV CLAHE clipLimit (default: 2.0).",
    )
    parser.add_argument(
        "--clahe-tile-grid",
        type=int,
        default=config.DEFAULT_CLAHE_TILE_GRID_SIZE[0],
        help="OpenCV CLAHE square tileGridSize dimension N -> (N, N) (default: 8).",
    )
    parser.add_argument(
        "--max-sessions-per-class",
        type=int,
        default=config.DEFAULT_MAX_SESSIONS_PER_CLASS,
        help="Maximum unique sessions per class (default: 2000; 0 = unlimited).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="Random seed for deterministic sampling and splitting (default: 42).",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Also save unsanitized raw packet images under outputs/images/raw/ for ablation.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of .7z archives.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    run_pipeline(
        dataset_root=args.dataset_root,
        extracted_dir=args.extracted_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid=(args.clahe_tile_grid, args.clahe_tile_grid),
        max_sessions_per_class=args.max_sessions_per_class,
        seed=args.seed,
        save_raw=args.save_raw,
        workers=args.workers,
        force_extract=args.force_extract,
    )


if __name__ == "__main__":
    main()
