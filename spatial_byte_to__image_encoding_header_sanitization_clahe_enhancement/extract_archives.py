"""Non-destructive extraction of USTC-TFC2016 .7z archives and PCAP discovery."""

from __future__ import annotations

import argparse
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import py7zr

import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

logger = logging.getLogger(__name__)

PCAP_SUFFIXES = {".pcap", ".pcapng"}
ARCHIVE_SUFFIXES = {".7z"}


@dataclass(frozen=True)
class ClassPcapSource:
    """Resolved PCAP source files for a single traffic class."""

    binary_label: str
    class_name: str
    pcap_paths: tuple[Path, ...]


def _find_pcaps(directory: Path) -> list[Path]:
    """Return sorted list of .pcap/.pcapng files under directory."""
    if not directory.exists():
        return []
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in PCAP_SUFFIXES
    )


def _extract_7z_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract a .7z archive into target_dir using py7zr with bsdtar fallback."""
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=target_dir)
        return
    except Exception as exc:
        logger.warning(
            "py7zr failed on %s (%s); attempting fallback via tar.exe",
            archive_path.name,
            exc,
        )

    result = subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(target_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to extract {archive_path} with both py7zr and tar: {result.stderr.strip()}"
        )


def prepare_dataset_pcaps(
    dataset_root: Path = config.DATASET_ROOT,
    extracted_dir: Path = config.EXTRACTED_PCAPS_DIR,
    binary_labels: Iterable[str] = config.BINARY_LABELS,
    force: bool = False,
) -> list[ClassPcapSource]:
    """Extract all .7z archives non-destructively and discover all class PCAPs.

    Uncompressed .pcap/.pcapng files in `dataset_root` are referenced read-only
    without copying or modifying anything inside `dataset_root`.
    `.7z` archives are extracted into `extracted_dir/{binary_label}/{class_name}/`.
    """
    dataset_root = Path(dataset_root)
    extracted_dir = Path(extracted_dir)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    sources: list[ClassPcapSource] = []

    for label in binary_labels:
        label_dir = dataset_root / label
        if not label_dir.is_dir():
            logger.warning("Label directory missing: %s", label_dir)
            continue

        for entry in sorted(label_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue

            suffix = entry.suffix.lower()
            class_name = entry.stem

            if suffix in PCAP_SUFFIXES:
                sources.append(
                    ClassPcapSource(
                        binary_label=label,
                        class_name=class_name,
                        pcap_paths=(entry,),
                    )
                )
            elif suffix in ARCHIVE_SUFFIXES:
                target_dir = extracted_dir / label / class_name
                marker = target_dir / ".extracted_ok"
                existing_pcaps = _find_pcaps(target_dir)

                if force or not (marker.exists() and existing_pcaps):
                    logger.info(
                        "Extracting %s/%s -> %s", label, entry.name, target_dir
                    )
                    _extract_7z_archive(entry, target_dir)
                    existing_pcaps = _find_pcaps(target_dir)
                    if not existing_pcaps:
                        raise RuntimeError(
                            f"Archive {entry} extracted no .pcap/.pcapng files into {target_dir}"
                        )
                    marker.write_text("ok\n", encoding="utf-8")
                else:
                    logger.info(
                        "Using already-extracted %s/%s (%d pcap files)",
                        label,
                        class_name,
                        len(existing_pcaps),
                    )

                sources.append(
                    ClassPcapSource(
                        binary_label=label,
                        class_name=class_name,
                        pcap_paths=tuple(existing_pcaps),
                    )
                )

    sources.sort(key=lambda s: (s.binary_label, s.class_name.lower()))
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract USTC-TFC2016 .7z archives non-destructively."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=config.DATASET_ROOT,
        help="Path to read-only USTC-TFC2016 dataset directory.",
    )
    parser.add_argument(
        "--extracted-dir",
        type=Path,
        default=config.EXTRACTED_PCAPS_DIR,
        help="Destination directory for extracted .7z archives.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract archives even if already extracted.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    sources = prepare_dataset_pcaps(
        dataset_root=args.dataset_root,
        extracted_dir=args.extracted_dir,
        force=args.force,
    )
    print(f"Prepared {len(sources)} classes:")
    for src in sources:
        print(
            f"  {src.binary_label}/{src.class_name}: {len(src.pcap_paths)} pcap file(s)"
        )


if __name__ == "__main__":
    main()
