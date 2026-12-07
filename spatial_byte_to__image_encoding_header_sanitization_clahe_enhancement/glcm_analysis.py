"""GLCM Haralick texture analysis for USTC-TFC2016 traffic images (CV Technique 1).

Computes 6 Haralick texture descriptors (contrast, dissimilarity, homogeneity,
energy, correlation, ASM) on both sanitized (pre-CLAHE) and CLAHE-enhanced
grayscale traffic images, then performs Benign vs. Malware statistical tests
(Mann-Whitney U, Cohen's d, median/IQR, mean/std) and per-class aggregations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

try:
    from skimage.feature import graycomatrix, graycoprops

    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "manifest.csv"

GLCM_FEATURES: List[str] = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
]

DEFAULT_LEVELS = 64
DEFAULT_DISTANCES = [1, 2]
DEFAULT_ANGLES = [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0]


def resolve_image_path(path_str: str, manifest_path: Path) -> Path:
    """Resolve an image path from manifest.csv robustly."""
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
    candidates = [
        SCRIPT_DIR / p,
        manifest_path.parent / p,
        manifest_path.parent.parent / p,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return p


def _quantize_image(img: np.ndarray, levels: int) -> np.ndarray:
    """Quantize uint8 [0, 255] image into [0, levels - 1]."""
    if levels == 256:
        return img.astype(np.uint8, copy=False)
    if levels == 64:
        return (img >> 2).astype(np.uint8)
    # General uniform quantization
    return np.clip((img.astype(np.uint16) * levels) // 256, 0, levels - 1).astype(np.uint8)


def _glcm_props_numpy(
    q_img: np.ndarray,
    levels: int,
    distances: List[int],
    angles: List[float],
) -> Dict[str, float]:
    """Fast vectorized NumPy GLCM implementation matching skimage's definitions.

    Computes symmetric, normalized GLCMs for each (distance, angle) pair,
    extracts all 6 Haralick properties, and averages across all pairs.
    """
    h, w = q_img.shape
    q_int = q_img.astype(np.int32)

    idx = np.arange(levels, dtype=np.float64)
    diff = idx[:, None] - idx[None, :]
    abs_diff = np.abs(diff)
    sq_diff = diff * diff
    homog_w = 1.0 / (1.0 + sq_diff)

    contrasts: List[float] = []
    dissims: List[float] = []
    homogs: List[float] = []
    asms: List[float] = []
    energies: List[float] = []
    corrs: List[float] = []

    for d in distances:
        for angle in angles:
            dr = int(round(math.sin(angle) * d))
            dc = int(round(math.cos(angle) * d))
            if dr == 0 and dc == 0:
                continue

            r0_start = max(0, -dr)
            r0_end = min(h, h - dr)
            c0_start = max(0, -dc)
            c0_end = min(w, w - dc)

            if r0_end <= r0_start or c0_end <= c0_start:
                continue

            a = q_int[r0_start:r0_end, c0_start:c0_end].ravel()
            b = q_int[r0_start + dr : r0_end + dr, c0_start + dc : c0_end + dc].ravel()

            # Symmetric co-occurrence counts
            flat_ab = a * levels + b
            flat_ba = b * levels + a
            counts = np.bincount(flat_ab, minlength=levels * levels) + np.bincount(
                flat_ba, minlength=levels * levels
            )
            total = counts.sum()
            if total == 0:
                continue

            P = counts.reshape(levels, levels).astype(np.float64) / float(total)

            contrast = float(np.sum(P * sq_diff))
            dissim = float(np.sum(P * abs_diff))
            homog = float(np.sum(P * homog_w))
            asm = float(np.sum(P * P))
            energy = math.sqrt(max(asm, 0.0))

            # Correlation (symmetric P => mu_i == mu_j, sigma_i == sigma_j)
            px = P.sum(axis=1)
            mu = float(np.sum(idx * px))
            var = float(np.sum(((idx - mu) ** 2) * px))
            if var > 1e-12:
                centered = idx - mu
                corr = float(np.sum(P * np.outer(centered, centered)) / var)
                corr = max(-1.0, min(1.0, corr))
            else:
                # Matches skimage convention for constant images
                corr = 1.0

            contrasts.append(contrast)
            dissims.append(dissim)
            homogs.append(homog)
            asms.append(asm)
            energies.append(energy)
            corrs.append(corr)

    if not contrasts:
        return {k: 0.0 for k in GLCM_FEATURES}

    return {
        "contrast": float(np.mean(contrasts)),
        "dissimilarity": float(np.mean(dissims)),
        "homogeneity": float(np.mean(homogs)),
        "energy": float(np.mean(energies)),
        "correlation": float(np.mean(corrs)),
        "ASM": float(np.mean(asms)),
    }


def _glcm_props_skimage(
    q_img: np.ndarray,
    levels: int,
    distances: List[int],
    angles: List[float],
) -> Dict[str, float]:
    """Compute GLCM Haralick features using scikit-image."""
    glcm = graycomatrix(
        q_img,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )
    out: Dict[str, float] = {}
    for feat in GLCM_FEATURES:
        vals = graycoprops(glcm, feat)
        val = float(np.nanmean(vals))
        if not math.isfinite(val):
            val = 1.0 if feat == "correlation" else 0.0
        out[feat] = val
    return out


def compute_glcm_features(
    img: np.ndarray,
    levels: int = DEFAULT_LEVELS,
    distances: Optional[List[int]] = None,
    angles: Optional[List[float]] = None,
    use_skimage: bool = HAS_SKIMAGE,
) -> Dict[str, float]:
    """Compute the 6 Haralick GLCM features for a single 2D uint8 grayscale image."""
    if distances is None:
        distances = DEFAULT_DISTANCES
    if angles is None:
        angles = DEFAULT_ANGLES

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    q_img = _quantize_image(img, levels)

    if use_skimage and HAS_SKIMAGE:
        return _glcm_props_skimage(q_img, levels, distances, angles)
    return _glcm_props_numpy(q_img, levels, distances, angles)


def _process_chunk(
    args: Tuple[List[Dict[str, str]], int, List[int], List[float], bool]
) -> List[Dict[str, object]]:
    """Worker function to compute GLCM features for a chunk of manifest rows."""
    rows, levels, distances, angles, use_skimage = args
    results: List[Dict[str, object]] = []

    for row in rows:
        for variant, path_key in (("sanitized", "sanitized_path"), ("clahe", "clahe_path")):
            img_path = row[path_key]
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Could not read grayscale image: {img_path}")
            feats = compute_glcm_features(
                img,
                levels=levels,
                distances=distances,
                angles=angles,
                use_skimage=use_skimage,
            )
            record: Dict[str, object] = {
                "session_id": row["session_id"],
                "binary_label": row["binary_label"],
                "class_name": row["class_name"],
                "split": row["split"],
                "variant": variant,
            }
            record.update(feats)
            results.append(record)
    return results


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d = (mean(a) - mean(b)) / pooled_std."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0
    v1 = float(np.var(a, ddof=1))
    v2 = float(np.var(b, ddof=1))
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / float(n1 + n2 - 2)
    if pooled_var <= 1e-18:
        return 0.0
    return float((float(np.mean(a)) - float(np.mean(b))) / math.sqrt(pooled_var))


def _dist_stats(arr: np.ndarray) -> Dict[str, float]:
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def build_summary(
    df: pd.DataFrame,
    levels: int,
    distances: List[int],
    angles: List[float],
    backend: str,
    max_per_class: Optional[int],
) -> Dict[str, object]:
    """Compute Benign vs. Malware statistical comparisons and per-class medians."""
    summary: Dict[str, object] = {
        "metadata": {
            "levels": levels,
            "distances": distances,
            "angles_rad": [round(a, 6) for a in angles],
            "backend": backend,
            "max_per_class": max_per_class,
            "features": GLCM_FEATURES,
            "cohens_d_convention": "(mean_malware - mean_benign) / pooled_std",
            "total_feature_rows": int(len(df)),
            "n_classes": int(df["class_name"].nunique()),
        },
        "comparisons": {},
        "per_class_medians": {},
    }

    for variant in ("sanitized", "clahe"):
        vdf = df[df["variant"] == variant]
        bdf = vdf[vdf["binary_label"] == "Benign"]
        mdf = vdf[vdf["binary_label"] == "Malware"]

        variant_comp: Dict[str, object] = {
            "n_benign": int(len(bdf)),
            "n_malware": int(len(mdf)),
            "features": {},
        }

        for feat in GLCM_FEATURES:
            b_vals = bdf[feat].to_numpy(dtype=np.float64)
            m_vals = mdf[feat].to_numpy(dtype=np.float64)

            if len(b_vals) > 0 and len(m_vals) > 0:
                u_stat, p_val = mannwhitneyu(m_vals, b_vals, alternative="two-sided")
                u_val = float(u_stat)
                p_float = float(p_val)
                d_val = _cohens_d(m_vals, b_vals)
            else:
                u_val, p_float, d_val = 0.0, 1.0, 0.0

            variant_comp["features"][feat] = {
                "benign": _dist_stats(b_vals),
                "malware": _dist_stats(m_vals),
                "mann_whitney_u": u_val,
                "p_value": p_float,
                "cohens_d": d_val,
            }

        summary["comparisons"][variant] = variant_comp

        # Per-class medians
        per_class: Dict[str, object] = {}
        for class_name, grp in vdf.groupby("class_name", sort=True):
            entry: Dict[str, object] = {
                "binary_label": str(grp["binary_label"].iloc[0]),
                "n": int(len(grp)),
            }
            for feat in GLCM_FEATURES:
                entry[feat] = float(grp[feat].median())
            per_class[str(class_name)] = entry
        summary["per_class_medians"][variant] = per_class

    return summary


def sample_manifest(
    manifest_df: pd.DataFrame, max_per_class: Optional[int], seed: int = 42
) -> pd.DataFrame:
    """Optionally subsample up to max_per_class rows per class deterministically."""
    if max_per_class is None or max_per_class <= 0:
        return manifest_df.reset_index(drop=True)

    parts = []
    for _, grp in manifest_df.groupby("class_name", sort=True):
        if len(grp) > max_per_class:
            parts.append(grp.sample(n=max_per_class, random_state=seed))
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def run_glcm_analysis(
    manifest_path: Path = DEFAULT_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_per_class: Optional[int] = 500,
    levels: int = DEFAULT_LEVELS,
    workers: int = 0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run full GLCM feature extraction and statistical summary."""
    t0 = time.perf_counter()
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    required_cols = {
        "session_id",
        "binary_label",
        "class_name",
        "split",
        "sanitized_path",
        "clahe_path",
    }
    missing = required_cols - set(manifest_df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    sampled_df = sample_manifest(manifest_df, max_per_class=max_per_class, seed=seed)

    records_in: List[Dict[str, str]] = []
    for row in sampled_df.itertuples(index=False):
        san_path = resolve_image_path(str(row.sanitized_path), manifest_path)
        cla_path = resolve_image_path(str(row.clahe_path), manifest_path)
        records_in.append(
            {
                "session_id": str(row.session_id),
                "binary_label": str(row.binary_label),
                "class_name": str(row.class_name),
                "split": str(row.split),
                "sanitized_path": str(san_path),
                "clahe_path": str(cla_path),
            }
        )

    use_skimage = HAS_SKIMAGE
    backend = "skimage" if use_skimage else "numpy_vectorized"
    n_workers = workers if workers > 0 else min(os.cpu_count() or 1, 8)
    if len(records_in) < 200:
        n_workers = 1

    print(
        f"[GLCM] Processing {len(records_in)} sessions ({len(records_in) * 2} images) "
        f"with levels={levels}, distances={DEFAULT_DISTANCES}, backend={backend}, workers={n_workers}"
    )

    if n_workers == 1:
        all_rows = _process_chunk(
            (records_in, levels, DEFAULT_DISTANCES, DEFAULT_ANGLES, use_skimage)
        )
    else:
        chunk_size = max(1, math.ceil(len(records_in) / (n_workers * 2)))
        chunks = [
            (
                records_in[i : i + chunk_size],
                levels,
                DEFAULT_DISTANCES,
                DEFAULT_ANGLES,
                use_skimage,
            )
            for i in range(0, len(records_in), chunk_size)
        ]
        all_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_process_chunk, chunks):
                all_rows.extend(res)

    features_df = pd.DataFrame(all_rows)

    # Sanity check: ensure strictly finite feature values
    feat_vals = features_df[GLCM_FEATURES].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(feat_vals)):
        raise ValueError("Non-finite GLCM feature values encountered!")

    output_dir.mkdir(parents=True, exist_ok=True)
    features_csv = output_dir / "glcm_features.csv"
    summary_json = output_dir / "glcm_summary.json"

    features_df.to_csv(features_csv, index=False)

    summary = build_summary(
        features_df,
        levels=levels,
        distances=DEFAULT_DISTANCES,
        angles=DEFAULT_ANGLES,
        backend=backend,
        max_per_class=max_per_class,
    )
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"[GLCM] Saved {features_csv} ({len(features_df)} rows) and {summary_json} in {elapsed:.2f}s")

    # Print concise comparison table
    for variant in ("sanitized", "clahe"):
        print(f"\n--- Benign vs. Malware GLCM ({variant}) ---")
        comp = summary["comparisons"][variant]["features"]
        for feat in GLCM_FEATURES:
            fstat = comp[feat]
            print(
                f"  {feat:14s} | Benign med={fstat['benign']['median']:.4f} "
                f"| Malware med={fstat['malware']['median']:.4f} "
                f"| d={fstat['cohens_d']:+.3f} | p={fstat['p_value']:.2e}"
            )

    return features_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute GLCM Haralick texture features and Benign vs. Malware statistics."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to outputs/manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for glcm_features.csv and glcm_summary.json",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=500,
        help="Max sessions per class to analyze (<=0 uses all sessions).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=DEFAULT_LEVELS,
        help="Number of gray levels for GLCM quantization (default: 64).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes (0 = auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic class subsampling.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_glcm_analysis(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        max_per_class=args.max_per_class if args.max_per_class > 0 else None,
        levels=args.levels,
        workers=args.workers,
        seed=args.seed,
    )
