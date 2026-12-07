"""Publication-ready visual comparisons for USTC-TFC2016 traffic images & GLCM features.

Generates 4 high-DPI (250 DPI) figures in outputs/figures/:
  1. benign_vs_malware_grid.png
  2. intensity_histograms.png
  3. glcm_benign_vs_malware_distributions.png
  4. per_class_glcm_heatmap.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "manifest.csv"
DEFAULT_GLCM_CSV = DEFAULT_OUTPUT_DIR / "glcm_features.csv"
DEFAULT_GLCM_JSON = DEFAULT_OUTPUT_DIR / "glcm_summary.json"
DEFAULT_FIG_DIR = DEFAULT_OUTPUT_DIR / "figures"

GLCM_FEATURES: List[str] = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
]

FEATURE_LABELS: Dict[str, str] = {
    "contrast": "Contrast",
    "dissimilarity": "Dissimilarity",
    "homogeneity": "Homogeneity",
    "energy": "Energy",
    "correlation": "Correlation",
    "ASM": "ASM",
}

COLOR_BENIGN = "#2563EB"
COLOR_MALWARE = "#DC2626"
COLOR_BG = "#FFFFFF"
COLOR_TEXT = "#111827"
COLOR_MUTED = "#4B5563"
COLOR_GRID = "#E5E7EB"

DPI = 250


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "font.family": "DejaVu Sans",
            "text.color": COLOR_TEXT,
            "axes.labelcolor": COLOR_TEXT,
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
        }
    )


def resolve_image_path(path_str: str, manifest_path: Path) -> Path:
    """Resolve an image path from manifest.csv robustly."""
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
    for cand in (SCRIPT_DIR / p, manifest_path.parent / p, manifest_path.parent.parent / p):
        if cand.exists():
            return cand
    return p


def _pick_representative_row(class_df: pd.DataFrame) -> pd.Series:
    """Pick a representative session near the class median nonzero_ratio."""
    if "nonzero_ratio" in class_df.columns and class_df["nonzero_ratio"].notna().any():
        non_trivial = class_df[class_df["nonzero_ratio"] >= 0.05]
        pool = non_trivial if len(non_trivial) > 0 else class_df
        med = float(pool["nonzero_ratio"].median())
        idx = (pool["nonzero_ratio"] - med).abs().idxmin()
        return pool.loc[idx]
    return class_df.iloc[len(class_df) // 2]


def _select_classes(classes: List[str], n: int = 5) -> List[str]:
    classes = sorted(classes)
    if len(classes) <= n:
        return classes
    indices = np.linspace(0, len(classes) - 1, n, dtype=int)
    return [classes[i] for i in indices]


def plot_benign_vs_malware_grid(
    manifest_df: pd.DataFrame, manifest_path: Path, out_path: Path
) -> None:
    """Figure 1: Side-by-side Benign vs. Malware grid (Sanitized vs. CLAHE)."""
    benign_classes = _select_classes(
        manifest_df.loc[manifest_df["binary_label"] == "Benign", "class_name"].unique().tolist(),
        n=5,
    )
    malware_classes = _select_classes(
        manifest_df.loc[manifest_df["binary_label"] == "Malware", "class_name"].unique().tolist(),
        n=5,
    )
    n_rows = max(len(benign_classes), len(malware_classes))

    fig = plt.figure(figsize=(11.2, 2.25 * n_rows + 1.5), dpi=DPI)
    gs = gridspec.GridSpec(
        n_rows,
        5,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.22, 1.0, 1.0],
        wspace=0.14,
        hspace=0.38,
        left=0.06,
        right=0.96,
        top=0.86,
        bottom=0.04,
    )

    fig.suptitle(
        "Representative Traffic Images: Benign vs. Malware (Sanitized vs. CLAHE)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
        color=COLOR_TEXT,
    )

    # Group headers
    fig.text(
        0.27,
        0.915,
        "BENIGN TRAFFIC",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=COLOR_BENIGN,
    )
    fig.text(
        0.75,
        0.915,
        "MALWARE TRAFFIC",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=COLOR_MALWARE,
    )

    # Vertical divider between Benign and Malware halves
    divider = plt.Line2D(
        [0.51, 0.51],
        [0.04, 0.92],
        transform=fig.transFigure,
        color="#D1D5DB",
        linewidth=1.3,
        linestyle="--",
    )
    fig.add_artist(divider)

    col_headers = {
        0: "Sanitized (Pre-CLAHE)",
        1: "CLAHE Enhanced",
        3: "Sanitized (Pre-CLAHE)",
        4: "CLAHE Enhanced",
    }

    for row_idx in range(n_rows):
        for side, class_list, col_pair, accent in (
            ("Benign", benign_classes, (0, 1), COLOR_BENIGN),
            ("Malware", malware_classes, (3, 4), COLOR_MALWARE),
        ):
            if row_idx >= len(class_list):
                continue
            cls_name = class_list[row_idx]
            cls_df = manifest_df[
                (manifest_df["binary_label"] == side) & (manifest_df["class_name"] == cls_name)
            ]
            sample = _pick_representative_row(cls_df)

            san_img = cv2.imread(
                str(resolve_image_path(str(sample["sanitized_path"]), manifest_path)),
                cv2.IMREAD_GRAYSCALE,
            )
            cla_img = cv2.imread(
                str(resolve_image_path(str(sample["clahe_path"]), manifest_path)),
                cv2.IMREAD_GRAYSCALE,
            )

            for c_idx, img in zip(col_pair, (san_img, cla_img)):
                ax = fig.add_subplot(gs[row_idx, c_idx])
                ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor(accent)
                    spine.set_linewidth(1.1)

                if row_idx == 0:
                    ax.set_title(
                        col_headers[c_idx],
                        fontsize=10,
                        fontweight="bold",
                        pad=18,
                        color=COLOR_TEXT,
                    )

                if c_idx in (0, 3):
                    nz_pct = float(np.mean(img > 0) * 100.0)
                    ax.set_ylabel(
                        f"{cls_name}\n({nz_pct:.0f}% nz)",
                        fontsize=9.2,
                        fontweight="bold",
                        color=accent,
                        labelpad=6,
                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_intensity_histograms(
    manifest_df: pd.DataFrame,
    manifest_path: Path,
    out_path: Path,
    max_per_class: int = 200,
    seed: int = 42,
) -> None:
    """Figure 2: Aggregate pixel intensity distributions before & after CLAHE."""
    parts = []
    for _, grp in manifest_df.groupby("class_name", sort=True):
        if len(grp) > max_per_class:
            parts.append(grp.sample(n=max_per_class, random_state=seed))
        else:
            parts.append(grp)
    sample_df = pd.concat(parts, ignore_index=True)

    counts: Dict[Tuple[str, str], np.ndarray] = {
        (v, lbl): np.zeros(256, dtype=np.int64)
        for v in ("sanitized", "clahe")
        for lbl in ("Benign", "Malware")
    }
    total_pixels: Dict[str, int] = {"Benign": 0, "Malware": 0}
    zero_pixels: Dict[str, int] = {"Benign": 0, "Malware": 0}

    for row in sample_df.itertuples(index=False):
        lbl = str(row.binary_label)
        san_img = cv2.imread(
            str(resolve_image_path(str(row.sanitized_path), manifest_path)),
            cv2.IMREAD_GRAYSCALE,
        )
        cla_img = cv2.imread(
            str(resolve_image_path(str(row.clahe_path), manifest_path)),
            cv2.IMREAD_GRAYSCALE,
        )
        if san_img is None or cla_img is None:
            continue
        mask = san_img > 0
        total_pixels[lbl] += int(san_img.size)
        zero_pixels[lbl] += int(san_img.size - np.count_nonzero(mask))
        counts[("sanitized", lbl)] += np.bincount(san_img[mask], minlength=256)
        counts[("clahe", lbl)] += np.bincount(cla_img[mask], minlength=256)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=DPI, sharey=False)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.14, wspace=0.22)

    fig.suptitle(
        "Active Payload Pixel Intensity Distributions (Zero-Padding Masked): Benign vs. Malware",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )

    x_vals = np.arange(0, 256)
    panel_meta = [
        ("sanitized", "Pre-CLAHE (Sanitized Payload Bytes)", 1),
        ("clahe", "Post-CLAHE (Contrast-Enhanced Payload Bytes)", 0),
    ]

    for ax, (variant, title, start_bin) in zip(axes, panel_meta):
        info_lines = []
        max_y = 0.0
        x_slice = x_vals[start_bin:]
        for lbl, color in (("Benign", COLOR_BENIGN), ("Malware", COLOR_MALWARE)):
            hist = counts[(variant, lbl)][start_bin:].astype(np.float64)
            nz_sum = float(hist.sum())
            density = (hist / nz_sum * 100.0) if nz_sum > 0 else hist
            mean_val = float(np.sum(x_slice * hist) / nz_sum) if nz_sum > 0 else 0.0
            zero_frac = (
                float(zero_pixels[lbl]) / float(total_pixels[lbl]) * 100.0
                if total_pixels[lbl] > 0
                else 0.0
            )
            max_y = max(max_y, float(np.max(density)) if len(density) else 0.0)

            ax.fill_between(x_slice, density, color=color, alpha=0.18, step="mid")
            ax.plot(x_slice, density, color=color, linewidth=1.5, label=lbl)
            info_lines.append(f"{lbl:7s}: zero-pad {zero_frac:4.1f}% | mean {mean_val:5.1f}")

        ax.set_title(title, pad=10)
        ax.set_xlabel("Pixel Intensity (Active Payload Region)")
        ax.set_ylabel("Payload Pixel Share (% per intensity level)")
        ax.set_xlim(start_bin, 255)
        ax.set_ylim(0, max(max_y * 1.28, 0.5))
        ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D1D5DB")

        ax.text(
            0.03,
            0.96,
            "\n".join(info_lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.95),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _format_p(p: float) -> str:
    if p == 0.0 or p < 1e-300:
        return "p < 1e-300"
    if p < 1e-3:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


def plot_glcm_distributions(
    glcm_df: pd.DataFrame, summary: Dict[str, object], out_path: Path
) -> None:
    """Figure 3: 6-panel violin + boxplot comparing Benign vs. Malware GLCM (post-CLAHE)."""
    clahe_df = glcm_df[glcm_df["variant"] == "clahe"]
    comp = summary["comparisons"]["clahe"]["features"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), dpi=DPI)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.08, wspace=0.25, hspace=0.34)

    n_b = summary["comparisons"]["clahe"]["n_benign"]
    n_m = summary["comparisons"]["clahe"]["n_malware"]
    fig.suptitle(
        f"GLCM Haralick Texture Distributions (Post-CLAHE): Benign (n={n_b:,}) vs. Malware (n={n_m:,})",
        fontsize=14,
        fontweight="bold",
        y=0.955,
    )

    for ax, feat in zip(axes.ravel(), GLCM_FEATURES):
        b_vals = clahe_df.loc[clahe_df["binary_label"] == "Benign", feat].to_numpy(dtype=np.float64)
        m_vals = clahe_df.loc[clahe_df["binary_label"] == "Malware", feat].to_numpy(dtype=np.float64)

        all_vals = np.concatenate([b_vals, m_vals])
        lo, hi = np.percentile(all_vals, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(hi - lo, 1e-6)

        # Clip solely for violin KDE stability so rare extreme tails don't flatten the violin
        b_clip = np.clip(b_vals, lo, hi)
        m_clip = np.clip(m_vals, lo, hi)

        vp = ax.violinplot(
            [b_clip, m_clip],
            positions=[1, 2],
            widths=0.62,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body, color in zip(vp["bodies"], (COLOR_BENIGN, COLOR_MALWARE)):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.28)
            body.set_linewidth(1.1)

        bp = ax.boxplot(
            [b_vals, m_vals],
            positions=[1, 2],
            widths=0.18,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#FFFFFF", linewidth=2.0),
            whiskerprops=dict(color=COLOR_MUTED, linewidth=1.2),
            capprops=dict(color=COLOR_MUTED, linewidth=1.2),
        )
        for box, color in zip(bp["boxes"], (COLOR_BENIGN, COLOR_MALWARE)):
            box.set_facecolor(color)
            box.set_edgecolor(COLOR_TEXT)
            box.set_alpha(0.85)
            box.set_linewidth(0.9)

        fstat = comp[feat]
        p_str = _format_p(float(fstat["p_value"]))
        d_val = float(fstat["cohens_d"])
        badge = f"Mann-Whitney {p_str}  |  Cohen's d = {d_val:+.2f}"

        whisker_top = max(float(np.max(w.get_ydata())) for w in bp["whiskers"])
        whisker_bot = min(float(np.min(w.get_ydata())) for w in bp["whiskers"])
        top_ref = max(hi, whisker_top)
        bot_ref = min(lo, whisker_bot)
        span_ref = max(top_ref - bot_ref, 1e-6)

        y_min = bot_ref - 0.07 * span_ref
        if feat in ("contrast", "dissimilarity", "homogeneity", "energy", "ASM"):
            y_min = max(0.0, y_min)
        y_max = top_ref + 0.24 * span_ref
        ax.set_ylim(y_min, y_max)

        ax.text(
            0.5,
            0.94,
            badge,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color=COLOR_TEXT,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F3F4F6", edgecolor="#D1D5DB"),
        )

        ax.set_title(FEATURE_LABELS[feat], pad=8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Benign", "Malware"], fontweight="bold")
        ax.get_xticklabels()[0].set_color(COLOR_BENIGN)
        ax.get_xticklabels()[1].set_color(COLOR_MALWARE)
        ax.grid(True, axis="y", color=COLOR_GRID, linestyle="--", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_per_class_heatmap(summary: Dict[str, object], out_path: Path) -> None:
    """Figure 4: 20-class z-scored GLCM texture signature heatmap grouped by Benign vs. Malware."""
    per_class = summary["per_class_medians"]["clahe"]

    benign_names = sorted(
        [c for c, info in per_class.items() if info["binary_label"] == "Benign"]
    )
    malware_names = sorted(
        [c for c, info in per_class.items() if info["binary_label"] == "Malware"]
    )
    ordered_classes = benign_names + malware_names
    n_benign = len(benign_names)
    n_total = len(ordered_classes)

    mat = np.zeros((n_total, len(GLCM_FEATURES)), dtype=np.float64)
    for r, cls in enumerate(ordered_classes):
        for c, feat in enumerate(GLCM_FEATURES):
            mat[r, c] = float(per_class[cls][feat])

    col_mean = mat.mean(axis=0, keepdims=True)
    col_std = mat.std(axis=0, keepdims=True)
    col_std = np.where(col_std < 1e-12, 1.0, col_std)
    z_mat = (mat - col_mean) / col_std

    fig, ax = plt.subplots(figsize=(11.4, 10.6), dpi=DPI)
    fig.subplots_adjust(left=0.22, right=0.89, top=0.90, bottom=0.07)

    im = ax.imshow(z_mat, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")

    ax.set_title(
        "Per-Class GLCM Texture Signatures (Post-CLAHE, Column Z-Scored Medians)",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
    )

    ax.set_xticks(np.arange(len(GLCM_FEATURES)))
    ax.set_xticklabels([FEATURE_LABELS[f] for f in GLCM_FEATURES], fontsize=9.8, fontweight="bold")
    ax.set_yticks(np.arange(n_total))
    ax.set_yticklabels(ordered_classes, fontsize=9.8, fontweight="bold")

    for idx, tick_lbl in enumerate(ax.get_yticklabels()):
        tick_lbl.set_color(COLOR_BENIGN if idx < n_benign else COLOR_MALWARE)

    # Cell annotations
    for r in range(n_total):
        for c in range(len(GLCM_FEATURES)):
            val = z_mat[r, c]
            txt_color = "#FFFFFF" if abs(val) > 1.35 else COLOR_TEXT
            ax.text(
                c,
                r,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if abs(val) > 1.0 else "normal",
                color=txt_color,
            )

    # Subtle gridlines between cells
    ax.set_xticks(np.arange(-0.5, len(GLCM_FEATURES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_total, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Bold divider between Benign and Malware blocks
    if 0 < n_benign < n_total:
        ax.axhline(n_benign - 0.5, color="#111827", linewidth=2.6)

        # Group side labels on the far left
        benign_center = (n_benign - 1) / 2.0
        malware_center = n_benign + (n_total - n_benign - 1) / 2.0
        ax.text(
            -0.25,
            1.0 - (benign_center + 0.5) / n_total,
            "BENIGN",
            transform=ax.transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=11,
            fontweight="bold",
            color=COLOR_BENIGN,
        )
        ax.text(
            -0.25,
            1.0 - (malware_center + 0.5) / n_total,
            "MALWARE",
            transform=ax.transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=11,
            fontweight="bold",
            color=COLOR_MALWARE,
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03)
    cbar.set_label("Z-Score (SDs from 20-Class Mean)", fontsize=10, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def run_visualizations(
    manifest_path: Path = DEFAULT_MANIFEST,
    glcm_csv_path: Path = DEFAULT_GLCM_CSV,
    glcm_json_path: Path = DEFAULT_GLCM_JSON,
    figures_dir: Path = DEFAULT_FIG_DIR,
) -> List[Path]:
    """Generate all 4 comparison figures."""
    t0 = time.perf_counter()
    _apply_style()

    manifest_df = pd.read_csv(manifest_path)
    glcm_df = pd.read_csv(glcm_csv_path)
    with open(glcm_json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    figures_dir.mkdir(parents=True, exist_ok=True)

    p1 = figures_dir / "benign_vs_malware_grid.png"
    p2 = figures_dir / "intensity_histograms.png"
    p3 = figures_dir / "glcm_benign_vs_malware_distributions.png"
    p4 = figures_dir / "per_class_glcm_heatmap.png"

    plot_benign_vs_malware_grid(manifest_df, manifest_path, p1)
    plot_intensity_histograms(manifest_df, manifest_path, p2)
    plot_glcm_distributions(glcm_df, summary, p3)
    plot_per_class_heatmap(summary, p4)

    elapsed = time.perf_counter() - t0
    print(f"[VIZ] Generated 4 figures in {figures_dir} ({elapsed:.2f}s):")
    for p in (p1, p2, p3, p4):
        print(f"  - {p}")
    return [p1, p2, p3, p4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication-ready Benign vs. Malware comparison figures."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--glcm-csv", type=Path, default=DEFAULT_GLCM_CSV)
    parser.add_argument("--glcm-json", type=Path, default=DEFAULT_GLCM_JSON)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIG_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualizations(
        manifest_path=args.manifest,
        glcm_csv_path=args.glcm_csv,
        glcm_json_path=args.glcm_json,
        figures_dir=args.figures_dir,
    )
