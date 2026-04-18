"""
analysis.py — Steganalysis & Forensic Detection Engine

Provides statistical and visual tools to detect the presence of LSB
steganography in an image.  Includes PSNR / SSIM metrics, chi-square
analysis, LSB plane visualisation, and pixel-difference heatmaps.
"""

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ─── Image Quality Metrics ─────────────────────────────────────────────


def compute_mse(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Compute the Mean Squared Error between two images.

    Args:
        image_a: First image as a NumPy array (H, W, 3), uint8.
        image_b: Second image with identical shape.

    Returns:
        The MSE value (0.0 means the images are identical).
    """
    err = np.mean((image_a.astype(np.float64) - image_b.astype(np.float64)) ** 2)
    return float(err)


def compute_psnr(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Compute the Peak Signal-to-Noise Ratio (dB).

    A higher PSNR indicates less difference.  Typical stego images
    have PSNR > 50 dB, making them visually indistinguishable.

    Args:
        image_a: First image (H, W, 3), uint8.
        image_b: Second image with identical shape.

    Returns:
        PSNR in decibels.  Returns ``float('inf')`` if images are
        identical.
    """
    mse = compute_mse(image_a, image_b)
    if mse == 0.0:
        return float("inf")
    max_pixel = 255.0
    return float(10.0 * math.log10((max_pixel ** 2) / mse))


def compute_ssim(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Compute a simplified Structural Similarity Index (SSIM).

    Uses the standard SSIM formula with default constants
    (K1=0.01, K2=0.03, L=255).  Operates on the luminance
    (grayscale) channel for speed.

    Args:
        image_a: First image (H, W, 3), uint8.
        image_b: Second image with identical shape.

    Returns:
        SSIM value in [−1, 1].  1.0 = identical.
    """
    # Convert to grayscale float64
    gray_a: np.ndarray = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_b: np.ndarray = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY).astype(np.float64)

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gray_b, (11, 11), 1.5)

    mu_a_sq = mu_a ** 2
    mu_b_sq = mu_b ** 2
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(gray_a ** 2, (11, 11), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(gray_b ** 2, (11, 11), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu_ab

    numerator = (2 * mu_ab + C1) * (2 * sigma_ab + C2)
    denominator = (mu_a_sq + mu_b_sq + C1) * (sigma_a_sq + sigma_b_sq + C2)

    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


# ─── LSB Plane Extraction ─────────────────────────────────────────────


def extract_lsb_plane(image: np.ndarray) -> np.ndarray:
    """Extract the LSB plane and amplify it to full brightness.

    Each pixel's LSB (0 or 1) is scaled to 0 or 255 so the hidden
    bit pattern becomes visible to the human eye.

    Args:
        image: Input image (H, W, 3), uint8, RGB order.

    Returns:
        An image of the same shape where each channel shows only
        its amplified LSB.
    """
    return ((image & 1) * 255).astype(np.uint8)


# ─── Chi-Square Analysis ──────────────────────────────────────────────


def chi_square_test(image: np.ndarray) -> Dict[str, float]:
    """Run a chi-square test on each colour channel to detect LSB embedding.

    Sequential LSB steganography creates Pairs of Values (PoVs) —
    adjacent even/odd intensity counts become more similar.  A low
    chi-square p-value on the PoVs indicates likely steganographic
    modification.

    Args:
        image: Input image (H, W, 3), uint8, RGB order.

    Returns:
        A dict mapping channel names ("R", "G", "B") to their
        chi-square statistic.  Higher values → more likely untouched.
    """
    channel_names = ("R", "G", "B")
    results: Dict[str, float] = {}

    for idx, name in enumerate(channel_names):
        channel = image[:, :, idx].ravel()
        hist = np.bincount(channel, minlength=256).astype(np.float64)

        chi2 = 0.0
        # Iterate over Pairs of Values: (0,1), (2,3), …, (254,255)
        for i in range(0, 256, 2):
            expected = (hist[i] + hist[i + 1]) / 2.0
            if expected > 0:
                chi2 += ((hist[i] - expected) ** 2) / expected
                chi2 += ((hist[i + 1] - expected) ** 2) / expected

        results[name] = round(chi2, 2)

    return results


# ─── Pixel Difference Heatmap ─────────────────────────────────────────


def pixel_difference_map(
    image_a: np.ndarray,
    image_b: np.ndarray,
    amplification: int = 50,
) -> np.ndarray:
    """Compute an amplified absolute difference between two images.

    The raw pixel differences (typically 0 or 1 for LSB changes) are
    multiplied by an amplification factor so they become visible.

    Args:
        image_a: First image (H, W, 3), uint8.
        image_b: Second image with identical shape.
        amplification: Multiplier for the difference values.

    Returns:
        An amplified difference image, clipped to [0, 255].
    """
    diff = np.abs(image_a.astype(np.int16) - image_b.astype(np.int16))
    amplified = np.clip(diff * amplification, 0, 255).astype(np.uint8)
    return amplified


# ─── Combined Analysis Report ─────────────────────────────────────────


def generate_single_image_analysis(
    image: np.ndarray,
    save_path: str = "single_analysis.png",
) -> Tuple[str, str]:
    """Generate a forensic analysis report for a single image.

    Produces a figure with:
      • The original image
      • The LSB plane visualisation
      • RGB histograms
      • Chi-square statistics per channel

    Args:
        image: Input image (H, W, 3), uint8, RGB order.
        save_path: Destination for the saved figure.

    Returns:
        A tuple of (figure_path, text_report).
    """
    lsb_plane = extract_lsb_plane(image)
    chi2 = chi_square_test(image)
    h, w, _ = image.shape

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.30)

    # ── Row 1: Original | LSB Plane | Chi-Square ──────────────────────
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(image)
    ax_orig.set_title("Input Image", fontsize=12, fontweight="bold")
    ax_orig.axis("off")

    ax_lsb = fig.add_subplot(gs[0, 1])
    ax_lsb.imshow(lsb_plane)
    ax_lsb.set_title("LSB Plane (amplified ×255)", fontsize=12, fontweight="bold")
    ax_lsb.axis("off")

    ax_chi = fig.add_subplot(gs[0, 2])
    channels = list(chi2.keys())
    values = list(chi2.values())
    bars = ax_chi.bar(channels, values, color=["#e74c3c", "#2ecc71", "#3498db"],
                      edgecolor="white", linewidth=1.2)
    ax_chi.set_title("Chi-Square Statistic per Channel", fontsize=12, fontweight="bold")
    ax_chi.set_ylabel("χ² Value")
    for bar, val in zip(bars, values):
        ax_chi.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # ── Row 2: Per-channel histograms ─────────────────────────────────
    colours = ["#e74c3c", "#2ecc71", "#3498db"]
    names = ["Red Channel", "Green Channel", "Blue Channel"]
    for idx in range(3):
        ax = fig.add_subplot(gs[1, idx])
        ax.hist(image[:, :, idx].ravel(), bins=256, range=(0, 256),
                color=colours[idx], alpha=0.85)
        ax.set_title(names[idx], fontsize=11, fontweight="bold")
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0, 256)

    fig.suptitle("Steganalysis — Single Image Forensic Report",
                 fontsize=15, fontweight="bold", y=1.01)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ── Text report ───────────────────────────────────────────────────
    avg_chi = sum(values) / len(values)
    if avg_chi < 100:
        verdict = "HIGH probability of LSB steganography detected."
        icon = "🔴"
    elif avg_chi < 200:
        verdict = "MODERATE probability — image may contain hidden data."
        icon = "🟡"
    else:
        verdict = "LOW probability — image appears clean."
        icon = "🟢"

    report = (
        f"Forensic Analysis Report\n"
        f"{'=' * 40}\n"
        f"  Image dimensions : {w} × {h} pixels\n"
        f"  Total capacity   : {w * h * 3:,} bits\n"
        f"\n"
        f"  Chi-Square Statistics (PoV test):\n"
        f"    Red   channel : χ² = {chi2['R']:.2f}\n"
        f"    Green channel : χ² = {chi2['G']:.2f}\n"
        f"    Blue  channel : χ² = {chi2['B']:.2f}\n"
        f"    Average       : χ² = {avg_chi:.2f}\n"
        f"\n"
        f"  {icon} Verdict: {verdict}\n"
    )
    return save_path, report


def generate_comparison_analysis(
    original: np.ndarray,
    stego: np.ndarray,
    save_path: str = "comparison_analysis.png",
) -> Tuple[str, str]:
    """Generate a full comparison report between original and stego images.

    Produces a figure with:
      • Side-by-side originals
      • Both LSB planes
      • Amplified pixel-difference heatmap
      • PSNR / SSIM / MSE metrics panel
      • Chi-square comparison

    Args:
        original: Original cover image (H, W, 3), uint8, RGB.
        stego: Stego image with identical shape.
        save_path: Destination for the saved figure.

    Returns:
        A tuple of (figure_path, text_report).
    """
    lsb_orig = extract_lsb_plane(original)
    lsb_stego = extract_lsb_plane(stego)
    diff_map = pixel_difference_map(original, stego)

    mse_val = compute_mse(original, stego)
    psnr_val = compute_psnr(original, stego)
    ssim_val = compute_ssim(original, stego)

    chi2_orig = chi_square_test(original)
    chi2_stego = chi_square_test(stego)

    h, w, _ = original.shape

    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.30)

    # ── Row 1: Original | Stego | Difference ─────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(original)
    ax1.set_title("Original Image", fontsize=12, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(stego)
    ax2.set_title("Stego Image", fontsize=12, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(diff_map)
    ax3.set_title("Pixel Difference (×50)", fontsize=12, fontweight="bold")
    ax3.axis("off")

    # ── Row 2: LSB Planes | Metrics ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(lsb_orig)
    ax4.set_title("LSB Plane — Original", fontsize=12, fontweight="bold")
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(lsb_stego)
    ax5.set_title("LSB Plane — Stego", fontsize=12, fontweight="bold")
    ax5.axis("off")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    psnr_str = f"{psnr_val:.2f} dB" if psnr_val != float("inf") else "∞ (identical)"
    metrics_text = (
        f"Image Quality Metrics\n"
        f"{'─' * 28}\n\n"
        f"  MSE  :  {mse_val:.6f}\n\n"
        f"  PSNR :  {psnr_str}\n\n"
        f"  SSIM :  {ssim_val:.6f}\n\n"
        f"{'─' * 28}\n"
        f"  Max Δ :  {int(np.max(np.abs(original.astype(int) - stego.astype(int))))}\n\n"
        f"  Pixels changed:\n"
        f"  {int(np.sum(np.any(original != stego, axis=2))):,}\n"
        f"  / {h * w:,}"
    )
    ax6.text(0.05, 0.95, metrics_text, transform=ax6.transAxes,
             fontsize=12, fontfamily="monospace", verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0f4ff",
                       edgecolor="#5b7fc7", alpha=0.9))
    ax6.set_title("Quality Assessment", fontsize=12, fontweight="bold")

    # ── Row 3: Chi-Square Comparison ──────────────────────────────────
    channel_labels = ["R", "G", "B"]
    colours_bar = ["#e74c3c", "#2ecc71", "#3498db"]
    x = np.arange(3)
    bar_w = 0.35

    ax7 = fig.add_subplot(gs[2, :])
    bars_orig = ax7.bar(x - bar_w / 2,
                        [chi2_orig[c] for c in channel_labels],
                        bar_w, label="Original", color=colours_bar,
                        alpha=0.7, edgecolor="white")
    bars_stego = ax7.bar(x + bar_w / 2,
                         [chi2_stego[c] for c in channel_labels],
                         bar_w, label="Stego", color=colours_bar,
                         alpha=1.0, edgecolor="black", linewidth=1.2)
    ax7.set_xticks(x)
    ax7.set_xticklabels(channel_labels, fontsize=12)
    ax7.set_ylabel("χ² Statistic", fontsize=12)
    ax7.set_title("Chi-Square Analysis — Original vs Stego (Pairs of Values test)",
                   fontsize=13, fontweight="bold")
    ax7.legend(fontsize=11)

    # Annotate bars
    for bar in list(bars_orig) + list(bars_stego):
        height = bar.get_height()
        ax7.text(bar.get_x() + bar.get_width() / 2, height + 0.3,
                 f"{height:.0f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Steganalysis — Comparative Forensic Report",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ── Text report ───────────────────────────────────────────────────
    report = (
        f"Comparative Forensic Report\n"
        f"{'=' * 44}\n"
        f"  Image dimensions  : {w} × {h} pixels\n"
        f"  Total capacity    : {w * h * 3:,} bits\n"
        f"\n"
        f"  Quality Metrics:\n"
        f"    MSE             : {mse_val:.6f}\n"
        f"    PSNR            : {psnr_str}\n"
        f"    SSIM            : {ssim_val:.6f}\n"
        f"    Max pixel diff  : {int(np.max(np.abs(original.astype(int) - stego.astype(int))))}\n"
        f"    Pixels modified : {int(np.sum(np.any(original != stego, axis=2))):,} / {h * w:,}\n"
        f"\n"
        f"  Chi-Square (Original → Stego):\n"
        f"    Red   : {chi2_orig['R']:.2f} → {chi2_stego['R']:.2f}\n"
        f"    Green : {chi2_orig['G']:.2f} → {chi2_stego['G']:.2f}\n"
        f"    Blue  : {chi2_orig['B']:.2f} → {chi2_stego['B']:.2f}\n"
    )

    # Verdict
    avg_drop = sum(chi2_orig[c] - chi2_stego[c] for c in channel_labels) / 3
    if avg_drop > 20:
        report += f"\n  🔴 DETECTED: Significant chi-square drop ({avg_drop:.1f}) suggests LSB embedding.\n"
    elif avg_drop > 5:
        report += f"\n  🟡 SUSPICIOUS: Moderate chi-square change ({avg_drop:.1f}).\n"
    else:
        report += f"\n  🟢 CLEAN: Negligible chi-square variation ({avg_drop:.1f}).\n"

    return save_path, report
