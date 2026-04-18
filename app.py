"""
app.py — Gradio Web Interface for Cryptographic Image Steganography

Provides a four-tab UI:
  • **Encode**        — Hide an AES-encrypted text message inside an image.
  • **Decode**        — Extract & decrypt a hidden text message.
  • **File Vault**    — Hide any file (PDF, ZIP, DOCX…) inside an image.
  • **Steganalysis**  — Forensic analysis to detect steganographic content.

Launch with:
    python app.py
"""

import os
import base64
import tempfile
from typing import Tuple, Optional

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import gradio as gr

from steganography import encode as stego_encode, decode as stego_decode
from steganography import _load_image_rgb
from crypto import encrypt_message, decrypt_message
from analysis import (
    generate_single_image_analysis,
    generate_comparison_analysis,
)

# Prefix used to distinguish file payloads from text payloads.
FILE_PAYLOAD_PREFIX: str = "::FILE::"


# ─── Histogram Analysis ────────────────────────────────────────────────


def generate_histogram(
    original: np.ndarray,
    stego: np.ndarray,
    save_path: str = "histogram_comparison.png",
) -> str:
    """Create a side-by-side RGB histogram comparison figure.

    Plots the per-channel intensity distributions of the original cover
    image and the stego image so that statistical similarity can be
    visually confirmed.

    Args:
        original: Original cover image as an RGB NumPy array.
        stego: Stego image as an RGB NumPy array.
        save_path: Where to save the resulting figure.

    Returns:
        The file path of the saved histogram PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colours = ("red", "green", "blue")
    channel_names = ("R", "G", "B")

    for idx, (colour, name) in enumerate(zip(colours, channel_names)):
        axes[0].hist(
            original[:, :, idx].ravel(),
            bins=256,
            range=(0, 256),
            color=colour,
            alpha=0.6,
            label=f"{name} channel",
        )
        axes[1].hist(
            stego[:, :, idx].ravel(),
            bins=256,
            range=(0, 256),
            color=colour,
            alpha=0.6,
            label=f"{name} channel",
        )

    axes[0].set_title("Original Image", fontsize=13, fontweight="bold")
    axes[1].set_title("Stego Image", fontsize=13, fontweight="bold")

    for ax in axes:
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.legend(loc="upper right")
        ax.set_xlim(0, 256)

    fig.suptitle(
        "Statistical Analysis: Original vs Stego Image",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ═══════════════════════════════════════════════════════════════════════
#  TAB 1 — Text Encode
# ═══════════════════════════════════════════════════════════════════════


def encode_callback(
    cover_image_path: str,
    secret_message: str,
    password: str,
) -> Tuple[Optional[str], Optional[str], str]:
    """Encode handler wired to the Gradio Encode tab.

    Args:
        cover_image_path: Path to the uploaded cover image.
        secret_message: The plaintext secret to hide.
        password: Password for AES encryption.

    Returns:
        (stego_image_path, histogram_path, status_text)
    """
    if cover_image_path is None:
        return None, None, "⚠️  Please upload a cover image."
    if not secret_message or not secret_message.strip():
        return None, None, "⚠️  Please enter a secret message."
    if not password or not password.strip():
        return None, None, "⚠️  Please enter a password."

    try:
        encrypted_payload = encrypt_message(secret_message, password)

        output_path = os.path.join(tempfile.gettempdir(), "stego_image.png")
        original_rgb, stego_rgb, status = stego_encode(
            cover_image_path, encrypted_payload, output_path
        )

        hist_path = os.path.join(tempfile.gettempdir(), "histogram_comparison.png")
        generate_histogram(original_rgb, stego_rgb, hist_path)

        local_hist = os.path.join(os.path.dirname(__file__), "histogram_comparison.png")
        generate_histogram(original_rgb, stego_rgb, local_hist)

        return output_path, hist_path, status

    except ValueError as ve:
        return None, None, f"❌ {ve}"
    except FileNotFoundError as fnf:
        return None, None, f"❌ {fnf}"
    except Exception as exc:
        return None, None, f"❌ Unexpected error during encoding: {exc}"


# ═══════════════════════════════════════════════════════════════════════
#  TAB 2 — Text Decode
# ═══════════════════════════════════════════════════════════════════════


def decode_callback(
    stego_image_path: str,
    password: str,
) -> Tuple[str, str]:
    """Decode handler wired to the Gradio Decode tab.

    Args:
        stego_image_path: Path to the uploaded stego image.
        password: Password for AES decryption.

    Returns:
        (decoded_message, status_text)
    """
    if stego_image_path is None:
        return "", "⚠️  Please upload a stego image."
    if not password or not password.strip():
        return "", "⚠️  Please enter the password."

    try:
        encrypted_payload = stego_decode(stego_image_path)
        plaintext = decrypt_message(encrypted_payload, password)

        # Guard: this may actually be a file payload, not text.
        if plaintext.startswith(FILE_PAYLOAD_PREFIX):
            return "", (
                "⚠️  This image contains a hidden FILE, not a text message.\n"
                "    Please use the 'File Vault' tab → Extract to recover it."
            )

        return plaintext, "Message decoded and decrypted successfully!"

    except ValueError as ve:
        return "", f"❌ {ve}"
    except FileNotFoundError as fnf:
        return "", f"❌ {fnf}"
    except Exception as exc:
        return "", f"❌ Unexpected error during decoding: {exc}"


# ═══════════════════════════════════════════════════════════════════════
#  TAB 3 — File Vault (Hide / Extract Any File)
# ═══════════════════════════════════════════════════════════════════════


def _file_to_payload(file_path: str) -> str:
    """Read a file and produce a payload string for embedding.

    Format: ``::FILE::<filename>|<base64_file_data>``

    Args:
        file_path: Path to the file on disk.

    Returns:
        A string payload encoding the file's name and contents.
    """
    filename = os.path.basename(file_path)
    with open(file_path, "rb") as fh:
        raw_bytes = fh.read()
    b64_data = base64.urlsafe_b64encode(raw_bytes).decode("ascii")
    return f"{FILE_PAYLOAD_PREFIX}{filename}|{b64_data}"


def _payload_to_file(payload: str, output_dir: str) -> str:
    """Reconstruct a file from a previously embedded payload string.

    Args:
        payload: The decrypted payload starting with ``::FILE::``.
        output_dir: Directory in which to write the recovered file.

    Returns:
        The path to the recovered file.

    Raises:
        ValueError: If the payload format is invalid.
    """
    if not payload.startswith(FILE_PAYLOAD_PREFIX):
        raise ValueError("Payload is not a file payload.")

    inner = payload[len(FILE_PAYLOAD_PREFIX):]
    if "|" not in inner:
        raise ValueError("Malformed file payload — missing separator.")

    filename, b64_data = inner.split("|", 1)
    raw_bytes = base64.urlsafe_b64decode(b64_data.encode("ascii"))

    out_path = os.path.join(output_dir, filename)
    with open(out_path, "wb") as fh:
        fh.write(raw_bytes)
    return out_path


def file_hide_callback(
    cover_image_path: str,
    secret_file: str,
    password: str,
) -> Tuple[Optional[str], str]:
    """Hide any file inside an image.

    Args:
        cover_image_path: Path to the uploaded cover image.
        secret_file: Path to the file to hide.
        password: Password for AES encryption.

    Returns:
        (stego_image_path, status_text)
    """
    if cover_image_path is None:
        return None, "⚠️  Please upload a cover image."
    if secret_file is None:
        return None, "⚠️  Please upload a file to hide."
    if not password or not password.strip():
        return None, "⚠️  Please enter a password."

    try:
        filename = os.path.basename(secret_file)
        file_size = os.path.getsize(secret_file)

        # Build payload: ::FILE::filename|base64data
        file_payload = _file_to_payload(secret_file)

        # Encrypt the whole payload.
        encrypted = encrypt_message(file_payload, password)

        # Embed into image.
        output_path = os.path.join(tempfile.gettempdir(), "stego_file_image.png")
        _, _, status = stego_encode(cover_image_path, encrypted, output_path)

        status_out = (
            f"File hidden successfully!\n"
            f"   File name       : {filename}\n"
            f"   File size       : {file_size:,} bytes\n"
            f"   Payload b64 len : {len(file_payload):,} chars\n"
            f"\n{status}"
        )
        return output_path, status_out

    except ValueError as ve:
        return None, f"❌ {ve}"
    except FileNotFoundError as fnf:
        return None, f"❌ {fnf}"
    except Exception as exc:
        return None, f"❌ Unexpected error: {exc}"


def file_extract_callback(
    stego_image_path: str,
    password: str,
) -> Tuple[Optional[str], str]:
    """Extract a hidden file from a stego image.

    Args:
        stego_image_path: Path to the uploaded stego image.
        password: Password for AES decryption.

    Returns:
        (recovered_file_path, status_text)
    """
    if stego_image_path is None:
        return None, "⚠️  Please upload a stego image."
    if not password or not password.strip():
        return None, "⚠️  Please enter the password."

    try:
        encrypted_payload = stego_decode(stego_image_path)
        decrypted = decrypt_message(encrypted_payload, password)

        if not decrypted.startswith(FILE_PAYLOAD_PREFIX):
            return None, (
                "⚠️  This image contains a hidden TEXT message, not a file.\n"
                "    Please use the 'Decode' tab to read it."
            )

        out_dir = tempfile.mkdtemp(prefix="stego_extracted_")
        recovered_path = _payload_to_file(decrypted, out_dir)
        file_size = os.path.getsize(recovered_path)
        filename = os.path.basename(recovered_path)

        status = (
            f"File extracted successfully!\n"
            f"   File name : {filename}\n"
            f"   File size : {file_size:,} bytes\n"
            f"   Saved to  : {recovered_path}"
        )
        return recovered_path, status

    except ValueError as ve:
        return None, f"❌ {ve}"
    except FileNotFoundError as fnf:
        return None, f"❌ {fnf}"
    except Exception as exc:
        return None, f"❌ Unexpected error: {exc}"


# ═══════════════════════════════════════════════════════════════════════
#  TAB 4 — Steganalysis & Security Audit
# ═══════════════════════════════════════════════════════════════════════


def steganalysis_single_callback(
    image_path: str,
) -> Tuple[Optional[str], str]:
    """Run forensic analysis on a single image.

    Args:
        image_path: Path to the uploaded image.

    Returns:
        (report_figure_path, text_report)
    """
    if image_path is None:
        return None, "⚠️  Please upload an image to analyse."

    try:
        image = _load_image_rgb(image_path)
        report_path = os.path.join(tempfile.gettempdir(), "single_analysis.png")
        fig_path, text_report = generate_single_image_analysis(image, report_path)
        return fig_path, text_report

    except Exception as exc:
        return None, f"❌ Error during analysis: {exc}"


def steganalysis_compare_callback(
    original_path: str,
    stego_path: str,
) -> Tuple[Optional[str], str]:
    """Run comparative forensic analysis between two images.

    Args:
        original_path: Path to the original cover image.
        stego_path: Path to the suspected stego image.

    Returns:
        (report_figure_path, text_report)
    """
    if original_path is None:
        return None, "⚠️  Please upload the original image."
    if stego_path is None:
        return None, "⚠️  Please upload the suspected stego image."

    try:
        original = _load_image_rgb(original_path)
        stego = _load_image_rgb(stego_path)

        if original.shape != stego.shape:
            return None, (
                f"❌ Image dimensions don't match.\n"
                f"   Original : {original.shape[1]}×{original.shape[0]}\n"
                f"   Stego    : {stego.shape[1]}×{stego.shape[0]}\n"
                f"   Both images must have the same dimensions."
            )

        report_path = os.path.join(tempfile.gettempdir(), "comparison_analysis.png")
        fig_path, text_report = generate_comparison_analysis(
            original, stego, report_path
        )
        return fig_path, text_report

    except Exception as exc:
        return None, f"❌ Error during analysis: {exc}"


# ═══════════════════════════════════════════════════════════════════════
#  GRADIO UI
# ═══════════════════════════════════════════════════════════════════════


def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks application.

    Returns:
        A ``gr.Blocks`` instance ready to be launched.
    """
    with gr.Blocks() as demo:
        gr.Markdown(
            """
            # 🔐 Cryptographic Image Steganography System
            Hide **AES-encrypted** secrets inside images using **LSB steganography**.
            The output image is visually identical to the original — only someone
            with the correct password can reveal the hidden content.

            **Four modes:** Text Encode/Decode · File Vault · Steganalysis
            """
        )

        with gr.Tabs():

            # ──────────────────────────────────────────────────────────
            #  TAB 1: Encode Text
            # ──────────────────────────────────────────────────────────
            with gr.TabItem("🖼️ Encode"):
                gr.Markdown("### Hide an encrypted text message inside an image")
                with gr.Row():
                    with gr.Column():
                        cover_image = gr.Image(
                            label="Cover Image", type="filepath",
                        )
                        secret_message = gr.Textbox(
                            label="Secret Message", lines=4,
                            placeholder="Type your secret message here…",
                        )
                        enc_password = gr.Textbox(
                            label="Password", type="password",
                            placeholder="Choose a strong password",
                        )
                        encode_btn = gr.Button(
                            "🔒 Encode & Hide Message", variant="primary",
                        )

                    with gr.Column():
                        stego_output = gr.Image(
                            label="Stego Image — download this",
                            type="filepath",
                        )
                        histogram_output = gr.Image(
                            label="Histogram Analysis", type="filepath",
                        )
                        encode_status = gr.Textbox(
                            label="Status", interactive=False,
                        )

                encode_btn.click(
                    fn=encode_callback,
                    inputs=[cover_image, secret_message, enc_password],
                    outputs=[stego_output, histogram_output, encode_status],
                )

            # ──────────────────────────────────────────────────────────
            #  TAB 2: Decode Text
            # ──────────────────────────────────────────────────────────
            with gr.TabItem("🔓 Decode"):
                gr.Markdown("### Extract and decrypt a hidden text message")
                with gr.Row():
                    with gr.Column():
                        stego_input = gr.Image(
                            label="Stego Image", type="filepath",
                        )
                        dec_password = gr.Textbox(
                            label="Password", type="password",
                            placeholder="Enter the password used during encoding",
                        )
                        decode_btn = gr.Button(
                            "🔑 Decode & Reveal Message", variant="primary",
                        )

                    with gr.Column():
                        decoded_message = gr.Textbox(
                            label="Hidden Message", lines=4,
                            interactive=False,
                        )
                        decode_status = gr.Textbox(
                            label="Status", interactive=False,
                        )

                decode_btn.click(
                    fn=decode_callback,
                    inputs=[stego_input, dec_password],
                    outputs=[decoded_message, decode_status],
                )

            # ──────────────────────────────────────────────────────────
            #  TAB 3: File Vault
            # ──────────────────────────────────────────────────────────
            with gr.TabItem("🗂️ File Vault"):
                gr.Markdown(
                    "### Hide or extract any file (PDF, ZIP, DOCX, images…) "
                    "inside a cover image"
                )

                with gr.Tabs():
                    # ── Sub-tab: Hide File ────────────────────────────
                    with gr.TabItem("📥 Hide File"):
                        with gr.Row():
                            with gr.Column():
                                fv_cover = gr.Image(
                                    label="Cover Image", type="filepath",
                                )
                                fv_file = gr.File(
                                    label="Secret File",
                                    file_types=None,  # any file type
                                )
                                fv_password = gr.Textbox(
                                    label="Password", type="password",
                                    placeholder="Choose a strong password",
                                )
                                fv_hide_btn = gr.Button(
                                    "📦 Hide File in Image", variant="primary",
                                )

                            with gr.Column():
                                fv_stego_out = gr.Image(
                                    label="Stego Image — download this",
                                    type="filepath",
                                )
                                fv_hide_status = gr.Textbox(
                                    label="Status", interactive=False, lines=6,
                                )

                        fv_hide_btn.click(
                            fn=file_hide_callback,
                            inputs=[fv_cover, fv_file, fv_password],
                            outputs=[fv_stego_out, fv_hide_status],
                        )

                    # ── Sub-tab: Extract File ─────────────────────────
                    with gr.TabItem("📤 Extract File"):
                        with gr.Row():
                            with gr.Column():
                                fv_stego_in = gr.Image(
                                    label="Stego Image", type="filepath",
                                )
                                fv_dec_password = gr.Textbox(
                                    label="Password", type="password",
                                    placeholder="Enter the password",
                                )
                                fv_extract_btn = gr.Button(
                                    "📂 Extract Hidden File", variant="primary",
                                )

                            with gr.Column():
                                fv_file_out = gr.File(
                                    label="Recovered File",
                                )
                                fv_extract_status = gr.Textbox(
                                    label="Status", interactive=False, lines=4,
                                )

                        fv_extract_btn.click(
                            fn=file_extract_callback,
                            inputs=[fv_stego_in, fv_dec_password],
                            outputs=[fv_file_out, fv_extract_status],
                        )

            # ──────────────────────────────────────────────────────────
            #  TAB 4: Steganalysis & Security Audit
            # ──────────────────────────────────────────────────────────
            with gr.TabItem("🔬 Steganalysis"):
                gr.Markdown(
                    "### Forensic detection — analyse images for hidden data\n"
                    "Run chi-square tests, inspect LSB planes, and compute "
                    "image quality metrics (PSNR, SSIM, MSE)."
                )

                with gr.Tabs():
                    # ── Sub-tab: Single Image Analysis ────────────────
                    with gr.TabItem("🔍 Single Image"):
                        gr.Markdown(
                            "*Upload any image to check if it likely "
                            "contains steganographic data.*"
                        )
                        with gr.Row():
                            with gr.Column():
                                sa_image = gr.Image(
                                    label="Image to Analyse", type="filepath",
                                )
                                sa_btn = gr.Button(
                                    "🔬 Run Forensic Analysis", variant="primary",
                                )

                            with gr.Column():
                                sa_report_img = gr.Image(
                                    label="Forensic Report",
                                    type="filepath",
                                )
                                sa_report_text = gr.Textbox(
                                    label="Analysis Report",
                                    interactive=False, lines=12,
                                )

                        sa_btn.click(
                            fn=steganalysis_single_callback,
                            inputs=[sa_image],
                            outputs=[sa_report_img, sa_report_text],
                        )

                    # ── Sub-tab: Comparative Analysis ─────────────────
                    with gr.TabItem("⚖️ Compare Two Images"):
                        gr.Markdown(
                            "*Upload the original and the suspected stego image "
                            "to get a full comparison: PSNR, SSIM, pixel diffs, "
                            "chi-square drop analysis.*"
                        )
                        with gr.Row():
                            with gr.Column():
                                ca_original = gr.Image(
                                    label="Original Image", type="filepath",
                                )
                                ca_stego = gr.Image(
                                    label="Suspected Stego Image",
                                    type="filepath",
                                )
                                ca_btn = gr.Button(
                                    "⚖️ Run Comparative Analysis",
                                    variant="primary",
                                )

                            with gr.Column():
                                ca_report_img = gr.Image(
                                    label="Forensic Report",
                                    type="filepath",
                                )
                                ca_report_text = gr.Textbox(
                                    label="Analysis Report",
                                    interactive=False, lines=16,
                                )

                        ca_btn.click(
                            fn=steganalysis_compare_callback,
                            inputs=[ca_original, ca_stego],
                            outputs=[ca_report_img, ca_report_text],
                        )

    return demo


# ─── Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    custom_css = """
    .gradio-container {
        max-width: 1100px !important;
        margin: auto !important;
    }
    """
    demo = build_ui()
    demo.launch(
        css=custom_css,
        theme=gr.themes.Soft(),
    )
