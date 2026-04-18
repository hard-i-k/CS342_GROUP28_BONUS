"""
steganography.py — Core LSB (Least Significant Bit) Steganography Engine

Provides functions to embed a secret payload into the least significant bits
of an image's pixel channels and to extract it back. Uses OpenCV for image I/O
and NumPy for efficient pixel manipulation.
"""

import cv2
import numpy as np
from typing import Tuple

# Unique stop delimiter appended to every payload so the decoder
# knows exactly where the hidden message ends.
STOP_DELIMITER: str = "$$$END$$$"

# Maximum fraction of the image's total bit capacity that a payload
# is allowed to consume.  Keeps the embedding imperceptible.
MAX_CAPACITY_RATIO: float = 0.80


def _text_to_bits(text: str) -> str:
    """Convert a UTF-8 string to a binary bitstring.

    Each byte of the UTF-8 encoding is represented as an 8-character
    string of '0' and '1' characters.

    Args:
        text: The plaintext string to convert.

    Returns:
        A string of '0' and '1' characters representing the binary payload.
    """
    encoded_bytes = text.encode("utf-8")
    return "".join(format(byte, "08b") for byte in encoded_bytes)


def _bits_to_text(bits: str) -> str:
    """Convert a binary bitstring back to a UTF-8 string.

    Args:
        bits: A string of '0' and '1' characters whose length is a
              multiple of 8.

    Returns:
        The decoded UTF-8 string.

    Raises:
        ValueError: If the bitstring length is not a multiple of 8 or
                    contains invalid UTF-8 sequences.
    """
    if len(bits) % 8 != 0:
        raise ValueError("Bitstring length is not a multiple of 8.")
    byte_chunks = [bits[i : i + 8] for i in range(0, len(bits), 8)]
    raw_bytes = bytes(int(chunk, 2) for chunk in byte_chunks)
    return raw_bytes.decode("utf-8", errors="replace")


def _load_image_rgb(image_path: str) -> np.ndarray:
    """Read an image from disk and return it as an RGB NumPy array.

    OpenCV loads images in BGR order by default; this helper converts
    to RGB so all downstream processing uses a consistent channel order.

    Args:
        image_path: Filesystem path to the image file.

    Returns:
        A NumPy array of shape (H, W, 3) with dtype uint8 in RGB order.

    Raises:
        FileNotFoundError: If the image cannot be read.
    """
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _save_image_png(image_rgb: np.ndarray, output_path: str) -> str:
    """Save an RGB image as a lossless PNG file.

    PNG is mandatory because lossy formats (JPEG, WebP) destroy LSB data.

    Args:
        image_rgb: NumPy array of shape (H, W, 3) in RGB order.
        output_path: Destination path (should end with '.png').

    Returns:
        The *output_path* that was written.

    Raises:
        IOError: If the image cannot be saved.
    """
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success = cv2.imwrite(output_path, img_bgr)
    if not success:
        raise IOError(f"Failed to save image to: {output_path}")
    return output_path


def check_capacity(image: np.ndarray, payload_bits: str) -> Tuple[int, int, bool]:
    """Check whether the payload fits inside the image.

    Args:
        image: NumPy array of shape (H, W, 3).
        payload_bits: The full binary bitstring (message + delimiter).

    Returns:
        A tuple of (total_capacity_bits, payload_length_bits, fits).
        *fits* is True when the payload uses ≤ 80 % of the capacity.
    """
    height, width, channels = image.shape
    total_capacity = height * width * channels  # one bit per channel
    payload_length = len(payload_bits)
    fits = payload_length <= int(total_capacity * MAX_CAPACITY_RATIO)
    return total_capacity, payload_length, fits


def encode(image_path: str, message: str, output_path: str = "stego_image.png") -> Tuple[np.ndarray, np.ndarray, str]:
    """Embed a message into an image using LSB steganography.

    The message is converted to a binary bitstring, the stop delimiter
    is appended, and each bit is embedded sequentially into the LSB of
    every colour channel of every pixel (left→right, top→bottom, R→G→B).

    Args:
        image_path: Path to the cover image.
        message: The payload string to hide (may already be encrypted).
        output_path: Where to save the resulting stego PNG.

    Returns:
        A tuple of (original_rgb, stego_rgb, status_message).

    Raises:
        ValueError: If the payload exceeds 80 % of image capacity.
        FileNotFoundError: If the cover image cannot be loaded.
    """
    original = _load_image_rgb(image_path)
    payload_bits = _text_to_bits(message + STOP_DELIMITER)

    total_cap, payload_len, fits = check_capacity(original, payload_bits)
    if not fits:
        usage_pct = (payload_len / total_cap) * 100
        raise ValueError(
            f"Error: Message too large for this image. "
            f"Payload needs {payload_len} bits but only "
            f"{int(total_cap * MAX_CAPACITY_RATIO)} bits "
            f"(80 % of {total_cap}) are available. "
            f"Current usage would be {usage_pct:.1f}%."
        )

    # Work on a copy so the original stays untouched for histogram analysis.
    stego = original.copy()
    height, width, _ = stego.shape
    bit_index = 0
    total_bits = len(payload_bits)

    for row in range(height):
        for col in range(width):
            for channel in range(3):  # R, G, B
                if bit_index < total_bits:
                    # Clear LSB with AND 0xFE, then set with OR bit.
                    stego[row, col, channel] = (
                        (int(stego[row, col, channel]) & 0xFE)
                        | int(payload_bits[bit_index])
                    )
                    bit_index += 1
                else:
                    break
            if bit_index >= total_bits:
                break
        if bit_index >= total_bits:
            break

    _save_image_png(stego, output_path)

    usage_pct = (payload_len / total_cap) * 100
    status = (
        f"Encoding successful!\n"
        f"   Image size     : {width}×{height} pixels\n"
        f"   Total capacity : {total_cap:,} bits\n"
        f"   Payload size   : {payload_len:,} bits\n"
        f"   Capacity used  : {usage_pct:.2f}%\n"
        f"   Output saved to: {output_path}"
    )
    return original, stego, status


def decode(image_path: str) -> str:
    """Extract a hidden message from a stego image.

    Reads LSBs from pixels in the same order used during encoding,
    reconstructs bytes, and stops when the stop delimiter is found.

    Args:
        image_path: Path to the stego PNG image.

    Returns:
        The extracted payload string (without the delimiter).

    Raises:
        FileNotFoundError: If the image cannot be loaded.
        ValueError: If no valid delimiter is found in the image.
    """
    image = _load_image_rgb(image_path)
    height, width, _ = image.shape

    bits: list[str] = []
    delimiter_bits = _text_to_bits(STOP_DELIMITER)
    delimiter_len = len(delimiter_bits)

    for row in range(height):
        for col in range(width):
            for channel in range(3):
                bits.append(str(int(image[row, col, channel]) & 1))

                # Check for delimiter every 8 bits once we have enough.
                if len(bits) >= delimiter_len and len(bits) % 8 == 0:
                    tail = "".join(bits[-delimiter_len:])
                    if tail == delimiter_bits:
                        # Everything before the delimiter is the message.
                        message_bits = "".join(bits[: len(bits) - delimiter_len])
                        return _bits_to_text(message_bits)

    raise ValueError(
        "No hidden message found. The image may not contain "
        "steganographic data, or it may have been corrupted."
    )
