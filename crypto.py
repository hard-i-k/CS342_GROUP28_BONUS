"""
crypto.py — Cryptographic Layer for Image Steganography

Provides password-based symmetric encryption using Fernet (AES-128-CBC
under the hood) with key derivation via PBKDF2-HMAC-SHA256.  A random
16-byte salt is generated for every encryption and prepended to the
ciphertext with a known delimiter so the decoder can re-derive the key.
"""

import os
import base64
from typing import Tuple

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

# Delimiter used to separate the base64-encoded salt from the ciphertext
# inside the payload string.
SALT_DELIMITER: str = "::SALT::"

# PBKDF2 iteration count — balances security and performance.
PBKDF2_ITERATIONS: int = 200_000

# Salt length in bytes.
SALT_LENGTH: int = 16


def _derive_key(password: str, salt: bytes) -> bytes:
    """Derive a Fernet-compatible key from a password and salt.

    Uses PBKDF2-HMAC-SHA256 with 200 000 iterations to produce a
    32-byte key, which is then base64url-encoded to meet Fernet's
    key-format requirement.

    Args:
        password: The user-supplied password string.
        salt: A 16-byte random salt.

    Returns:
        A 44-byte base64url-encoded key suitable for ``Fernet(key)``.
    """
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=PBKDF2_ITERATIONS,
    )
    derived = kdf.derive(password.encode("utf-8"))
    return base64.urlsafe_b64encode(derived)


def encrypt_message(message: str, password: str) -> str:
    """Encrypt a message with a password and return a storable payload.

    Workflow:
        1. Generate a random 16-byte salt.
        2. Derive a Fernet key from the password + salt.
        3. Encrypt the UTF-8 message with Fernet.
        4. Base64-encode the salt and concatenate with the ciphertext
           using the ``::SALT::`` delimiter.

    The returned string can be embedded directly into an image.

    Args:
        message: The plaintext secret message.
        password: The user-chosen password.

    Returns:
        A string of the form ``<b64_salt>::SALT::<ciphertext>``.
    """
    salt = os.urandom(SALT_LENGTH)
    key = _derive_key(password, salt)
    fernet = Fernet(key)
    ciphertext: bytes = fernet.encrypt(message.encode("utf-8"))

    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    cipher_str = ciphertext.decode("ascii")

    return f"{salt_b64}{SALT_DELIMITER}{cipher_str}"


def decrypt_message(payload: str, password: str) -> str:
    """Decrypt a payload that was produced by ``encrypt_message``.

    Splits the payload on ``::SALT::`` to recover the salt and
    ciphertext, re-derives the Fernet key using the supplied password,
    and decrypts.

    Args:
        payload: The encoded string extracted from the stego image.
        password: The password used during encryption.

    Returns:
        The original plaintext message.

    Raises:
        ValueError: If the payload format is invalid or the password
                    is wrong (Fernet's ``InvalidToken``).
    """
    if SALT_DELIMITER not in payload:
        raise ValueError(
            "Invalid payload format — missing salt delimiter. "
            "The image may not contain a valid encrypted message."
        )

    salt_b64, cipher_str = payload.split(SALT_DELIMITER, 1)

    try:
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
    except Exception as exc:
        raise ValueError(f"Corrupted salt in payload: {exc}") from exc

    key = _derive_key(password, salt)
    fernet = Fernet(key)

    try:
        plaintext_bytes = fernet.decrypt(cipher_str.encode("ascii"))
    except InvalidToken:
        raise ValueError("Wrong password or corrupted image.")

    return plaintext_bytes.decode("utf-8")
