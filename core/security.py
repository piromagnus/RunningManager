"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Fernet symmetric encryption helpers for OAuth and provider tokens.
"""

from __future__ import annotations

from typing import Optional

from cryptography.fernet import Fernet


def get_fernet(key: Optional[str]) -> Optional[Fernet]:
    """Build a Fernet instance from a base64 key string, or None when unset."""
    if not key:
        return None
    return Fernet(key.encode("utf-8"))


def encrypt_text(fernet: Fernet, plaintext: str) -> str:
    """Encrypt UTF-8 plaintext into a Fernet token string."""
    return fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_text(fernet: Fernet, token: str) -> str:
    """Decrypt a Fernet token string back to UTF-8 plaintext."""
    return fernet.decrypt(token.encode("utf-8")).decode("utf-8")
