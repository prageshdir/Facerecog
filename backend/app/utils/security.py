"""Security utilities: encryption for stored embeddings and API key management."""
import base64
import os
import hashlib
import hmac
import json
from typing import Union

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


def get_fernet_key(secret_key: str) -> bytes:
    """Derive a Fernet-compatible key from the application secret."""
    salt = b"facerecog_embedding_salt_v1"
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(secret_key.encode()))


def encrypt_embedding(embedding: list[float], secret_key: str) -> str:
    """Encrypt a face/gait embedding for secure storage."""
    fernet = Fernet(get_fernet_key(secret_key))
    data = json.dumps(embedding).encode()
    return fernet.encrypt(data).decode()


def decrypt_embedding(encrypted: str, secret_key: str) -> list[float]:
    """Decrypt a stored embedding."""
    fernet = Fernet(get_fernet_key(secret_key))
    data = fernet.decrypt(encrypted.encode())
    return json.loads(data.decode())


def generate_api_key() -> str:
    """Generate a secure random API key."""
    return base64.urlsafe_b64encode(os.urandom(32)).decode()


def verify_api_key(provided: str, stored_hash: str) -> bool:
    """Verify an API key against its stored hash."""
    expected = hashlib.sha256(provided.encode()).hexdigest()
    return hmac.compare_digest(expected, stored_hash)


def hash_api_key(api_key: str) -> str:
    """Hash an API key for storage."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Remove potentially dangerous characters from filenames."""
    import re
    basename = os.path.basename(filename)
    safe = re.sub(r"[^\w\-_\.]", "_", basename)
    # Prevent directory traversal
    safe = safe.lstrip("./")
    return safe or "upload"


def validate_image_content(data: bytes) -> bool:
    """
    Validate that bytes represent a valid image by checking magic bytes.
    Prevents uploading malicious files disguised as images.
    """
    signatures = {
        b"\xff\xd8\xff": "jpeg",
        b"\x89PNG\r\n\x1a\n": "png",
        b"GIF8": "gif",
        b"RIFF": "webp",  # WebP starts with RIFF
    }
    for sig in signatures:
        if data.startswith(sig):
            return True
    return False
