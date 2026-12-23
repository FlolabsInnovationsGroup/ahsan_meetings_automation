"""The buddy's own ES256 key pair, created on first start in the data volume (mode 600)."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from .config import KitConfig

ASSERTION_S = 45  # the platform takes 60 at most; the rest is room for a clock that is a little off


def write_private(path: Path, data: bytes) -> None:
    """Write a file only we may read, all of it or nothing: a crash in between leaves the old file as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_private(path: Path) -> bytes:
    """Read a key file; one that an older version left readable for others is closed on the way."""
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)
    return path.read_bytes()


def _b64(n: int) -> str:
    return base64.urlsafe_b64encode(n.to_bytes(32, "big")).rstrip(b"=").decode()


@dataclass(frozen=True)
class BuddyKeys:
    private_pem: bytes = field(repr=False)
    kid: str
    public_jwk: dict

    def assertion(self, config: KitConfig) -> str:
        """Proves to the platform that we are this buddy. Short-lived and good for one use."""
        now, me = int(time.time()), f"buddy:{config.buddy_id}"
        claims = {"iss": me, "sub": me, "aud": config.audience, "iat": now, "exp": now + ASSERTION_S,
                  "jti": str(uuid.uuid4())}
        return jwt.encode(claims, self.private_pem, algorithm="ES256", headers={"kid": self.kid})


def load_or_create_keys(directory: Path, filename: str = "buddy-es256.pem") -> BuddyKeys:
    """`filename`: a buddy that already has a key file keeps its name. A new key would make it a stranger."""
    path = Path(directory) / filename
    if not path.exists():
        write_private(path, ec.generate_private_key(ec.SECP256R1()).private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    pem = read_private(path)
    nums = serialization.load_pem_private_key(pem, password=None).public_key().public_numbers()
    jwk = {"kty": "EC", "crv": "P-256", "x": _b64(nums.x), "y": _b64(nums.y)}
    # The platform's rule: sha256 of the canonical JWK (crv, kty, x, y; sorted keys, no spaces), first 16 hex.
    kid = hashlib.sha256(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return BuddyKeys(private_pem=pem, kid=kid, public_jwk={**jwk, "kid": kid, "alg": "ES256", "use": "sig"})
