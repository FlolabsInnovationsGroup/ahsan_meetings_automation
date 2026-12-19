"""The buddy's own ES256 key pair, created on first start in the data dir (mode 600)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec


def _b64(n: int) -> str:
    return base64.urlsafe_b64encode(n.to_bytes(32, "big")).rstrip(b"=").decode()


@dataclass
class BuddyKeys:
    private_pem: bytes
    kid: str
    public_jwk: dict


def load_or_create_keys(directory: Path) -> BuddyKeys:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "buddy-es256.pem"
    if path.exists():
        pem = path.read_bytes()
        private = serialization.load_pem_private_key(pem, password=None)
    else:
        private = ec.generate_private_key(ec.SECP256R1())
        pem = private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(pem)
    nums = private.public_key().public_numbers()
    jwk = {"kty": "EC", "crv": "P-256", "x": _b64(nums.x), "y": _b64(nums.y)}
    # The hub's rule: sha256 of the canonical JWK (crv, kty, x, y; sorted keys, no spaces), first 16 hex.
    kid = hashlib.sha256(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    jwk.update({"kid": kid, "alg": "ES256", "use": "sig"})
    return BuddyKeys(private_pem=pem, kid=kid, public_jwk=jwk)
