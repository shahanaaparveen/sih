"""Supabase Auth access-token verification for the API boundary."""
from functools import lru_cache
from uuid import UUID

import jwt
from jwt import PyJWKClient

from config import settings


@lru_cache(maxsize=8)
def _jwks_client(url: str) -> PyJWKClient:
    return PyJWKClient(url, cache_keys=True, timeout=5)


def verify_access_token(token: str) -> str:
    try:
        header = jwt.get_unverified_header(token)
        algorithm = header.get("alg")
        if algorithm == "HS256":
            if not settings.SUPABASE_JWT_SECRET:
                raise ValueError("HS256 token verification is not configured")
            key = settings.SUPABASE_JWT_SECRET
        elif algorithm in {"ES256", "RS256"}:
            jwks_url = settings.SUPABASE_URL.rstrip("/") + "/auth/v1/.well-known/jwks.json"
            key = _jwks_client(jwks_url).get_signing_key_from_jwt(token).key
        else:
            raise ValueError("Unsupported JWT signing algorithm")

        claims = jwt.decode(token, key, algorithms=[algorithm], audience="authenticated",
                            issuer=settings.SUPABASE_URL.rstrip("/") + "/auth/v1",
                            options={"require": ["exp", "sub", "iss", "aud"]})
        return str(UUID(claims["sub"]))
    except Exception as exc:
        raise ValueError("Invalid or expired Supabase access token") from exc
