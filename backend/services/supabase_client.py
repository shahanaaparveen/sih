"""Server-side Supabase client setup for new and legacy API keys.

supabase-py 2.34.1 initializes every client with both ``apikey`` and
``Authorization: Bearer <supabase_key>``. New ``sb_secret_`` keys are opaque API
keys, not JWTs, so keep only the apikey header for them. Legacy service_role
JWTs retain the SDK's bearer header for compatibility.
"""
from __future__ import annotations

import base64
import json
from typing import Any, MutableMapping


def is_legacy_service_role_jwt(api_key: str) -> bool:
    """Identify legacy JWT service keys for header compatibility only.

    This does not verify a token or grant access; Supabase remains responsible
    for validating its signature and claims.
    """
    parts = api_key.split(".")
    if len(parts) != 3 or not parts[0].startswith("eyJ"):
        return False
    try:
        payload = parts[1] + ("=" * (-len(parts[1]) % 4))
        claims = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
        return claims.get("role") == "service_role"
    except (ValueError, UnicodeError, json.JSONDecodeError):
        return False


def api_key_headers(api_key: str) -> dict[str, str]:
    """Build API-key headers without treating opaque keys as bearer JWTs."""
    headers = {"apikey": api_key}
    if is_legacy_service_role_jwt(api_key):
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _replace_api_key_headers(headers: MutableMapping[str, Any], api_key: str) -> None:
    for name in list(headers):
        if name.lower() in {"apikey", "authorization"}:
            del headers[name]
    headers["apikey"] = api_key
    if is_legacy_service_role_jwt(api_key):
        headers["Authorization"] = f"Bearer {api_key}"


def create_supabase_client(url: str, api_key: str, options=None):
    """Create a pinned supabase-py client with safe server-key headers.

    The SDK's default header is correct for legacy JWT keys but invalid for
    opaque ``sb_secret_`` keys. Configure both the shared SDK headers and the
    Auth client's copy before any database or Storage subclient is created.
    """
    from supabase import create_client

    client = create_client(url, api_key, options=options)
    _replace_api_key_headers(client.options.headers, api_key)
    _replace_api_key_headers(client.auth._headers, api_key)
    return client
