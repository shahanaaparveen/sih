import base64
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from contextlib import nullcontext
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import ec

BACKEND = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

import config
from services.auth import verify_access_token
from services.object_storage import SupabaseObjectStorage
from services.supabase_client import api_key_headers, create_supabase_client


TEST_SECRET_API_KEY = "sb" + "_secret_" + "test_only_not_a_credential"
TEST_SUPABASE_URL = "https://unit-test.supabase.co"


class SupabaseSdkHeaderTests(unittest.TestCase):
    def setUp(self):
        self.requests = []

        def handler(request):
            self.requests.append(request)
            path = request.url.path
            if path == "/rest/v1/aero3d_documents":
                return httpx.Response(200, json=[{"id": "doc-1"}])
            if path == "/rest/v1/rpc/aero3d_claim_job":
                return httpx.Response(200, json=[])
            if path == "/storage/v1/bucket":
                return httpx.Response(200, json=[])
            if path == "/storage/v1/object/private-results/project/result.bin":
                if request.method == "GET":
                    return httpx.Response(200, content=b"stored-result")
                if request.method == "POST":
                    return httpx.Response(200, json={"Key": "private-results/project/result.bin"})
            if path == "/storage/v1/object/sign/private-results/project/result.bin":
                return httpx.Response(200, json={"signedURL": "/object/sign/private-results/project/result.bin?token=fake"})
            if path == "/storage/v1/object/private-results":
                return httpx.Response(200, json={"message": "deleted"})
            return httpx.Response(404, json={"message": "unexpected test request"})

        self.http = httpx.Client(transport=httpx.MockTransport(handler))

    def tearDown(self):
        self.http.close()

    def test_pinned_sdk_default_is_known_to_duplicate_opaque_key_as_bearer(self):
        from supabase import create_client

        self.assertEqual(version("supabase"), "2.34.1")
        sdk_client = create_client(TEST_SUPABASE_URL, TEST_SECRET_API_KEY)
        self.assertEqual(sdk_client.options.headers.get("apiKey"), TEST_SECRET_API_KEY)
        self.assertEqual(sdk_client.options.headers.get("Authorization"), f"Bearer {TEST_SECRET_API_KEY}")

    def test_pinned_sdk_secret_client_routes_database_rpc_and_storage_with_apikey_only(self):
        self.assertEqual(version("supabase"), "2.34.1")
        from supabase.lib.client_options import SyncClientOptions

        sdk_client = create_supabase_client(
            TEST_SUPABASE_URL,
            TEST_SECRET_API_KEY,
            options=SyncClientOptions(httpx_client=self.http),
        )

        rows = sdk_client.table("aero3d_documents").select("id").execute().data
        self.assertEqual(rows, [{"id": "doc-1"}])
        rpc_rows = sdk_client.rpc("aero3d_claim_job", {"p_worker_id": "test-worker"}).execute().data
        self.assertEqual(rpc_rows, [])
        self.assertEqual(sdk_client.storage.list_buckets(), [])

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "result.bin")
            with open(source, "wb") as stream:
                stream.write(b"generated-result")
            storage = SupabaseObjectStorage.__new__(SupabaseObjectStorage)
            storage.client = sdk_client
            storage.upload_file("private-results", "project/result.bin", source)
            self.assertEqual(sdk_client.storage.from_("private-results").download("project/result.bin"), b"stored-result")
            signed = storage.signed_url("private-results", "project/result.bin", 60)
            self.assertIn("/object/sign/private-results/project/result.bin", signed)
            sdk_client.storage.from_("private-results").remove(["project/result.bin"])

        self.assertEqual(len(self.requests), 7)
        for request in self.requests:
            self.assertEqual(request.headers.get("apikey"), TEST_SECRET_API_KEY)
            self.assertIsNone(request.headers.get("authorization"), request.url.path)
        self.assertEqual(
            {(request.method, request.url.path) for request in self.requests},
            {
                ("GET", "/rest/v1/aero3d_documents"),
                ("POST", "/rest/v1/rpc/aero3d_claim_job"),
                ("GET", "/storage/v1/bucket"),
                ("POST", "/storage/v1/object/private-results/project/result.bin"),
                ("GET", "/storage/v1/object/private-results/project/result.bin"),
                ("POST", "/storage/v1/object/sign/private-results/project/result.bin"),
                ("DELETE", "/storage/v1/object/private-results"),
            },
        )

    def test_legacy_service_role_jwt_keeps_bearer_compatibility(self):
        header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        claims = base64.urlsafe_b64encode(b'{"role":"service_role"}').decode().rstrip("=")
        legacy_key = f"{header}.{claims}.synthetic-signature"
        headers = api_key_headers(legacy_key)
        self.assertEqual(headers["apikey"], legacy_key)
        self.assertEqual(headers["Authorization"], f"Bearer {legacy_key}")

        from supabase.lib.client_options import SyncClientOptions
        sdk_client = create_supabase_client(
            TEST_SUPABASE_URL,
            legacy_key,
            options=SyncClientOptions(httpx_client=self.http),
        )
        sdk_client.table("aero3d_documents").select("id").execute()
        request = self.requests[-1]
        self.assertEqual(request.headers.get("apikey"), legacy_key)
        self.assertEqual(request.headers.get("authorization"), f"Bearer {legacy_key}")

    def test_raw_download_uses_secret_apikey_only(self):
        class Response:
            def raise_for_status(self):
                pass

            def iter_bytes(self, _chunk_size):
                yield b"private-download"

        storage = SupabaseObjectStorage.__new__(SupabaseObjectStorage)
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "stored.bin")
            with patch.object(config.settings, "SUPABASE_SERVICE_ROLE_KEY", TEST_SECRET_API_KEY):
                with patch("httpx.stream", return_value=nullcontext(Response())) as stream:
                    storage.download_file("private-videos", "project/source.mp4", target)
            call = stream.call_args
            self.assertEqual(call.kwargs["headers"]["apikey"], TEST_SECRET_API_KEY)
            self.assertNotIn("Authorization", call.kwargs["headers"])
            with open(target, "rb") as file:
                self.assertEqual(file.read(), b"private-download")

    def test_tus_create_and_chunk_requests_use_secret_apikey_only(self):
        storage = SupabaseObjectStorage.__new__(SupabaseObjectStorage)
        create_calls, patch_calls = [], []

        def create_upload(_url, headers, **_kwargs):
            create_calls.append(dict(headers))
            return SimpleNamespace(headers={"location": "/upload/session"}, status_code=201, content=b"")

        def send_chunk(_url, data, headers, **_kwargs):
            patch_calls.append(dict(headers))
            offset = int(headers["upload-offset"]) + len(data)
            return SimpleNamespace(status_code=204, content=b"", headers={"upload-offset": str(offset)})

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "large.bin")
            with open(source, "wb") as stream:
                stream.truncate(6 * 1024 * 1024 + 1)
            with patch.object(config.settings, "SUPABASE_URL", TEST_SUPABASE_URL), \
                 patch.object(config.settings, "SUPABASE_SERVICE_ROLE_KEY", TEST_SECRET_API_KEY), \
                 patch("requests.post", side_effect=create_upload), \
                 patch("requests.patch", side_effect=send_chunk):
                storage.upload_file("private-videos", "project/large.bin", source)

        self.assertEqual(len(create_calls), 1)
        self.assertEqual(len(patch_calls), 2)
        for headers in create_calls + patch_calls:
            self.assertEqual(headers.get("apikey"), TEST_SECRET_API_KEY)
            self.assertNotIn("Authorization", headers)


class AsymmetricUserJwtTests(unittest.TestCase):
    def test_es256_user_access_token_is_verified_through_jwks(self):
        private_key = ec.generate_private_key(ec.SECP256R1())
        public_key = private_key.public_key()
        user_id = str(uuid4())
        now = datetime.now(timezone.utc)
        claims = {
            "sub": user_id,
            "aud": "authenticated",
            "iss": TEST_SUPABASE_URL + "/auth/v1",
            "iat": now,
            "exp": now + timedelta(minutes=3),
        }
        user_token = jwt.encode(claims, private_key, algorithm="ES256", headers={"kid": "test-kid"})
        jwks = SimpleNamespace(get_signing_key_from_jwt=lambda token: SimpleNamespace(key=public_key))

        with patch.object(config.settings, "SUPABASE_URL", TEST_SUPABASE_URL), \
             patch("services.auth._jwks_client", return_value=jwks) as get_jwks:
            self.assertEqual(verify_access_token(user_token), user_id)

        get_jwks.assert_called_once_with(TEST_SUPABASE_URL + "/auth/v1/.well-known/jwks.json")


if __name__ == "__main__":
    unittest.main()
