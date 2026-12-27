"""Regression tests for #3653: BOLA/IDOR on /v1/secret/* via x-user-id.

Storage used to be selected by the bare, client-supplied ``x-user-id``
header, so knowing (or guessing) a user id was enough to list, read the
raw blob of, and delete that user's secret conversations, and to poll a
secret-sharing request and collect the confirmed workspace secret.

Now storage is namespaced by proof: hash(user_id, workspace_secret), or a
validated Basic-auth username.  Without proof a request only reaches the
plaintext/local namespace for that user id (documented tradeoff for
single-user local installs), never a secret-protected namespace.
Secret-sharing requests additionally require a per-request creator token
to poll/cancel, and workspace-secret proof to list/confirm.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from g4f.mcp import pa_provider as pa

# Optional dependencies of the encrypted/API flows below. The module
# itself imports without them, so guard the tests that need them:
# without the guards they error (not skip) in the minimum-requirements
# CI job, which is why this file must declare them explicitly.
try:
    import cryptography  # noqa: F401

    has_cryptography = True
except ImportError:
    has_cryptography = False

try:
    import fastapi  # noqa: F401

    has_fastapi = True
except ImportError:
    has_fastapi = False


class SecretStorageTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        env = mock.patch.dict(os.environ, {"G4F_DIR": str(base / "workspace")})
        env.start()
        self.addCleanup(env.stop)
        secret_dir = mock.patch.object(pa, "SECRET_DIR", base / "secret")
        secret_dir.start()
        self.addCleanup(secret_dir.stop)
        self.base = base


class TestSecretNamespaceBinding(SecretStorageTestCase):
    def save_encrypted(self):
        result = pa.save_secret_conversation(
            "alice",
            {"id": "c1", "title": "private", "items": [{"x": "MARKER"}]},
            "alice-secret",
        )
        self.assertTrue(result["saved"])

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_bare_user_id_cannot_list_read_blob_or_delete(self):
        self.save_encrypted()
        self.assertEqual(pa.list_secret_conversations("alice"), [])
        self.assertIsNone(pa.get_secret_conversation("alice", "c1"))
        self.assertIsNone(pa.get_secret_conversation_blob("alice", "c1"))
        self.assertFalse(pa.delete_secret_conversation("alice", "c1"))
        # The conversation is still there for the owner.
        self.assertEqual(
            [e["id"] for e in pa.list_secret_conversations("alice", "alice-secret")],
            ["c1"],
        )

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_wrong_secret_and_cross_user_are_denied(self):
        self.save_encrypted()
        for user_id, secret in (("alice", "wrong"), ("bob", "alice-secret")):
            with self.subTest(user_id=user_id, secret=secret):
                self.assertEqual(pa.list_secret_conversations(user_id, secret), [])
                self.assertIsNone(pa.get_secret_conversation(user_id, "c1", secret))
                self.assertIsNone(
                    pa.get_secret_conversation_blob(user_id, "c1", secret)
                )
                self.assertFalse(pa.delete_secret_conversation(user_id, "c1", secret))

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_legitimate_secret_flow_still_works(self):
        self.save_encrypted()
        conv = pa.get_secret_conversation("alice", "c1", "alice-secret")
        self.assertEqual(conv["items"], [{"x": "MARKER"}])
        self.assertTrue(pa.get_secret_conversation_blob("alice", "c1", "alice-secret"))
        self.assertTrue(pa.delete_secret_conversation("alice", "c1", "alice-secret"))
        self.assertEqual(pa.list_secret_conversations("alice", "alice-secret"), [])

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_sanitisation_collision_is_separated(self):
        self.assertNotEqual(
            pa.get_secret_workspace_dir("alice@example.com", "s"),
            pa.get_secret_workspace_dir("alice_example_com", "s"),
        )
        pa.save_secret_conversation(
            "alice@example.com", {"id": "c1", "items": []}, "s"
        )
        self.assertEqual(pa.list_secret_conversations("alice_example_com", "s"), [])
        self.assertEqual(
            len(pa.list_secret_conversations("alice@example.com", "s")), 1
        )

    def test_plaintext_local_flow_still_works(self):
        # Documented tradeoff: no workspace secret = plaintext namespace,
        # reachable by bare user id for single-user local installs.
        pa.save_secret_conversation("alice", {"id": "c1", "items": [{"x": 1}]})
        self.assertEqual(len(pa.list_secret_conversations("alice")), 1)
        self.assertIsNotNone(pa.get_secret_conversation("alice", "c1"))

    def test_basic_auth_namespace_is_not_reachable_by_bare_id(self):
        pa.save_secret_conversation(
            "alice", {"id": "c1", "items": []}, None, authenticated_user="alice"
        )
        self.assertEqual(pa.list_secret_conversations("alice"), [])
        self.assertEqual(
            pa.list_secret_conversations(
                "alice", None, authenticated_user="bob"
            ),
            [],
        )
        self.assertEqual(
            len(
                pa.list_secret_conversations(
                    "alice", None, authenticated_user="alice"
                )
            ),
            1,
        )


class TestSecretRequestBinding(SecretStorageTestCase):
    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_poll_requires_creator_token_and_does_not_burn_secret(self):
        pa.save_secret_conversation("alice", {"id": "c1", "items": []}, "alice-secret")
        created = pa.create_secret_request("alice", "new-device")
        self.assertTrue(created["request_token"])
        pa.confirm_secret_request("alice", created["request_id"], "alice-secret")
        for token in (None, "", "wrong-token"):
            result = pa.poll_secret_request("alice", created["request_id"], token)
            self.assertEqual(result["status"], "forbidden")
            self.assertNotIn("secret", result)
        # Failed polls did not consume the confirmed secret.
        result = pa.poll_secret_request(
            "alice", created["request_id"], created["request_token"]
        )
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["secret"], "alice-secret")
        # And it is handed out exactly once.
        result = pa.poll_secret_request(
            "alice", created["request_id"], created["request_token"]
        )
        self.assertEqual(result["status"], "not_found")

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_list_and_confirm_require_matching_secret(self):
        pa.save_secret_conversation("alice", {"id": "c1", "items": []}, "alice-secret")
        created = pa.create_secret_request("alice", "new-device")
        with self.assertRaises(PermissionError):
            pa.list_secret_requests("alice")
        with self.assertRaises(PermissionError):
            pa.list_secret_requests("alice", "wrong")
        listed = pa.list_secret_requests("alice", "alice-secret")
        self.assertEqual([r["id"] for r in listed], [created["request_id"]])
        self.assertNotIn("token_hash", listed[0])
        self.assertNotIn("secret", listed[0])
        with self.assertRaises(PermissionError):
            pa.confirm_secret_request("alice", created["request_id"], "attacker")
        self.assertTrue(
            pa.confirm_secret_request("alice", created["request_id"], "alice-secret")[
                "confirmed"
            ]
        )

    def test_delete_request_requires_token_or_secret_proof(self):
        created = pa.create_secret_request("alice", "new-device")
        with self.assertRaises(PermissionError):
            pa.delete_secret_request("alice", created["request_id"])
        self.assertTrue(
            pa.delete_secret_request(
                "alice", created["request_id"], created["request_token"]
            )
        )


class TestLegacyMigration(SecretStorageTestCase):
    def legacy_dir(self, user_id="alice"):
        legacy = self.base / "secret" / pa._legacy_safe_id(user_id)
        (legacy / "conversations").mkdir(parents=True)
        return legacy

    def test_plaintext_legacy_migrates_to_plaintext_namespace(self):
        legacy = self.legacy_dir()
        (legacy / "conversations" / "c1.json").write_text(
            json.dumps({"id": "c1", "items": []}), encoding="utf-8"
        )
        (legacy / "conversations" / "index.json").write_text(
            json.dumps([{"id": "c1", "title": "old"}]), encoding="utf-8"
        )
        self.assertEqual(
            [e["id"] for e in pa.list_secret_conversations("alice")], ["c1"]
        )
        self.assertFalse(legacy.exists())

    @unittest.skipUnless(has_cryptography, "cryptography is not installed")
    def test_encrypted_legacy_needs_the_secret_to_migrate(self):
        legacy = self.legacy_dir()
        (legacy / "conversations" / "c1.json").write_bytes(
            pa._encrypt_json_file({"id": "c1", "items": [{"x": 1}]}, "alice-secret")
        )
        (legacy / "conversations" / "index.json").write_text(
            json.dumps([{"id": "c1", "title": "old"}]), encoding="utf-8"
        )
        # Bare id and wrong secret neither see nor claim the legacy data.
        self.assertEqual(pa.list_secret_conversations("alice"), [])
        self.assertEqual(pa.list_secret_conversations("alice", "wrong"), [])
        self.assertTrue((legacy / "conversations" / "c1.json").exists())
        # The owner, proving the secret by decrypting, migrates it.
        self.assertEqual(
            [e["id"] for e in pa.list_secret_conversations("alice", "alice-secret")],
            ["c1"],
        )
        self.assertFalse(legacy.exists())
        self.assertIsNotNone(pa.get_secret_conversation("alice", "c1", "alice-secret"))


@unittest.skipUnless(
    has_fastapi and has_cryptography, "fastapi/cryptography not installed"
)
class TestSecretApiRoutes(SecretStorageTestCase):
    """End-to-end through the FastAPI routes (both header flows)."""

    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient

        import g4f.api as api_module
        from g4f.config import AppConfig

        self.AppConfig = AppConfig
        for attr, value in (("dev", False), ("gui", False), ("demo", False),
                            ("g4f_api_key", None)):
            patcher = mock.patch.object(AppConfig, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(api_module.create_app(), raise_server_exceptions=False)
        self.secret_headers = {
            "x-user-id": "alice",
            "x-workspace-secret": "alice-secret",
        }

    def test_secret_conversation_routes_require_the_secret(self):
        response = self.client.post(
            "/v1/secret/conversations",
            json={"id": "c1", "title": "private", "items": [{"x": "MARKER"}]},
            headers=self.secret_headers,
        )
        self.assertEqual(response.status_code, 200, response.text)
        bare = {"x-user-id": "alice"}
        wrong = {"x-user-id": "alice", "x-workspace-secret": "wrong"}
        for headers in (bare, wrong):
            self.assertEqual(
                self.client.get("/v1/secret/conversations", headers=headers).json(),
                {"conversations": []},
            )
            self.assertEqual(
                self.client.get(
                    "/v1/secret/conversations/c1",
                    headers={**headers, "x-raw-blob": "true"},
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.delete(
                    "/v1/secret/conversations/c1", headers=headers
                ).status_code,
                404,
            )
        listed = self.client.get(
            "/v1/secret/conversations", headers=self.secret_headers
        ).json()
        self.assertEqual([e["id"] for e in listed["conversations"]], ["c1"])
        self.assertEqual(
            self.client.delete(
                "/v1/secret/conversations/c1", headers=self.secret_headers
            ).status_code,
            200,
        )

    def test_secret_request_flow_requires_token_and_secret(self):
        self.client.post(
            "/v1/secret/conversations",
            json={"id": "c1", "items": []},
            headers=self.secret_headers,
        )
        created = self.client.post(
            "/v1/secret/request",
            json={"device_name": "new-device"},
            headers={"x-user-id": "alice"},
        ).json()
        self.assertTrue(created["request_token"])
        # Listing without / with the wrong secret is forbidden.
        self.assertEqual(
            self.client.get(
                "/v1/secret/requests", headers={"x-user-id": "alice"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/v1/secret/requests",
                headers={"x-user-id": "alice", "x-workspace-secret": "wrong"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/v1/secret/requests", headers=self.secret_headers
            ).status_code,
            200,
        )
        confirmed = self.client.post(
            "/v1/secret/request/confirm",
            json={
                "request_id": created["request_id"],
                "workspace_secret": "alice-secret",
            },
            headers={"x-user-id": "alice"},
        )
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        # Polling with only user id + request id cannot collect the secret.
        poll = self.client.get(
            f"/v1/secret/request/{created['request_id']}",
            headers={"x-user-id": "alice"},
        )
        self.assertEqual(poll.status_code, 403)
        self.assertNotIn("alice-secret", poll.text)
        poll = self.client.get(
            f"/v1/secret/request/{created['request_id']}",
            headers={
                "x-user-id": "alice",
                "x-secret-request-token": created["request_token"],
            },
        )
        self.assertEqual(poll.status_code, 200)
        self.assertEqual(poll.json()["secret"], "alice-secret")

    def test_basic_auth_username_is_the_identity(self):
        from fastapi.testclient import TestClient

        import g4f.api as api_module

        def basic(username):
            token = base64.b64encode(f"{username}:shared-key".encode()).decode()
            return {"Authorization": f"Basic {token}"}

        with mock.patch.object(self.AppConfig, "g4f_api_key", "shared-key"):
            client = TestClient(api_module.create_app(), raise_server_exceptions=False)
            saved = client.post(
                "/v1/secret/conversations",
                json={"id": "c1", "items": []},
                headers=basic("alice"),
            )
            self.assertEqual(saved.status_code, 200, saved.text)
            # Another Basic user, and a shared-key holder claiming alice via
            # x-user-id, both land in different (empty) namespaces.
            self.assertEqual(
                client.get("/v1/secret/conversations", headers=basic("bob")).json(),
                {"conversations": []},
            )
            self.assertEqual(
                client.get(
                    "/v1/secret/conversations",
                    headers={
                        "Authorization": "Bearer shared-key",
                        "x-user-id": "alice",
                    },
                ).json(),
                {"conversations": []},
            )
            listed = client.get(
                "/v1/secret/conversations", headers=basic("alice")
            ).json()
            self.assertEqual([e["id"] for e in listed["conversations"]], ["c1"])


if __name__ == "__main__":
    unittest.main()
