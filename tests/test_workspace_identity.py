import hashlib
import hmac
import time
import uuid

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main as main_module
import app.security as security_module
from app.security import (
    SessionStore,
    owner_scope_for_workspace_client,
    workspace_identity_signature_payload,
    settings,
)


def _signed_headers(client_id: str, secret: str, timestamp: int | None = None):
    issued_at = int(time.time()) if timestamp is None else timestamp
    payload = f"studio-workspace-v1\n{client_id}\n{issued_at}".encode()
    signature = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return str(issued_at), signature


def test_workspace_client_identity_has_stable_scope_across_provider_sessions(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    client_id = str(uuid.uuid4())
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    timestamp, signature = _signed_headers(client_id, secret)

    first = owner_scope_for_workspace_client(client_id, timestamp, signature)
    second = owner_scope_for_workspace_client(client_id, timestamp, signature)

    assert len(first) == 64
    assert first == second


def test_workspace_client_identity_separates_clients(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)

    client_a = str(uuid.uuid4())
    client_b = str(uuid.uuid4())
    timestamp_a, signature_a = _signed_headers(client_a, secret)
    timestamp_b, signature_b = _signed_headers(client_b, secret)

    scope_a = owner_scope_for_workspace_client(client_a, timestamp_a, signature_a)
    scope_b = owner_scope_for_workspace_client(client_b, timestamp_b, signature_b)

    assert scope_a != scope_b


def test_workspace_client_identity_rejects_tampered_signature(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    client_id = str(uuid.uuid4())
    timestamp, _signature = _signed_headers(client_id, secret)

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client(client_id, timestamp, "0" * 64)
    assert error.value.status_code == 401


def test_workspace_client_identity_rejects_stale_timestamp(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    client_id = str(uuid.uuid4())
    stale_time = int(time.time()) - 300
    timestamp, signature = _signed_headers(client_id, secret, stale_time)

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client(client_id, timestamp, signature)
    assert error.value.status_code == 401


def test_workspace_client_identity_fails_closed_when_secret_is_missing(monkeypatch):
    monkeypatch.setattr(settings, "workspace_identity_secret", "")
    client_id = str(uuid.uuid4())
    timestamp, signature = _signed_headers(client_id, "irrelevant-secret")

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client(client_id, timestamp, signature)
    assert error.value.status_code == 503


def test_workspace_client_identity_rejects_malformed_client_id(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    timestamp, signature = _signed_headers("not-a-uuid", secret)

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client("not-a-uuid", timestamp, signature)
    assert error.value.status_code == 401


def test_workspace_client_identity_v2_binds_a_unique_nonce_and_stable_owner_scope(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    client_id = str(uuid.uuid4())
    nonce = "A" * 32
    timestamp = str(int(time.time()))
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    signature = hmac.new(
        secret.encode(),
        workspace_identity_signature_payload(client_id.lower(), timestamp, nonce),
        hashlib.sha256,
    ).hexdigest()

    first = owner_scope_for_workspace_client(client_id, timestamp, signature, nonce)
    second = owner_scope_for_workspace_client(client_id, timestamp, signature, nonce)

    assert len(first) == 64
    assert first == second


def test_workspace_client_identity_v2_rejects_nonce_mutation(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    client_id = str(uuid.uuid4())
    timestamp = str(int(time.time()))
    nonce = "A" * 32
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    signature = hmac.new(
        secret.encode(),
        workspace_identity_signature_payload(client_id.lower(), timestamp, nonce),
        hashlib.sha256,
    ).hexdigest()

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client(client_id, timestamp, signature, "B" * 32)
    assert error.value.status_code == 401


def test_workspace_client_identity_v2_rejects_malformed_nonce(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    client_id = str(uuid.uuid4())
    timestamp = str(int(time.time()))
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    signature = hmac.new(
        secret.encode(),
        workspace_identity_signature_payload(client_id.lower(), timestamp, "bad"),
        hashlib.sha256,
    ).hexdigest()

    with pytest.raises(HTTPException) as error:
        owner_scope_for_workspace_client(client_id, timestamp, signature, "bad")
    assert error.value.status_code == 401



def test_workspace_identity_nonce_is_consumed_once(monkeypatch):
    import asyncio

    monkeypatch.setattr(main_module, "store", SessionStore(redis_client=None))
    nonce = "C" * 32

    async def verify():
        await main_module._consume_workspace_identity_nonce(nonce)
        with pytest.raises(HTTPException) as error:
            await main_module._consume_workspace_identity_nonce(nonce)
        assert error.value.status_code == 401
        assert "already been used" in error.value.detail

    asyncio.run(verify())


def test_workspace_identity_nonce_store_outage_fails_closed(monkeypatch):
    import asyncio

    from app.security import SessionStoreUnavailable

    class UnavailableStore:
        async def set_if_absent(self, key, value, ttl):
            raise SessionStoreUnavailable("unavailable")

    monkeypatch.setattr(main_module, "store", UnavailableStore())

    async def verify():
        with pytest.raises(HTTPException) as error:
            await main_module._consume_workspace_identity_nonce("D" * 32)
        assert error.value.status_code == 503

    asyncio.run(verify())



def test_gateway_session_create_rejects_replayed_v2_workspace_assertion(monkeypatch):
    secret = "workspace-identity-secret-" + "x" * 48
    client_id = str(uuid.uuid4())
    nonce = "E" * 32
    timestamp = str(int(time.time()))
    monkeypatch.setattr(settings, "workspace_identity_secret", secret)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "redis_token", "")
    session_store = SessionStore(redis_client=None)
    monkeypatch.setattr(main_module, "store", session_store)
    monkeypatch.setattr(security_module, "store", session_store)

    signature = hmac.new(
        secret.encode(),
        workspace_identity_signature_payload(client_id.lower(), timestamp, nonce),
        hashlib.sha256,
    ).hexdigest()
    headers = {
        "X-Studio-Workspace-Client-Id": client_id,
        "X-Studio-Workspace-Timestamp": timestamp,
        "X-Studio-Workspace-Nonce": nonce,
        "X-Studio-Workspace-Signature": signature,
    }
    payload = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "api_key": "gateway-test-provider-key",
        "project": "portfolio",
        "ttl_seconds": 600,
    }

    client = TestClient(main_module.app)
    first = client.post("/v1/demo/session", headers=headers, json=payload)
    second = client.post("/v1/demo/session", headers=headers, json=payload)

    assert first.status_code == 200
    assert second.status_code == 401
    assert "already been used" in second.json()["detail"]
