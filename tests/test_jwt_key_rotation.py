import time

import jwt
import pytest
from fastapi import HTTPException

from app.config import settings
from app.security import create_jwt, decode_jwt


CURRENT_SECRET = "current-gateway-signing-secret-" + "c" * 32
PREVIOUS_SECRET = "previous-gateway-signing-secret-" + "p" * 32


def _claims():
    now = int(time.time())
    return {
        "iss": "portfolio-llm-gateway",
        "sub": "session-123",
        "sid": "session-123",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "project": "portfolio",
        "session_project": "portfolio",
        "owner_scope": "a" * 64,
        "iat": now,
        "exp": now + 300,
        "jti": "rotation-test",
    }


def _token(secret: str, kid: str | None = None) -> str:
    headers = {"kid": kid} if kid is not None else None
    return jwt.encode(_claims(), secret, algorithm="HS256", headers=headers)


def _configure(monkeypatch, *, previous_keys=None, legacy_previous=None):
    monkeypatch.setattr(settings, "jwt_secret", CURRENT_SECRET)
    monkeypatch.setattr(settings, "jwt_key_id", "current-2026-12", raising=False)
    monkeypatch.setattr(settings, "jwt_previous_keys", previous_keys or {}, raising=False)
    monkeypatch.setattr(settings, "jwt_previous_secrets", legacy_previous or [])


def test_new_gateway_tokens_include_the_active_key_id(monkeypatch):
    _configure(monkeypatch)

    token = create_jwt(
        "session-123",
        "openai",
        "gpt-4o-mini",
        "portfolio",
        300,
        owner_scope="a" * 64,
    )

    assert jwt.get_unverified_header(token)["kid"] == "current-2026-12"
    assert decode_jwt(token)["sid"] == "session-123"


def test_decoder_selects_a_previous_signing_key_by_kid(monkeypatch):
    _configure(monkeypatch, previous_keys={"previous-2026-11": PREVIOUS_SECRET})

    token = _token(PREVIOUS_SECRET, "previous-2026-11")

    assert decode_jwt(token)["sid"] == "session-123"


def test_unknown_kid_never_falls_back_to_the_active_signing_key(monkeypatch):
    _configure(monkeypatch)

    token = _token(CURRENT_SECRET, "unrecognized-key")

    with pytest.raises(HTTPException) as error:
        decode_jwt(token)

    assert error.value.status_code == 401


def test_kid_must_match_the_key_that_signed_the_token(monkeypatch):
    _configure(monkeypatch, previous_keys={"previous-2026-11": PREVIOUS_SECRET})

    token = _token(CURRENT_SECRET, "previous-2026-11")

    with pytest.raises(HTTPException) as error:
        decode_jwt(token)

    assert error.value.status_code == 401


def test_legacy_tokens_without_kid_remain_verifiable_during_overlap(monkeypatch):
    _configure(monkeypatch, legacy_previous=[PREVIOUS_SECRET])

    token = _token(PREVIOUS_SECRET)

    assert decode_jwt(token)["sid"] == "session-123"
