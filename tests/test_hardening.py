import asyncio

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.config import ModelConfig, settings
from app.llm import ProviderError, complete
from app.main import RequestSizeLimitMiddleware, app


client = TestClient(app)


def _model():
    return ModelConfig(
        id="test-model",
        provider="openai",
        model_id="gpt-4o-mini",
    )


def _request():
    return {"messages": [{"role": "user", "content": "Hello"}]}


def test_default_output_token_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(settings, "max_output_tokens", 512)

    kwargs = llm._build_openai_kwargs(_model(), _request())

    assert kwargs["max_completion_tokens"] == 512
    assert "max_tokens" not in kwargs


def test_max_completion_tokens_are_capped(monkeypatch):
    monkeypatch.setattr(settings, "max_output_tokens", 256)

    kwargs = llm._build_openai_kwargs(
        _model(),
        {
            **_request(),
            "max_tokens": 100,
            "max_completion_tokens": 1000,
        },
    )

    assert kwargs["max_completion_tokens"] == 256
    assert "max_tokens" not in kwargs


def test_provider_exception_is_sanitized(monkeypatch):
    class FakeCompletions:
        async def create(self, **_kwargs):
            raise RuntimeError(
                "Sensitive upstream detail: sk-secret-example"
            )

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

        async def close(self):
            return None

    monkeypatch.setattr(
        llm,
        "_openai_client",
        lambda *_args: FakeClient(),
    )

    with pytest.raises(ProviderError) as error:
        asyncio.run(
            complete(_model(), "test-api-key", _request())
        )

    assert "sk-secret-example" not in str(error.value)


def test_request_size_middleware_rejects_content_length():
    app_called = False
    sent_messages = []

    async def downstream(scope, receive, send):
        nonlocal app_called
        app_called = True

    async def receive():
        raise AssertionError(
            "Oversized Content-Length should be rejected before reading"
        )

    async def send(message):
        sent_messages.append(message)

    middleware = RequestSizeLimitMiddleware(
        downstream,
        max_bytes=5,
    )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-length", b"6")],
    }

    asyncio.run(middleware(scope, receive, send))

    assert app_called is False
    assert sent_messages[0]["status"] == 413


def test_request_size_middleware_rejects_chunked_body():
    app_called = False
    sent_messages = []
    incoming = [
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": False},
    ]

    async def downstream(scope, receive, send):
        nonlocal app_called
        app_called = True

    async def receive():
        return incoming.pop(0)

    async def send(message):
        sent_messages.append(message)

    middleware = RequestSizeLimitMiddleware(
        downstream,
        max_bytes=5,
    )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }

    asyncio.run(middleware(scope, receive, send))

    assert app_called is False
    assert sent_messages[0]["status"] == 413


def test_session_ttl_is_capped_by_server_setting(monkeypatch):
    monkeypatch.setattr(settings, "session_ttl_seconds", 600)

    response = client.post(
        "/v1/demo/session",
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": "test-api-key-123456",
            "project": "gateway-test",
            "ttl_seconds": 3600,
        },
    )

    assert response.status_code == 200
    assert response.json()["expires_in"] == 600


def test_readiness_endpoint():
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_session_status_requires_bearer_token():
    response = client.get("/v1/demo/session/status")
    assert response.status_code == 401



def test_chat_request_rejects_messages_without_a_supported_role():
    from pydantic import ValidationError
    from app.models import ChatCompletionRequest

    with pytest.raises(ValidationError, match="supported role"):
        ChatCompletionRequest(messages=[{"role": "root", "content": "Hello"}])


def test_chat_request_rejects_non_text_non_parts_message_content():
    from pydantic import ValidationError
    from app.models import ChatCompletionRequest

    with pytest.raises(ValidationError, match="content must be text"):
        ChatCompletionRequest(messages=[{"role": "user", "content": {"unexpected": "object"}}])


def test_chat_request_rejects_excessive_nested_payload_depth():
    from pydantic import ValidationError
    from app.models import ChatCompletionRequest

    nested = "leaf"
    for _ in range(14):
        nested = [nested]
    with pytest.raises(ValidationError, match="nesting is too deep"):
        ChatCompletionRequest(messages=[{"role": "user", "content": nested}])


def test_chat_request_accepts_supported_multimodal_content_parts():
    from app.models import ChatCompletionRequest

    request = ChatCompletionRequest(messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},
        ],
    }])
    assert len(request.messages) == 1



def _legacy_jwt_without_key_id(secret, session_id):
    import jwt
    import time

    now = int(time.time())
    return jwt.encode(
        {
            "iss": "portfolio-llm-gateway",
            "sub": session_id,
            "sid": session_id,
            "provider": "openai",
            "model": "gpt-4o-mini",
            "project": "portfolio",
            "session_project": "portfolio",
            "owner_scope": "a" * 64,
            "iat": now,
            "exp": now + 600,
            "jti": "legacy-rotation-test",
        },
        secret,
        algorithm="HS256",
    )


def test_jwt_previous_secret_verifies_existing_tokens_but_new_tokens_use_current_secret(monkeypatch):
    import jwt
    from app.security import create_jwt, decode_jwt

    previous = "previous-jwt-signing-secret-" + "p" * 40
    current = "current-jwt-signing-secret-" + "c" * 40
    monkeypatch.setattr(settings, "jwt_secret", previous)
    monkeypatch.setattr(settings, "jwt_previous_secrets", [])
    previous_token = _legacy_jwt_without_key_id(previous, "session-rotation")

    monkeypatch.setattr(settings, "jwt_secret", current)
    monkeypatch.setattr(settings, "jwt_previous_secrets", [previous])
    assert decode_jwt(previous_token)["sid"] == "session-rotation"

    new_token = create_jwt(
        "session-current",
        "openai",
        "gpt-4o-mini",
        "portfolio",
        600,
    )
    new_claims = jwt.decode(
        new_token,
        current,
        algorithms=["HS256"],
        issuer="portfolio-llm-gateway",
    )
    assert new_claims["sid"] == "session-current"
    with pytest.raises(jwt.InvalidTokenError):
        jwt.decode(new_token, previous, algorithms=["HS256"])


def test_jwt_previous_secret_is_rejected_after_rotation_overlap_is_removed(monkeypatch):
    from fastapi import HTTPException
    from app.security import create_jwt, decode_jwt

    previous = "previous-jwt-signing-secret-" + "p" * 40
    current = "current-jwt-signing-secret-" + "c" * 40
    monkeypatch.setattr(settings, "jwt_secret", previous)
    token = _legacy_jwt_without_key_id(previous, "session-retired")
    monkeypatch.setattr(settings, "jwt_secret", current)
    monkeypatch.setattr(settings, "jwt_previous_secrets", [])
    with pytest.raises(HTTPException) as error:
        decode_jwt(token)
    assert error.value.status_code == 401
