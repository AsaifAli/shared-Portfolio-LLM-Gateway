from __future__ import annotations

import asyncio
import uuid

import pytest

from app.security import SessionStore


@pytest.fixture
def memory_store(monkeypatch):
    store = SessionStore(redis_client=None)
    monkeypatch.setattr(store, "_redis", None)
    return store


def run(coro):
    return asyncio.run(coro)


def test_owner_budget_reservations_are_atomic_under_concurrency(memory_store):
    owner = f"owner-{uuid.uuid4().hex}"

    async def exercise():
        return await asyncio.gather(*(
            memory_store.reserve_usage_budget(
                owner_scope=owner,
                session_id=f"session-{index}",
                reservation_id=f"reservation-{index}",
                reserved_tokens=10,
                owner_limit=100,
                session_limit=100,
                ttl_seconds=3600,
            )
            for index in range(24)
        ))

    accepted = run(exercise())
    assert sum(accepted) == 10


def test_session_budget_is_isolated_and_owner_budget_is_shared(memory_store):
    owner = f"owner-{uuid.uuid4().hex}"

    async def exercise():
        first = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="a-1",
            reserved_tokens=30,
            owner_limit=100,
            session_limit=50,
            ttl_seconds=3600,
        )
        second = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-b",
            reservation_id="b-1",
            reserved_tokens=30,
            owner_limit=100,
            session_limit=50,
            ttl_seconds=3600,
        )
        over_session = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-b",
            reservation_id="b-2",
            reserved_tokens=21,
            owner_limit=100,
            session_limit=50,
            ttl_seconds=3600,
        )
        other_owner = await memory_store.reserve_usage_budget(
            owner_scope="different-owner",
            session_id="session-c",
            reservation_id="c-1",
            reserved_tokens=100,
            owner_limit=100,
            session_limit=100,
            ttl_seconds=3600,
        )
        return first, second, over_session, other_owner

    assert run(exercise()) == (True, True, False, True)


def test_settlement_reconciles_reserved_tokens_to_reported_usage(memory_store):
    owner = f"owner-{uuid.uuid4().hex}"

    async def exercise():
        reserved = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="settle-1",
            reserved_tokens=80,
            owner_limit=100,
            session_limit=100,
            ttl_seconds=3600,
        )
        settled = await memory_store.settle_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="settle-1",
            actual_tokens=25,
            ttl_seconds=3600,
        )
        next_request = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="settle-2",
            reserved_tokens=75,
            owner_limit=100,
            session_limit=100,
            ttl_seconds=3600,
        )
        too_much = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="settle-3",
            reserved_tokens=1,
            owner_limit=100,
            session_limit=100,
            ttl_seconds=3600,
        )
        return reserved, settled, next_request, too_much

    assert run(exercise()) == (True, True, True, False)


def test_unknown_usage_consumes_the_full_reservation_and_settlement_is_idempotent(memory_store):
    owner = f"owner-{uuid.uuid4().hex}"

    async def exercise():
        reserved = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="unknown-usage",
            reserved_tokens=40,
            owner_limit=50,
            session_limit=50,
            ttl_seconds=3600,
        )
        first = await memory_store.settle_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="unknown-usage",
            actual_tokens=None,
            ttl_seconds=3600,
        )
        second = await memory_store.settle_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="unknown-usage",
            actual_tokens=1,
            ttl_seconds=3600,
        )
        blocked = await memory_store.reserve_usage_budget(
            owner_scope=owner,
            session_id="session-a",
            reservation_id="after-unknown",
            reserved_tokens=11,
            owner_limit=50,
            session_limit=50,
            ttl_seconds=3600,
        )
        return reserved, first, second, blocked

    assert run(exercise()) == (True, True, False, False)



from fastapi.testclient import TestClient

import app.main as main_module
from app.config import settings
from app.security import decode_jwt, store as gateway_store


client = TestClient(main_module.app)


@pytest.fixture
def isolated_gateway(monkeypatch):
    monkeypatch.setattr(gateway_store, "_redis", None)
    gateway_store._memory.clear()
    gateway_store._memory_budget_counters.clear()
    gateway_store._memory_budget_reservations.clear()
    monkeypatch.setattr(settings, "daily_token_budget_per_owner", 0)
    monkeypatch.setattr(settings, "daily_token_budget_per_session", 0)
    monkeypatch.setattr(settings, "max_output_tokens", 10)
    yield
    gateway_store._memory.clear()
    gateway_store._memory_budget_counters.clear()
    gateway_store._memory_budget_reservations.clear()


def _create_portfolio_session() -> str:
    response = client.post(
        "/v1/demo/session",
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": "test-provider-key-123456",
            "project": "portfolio",
            "ttl_seconds": 600,
        },
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def _daily_owner_counter_key(owner_scope: str, counter: str) -> str:
    owner_digest = __import__("hashlib").sha256(owner_scope.encode("utf-8")).hexdigest()
    bucket = __import__("time").strftime("%Y%m%d", __import__("time").gmtime())
    return f"llm:usage:{{{owner_digest}:{bucket}}}:owner:{counter}"


def test_chat_completion_rejects_owner_budget_before_provider_call(isolated_gateway, monkeypatch):
    settings.daily_token_budget_per_owner = 25
    token = _create_portfolio_session()
    provider_called = False

    async def unexpected_provider_call(*_args, **_kwargs):
        nonlocal provider_called
        provider_called = True
        raise AssertionError("Provider must not be called when the owner budget is exhausted.")

    monkeypatch.setattr(main_module, "complete", unexpected_provider_call)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 429
    assert "daily Gateway token budget" in response.json()["detail"]
    assert provider_called is False


def test_chat_completion_settles_actual_provider_usage(isolated_gateway, monkeypatch):
    settings.daily_token_budget_per_owner = 1000
    settings.daily_token_budget_per_session = 1000
    token = _create_portfolio_session()
    claims = decode_jwt(token)

    async def fake_complete(*_args, **_kwargs):
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }

    monkeypatch.setattr(main_module, "complete", fake_complete)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 200
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "used")][1] == 5
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "reserved")][1] == 0


def test_chat_completion_provider_failure_conservatively_consumes_reservation(isolated_gateway, monkeypatch):
    settings.daily_token_budget_per_owner = 1000
    token = _create_portfolio_session()
    claims = decode_jwt(token)

    async def failing_complete(*_args, **_kwargs):
        raise RuntimeError("simulated provider failure")

    monkeypatch.setattr(main_module, "complete", failing_complete)
    non_raising_client = TestClient(main_module.app, raise_server_exceptions=False)
    response = non_raising_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    expected_reservation = main_module._usage_reservation_upper_bound(
        {"messages": [{"role": "user", "content": "Hello"}]},
        max_output_tokens=settings.max_output_tokens,
    )
    assert response.status_code == 500
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "used")][1] == expected_reservation
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "reserved")][1] == 0


def test_chat_completion_provider_rate_limit_keeps_safe_http_status_and_consumes_reservation(isolated_gateway, monkeypatch):
    from app.llm import ProviderRateLimitError

    settings.daily_token_budget_per_owner = 1000
    token = _create_portfolio_session()
    claims = decode_jwt(token)

    async def rate_limited_complete(*_args, **_kwargs):
        raise ProviderRateLimitError(retry_after="7")

    monkeypatch.setattr(main_module, "complete", rate_limited_complete)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )

    expected_reservation = main_module._usage_reservation_upper_bound(
        {"messages": [{"role": "user", "content": "Hello"}]},
        max_output_tokens=settings.max_output_tokens,
    )
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "used")][1] == expected_reservation
    assert gateway_store._memory_budget_counters[_daily_owner_counter_key(claims["owner_scope"], "reserved")][1] == 0
