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
