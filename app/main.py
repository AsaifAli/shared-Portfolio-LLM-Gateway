from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from typing import Any
import logging

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .config import model_config_for_user, settings
from .llm import (
    ProviderError,
    ProviderRateLimitError,
    complete,
    prepare_stream,
)
from .models import (
    ChatCompletionRequest,
    ProviderModel,
    ProvidersResponse,
    RevokeResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionHandoffRequest,
    SessionHandoffResponse,
    SessionExchangeRequest,
    SessionExchangeResponse,
)
from .handoff import (
    HANDOFF_CODE_TTL_SECONDS,
    exchange_session_handoff,
    issue_session_handoff,
)
from .security import (
    create_jwt,
    decrypt_secret,
    encrypt_secret,
    enforce_rate_limit,
    enforce_session_create_rate_limit,
    load_session_context,
    load_session_from_request,
    new_session_id,
    owner_scope_for_session,
    owner_scope_for_user,
    owner_scope_for_workspace_client,
    verify_supabase_access_token,
    store,
    SessionStoreUnavailable,
)


settings.validate_runtime()
logger = logging.getLogger(__name__)


async def _consume_workspace_identity_nonce(nonce: str) -> None:
    """Consume a v2 workspace assertion nonce once in the shared session store."""
    digest = hashlib.sha256(nonce.encode("ascii")).hexdigest()
    try:
        consumed = await store.set_if_absent(
            f"llm:workspace-identity-nonce:{digest}",
            "1",
            120,
        )
    except SessionStoreUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Workspace identity replay protection is temporarily unavailable.",
        ) from exc
    if not consumed:
        raise HTTPException(
            status_code=401,
            detail="Workspace identity assertion has already been used.",
        )

class RequestSizeLimitMiddleware:
    """
    Enforce a request-body limit before FastAPI parses the body.

    This checks Content-Length when present and also counts streamed
    request chunks, so requests without Content-Length are bounded too.
    """

    def __init__(
        self,
        app: Any,
        max_bytes: int,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _send_error(
        self,
        send: Any,
        status_code: int,
        message: str,
    ) -> None:
        body = json.dumps(
            {"detail": message}
        ).encode("utf-8")

        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })

        await send({
            "type": "http.response.body",
            "body": body,
            "more_body": False,
        })

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or not scope.get("path", "").startswith("/v1/")
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")

        if content_length is not None:
            try:
                declared_length = int(content_length)
            except (TypeError, ValueError):
                await self._send_error(
                    send,
                    400,
                    "Invalid Content-Length header",
                )
                return

            if declared_length < 0:
                await self._send_error(
                    send,
                    400,
                    "Invalid Content-Length header",
                )
                return

            if declared_length > self.max_bytes:
                await self._send_error(
                    send,
                    413,
                    "Request body too large",
                )
                return

        chunks: list[bytes] = []
        total_bytes = 0

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")
            total_bytes += len(chunk)

            if total_bytes > self.max_bytes:
                await self._send_error(
                    send,
                    413,
                    "Request body too large",
                )
                return

            chunks.append(chunk)

            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered

            if not delivered:
                delivered = True

                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": False,
                }

            return await receive()

        await self.app(
            scope,
            replay_receive,
            send,
        )


app = FastAPI(
    title=settings.app_name,
    version="1.1.0",
)

app.add_middleware(
    RequestSizeLimitMiddleware,
    max_bytes=settings.max_input_bytes,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_origin_regex=settings.allow_origin_regex or None,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

@app.exception_handler(SessionStoreUnavailable)
async def session_store_unavailable_handler(
    request: Request,
    exc: SessionStoreUnavailable,
):
    logger.warning(
        "Returning 503 because the session store is unavailable: path=%s",
        request.url.path,
    )

    return JSONResponse(
        status_code=503,
        headers={"Retry-After": "5"},
        content={
            "detail": "Session store is temporarily unavailable."
        },
    )

@app.get("/healthz")
@app.get("/v1/health")
async def health() -> dict[str, str]:
    # Liveness only: confirms that the process is responding.
    return {
        "status": "ok",
        "service": settings.app_name,
    }


@app.get("/readyz")
@app.get("/v1/ready")
async def readiness() -> dict[str, str]:
    if not await store.ping():
        raise HTTPException(
            status_code=503,
            detail="Session store is unavailable",
            headers={"Retry-After": "5"},
        )

    return {
        "status": "ready",
        "service": settings.app_name,
        "session_store": store.backend,
    }


@app.get("/v1/providers", response_model=ProvidersResponse)
async def providers() -> ProvidersResponse:
    return ProvidersResponse(
        providers=[
            ProviderModel(
                id=model.id,
                provider=model.provider,
                model_id=model.model_id,
                label=model.label,
                recommended=model.recommended,
            )
            for model in settings.models.values()
        ]
    )


@app.get("/v1/models")
async def models() -> dict[str, list[dict[str, object]]]:
    return {
        "data": [
            {
                "id": model.id,
                "object": "model",
                "owned_by": model.provider,
                "model_id": model.model_id,
                "recommended": model.recommended,
            }
            for model in settings.models.values()
        ]
    }


@app.post(
    "/v1/demo/session",
    response_model=SessionCreateResponse,
)
async def create_session(
    payload: SessionCreateRequest,
    request: Request,
) -> SessionCreateResponse:
    await enforce_session_create_rate_limit(
        request.client.host if request.client else "unknown"
    )

    try:
        model_config_for_user(
            payload.provider,
            payload.model,
            allowed_models=(
                settings.models
                if (
                    payload.project.strip().lower() == "portfolio"
                    and not payload.allow_custom_model
                )
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    api_key = payload.api_key

    if not api_key:
        fallback_matches = (
            settings.fallback_api_key
            and settings.fallback_provider == payload.provider
            and settings.fallback_model_id == payload.model
        )

        if not fallback_matches:
            raise HTTPException(
                status_code=400,
                detail=(
                    "A provider API key is required for this session"
                ),
            )

        api_key = settings.fallback_api_key

    # The configured server TTL is the maximum session lifetime.
    requested_ttl = (
        payload.ttl_seconds
        if payload.ttl_seconds is not None
        else settings.session_ttl_seconds
    )

    ttl = min(
        requested_ttl,
        settings.session_ttl_seconds,
    )

    sid = new_session_id()
    authorization = request.headers.get("authorization", "")
    auth_parts = authorization.split()
    if authorization and (
        len(auth_parts) != 2 or auth_parts[0].lower() != "bearer"
    ):
        raise HTTPException(status_code=401, detail="Invalid Supabase authorization header")

    workspace_client_id = request.headers.get("x-studio-workspace-client-id", "")
    workspace_timestamp = request.headers.get("x-studio-workspace-timestamp", "")
    workspace_signature = request.headers.get("x-studio-workspace-signature", "")
    workspace_nonce = request.headers.get("x-studio-workspace-nonce", "")
    workspace_identity_values = (
        workspace_client_id,
        workspace_timestamp,
        workspace_signature,
    )
    has_workspace_identity = any(workspace_identity_values) or bool(workspace_nonce)

    if has_workspace_identity and not all(workspace_identity_values):
        raise HTTPException(status_code=401, detail="Incomplete workspace identity assertion")

    if auth_parts and has_workspace_identity:
        raise HTTPException(
            status_code=400,
            detail="Use either a verified Supabase identity or a signed workspace identity, not both.",
        )

    if has_workspace_identity:
        if payload.project.strip().lower() != "portfolio":
            raise HTTPException(
                status_code=400,
                detail="Workspace identity can only create a portfolio BYOK session.",
            )
        owner_scope = owner_scope_for_workspace_client(
            workspace_client_id,
            workspace_timestamp,
            workspace_signature,
            workspace_nonce or None,
        )
        if workspace_nonce:
            await _consume_workspace_identity_nonce(workspace_nonce)
    elif auth_parts:
        # A supplied identity token must validate; never silently downgrade an
        # expired/invalid authenticated request into an anonymous BYOK scope.
        supabase_user_id = await verify_supabase_access_token(auth_parts[1])
        owner_scope = owner_scope_for_user(supabase_user_id)
    else:
        # Public Technical Lab BYOK remains anonymous and per-session scoped.
        owner_scope = owner_scope_for_session(sid)

    record = {
        "sid": sid,
        "provider": payload.provider,
        "model": payload.model,
        "project": payload.project,
        "owner_scope": owner_scope,
        "workspace_identity_bound": has_workspace_identity,
        "allow_custom_model": payload.allow_custom_model,
        "credential": encrypt_secret(api_key),
        "created_at": int(time.time()),
    }

    await store.set(
        f"llm:session:{sid}",
        json.dumps(record),
        ttl,
    )

    token = create_jwt(
        sid,
        payload.provider,
        payload.model,
        payload.project,
        ttl,
        owner_scope=owner_scope,
    )

    return SessionCreateResponse(
        access_token=token,
        expires_in=ttl,
        provider=payload.provider,
        model=payload.model,
        project=payload.project,
    )


@app.post(
    "/v1/demo/session/handoff",
    response_model=SessionHandoffResponse,
)
async def create_handoff(
    payload: SessionHandoffRequest,
    request: Request,
    response: Response,
) -> SessionHandoffResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    claims, session = await load_session_context(request)

    await enforce_rate_limit(
        session["sid"],
        request.client.host if request.client else "unknown",
    )

    code = await issue_session_handoff(
        claims,
        session,
        payload.project,
    )

    return SessionHandoffResponse(
        code=code,
        expires_in=HANDOFF_CODE_TTL_SECONDS,
        project=payload.project,
    )


@app.post(
    "/v1/demo/session/exchange",
    response_model=SessionExchangeResponse,
)
async def exchange_handoff(
    payload: SessionExchangeRequest,
    request: Request,
    response: Response,
) -> SessionExchangeResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    await enforce_session_create_rate_limit(
        request.client.host if request.client else "unknown"
    )

    identity_headers = (
        request.headers.get("x-studio-workspace-client-id", ""),
        request.headers.get("x-studio-workspace-timestamp", ""),
        request.headers.get("x-studio-workspace-signature", ""),
    )
    workspace_nonce = request.headers.get("x-studio-workspace-nonce", "")
    has_identity = any(identity_headers) or bool(workspace_nonce)
    if has_identity and not all(identity_headers):
        raise HTTPException(status_code=401, detail="Incomplete workspace identity assertion.")

    expected_owner_scope = None
    if has_identity:
        expected_owner_scope = owner_scope_for_workspace_client(
            *identity_headers,
            workspace_nonce or None,
        )
        if workspace_nonce:
            await _consume_workspace_identity_nonce(workspace_nonce)

    return await exchange_session_handoff(
        payload.code,
        payload.project,
        expected_owner_scope=expected_owner_scope,
    )


@app.get("/v1/demo/session/status")
async def session_status(
    request: Request,
) -> dict[str, object]:
    claims, record = await load_session_context(request)

    return {
        "active": True,
        "sid": claims["sid"],
        "provider": record["provider"],
        "model": record["model"],
        "project": claims["project"],
        "session_project": record["project"],
        "owner_scope": record.get("owner_scope") or owner_scope_for_session(claims["sid"]),
        "expires_at": claims["exp"],
    }


@app.post(
    "/v1/demo/session/revoke",
    response_model=RevokeResponse,
)
async def revoke_session(
    request: Request,
) -> RevokeResponse:
    session = await load_session_from_request(request)

    await store.delete(
        f"llm:session:{session['sid']}"
    )

    return RevokeResponse()


def _daily_budget_window() -> tuple[str, int]:
    """Return the current UTC date bucket and seconds until its expiry."""
    now = int(time.time())
    bucket = time.strftime("%Y%m%d", time.gmtime(now))
    ttl = 86400 - (now % 86400) + 60
    return bucket, ttl


def _usage_reservation_upper_bound(
    body: dict[str, Any],
    *,
    max_output_tokens: int,
) -> int:
    """Conservatively reserve serialized input bytes plus the maximum output."""
    messages = body.get("messages", [])
    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    input_upper_bound = len(serialized.encode("utf-8"))
    requested_output = body.get("max_completion_tokens") or body.get("max_tokens") or max_output_tokens
    output_upper_bound = min(max(1, int(requested_output)), max_output_tokens)
    return max(1, input_upper_bound + output_upper_bound)


def _usage_tokens(response: Any) -> int | None:
    """Read provider-reported total tokens without interpreting missing usage as zero."""
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return None

    def value(name: str) -> int | None:
        raw = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
            or raw < 0
        ):
            return None
        return int(raw)

    total = value("total_tokens")
    if total is not None:
        return total
    prompt = value("prompt_tokens")
    completion = value("completion_tokens")
    if prompt is None and completion is None:
        return None
    return (prompt or 0) + (completion or 0)


def _stream_event_usage_tokens(event: str) -> int | None:
    for line in str(event or "").splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            usage = _usage_tokens(payload)
            if usage is not None:
                return usage
    return None


async def _reserve_daily_usage(session: dict[str, Any], body: dict[str, Any]) -> dict[str, Any] | None:
    owner_limit = settings.daily_token_budget_per_owner
    session_limit = settings.daily_token_budget_per_session
    if owner_limit <= 0 and session_limit <= 0:
        return None

    session_id = str(session.get("sid") or "").strip()
    if not session_id:
        raise HTTPException(status_code=401, detail="Invalid Gateway session.")
    owner_scope = str(session.get("owner_scope") or owner_scope_for_session(session_id))
    bucket_id, ttl_seconds = _daily_budget_window()
    reservation_id = uuid.uuid4().hex
    reserved_tokens = _usage_reservation_upper_bound(
        body,
        max_output_tokens=settings.max_output_tokens,
    )
    allowed = await store.reserve_usage_budget(
        owner_scope=owner_scope,
        session_id=session_id,
        reservation_id=reservation_id,
        reserved_tokens=reserved_tokens,
        owner_limit=owner_limit,
        session_limit=session_limit,
        ttl_seconds=ttl_seconds,
        bucket_id=bucket_id,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="The daily Gateway token budget has been reached.",
            headers={"Retry-After": str(ttl_seconds)},
        )
    return {
        "owner_scope": owner_scope,
        "session_id": session_id,
        "reservation_id": reservation_id,
        "ttl_seconds": ttl_seconds,
        "bucket_id": bucket_id,
    }


async def _settle_daily_usage(
    reservation: dict[str, Any] | None,
    actual_tokens: int | None,
) -> None:
    if reservation is None:
        return
    try:
        await store.settle_usage_budget(
            **reservation,
            actual_tokens=actual_tokens,
        )
    except SessionStoreUnavailable:
        # Leave the Redis reservation to expire at the UTC-day boundary. This
        # conservatively blocks more work rather than silently freeing budget.
        logger.error("daily_usage_budget_settlement_unavailable")


async def _budgeted_stream(
    events: Any,
    reservation: dict[str, Any] | None,
):
    actual_tokens = None
    try:
        async for event in events:
            if actual_tokens is None:
                actual_tokens = _stream_event_usage_tokens(event)
            yield event
    finally:
        await _settle_daily_usage(reservation, actual_tokens)


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
):
    session = await load_session_from_request(request)

    await enforce_rate_limit(
        session["sid"],
        request.client.host if request.client else "unknown",
    )

    try:
        model_cfg = model_config_for_user(
            session["provider"],
            session["model"],
            allowed_models=(
                settings.models
                if (
                    str(session.get("project", "")).strip().lower() == "portfolio"
                    and not session.get("allow_custom_model", False)
                )
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid session model configuration",
        ) from exc

    api_key = decrypt_secret(session["credential"])

    body = payload.model_dump(exclude_none=True)
    reservation = await _reserve_daily_usage(session, body)

    if payload.stream:
        try:
            # Prime the upstream stream before response headers are sent.
            # Authentication, model, quota and connection failures can then
            # return a truthful HTTP status instead of a misleading HTTP 200.
            event_stream = await prepare_stream(
                model_cfg,
                api_key,
                body,
            )
        except ProviderError as exc:
            await _settle_daily_usage(reservation, None)
            headers = {}
            if exc.retry_after:
                headers["Retry-After"] = exc.retry_after
            return JSONResponse(
                status_code=exc.status_code,
                headers=headers,
                content={
                    "error": {
                        "message": str(exc),
                        "type": exc.code,
                        "code": exc.code,
                    }
                },
            )

        return StreamingResponse(
            _budgeted_stream(event_stream, reservation),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        response = await complete(
            model_cfg,
            api_key,
            body,
        )
    except ProviderRateLimitError as exc:
        await _settle_daily_usage(reservation, None)
        headers = {}
        if exc.retry_after:
            headers["Retry-After"] = exc.retry_after
        return JSONResponse(
            status_code=429,
            headers=headers,
            content={
                "error": {
                    "message": "The upstream provider rate-limited this request.",
                    "type": "rate_limit_error",
                    "code": "rate_limit",
                }
            },
        )
    except ProviderError as exc:
        await _settle_daily_usage(reservation, None)
        headers = {}
        if exc.retry_after:
            headers["Retry-After"] = exc.retry_after
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={
                "error": {
                    "message": str(exc),
                    "type": exc.code,
                    "code": exc.code,
                }
            },
        )
    except Exception:
        await _settle_daily_usage(reservation, None)
        raise

    await _settle_daily_usage(reservation, _usage_tokens(response))
    if hasattr(response, "model_dump"):
        return JSONResponse(content=response.model_dump())
    return JSONResponse(content=dict(response))
