# Portfolio LLM Gateway

Shared provider-agnostic inference gateway for the portfolio's interactive AI projects.

The gateway provides a single OpenAI-compatible inference interface while keeping each user's provider credentials outside client applications and project repositories.

## What changed in the portfolio-ready release

### BYOK session architecture

```text
Portfolio
   │
   │ create BYOK session
   ▼
Gateway
   ├── encrypt provider credential
   ├── store short-lived session in Redis
   └── issue temporary JWT
   │
   ▼
Interactive Project
   │ Authorization: Bearer <session JWT>
   ▼
POST /v1/chat/completions
   │
   ▼
Gateway resolves session
   │
   ▼
Direct provider adapters (official SDKs)
   │
   ▼
User-selected provider/model
```

Provider API keys are not placed in JWT claims, browser storage, URLs, or project source code. The studio website proxies Gateway session creation, status and revocation through same-origin server routes; the Gateway bearer stays in a path-scoped HttpOnly cookie and the browser receives only non-sensitive provider/model/expiry metadata. Only a random, project-bound, single-use code is passed to a demo application's URL. The receiving app removes that code immediately and exchanges it server-side. Handoff codes expire after 60 seconds and are atomically consumed once. Other client applications must keep any Gateway bearer short-lived and session-scoped; never put it in localStorage.

### Stable client workspace identity

The Studio Client Workspace uses individually issued, non-email access keys. When a signed workspace identity assertion is present on BYOK session creation, the Gateway verifies a short-lived HMAC from the trusted Studio Worker and assigns a stable owner scope derived from that client record. Multiple BYOK sessions for the same client therefore retain the same application-data tenant scope, while different client records remain isolated.

The assertion carries only the opaque workspace access-key record ID and a timestamp. It does not contain the raw client access key, provider credential or email address. It is accepted only with `WORKSPACE_IDENTITY_SECRET`, expires after 60 seconds, and is restricted to `project=portfolio`. Requests without the assertion retain the existing per-session anonymous scope; the optional Supabase Auth identity flow remains available for other trusted contexts.

Configure the **same random secret** on the existing Studio Cloudflare Worker as `WORKSPACE_GATEWAY_IDENTITY_SECRET` and on this Gateway service as `WORKSPACE_IDENTITY_SECRET`. Generate it with `openssl rand -hex 32`, store it only as a secret in both hosting providers, and never commit it. Keep it stable: rotating it changes derived tenant scopes and requires a deliberate owner-scope migration.

### Demo stability

The hosted portfolio gateway is tuned for multi-step agent workflows rather than only single chat requests:

- Higher default per-session request budget (`MAX_REQUESTS_PER_MINUTE=60`)
- `Retry-After` guidance on gateway throttling responses
- Provider rate-limit errors are normalized as explicit `429` responses rather than being mislabeled as generic upstream failures
- The gateway remains compatible with request-scoped project sessions

A portfolio demo can still be limited by an upstream provider's own quota/rate limit; the gateway does not bypass provider policy.

## Projects using the gateway

- QuoteSense — procurement quotation analysis
- WebQA — web application QA intelligence
- FlowPilot / AI Automation — asynchronous agent workflows
- EvidenceFlow — verified RAG / research
- LegacyLens — software modernization

## Core capabilities

- OpenAI-compatible `POST /v1/chat/completions`
- Provider-specific direct SDK adapters for OpenAI, OpenRouter, Gemini and Anthropic
- Encrypted provider credentials
- Redis-backed session storage with TTL
- Short-lived JWT authentication
- Per-session / IP rate limiting
- Server-side model registry for portfolio sessions, exposed through `/v1/providers` with the actual provider model IDs
- Portfolio BYOK sessions use registry presets by default; a user may explicitly opt into a custom model ID, which is still validated against the selected provider and identifier rules
- Project-scoped sessions can use custom provider model IDs after identifier/provider validation
- Optional controlled fallback
- Health / readiness endpoints

## Production configuration

Recommended demo-safe defaults include:

```env
SESSION_TTL_SECONDS=1800
MAX_REQUESTS_PER_MINUTE=60
MAX_OUTPUT_TOKENS=4096
```

Required production configuration still includes the JWT secret, encryption key, Redis credentials, and model registry. The portfolio workbench reads suggested presets from `/v1/providers`; add or change these defaults through `MODEL_REGISTRY_JSON`. A user connecting their own provider account may instead enable the explicit custom-model option and enter a model ID supported by that provider. The Gateway validates the provider and model identifier and retains the choice only in that temporary session.

## JWT signing-key rotation

New Gateway JWTs include a `kid` header. Configure:

- `GATEWAY_JWT_KEY_ID` — safe 1–64 character identifier for the active signing key (defaults to `primary`).
- `GATEWAY_JWT_SECRET` — the active signing secret; new tokens are always signed with this value.
- `GATEWAY_JWT_PREVIOUS_KEYS_JSON` — optional JSON object mapping up to five previous key IDs to verification-only secrets. A token with a `kid` is verified only with the key mapped to that exact ID; unknown IDs are rejected without fallback.
- `GATEWAY_JWT_PREVIOUS_SECRETS` — legacy, comma-separated compatibility list (maximum five) for tokens issued before `kid` was introduced. It is used only when a token has no `kid`.

All signing and previous verification secrets must contain at least 32 characters. Keep old secrets only for the maximum outstanding JWT/session lifetime plus a deployment overlap. After all old tokens have expired and all instances use the new key ID, remove the old key entry. Do not put secrets in source control, logs, browser state or workflow output. This is verification overlap, not a secret manager or automatic rotation service.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Generate secrets:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

## API flow

1. Portfolio creates a session with the selected provider/model and user credential.
2. Gateway encrypts the credential and stores the temporary session in Redis.
3. Gateway returns a short-lived JWT.
4. The project forwards the JWT for inference requests.
5. Gateway resolves the session and calls the selected provider through its direct SDK adapter.
6. Session expiration/revocation removes access to the provider credential.

## Security rules

Never:

- log provider API keys
- place provider keys in JWTs
- place provider keys in URLs
- store provider keys in browser localStorage
- expose provider credentials to project frontends
- commit `.env` or production secrets

## Testing

Run the repository's configured lint, test, and compile checks before deployment. Integration coverage should include session creation, expiration, authorization failure, provider routing, project handoff, and rate-limit behavior.

## Portfolio positioning

**Shared inference infrastructure** — secure BYOK sessions, provider abstraction, request-scoped routing, and predictable rate-limit/error behavior for multiple AI portfolio applications.


## Optional daily token allowances

The Gateway can enforce UTC-day token allowances at both the stable workspace-owner
level and the individual session level. Configure these optional environment values
on the Gateway service:

```env
DAILY_TOKEN_BUDGET_PER_OWNER=0
DAILY_TOKEN_BUDGET_PER_SESSION=0
```

A value of `0` disables that limit (the default). Positive values are daily token
allowances, not dollar budgets, invoices, or provider-side spending caps. The owner
allowance is shared by sessions carrying the same verified owner scope; the session
allowance is isolated to one Gateway session.

Before inference, the Gateway atomically reserves a conservative allowance based on
the serialized message payload size plus the request's output-token allowance, capped
by `MAX_OUTPUT_TOKENS`. If the configured owner or session allowance would be
exceeded, the request is rejected with HTTP 429 before contacting the provider.
When the provider returns usage metadata, the reservation is reconciled to its
reported token total. If usage metadata is unavailable or a provider request fails
after reservation, the full reservation is retained for the current UTC day rather
than assuming that the request was free. A Redis failure while reserving returns
503; the Gateway does not fall back to process-local counters in production.

These application-side token allowances are a guardrail, not a guarantee of the
provider's invoice amount. Provider pricing, account quotas, and provider-side
billing remain authoritative. Configure the limits explicitly after choosing
allowances appropriate to the expected workload; do not infer them from USD cost
estimates.
