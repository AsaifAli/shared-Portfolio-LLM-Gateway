# Security Review — Portfolio LLM Gateway

This gateway handles user-provided provider API credentials and bearer session JWTs. Treat it as a high-value credential boundary. This review is based on visible source/configuration and is not a production penetration test.

## Observed controls
- JWTs use HS256 and require standard identity/expiry claims. New tokens carry a `kid` selected by `GATEWAY_JWT_KEY_ID`; the active `GATEWAY_JWT_SECRET` signs new tokens. Up to five `GATEWAY_JWT_PREVIOUS_KEYS_JSON` entries are verification-only and selected only by exact `kid`. The bounded `GATEWAY_JWT_PREVIOUS_SECRETS` list is reserved for pre-`kid` tokens without a key ID. All secrets must be at least 32 characters.
- Provider keys are encrypted before session persistence using Fernet; production requires an explicit encryption key and Redis.
- Optional authenticated-owner binding is implemented: when `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` are configured, the Gateway verifies the supplied Supabase access token with `/auth/v1/user` (redirects/proxy environment disabled) and derives a stable opaque owner hash. Unauthenticated BYOK sessions remain supported but receive a separate per-session scope.
- The owner scope is returned from Gateway status and carried through one-time project handoff; apps must compare it server-side, never accept a scope supplied in workflow payloads.
- Redis-backed session store fails closed when configured Redis is unavailable.
- Session and per-IP throttling are implemented in `app/security.py`.
- Handoff uses a random code, stores a SHA-256 digest, bounds TTL, validates project audience, and uses Redis GETDEL for single-use redemption (`app/handoff.py`, `app/security.py`).
- CORS allows explicit configured origins, disallows credentials, and production rejects wildcard/localhost/regex origins (`app/config.py`, `app/main.py`).
- Request body limits are enforced for inference POST routes.
- Provider exception logs record exception class/status metadata rather than raw provider messages (`app/llm.py`).
- SQL, file uploads, password auth, RLS and webhook receiver are not present in the gateway service.
- API keys are supplied via server-side environment variables; provider keys are not included in JWT claims or gateway-generated browser URLs.

## BYOK compatibility and identity activation
The Gateway retains its encrypted provider-key store, short-lived bearer JWT, and one-time project handoff semantics. The Studio BFF stores the Gateway bearer in a project-scoped HttpOnly cookie and returns only safe session metadata to browser code. The shared frontend package removes launch codes before the first request and uses same-origin cookie-authenticated requests. The Studio's Supabase identity attachment remains opt-in via the server-only `GATEWAY_SUPABASE_IDENTITY_ENABLED=true` runtime binding; configure both Gateway Supabase variables before enabling the flag. With the flag off, the current guest BYOK flow remains available.

## Important architectural note
The Gateway returns a short-lived bearer JWT only to a trusted server-side caller. The Studio BFF stores that upstream token in a path-scoped HttpOnly cookie and never returns it to browser JavaScript. The shared frontend clients use same-origin APIs and strip caller-supplied Gateway bearer headers. Other consuming apps must use a server-side proxy or an equally narrow, short-lived session boundary; never place Gateway or provider credentials in browser-readable storage. Keep short TTLs, project-scoped audiences, no-store responses and one-time server-side handoff.

## Optional daily token budgets

The Gateway supports atomic UTC-day token allowances using `DAILY_TOKEN_BUDGET_PER_OWNER` and `DAILY_TOKEN_BUDGET_PER_SESSION`. A zero value disables the corresponding ceiling. Inference reserves a conservative input/output upper bound before provider execution and settles against provider-reported usage; if usage is unavailable, the reservation is consumed conservatively rather than recorded as zero.

These controls are token quotas, not USD spend limits, per-provider billing enforcement, or a FlowPilot-specific financial budget. The repository defaults both values to disabled. No limit has been activated or a provider billing policy selected by this remediation pass. Operators must set explicit limits and monitor provider invoices separately before describing spend as capped.

## Workspace identity assertion replay boundary

The Studio now emits `studio-workspace-v2` assertions: an HMAC over the normalized workspace client UUID, Unix timestamp, and a fresh 192-bit nonce. The Gateway validates the 60-second clock-skew window and atomically consumes the nonce in its existing session store before creating a portfolio session or exchanging a project handoff. A duplicate nonce is rejected, and a Redis/session-store failure fails closed. The nonce has a bounded 120-second TTL, covering the timestamp acceptance window even when the producer clock is slightly ahead.

The Gateway temporarily accepts `studio-workspace-v1` assertions without a nonce for rolling-deployment compatibility. Those legacy assertions remain replayable within their 60-second validity window. The Studio producer in the current source tree now emits v2; remove v1 acceptance only after the deployed Studio Worker is confirmed to have rolled out the v2 producer. The assertion secret, signature and nonce must remain server-to-server; never expose them to browser code or accept a client-supplied owner scope.

## Remaining / recommended work
1. **Nested payload validation — CODE COMPLETE:** chat-completion message roles/content and nested payload depth, node and field counts are bounded in the inference request path; regression tests run in CI. Continue to revalidate if the accepted request schema grows.
2. **JWT key rotation — CODE COMPLETE, operations external:** new tokens carry `kid`; exact key-ID matching selects the active or one of up to five previous verification-only keys. The legacy no-`kid` list is capped at five and used only for older tokens. Rotation still requires an operator-controlled overlap and removal after maximum token lifetime.
3. Add a distributed edge/WAF rate limit in addition to Redis application limits (hosting configuration; not provisioned by this pass).
4. Verify end-to-end Gateway request/correlation ID propagation and redaction in hosted proxy/APM logs.
5. **Studio session boundary — CODE INTEGRATED:** the current Studio source emits nonce-bound v2 identity assertions and stores Gateway JWTs in project-scoped HttpOnly cookies. Confirm the deployed Worker rollout and CSP separately; keep legacy v1 verification until rollout evidence exists.
6. Scan resolved Python dependencies and container base image for high/critical vulnerabilities.
7. Configure GitHub/hosting/provider MFA and secret rotation outside the repository.

## 20-control assessment
| # | Control | Result |
|---|---|---|
|01|SQLi|N/A — no SQL persistence in gateway|
|02|XSS|PARTIAL — API JSON only; caller apps must safely render model/document output|
|03|CSRF|N/A/PARTIAL — bearer-header API, no cookie auth; revisit if cookie sessions are introduced|
|04|File upload|N/A — no upload endpoints|
|05|SSRF|PASS for provider routing — provider destinations are hard-coded SDK endpoints; Gemini remote image URLs are rejected|
|06|BOLA/IDOR|IMPROVED/PARTIAL — signed sessions contain a server-derived owner scope that is checked against the Redis session record and survives handoff; downstream apps must enforce that scope on their own data|
|07|Rate limiting|PASS in app — Redis session/IP counters; add edge protection|
|08|Password hashing|N/A — no passwords|
|09|MFA|EXTERNAL — enable for provider, GitHub and hosting admins|
|10|Server-side permissions|PASS for inference — requires live session and validates project-bound handoff|
|11|RLS|N/A — no application database|
|12|JWT secret|PASS for configured current/previous verification keys; operational rotation still requires a controlled overlap and expiry window|
|13|Server-side API keys|PASS — provider keys encrypted and server-side|
|14|No browser-readable Gateway tokens|PASS for the Studio workspace apps in the current source contract — app-scoped HttpOnly cookies; browser clients expose only safe metadata|
|15|No default credentials|PASS in production config — missing secrets fail closed; verify deployment values|
|16|Strict CORS|PASS — explicit origins, no credentials, production validation|
|17|Webhook signatures|N/A — no webhook receiver|
|18|Source maps|N/A — no frontend bundle|
|19|Clean logs|PASS in provider adapter — raw upstream messages/keys are not logged; verify hosting proxy logs|
|20|Dependency patching|UNVERIFIED — run resolver-aware audit and container scan|

## AI audit prompt
Act as a Principal Application Security Engineer. Audit all 20 controls and cite exact file/line evidence. Mark PASS, PARTIAL, FAIL or N/A without assuming absence means pass. For each finding state exploit preconditions, impact, minimal safe patch, and regression test. Separate code controls from deployment controls. Do not print credentials, tokens or secret values.
## Coordinated remediation verification — 22 December 2026

Latest Gateway code change: `07bb65658b781d1849330636642c71938323b425` (verification-only JWT key rotation). The following documentation commit also records the workspace assertion replay boundary.

Latest inspected GitHub Actions run: [CI run 50875877264](https://github.com/AsaifAli/shared-Portfolio-LLM-Gateway/actions/runs/50875877264), successful.

- Python compile check: passed.
- Gateway tests: **106 passed, 1 skipped**.

Code-level remediations covered by this CI run:

- Chat completion message role/content validation and nested payload depth/node/field limits, without adding a validation dependency.
- Existing request-byte limits remain in force.
- New JWTs are signed only with the current `GATEWAY_JWT_SECRET`; explicitly configured previous keys are verification-only during a bounded rotation overlap.
- Regression tests cover old-key verification, current-key signing and rejection after the previous key is removed.

The Studio Worker source now emits nonce-bound `studio-workspace-v2`; the Gateway atomically consumes v2 nonces and rejects reuse. The Gateway still accepts nonce-free v1 during the rolling-deployment compatibility window. Confirm the deployed Worker has rolled out v2 before disabling v1. Source changes alone do not prove hosted rollout.

These are source and CI results, not a live provider or production key-rotation acceptance.


## Daily usage allowances — code-level control

The Gateway now supports optional UTC-day token allowances for both the stable
owner scope and an individual Gateway session:

- `DAILY_TOKEN_BUDGET_PER_OWNER` applies across all sessions that share a verified
  workspace/Supabase owner scope.
- `DAILY_TOKEN_BUDGET_PER_SESSION` applies to one Gateway session.
- Both default to `0` (disabled). Positive values are token allowances, not USD
  spend ceilings or provider billing controls.

The inference route reserves capacity atomically in Redis before calling the
provider. Reservation keys are hashed and share a Redis Cluster hash tag so the
Lua operation updates owner and session counters together. Provider-reported
usage settles the reservation. A provider failure or missing usage metadata
conservatively consumes the full reservation; an unavailable settlement leaves
the reservation in place until the UTC-day TTL expires. A reservation backend
failure returns a non-success response and does not fall back to local memory.

Regression coverage includes concurrent reservation races, owner/session
separation, actual-usage reconciliation, duplicate settlement, unknown-usage
conservatism, rejection before provider invocation, and provider-rate-limit
status preservation. These are code and GitHub Actions checks; configure limits
only after choosing explicit token allowances for the expected workload. They
do not establish a provider invoice cap or live deployment acceptance.


## Key-ID JWT rotation implementation — 22 December 2026

Current Gateway main commit: `0e521340c029c12f3902e4a4d5eff691c1f27367`.
GitHub Actions: [quality run 50976205874](https://github.com/AsaifAli/shared-Portfolio-LLM-Gateway/actions/runs/50976205874) — **passed, 130 passed, 1 skipped**.

- Newly issued JWTs include `kid` set by `GATEWAY_JWT_KEY_ID`.
- A `kid`-bearing token is checked only against the active key or the exact previous key ID. Unknown IDs and mismatched signing keys fail closed.
- `GATEWAY_JWT_PREVIOUS_KEYS_JSON` accepts at most five previous key-ID/secret pairs. The legacy `GATEWAY_JWT_PREVIOUS_SECRETS` list is also limited to five and is consulted only for pre-`kid` tokens.
- New regression tests first failed on the previous implementation (**4 failed, 123 passed, 1 skipped**) and pass on this commit. The older rotation fixture now creates a genuine no-`kid` JWT, so it verifies the intended compatibility path.

This is code/CI verification. It is not a live secret rotation, hosted deployment acceptance or external key custody exercise. Retain previous keys only for the maximum remaining session TTL and deployment overlap, and remove them after old tokens have expired.
