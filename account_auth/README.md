# Cerebra account access — local prototype

This is an isolated **loopback-only test service**. It does not create real user accounts, connect to Render, forward model requests, or deploy anything. Python 3.11+ standard library only. Do not expose it directly to the Internet.

## Local entry point

Run the actual HTTP integration tests (57 + 9 checks, temporary SQLite, randomly generated dummy credentials, no token/password output):

```
python integration_test.py
python race_test.py
```

For a local test fixture only, provide a new private SQLite path. Owner/admin creation is explicitly terminal-only and password is read through getpass; the public registration endpoint never accepts role. Never pass a password or API token as a command argument.

```
python auth_server.py --db ./test-auth.sqlite3 --create-test-owner dummy-owner
python auth_server.py --db ./test-auth.sqlite3 --allow-test-registration
```

Binds **127.0.0.1:8765**. Registration disabled unless the explicit test flag is passed. Only one owner role can exist. No default credentials. Owner is an account role, not inferred from username; production owner identity must be provisioned by trusted operator.

## API contract

All authenticated routes use `Authorization: Bearer <session token>`. JSON request bodies use exact keys. Session token is returned once at login. Do not put keys in URLs or client source.

| Route | Request / response |
|---|---|
| GET /health | `{status:"ok",mode:"local_auth_prototype_only",model_inference:false}` |
| POST /auth/register | `{username,password}` => 201 `{id,username}`; test flag required; user role only |
| POST /auth/login | `{username,password}` => 200 `{token,token_id,token_type:"Bearer",expires_at}` |
| GET /auth/me | `{account_id,username,role}` where role is user/admin/owner |
| GET /auth/limits | `{unlimited,limit,window_seconds,used,remaining}`; null limit/remaining for unlimited |
| POST /owner/limits/self | owner only; `{unlimited:true|false}` => same limits response |
| GET /auth/tokens | `{tokens:[{id,created_at,expires_at,revoked_at}]}`; no secret |
| POST /auth/tokens/revoke | own token `{token_id}` => `{revoked:true}` |
| POST /admin/accounts/limits | admin/owner only; regular target `{username,limit}`, integer 1–600 per configured window, => `{username,limit,unlimited:false}` |
| POST /admin/accounts/block | admin/owner only; regular target `{username}` => `{blocked:true,revoked_tokens}` |
| GET /admin/audit | admin/owner only; `{events:[{created_at,actor_id,target_id,action,detail}]}` up to 100 newest |
| POST /v1/chat, /v1/chat/completions, /v1/images/generate, /generate | **Authentication gate simulation only**, returns JSON `{authorized:true,model_inference:false,mode:"local_auth_prototype_only",route}`. No real model generation or forwarding. |

401 invalid/expired/revoked/blocked credentials; 403 unavailable or forbidden role; 404 resource not found; 409 duplicate test account; 429 rate charged to account across all tokens and model routes. Fixed-window default 60 requests/60 seconds; owner switch does not remove provider/compute limitations. The counter is atomic SQLite transaction; concurrent integration test allowed exactly 3 of 12 requests. Admin limit changes do not reset existing usage. Owner alone can toggle own unlimited, other accounts always finite.

## Security scope and persistence

- Password stored only as salted scrypt digest (32-byte output, random 16-byte salt, N=32768, r=8,p=1); API tokens use 32 cryptographically random bytes and only their SHA256 digests are retained. The source never contains real credentials or keys. Use stronger/benchmark password KDF parameters and audited identity provider as appropriate for production.
- Expiry, owner-only limit control, per-token revoke, block plus revoke all and deny future login, role checks and audit events for admin limits, bans and owner toggles. Logs are deliberately empty of requests/headers/bodies; no plaintext credentials in DB tested. Local login attempts are rate-limited per normalized username and actual socket source/global budget; registration also source/global limited. Proxy forwarding headers ignored. At most 16 workers and 5-second socket timeout. Mutation token validity, expiry and role rechecked inside the same transaction after request parsing; deterministic HTTP interleavings test revoked or expired token cannot mutate.
- **Not production-ready**: no TLS termination, MFA, email verification, account recovery, public registration abuse defenses, trusted proxy/source identification, distributed rate limit, refresh flow, session hardening, durable remotely backed DB, external security review, reverse proxy, real API gateway or client end-to-end testing. HTTP is for loopback only. Public service must use HTTPS and a durable database, backups/migrations, global and per-account throttling, worker/memory limits appropriate to the host, validated inference requests.
- SQLite file state survives process restart when the same durable file is reused. Free Render instance filesystem is not a durable persistent DB; do not rely on it for account/token/ban/audit state. An actual production implementation should use a managed durable transactional backend; **no deployment, pricing or provider setup here**.
- Future central gateway should authenticate a user token, check the per-account limit, validate payload/model selection, then forward to Lumina/Uria using server-side upstream secrets. Never expose the existing model-specific Render Bearer keys to desktop/mobile clients. This local prototype deliberately does not forward anything.
- Test source branch is isolated; historical production model branches and Actions are unchanged.
