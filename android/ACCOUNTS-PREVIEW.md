# Cerebra AI Android 0.8 — account preview

This is an isolated, side-by-side Android APK (package `dev.egor.cerebra.accounts.preview`), not an update to the existing production app. Android 8+ (API 26). CI tests use dummy accounts and a loopback prototype only. The preview has a disposable signing certificate. If replacing an earlier disposable preview, uninstall only that preview first; do not uninstall the existing production app.

## Account mode

Open the side menu → Аккаунт Cerebra · лимиты. Sign in to your configured HTTPS account gateway on an `*.onrender.com` host. A deployed gateway has not yet been provided. Registration is allowed only if the server explicitly enables it. The app does not create owner accounts.

The account token is encrypted using AndroidKeyStore; password input is not persisted. Signed-in model requests go only to the same account gateway, with cross-account histories separated by the gateway and account ID. The server enforces quota and account status. Owner-only self-unlimited controls and administrator limit/ban controls call the server; ordinary accounts cannot bypass its policy. Logout requests token revocation; a separate clearly labeled local-only erase option does not revoke a remote token.

Legacy direct own Lumina/Uria endpoints remain as separately configured old-mode connections and are not represented as public account-backed service. Signed-in calls never silently fall back to those endpoints. Uria supports the current deployed own model protocol for 32×32 colored shapes; the experimental 128/512 models are not deployed.

## Verification

Run [51347791682](https://github.com/egordev1/Cerebra-AI/actions/runs/51347791682) compiled the APK, verified its v2/v3 signature, passed 31 client protocol checks and 20 actual HTTP account contract checks against pinned backend commit 0e3db7cd0d41110280f84cc0e4fdab1dace391bd, plus the old Lumina regression suite. No live model or Android device/emulator test was performed. No public release or deployment. APK SHA-256 `550650c83c9a35c84e686a54d759953f75c9cbb03e67f0281989703f9459320e`.
