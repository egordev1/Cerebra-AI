Cerebra own Lumina10M Node CPU backend — Render Free

No external model API, pretrained weights or token service. The server executes the verified own transformer using JS float32 + incremental KV, in a single computation Worker. Client-compatible with Android 0.7 (/health and /v1/chat, Bearer, messages). The old model used for smoke tests is experimental and may answer incorrectly. No deployment has occurred.

Prerequisites:
Node 22+ or Docker.
Export the approved checkpoint into live/ using exporter from lumina-live-draft/export_live.py. It contains immutable manifest.json, tokenizer.json and ten weight chunks for the 10M architecture. The original verified manifest digest and weight hash for the first 10M are:
LUMINA_MANIFEST_SHA256=dadab001e6af58c35c70ae55f942ec0b38812abd59ad522b89d5b04ba11edb99
LUMINA_WEIGHTS_SHA256=13ed2f96df62599adf4e86e4e0f7c15b673ffa716cadd8b7c991ddb257e0d572
First checkpoint is not a quality upgrade or V2; new model acceptance requires evaluation, new export and explicitly updated hash settings through Render. Tensor config stays exact 320×7×10, context 512, vocab 2048. Backend accepts future verified manifests of same architecture if the two pinned hashes are updated. Every chunk, tokenizer and concatenated binary is checked before accepting requests. Export source_run metadata is surfaced in startup readiness internally. No dynamic downloads.

Configure LUMINA_API_TOKEN in Render secret settings only, high entropy random printable ASCII 32–256 characters (never commit, never post token in chat). For local testing, use disposable dummy secret. Put the same secret in encrypted Android settings. Set LUMINA_MODEL_DIR if live directory lives outside server directory. PORT is injected by Render, default 10000. HOST default 0.0.0.0, local smoke use 127.0.0.1.

Deploy only after user approves Render signup/service setup and latest weights are confirmed. Blueprint assumes files are at deploy branch root. Render Free has 0.1 CPU, 512 MB RAM, 750 free instance hours per workspace/month, 5 GB/mo outbound bandwidth, and sleeps after 15 minutes. A cold request can take about a minute. Do not select paid plan or add payment method; absent a payment method, usage overflow suspends services/builds. Model baked into image: no persistent disk and avoids per-request external transfers. Auto deploy disabled: publish verified releases only. Free tier may restart service and has no always-on guarantee.

Request contracts:
GET /health -> status ready/loading, model lumina, revision (hash|null), busy. HTTP 200 only when verified loaded; 503 otherwise. No user text or secrets in logs; public health reveals model revision, not credentials.
POST /v1/chat (also /v1/chat/completions)
Authorization: Bearer <secret>, Content-Type: application/json
{"model":"lumina","messages":[{"role":"user","content":"Привет"}],"max_tokens":128}
Response:
{"model":"lumina","revision":"<weights SHA256>","choices":[{"index":0,"message":{"role":"assistant","content":"..."},"finish_reason":"stop"}]}
One active generation, no queue. Prior up to three complete user/assistant pairs plus new user turn. Case-preserving byte-BPE training prompt format, bounded 512 context, trim oldest history pairs, question maximum 384 tokens; max_tokens integer 1–128. Body max 16 KB, each turn ≤4096 UTF8 bytes, no tool/system roles, model must be lumina. Errors use safe Russian message and code: 400 invalid/context, 401 wrong token, 413 too large, 422 empty/invalid UTF8, 429 busy, 503 model loading, 504 generation budget. Worker 70s soft deadline, 85s hard restart; cancelled on client disconnect. No automatic retries of user requests. HTTP ingress TLS via Render; use HTTPS in Android.

Smoke test: node test_server.js /absolute/path/to/verified/live (disposable credentials, local HTTP only). Actual owner-approved V6 candidate checkpoint (run 51137926758, step 450) output should be «Привет! О чём хочешь поговорить?». Old frozen audit 2/20 versus V1 3/20; fresh audit 5/15 versus V1 0/15. Release approved despite regression; no automated Render deploy. Device/network/cold start Render latency untested. No deployment, no card, no billing changes.

Telemetry (new optional fields on successful nonstreaming responses):
"usage":{"prompt_tokens":12,"completion_tokens":7,"total_tokens":19}
"timings":{"prefill_ms":45.3,"generation_ms":65.2,"tokens_per_second":107.36}
Numbers above illustrate shape only, NOT measured output.
prompt_tokens is the actual ByteBPE/control IDs fed into model after dropping oldest
history pairs: includes USER/BOT and previous END markers. completion_tokens counts
all generated non-END IDs, including whitespace/byte fragments, even if display
trims whitespace; final END is excluded. total_tokens is their sum, not billing.
prefill_ms is worker model-forward time over retained prompt; generation_ms starts
after prefill and includes greedy selection/decoding and final END decision, excludes
HTTP, cold boot, tokenization and queue time. tokens_per_second is completion_tokens
divided by elapsed generation seconds, calculated in the worker from monotonic time.
Only a complete successful response includes the metrics; invalid/missing timing is
omitted, not replaced with estimates. Existing clients can ignore both new fields.
