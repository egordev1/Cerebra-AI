# Original Cerebra Lumina online backend (Render Free)

This service runs the project's own from-scratch Synthesis Lumina causal transformer (width 192, 6 layers/6 attention heads, 1024 positions, 260 byte/control tokens), not a provider model. Only a verified NPZ snapshot is accepted. No PyTorch, pickle loader, network inference, tool calls, or command execution in the service.

1. In the training environment, after a successful verified own-model training:
   `python export_npz.py path/to/lumina.pt lumina.npz`
   Save the printed SHA-256 separately alongside the exact training commit. Only publish weights from your own confirmed checkpoint.
2. Place the resulting immutable NPZ in the deployment directory together with this backend. Commit source and verified weights to a deployment branch; do not put credentials in the repository. Configure Render Docker service on Free compute, with this directory as build context. It may sleep after 15 min and take about one minute to wake. Never add a payment method if zero cost is mandatory.
3. In Render environment variables configure `LUMINA_WEIGHTS_SHA256` to the exact printed digest and `LUMINA_API_TOKEN` to a cryptographically random secret at least 32 characters. Enter token only in Render secret settings and the Android app's encrypted credential store, never in chat or GitHub.
4. Requests to Render are HTTPS via its managed TLS proxy. Gunicorn uses a single worker, two threads, one in-flight generation, one BLAS thread, and no access logs. The endpoint does not retain dialogue; it accepts limited recent turns from the phone only. Render infrastructure may collect service metadata.

## API

GET /health → `{"status":"ready","model":"lumina"}`

POST /v1/chat (also /v1/chat/completions), headers Authorization: Bearer <secret>, Content-Type: application/json.
Body:
```json
{"model":"lumina","messages":[{"role":"user","content":"Привет"}],"max_tokens":128}
```
Response:
```json
{"model":"lumina","revision":"<sha256>","choices":[{"index":0,"message":{"role":"assistant","content":"..."},"finish_reason":"stop"}]}
```
The messages array must have 1–7 alternating user/assistant objects and end with user. Model must be lumina. max_tokens 1–256, default 128. Current question max 510 UTF-8 bytes after trim/lowercasing; at most 512 total prompt tokens, oldest pairs dropped. Body max 16 KB. Errors return `{"error":{"code":"...","message":"..."}}`; 401 invalid secret, 400 malformed/context, 429 busy, 422 empty answer, 504 generation timeout. Finish reasons stop/length/timeout. Model quality is not guaranteed by this backend: evaluate changing prompts separately from memorized examples.

## Limitations
Render Free 0.1 CPU, 512 MB; latency must be measured after actual deployment. A 70-second internal generation budget and 120-second outer worker timeout bound resource usage; slow partial replies use finish_reason timeout. No continuous training on Render. No public deployment or real credential use has been performed.
