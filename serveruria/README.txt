Cerebra / Synthesis Uria V1 • experimental own image model
This is the original trained-from-random 58.6M parameter conditional pixel diffusion
model from run 51137664621, 1000 updates on synthetic geometric shapes. No foreign
weights, image APIs or procedural drawing used to generate outputs. Genuine 32x32
images; no ability to generate arbitrary scenes yet. The FP16 storage checkpoint
is cast to its exact FP32 values and exported to ONNX (external tensor data).
The pinned ONNX and external tensor file are checked before readiness, including
the reconstructed Docker file from <100MB chunks. CPU Runtime 1.20.1 one thread,
no prepacking/arena. Local test: 32 steps 1.82s, 278MiB RSS; full HTTP daemon
peak 289MiB. Free Render 512MB is plausible, not production-tested. Render
0.1CPU can take much longer and may sleep when idle. Separate service may
share the same 750 free instance-hours/month budget with Lumina, so monitor
quota; use Free only, no paid plan/card, do not bypass sleep. No automatic
deployment initially.

API:
GET /health: status, model:uria, revision (checkpoint SHA256), resolution:32,
steps:32, busy, experimental. No credential required; no private data.
POST /v1/images/generate (alias /generate): Authorization Bearer <URIA_API_TOKEN>
Content-Type application/json
{"model":"uria","prompt":"красный круг слева","seed":701}
Seed optional uint32; same seed + prompt deterministic with this runtime/revision.
Colors красный, зелёный, синий, жёлтый; figures круг, квадрат, треугольник;
positions слева, по центру, справа. Other prompts rejected, not sent anywhere.
200 image/png 32x32 RGB with X-Uria-Model, X-Uria-Revision, X-Uria-Seed,
X-Uria-Generation-Ms, X-Uria-Width, X-Uria-Height, X-Uria-Steps.
Errors JSON, 401 wrong token, 400 prompt/model/seed, 429 busy, 504 generation
deadline (checked each denoising step), 500 generation failure. No retry.
No prompts/credentials logged; no CORS, file serving, external inference,
commands or URLs accepted. Max request 2048 bytes, 8 socket threads, one
generation. Token separate from Lumina. Keep secret in Render Environment
and encrypted Windows settings, never commit it. The model revision may
change; client validates model and response but doesn't pin one revision.

Local reproduction uses torch==2.8.0 CPU, onnx==1.17.0, numpy==2.3.5,
onnxruntime==1.20.1. Same initial Gaussian and schedule reference gave final
max error <1e-6 and pixel mean absolute error 0 vs PyTorch. Production requests
use NumPy PCG64 Gaussian with provided seed. This need not equal torch's PRNG.
