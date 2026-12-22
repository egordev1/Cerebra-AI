FROM python:3.12-slim AS assemble
WORKDIR /weights
COPY model/uria-external.onnx model/weights-*.bin model/schedule.npz model/release.json ./
RUN cat weights-*.bin > uria-weights.bin && echo "2642f1037106d68c3c1f75bcf07f3324019f286f6d23691742a35e080aab3f06  uria-weights.bin" | sha256sum -c - && echo "8f9f0cda397cc48283da473d0f9af9593373e37a580f4f6aee07e16063867ff0  uria-external.onnx" | sha256sum -c -
# The final server validates all exact hashes against a pinned reviewed release.json.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOST=0.0.0.0 PORT=10000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py sampler_v3.py ./
COPY --from=assemble /weights/uria-external.onnx /weights/uria-weights.bin /weights/schedule.npz /weights/release.json ./
RUN useradd --system --uid 10001 uria
USER uria
EXPOSE 10000
CMD ["python","server.py"]
