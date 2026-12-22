FROM python:3.12-slim AS assemble
WORKDIR /weights
COPY model/uria-external.onnx model/weights-*.bin ./
RUN cat weights-*.bin > uria-weights.bin && echo '938f1b23fbe51be4e35761f73968449508c6cce925208a5c9ac84ec0aea2419a  uria-weights.bin' | sha256sum -c - && echo 'd0ee464628411ba5c79aeec053c1ecc965ac42bb559d8293d76b5612f2575a59  uria-external.onnx' | sha256sum -c -
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOST=0.0.0.0 PORT=10000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py ./
COPY --from=assemble /weights/uria-external.onnx /weights/uria-weights.bin ./
RUN useradd --system --uid 10001 uria
USER uria
EXPOSE 10000
CMD ["python","server.py"]
