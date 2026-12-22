FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model.py app.py lumina.npz ./
RUN useradd -m -u 10001 lumina && chown -R lumina:lumina /app
USER lumina
ENV LUMINA_WEIGHTS=/app/lumina.npz
EXPOSE 10000
CMD ["sh","-c","exec gunicorn --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:${PORT:-10000} 'app:create_app()'"]
