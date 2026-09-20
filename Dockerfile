# syntax=docker/dockerfile:1
# ---------- Etapa de build: instala dependencias en un venv ----------
FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r requirements.txt

# ---------- Etapa final: imagen minima, usuario sin privilegios ----------
FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/data/fastembed
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/fastembed && chown -R appuser:appuser /data
COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
