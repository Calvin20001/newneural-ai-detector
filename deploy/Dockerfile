FROM python:3.11-slim

# CPU-only torch -- this Space has no GPU, and the default pip index would
# otherwise pull a much larger CUDA build for no benefit.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Non-root user so huggingface_hub's model cache (~/.cache/huggingface) has
# a real, writable HOME to download LUAR-MUD into at startup.
RUN useradd -m -u 1000 appuser
ENV HOME=/home/appuser
WORKDIR /app

COPY --chown=appuser:appuser src /app/src
COPY --chown=appuser:appuser models /app/models

USER appuser

ENV DETECTOR_MODEL_PATH=/app/models/vendor_detect/luar_head.joblib

# Cloud Run's filesystem is ephemeral -- every cold start would otherwise
# re-download LUAR-MUD from the HF Hub, and unauthenticated downloads hit a
# 429 rate limit fast (confirmed in production logs). Bake the weights into
# the image at build time instead, as appuser so runtime finds them already
# owned/cached correctly, then force offline mode so no request ever has to
# reach the Hub again.
RUN python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('rrivera1849/LUAR-MUD', trust_remote_code=True); AutoModel.from_pretrained('rrivera1849/LUAR-MUD', trust_remote_code=True)"
ENV HF_HUB_OFFLINE=1

# Cloud Run injects PORT at runtime (default 8080) and requires the
# container to listen on it -- shell form so $PORT actually expands,
# with a local-testing fallback if it's unset.
CMD exec uvicorn src.detector_service:app --host 0.0.0.0 --port ${PORT:-8080}
