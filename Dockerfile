# Prediction API: FastAPI serving the trained LightGBM models from src/models/saved/.
#   docker build -t ttc-delay-api .
#   docker run --rm -p 8000:8000 ttc-delay-api        # http://localhost:8000/docs
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src/ src/
RUN test -f src/models/saved/delay_classifier.joblib \
    && test -f src/models/saved/delay_minutes.joblib \
    && test -f src/models/saved/api_lookups.json

RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# Hosts such as Render set PORT; CORS_ORIGINS limits which front-end origins may call the API.
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
