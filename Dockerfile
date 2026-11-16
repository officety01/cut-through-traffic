# Cut-Through Traffic Explorer: web app (default) and REST API from one image.
#   docker compose up --build        -> app on :8501, API on :8000
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Dependencies first so code/data changes don't reinstall packages
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the app and API need at runtime (no raw downloads, no pipeline)
COPY .streamlit/ .streamlit/
COPY pipeline/routing.py pipeline/routing.py
COPY app/ app/
COPY api/ api/
COPY data/interim/nodes.parquet data/interim/edges.parquet data/interim/
COPY data/processed/streets.parquet data/processed/edge_flows.parquet \
     data/processed/paths_am.npz data/processed/paths_pm.npz \
     data/processed/model_metrics.json data/processed/

RUN useradd --create-home appuser && chown -R appuser /srv
USER appuser

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
