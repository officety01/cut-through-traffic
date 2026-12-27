# Cut-Through Traffic Explorer (Tallahassee / Leon County)

Estimates how often navigation apps route drivers through residential streets, and tests
which fixes would help.

**Live app:** https://cut-through-traffic.tyofficer.dev (password-protected to keep out bots;
login available on request, or [run it locally](#run-locally)) · **Guide:** [USER_GUIDE.md](USER_GUIDE.md)

```
pipeline/   01_network → 02_demand → 03_counts → 04_assign → 05_model  (+ validate_osrm.py)
app/        streamlit_app.py (UI), engine.py (data + what-if rerouting), methodology.md
api/        main.py (FastAPI REST API)
Dockerfile, docker-compose.yml   one image, two services (app :8501, api :8000)
data/       interim/ + processed/ are committed so the app runs without rebuilding
```

## Run locally

`docker compose up --build -d` → web app at http://localhost:8501, REST API at
http://localhost:8000/docs. Stop with `docker compose down`.
