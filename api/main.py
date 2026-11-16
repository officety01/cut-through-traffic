"""REST API for the Cut-Through Traffic model.

Run:   uvicorn api.main:app --port 8000        (from the project root)
Docs:  http://localhost:8000/docs               (interactive Swagger UI)
"""
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from engine import Model  # noqa: E402

app = FastAPI(title="Cut-Through Traffic API",
              description="Simulated navigation-app cut-through traffic for Tallahassee / Leon County, FL. "
                          "All numbers are model estimates (see /model).", version="1.0")
M = Model()
S = M.streets
_c = S.geometry.to_crs("EPSG:32616").centroid.to_crs("EPSG:4326")
S["clon"], S["clat"] = _c.x.values, _c.y.values

FIELDS = ["name", "highway", "risk_level", "risk_score", "pred_aadt", "aadt_lo", "aadt_hi", "through_daily",
          "ff_thr", "am_thr", "pm_thr", "am_thr_share", "pm_thr_share", "app_induced_am", "app_induced_pm"]


def near(lat, lon, radius_m):
    d = 6371000 * np.hypot(np.deg2rad(S.clat - lat), np.deg2rad(S.clon - lon) * np.cos(np.deg2rad(lat)))
    return S[d <= radius_m]


def street_summary(df):
    g = df.groupby("name")
    out = g.agg(risk_score=("risk_score", "max"), pred_aadt=("pred_aadt", "max"),
                through_daily=("through_daily", "max"), am_through_per_hr=("am_thr", "max"),
                pm_through_per_hr=("pm_thr", "max"), freeflow_through_per_hr=("ff_thr", "max"),
                app_induced_am_per_hr=("app_induced_am", "max"), segments=("name", "size"))
    out["risk_level"] = g.risk_level.first()
    return out.sort_values("through_daily", ascending=False).round(1).reset_index()


@app.get("/health")
def health():
    return {"status": "ok", "edges": int(len(S)), "neighborhood_edges": int(S.is_neighborhood.sum())}


@app.get("/streets", summary="Neighborhood streets near a point, ranked by cut-through traffic")
def streets(lat: float = Query(..., examples=[30.4515]), lon: float = Query(..., examples=[-84.2797]),
            radius_m: int = Query(1000, ge=100, le=5000), limit: int = Query(25, ge=1, le=500)):
    df = near(lat, lon, radius_m)
    df = df[df.is_neighborhood]
    if df.empty:
        raise HTTPException(404, "No neighborhood streets in that radius (coverage: Leon County, FL).")
    return street_summary(df).head(limit).to_dict(orient="records")


@app.get("/street", summary="Detail for one street (optionally limited to an area)")
def street(name: str, lat: float | None = None, lon: float | None = None, radius_m: int = 3000):
    df = near(lat, lon, radius_m) if lat is not None and lon is not None else S
    df = df[df.name.str.lower() == name.lower()]
    if df.empty:
        raise HTTPException(404, f"Street '{name}' not found.")
    return {"summary": street_summary(df).iloc[0].to_dict(),
            "segments": df[FIELDS].round(3).assign(edge_id=df.index).to_dict(orient="records")}


@app.get("/leaderboard", summary="Top cut-through streets in the county")
def leaderboard(limit: int = Query(25, ge=1, le=500), min_aadt: int = 300):
    df = S[S.is_neighborhood & (S.pred_aadt >= min_aadt)]
    return street_summary(df).head(limit).to_dict(orient="records")


@app.post("/whatif", summary="Simulate traffic calming or a through-traffic closure on a street")
def whatif(name: str, lat: float | None = None, lon: float | None = None, radius_m: int = 1500,
           intervention: Literal["calm", "close"] = "calm", period: Literal["am", "pm"] = "am"):
    """Without lat/lon, uses the stretch (neighborhood) of that street with the most through traffic."""
    df = near(lat, lon, radius_m) if lat is not None and lon is not None else S
    df = df[df.is_neighborhood & (df.name.str.lower() == name.lower())]
    if df.empty:
        raise HTTPException(404, f"Neighborhood street '{name}' not found"
                                 + (" near that point." if lat is not None else "."))
    if lat is None or lon is None:
        df = df[df.hood == df.loc[df.through_daily.idxmax(), "hood"]]
    r = M.what_if(df.index.values, intervention, period)
    e = r["edges"]
    thr = S[f"{period}_thr"].values
    changed = np.flatnonzero(np.abs(r["d_flow"]) >= 1)
    top_inc = sorted(((S.name.values[i], float(r["d_flow"][i])) for i in changed if r["d_flow"][i] > 0),
                     key=lambda x: -x[1])
    seen, increases = set(), []
    for n, v in top_inc:
        if n not in seen:
            seen.add(n)
            increases.append({"street": n, "added_veh_per_hr": round(v, 1)})
    return {
        "street": name, "intervention": intervention, "period": period,
        "through_before_per_hr": round(float(thr[e].max()), 1),
        "through_after_per_hr": round(float(max((thr[e] + r["d_thr"][e]).max(), 0)), 1),
        "rerouted_vehicles": round(r["rerouted_veh"], 1),
        "avg_added_seconds_for_affected": round(r["added_sec_per_affected"], 1),
        "largest_increases_elsewhere": increases[:10],
    }


@app.get("/model", summary="Model accuracy and calibration")
def model_info():
    return M.metrics
