# Cut-Through Traffic Explorer — User Guide

**Live app:** https://cut-through-traffic.tyofficer.dev  ·  **Coverage:** Tallahassee / Leon County, Florida

## What it does

When an arterial road backs up at rush hour, Google Maps, Apple Maps and Waze recommend
whatever route is fastest, and that is often a residential side street. This tool estimates,
for every residential street in Leon County:

* how many vehicles cut through it (trips that start and end **outside** its neighborhood),
* how much of that is caused by rush-hour rerouting compared with an empty-road baseline,
* where the cut-through drivers are coming from and going to, and
* what would happen if the street got speed humps or were closed to through traffic.

> **Note:** navigation companies don't publish their routing data. The numbers here are
> **model estimates** built from Census commute data, OpenStreetMap, a traffic simulation and
> an ML model trained on FDOT traffic counts. See *How it works* below.

---

## Using the live app

Open **https://cut-through-traffic.tyofficer.dev** in any browser. Nothing to install. The first
load takes about 10 seconds while the road network loads.

## Running the app locally with Docker (optional)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine
with Compose). From the project folder:

```bash
docker compose up --build -d     # first build takes a few minutes
```

| Service | URL |
|---|---|
| Web app | http://localhost:8501 |
| REST API | http://localhost:8000 (interactive docs at http://localhost:8000/docs) |

Stop it with `docker compose down`. To run only the web app:
`docker build -t cut-through-traffic . && docker run -p 8501:8501 cut-through-traffic`.

All processed data is built into the image, so the app runs offline. The only network call
is the address search, which uses the free OpenStreetMap geocoder.

---

## Walkthrough

### 1. Find your area (left sidebar)
* **Look up an address or place**: type an address, intersection or landmark and press
  **Search**. Examples: `Lake Ella, Tallahassee`, `1700 N Monroe St, Tallahassee`,
  `Myers Park, Tallahassee`.
* **…or jump to a demo hotspot**: one click goes to one of the county's highest-ranked
  cut-through streets.
* **Search radius**: how much area around the point to show (300 m–3 km).
* **Time of day**: *AM rush (7–8 am)*, *PM rush (5–6 pm)* or *No traffic (free-flow)*.
  Switching between rush hour and free-flow shows how the routing changes.
* **Color streets by**:

| Option | Meaning |
|---|---|
| Cut-through risk (daily) | Red = Severe (≥1,500 through veh/day), orange = High (500–1,499), yellow = Moderate (100–499), green = Low |
| Through traffic this hour | Simulated through vehicles in the selected hour |
| Extra through traffic from app rerouting | Rush-hour through traffic minus the empty-road baseline |
| Predicted daily volume (AADT) | ML-predicted total vehicles per day, all roads |

### 2. Map tab
Hover over any street to see its risk, through traffic and predicted daily volume. **Click a
street** to select it for the next two tabs. The summary row counts the neighborhood streets
in view and how many are High or Severe.

### 3. Street report tab
Choose a street from the dropdown; it defaults to the one you clicked or the worst one in view.
* **Cut-through risk** level and percentile
* **Estimated daily through vehicles** and what share of all traffic that is
* **Predicted total daily traffic** with an 80% range. "Low confidence" means the street is quieter than
  any road the model was trained on.
* **Added at rush hour by app rerouting**: extra through vehicles per hour caused by congestion
* A bar chart comparing **No traffic vs AM rush vs PM rush**
* An **origin → destination arc map**: blue ends are where through drivers start and red
  ends are where they're going

### 4. What-if fixes tab
1. Pick a street and an intervention: **Speed humps** (slows the street to ~15 mph) or **Close
   to through traffic** (a diverter or barrier; residents keep access).
2. Choose AM or PM and press **Run simulation**. It takes about a second.
3. Read the results:
   * through traffic on the street **before → after**
   * how many drivers change route, and their **average added delay**
   * **worst spillover**: the other neighborhood street that gains the most traffic.
     A big number means the fix moves the problem next door.
   * a map with red streets gaining traffic and blue streets losing it, plus a table of the
     largest increases

*Example:* closing **Croydon Drive** at AM rush cuts its through traffic from about 565 to
33 vehicles/hour. Most of it moves to High Road (a collector), at a cost of about 6.5 seconds
per affected driver.

### 5. Leaderboard tab
The top 25 cut-through streets in your search area or **all of Leon County**, filterable by
minimum daily volume. Pick one and press **Go** to jump the map there.

### 6. Methodology tab
How the model works, accuracy tables and feature importance.

---

## REST API (optional)

The same model is available as a JSON API. `docker compose up` starts it at
http://localhost:8000, with interactive docs at http://localhost:8000/docs.

| Endpoint | Example | Returns |
|---|---|---|
| `GET /streets` | `/streets?lat=30.4515&lon=-84.2797&radius_m=1000` | Neighborhood streets near a point, ranked |
| `GET /street` | `/street?name=Croydon Drive` | Street summary + every segment |
| `GET /leaderboard` | `/leaderboard?limit=10` | Top cut-through streets countywide |
| `POST /whatif` | `/whatif?name=Croydon Drive&intervention=close&period=am` | Before/after, delay, spillover streets |
| `GET /model` | `/model` | Accuracy metrics and calibration |

---

## How it works (short version)

1. **Network:** every drivable road in Leon County from OpenStreetMap (14k intersections,
   34k segments), grouped into *neighborhoods*: clusters of local streets bounded by
   major roads.
2. **Demand:** 121,000 real commuter home → work pairs from **U.S. Census LODES 2023**.
3. **"App" routing:** everyone takes the fastest path (Dijkstra). At rush hour, roads slow
   as they fill (BPR volume-delay function) and everyone is re-routed until routes settle
   (user equilibrium). This is how congestion-aware navigation moves drivers onto side
   streets. Demand is calibrated to FDOT peak-hour counts.
4. **Validation of routing:** our routes match the open-source **OSRM** router on 85% of
   sampled trips (>90% path overlap).
5. **ML model:** a gradient-boosted regressor trained on **FDOT 2025 traffic counts**
   (394 road sections) predicts daily traffic for every road.

| Spatial cross-validation (whole areas held out) | Median error | R² (log) |
|---|---|---|
| **ML model** | **30%** | **0.53** |
| Baseline: raw simulation | 44% | 0.12 |
| Baseline: road-class average | 43% | 0.35 |
| ML model on roads < 5,000 veh/day | 64% | — |

**Limitations:** estimates, not measured app data. Commute trips only. No turn or stop-sign
delays. OSM sometimes tags rural connectors as "residential". The what-if tool holds other
roads' travel times fixed. Use the tool to find candidate streets, then confirm with a real
traffic count.

## Rebuilding the data (optional, ~10 min)

```bash
pip install -r requirements-pipeline.txt
./run_pipeline.sh                      # downloads OSM, LODES, FDOT, then runs steps 01–05
python pipeline/validate_osrm.py       # optional OSRM route comparison
```
Then run `docker compose up --build -d` to bake the new data into the image.
To cover another area, edit `PLACE`, `COUNTY_FIPS`, `STATE` and `FDOT_COUNTY_NAME` in
`pipeline/config.py`. FDOT counts are Florida-only; other states need their DOT's AADT layer.

**Data sources:** OpenStreetMap contributors (ODbL) · U.S. Census Bureau LEHD LODES 8 ·
Florida DOT Transportation Data & Analytics Office (AADT 2025) · OSRM demo server.
