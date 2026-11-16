"""Shared settings for the cut-through traffic pipeline.

Change PLACE / COUNTY_FIPS to run the whole pipeline for another area.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
for _d in (RAW, INTERIM, PROCESSED):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Study area ---------------------------------------------------------
PLACE = "Leon County, Florida, USA"   # whole county so commuters from the edges are routed
STATE = "fl"
COUNTY_FIPS = "12073"                 # Leon County
FDOT_COUNTY_NAME = "Leon"
LODES_YEAR = 2023
PROJECTED_CRS = "EPSG:32616"          # UTM 16N (metres) for Tallahassee

# ---- Road classes -------------------------------------------------------
# "Local" streets are the ones we score for cut-through traffic.
LOCAL_CLASSES = {"residential", "living_street", "unclassified", "service"}

# Per-lane hourly capacity (veh/hr/lane) and fallback lanes by OSM highway class.
CAPACITY_PER_LANE = {
    "motorway": 2000, "motorway_link": 1500, "trunk": 1800, "trunk_link": 1400,
    "primary": 1000, "primary_link": 900, "secondary": 900, "secondary_link": 800,
    "tertiary": 800, "tertiary_link": 700, "unclassified": 600,
    "residential": 600, "living_street": 400, "service": 400,
}
DEFAULT_LANES = {
    "motorway": 2, "trunk": 2, "primary": 2, "secondary": 1, "tertiary": 1,
}

# ---- Traffic assignment -------------------------------------------------
BPR_ALPHA = 0.15          # standard Bureau of Public Roads volume-delay parameters
BPR_BETA = 4.0
MSA_ITERATIONS = 10       # method of successive averages iterations per peak period
