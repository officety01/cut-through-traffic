"""Step 3: download FDOT AADT traffic counts and match them to network edges.

FDOT publishes two-way Annual Average Daily Traffic on counted road sections.
An OSM edge is matched to a section if most of it lies inside a 20 m buffer
around the section (this drops cross streets that only clip the buffer).

Outputs
  data/interim/fdot_segments.parquet  seg_id, AADT, K factor, length, geometry
  data/interim/fdot_match.parquet     seg_id, edge_idx, overlap_m
"""
import geopandas as gpd
import requests

import config as C

URL = ("https://services1.arcgis.com/O1JpcwDW8sjYuddV/ArcGIS/rest/services/"
       "Annual_Average_Daily_Traffic_TDA/FeatureServer/0/query")
BUFFER_M = 20
MIN_INSIDE_FRAC = 0.6


def main():
    r = requests.get(URL, params={
        "where": f"COUNTY='{C.FDOT_COUNTY_NAME}'", "outFields": "*", "outSR": 4326,
        "f": "geojson", "resultRecordCount": 4000}, timeout=120)
    r.raise_for_status()
    seg = gpd.GeoDataFrame.from_features(r.json()["features"], crs="EPSG:4326")
    seg = seg[seg.AADT > 0].reset_index(drop=True)
    seg["seg_id"] = seg.index
    seg = seg.to_crs(C.PROJECTED_CRS)
    seg["seg_len"] = seg.length
    print(f"{len(seg)} FDOT sections (year {seg.YEAR_.max()}), AADT {seg.AADT.min()}-{seg.AADT.max():,}")

    edges = gpd.read_parquet(C.INTERIM / "edges.parquet").to_crs(C.PROJECTED_CRS)
    edges["edge_idx"] = edges.index
    edges["elen"] = edges.length
    buf = seg[["seg_id", "geometry"]].copy()
    buf["geometry"] = buf.buffer(BUFFER_M, cap_style="flat")

    cand = gpd.sjoin(edges[["edge_idx", "elen", "geometry"]], buf, predicate="intersects")
    bgeom = buf.set_index("seg_id").geometry
    cand["overlap_m"] = [g.intersection(bgeom[s]).length for g, s in zip(cand.geometry, cand.seg_id)]
    m = cand[cand.overlap_m >= MIN_INSIDE_FRAC * cand.elen][["seg_id", "edge_idx", "overlap_m"]]
    m.to_parquet(C.INTERIM / "fdot_match.parquet")

    cover = m.groupby("seg_id").overlap_m.sum() / seg.set_index("seg_id").seg_len
    print(f"Matched {m.seg_id.nunique()}/{len(seg)} sections to {m.edge_idx.nunique():,} edges; "
          f"median coverage {cover.median():.2f} (≈2.0 for two-way roads)")
    hw = edges.loc[m.edge_idx.unique(), "highway"].value_counts()
    print("Matched edge classes:", hw.to_dict())

    cols = ["seg_id", "ROADWAY", "DESC_FRM", "DESC_TO", "AADT", "KFCTR", "DFCTR", "YEAR_", "seg_len", "geometry"]
    seg[cols].to_parquet(C.INTERIM / "fdot_segments.parquet")


if __name__ == "__main__":
    main()
