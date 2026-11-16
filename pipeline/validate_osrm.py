"""Optional check: do our free-flow routes match OSRM, a production open-source router?

Samples commuter trips, routes each with our engine and with the public OSRM demo
server (1 request/second, per its usage policy), and reports how much of each OSRM
route our route follows plus the travel-time ratio.

Output: data/processed/osrm_validation.json
"""
import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString
from shapely.ops import unary_union

import config as C
from routing import build_graph

N = 40
OSRM = "https://router.project-osrm.org/route/v1/driving/{},{};{},{}"


def main():
    nodes = pd.read_parquet(C.INTERIM / "nodes.parquet")
    edges = gpd.read_parquet(C.INTERIM / "edges.parquet")
    od = pd.read_parquet(C.INTERIM / "od.parquet")
    g = build_graph(nodes, edges)
    rng = np.random.default_rng(1)
    sample = od.sample(N, weights="workers", random_state=rng)
    rows = []
    for o, d in zip(sample.o_node, sample.d_node):
        ep = g.get_shortest_paths(int(o), to=int(d), weights=edges.travel_time.values, output="epath")[0]
        ours = unary_union(list(edges.geometry.values[ep]))
        ours_t = edges.travel_time.values[ep].sum()
        url = OSRM.format(nodes.x[o], nodes.y[o], nodes.x[d], nodes.y[d])
        try:
            r = requests.get(url, params={"overview": "full", "geometries": "geojson"},
                             headers={"User-Agent": "cut-through-traffic-explorer/1.0 (student project)"},
                             timeout=20).json()
            route = r["routes"][0]
        except Exception as e:
            print("  OSRM request failed:", e)
            time.sleep(2)
            continue
        osrm_line = gpd.GeoSeries([LineString(route["geometry"]["coordinates"])], crs=4326).to_crs(C.PROJECTED_CRS)[0]
        ours_p = gpd.GeoSeries([ours], crs=4326).to_crs(C.PROJECTED_CRS)[0]
        overlap = osrm_line.intersection(ours_p.buffer(25)).length / max(osrm_line.length, 1)
        rows.append({"overlap": overlap, "time_ratio": ours_t / max(route["duration"], 1),
                     "km": route["distance"] / 1000})
        time.sleep(1.1)
    df = pd.DataFrame(rows)
    res = {"n_routes": len(df), "median_route_overlap": float(df.overlap.median()),
           "share_overlap_over_90pct": float((df.overlap > 0.9).mean()),
           "median_time_ratio_ours_vs_osrm": float(df.time_ratio.median()),
           "median_trip_km": float(df.km.median())}
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.PROCESSED / "osrm_validation.json", "w"), indent=2)


if __name__ == "__main__":
    main()
