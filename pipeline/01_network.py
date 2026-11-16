"""Step 1: download the drivable road network and define neighborhoods.

Outputs
  data/interim/nodes.parquet   node id, x/y (lon/lat), neighborhood id (-1 = on a major road)
  data/interim/edges.parquet   one row per directed edge with class, speed, capacity, geometry
"""
import time

import numpy as np
import osmnx as ox
import pandas as pd

import config as C


def first(v):
    """OSM tags sometimes come back as lists after simplification; take the first."""
    return v[0] if isinstance(v, list) else v


def parse_lanes(v, hw):
    v = first(v)
    try:
        n = int(float(str(v).split(";")[0]))
        return max(1, n)
    except (TypeError, ValueError):
        return C.DEFAULT_LANES.get(hw.replace("_link", ""), 1)


OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
]


def download_graph():
    """Try each public Overpass mirror with backoff; the main server is often busy."""
    last = None
    for attempt in range(3):
        for url in OVERPASS_MIRRORS:
            ox.settings.overpass_url = url
            try:
                print(f"  trying {url}")
                return ox.graph_from_place(C.PLACE, network_type="drive", simplify=True)
            except Exception as e:  # server busy / timeout -> next mirror
                last = e
                print(f"  failed: {str(e).splitlines()[0][:100]}")
        time.sleep(30 * (attempt + 1))
    raise RuntimeError("All Overpass mirrors failed") from last


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def main():
    print(f"Downloading drive network for {C.PLACE} ...")
    G = download_graph()
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)
    nodes, edges = ox.graph_to_gdfs(G)
    edges = edges.reset_index()  # u, v, key columns

    edges["highway"] = edges["highway"].map(first).astype(str)
    edges["name"] = edges["name"].map(first) if "name" in edges else None
    edges["lanes_n"] = [parse_lanes(l, h) for l, h in zip(edges.get("lanes"), edges["highway"])]
    # OSM two-way roads list total lanes; each direction gets roughly half.
    oneway = edges["oneway"].astype(bool)
    edges.loc[~oneway, "lanes_n"] = np.maximum(1, edges.loc[~oneway, "lanes_n"] // 2)
    edges["capacity"] = edges["lanes_n"] * edges["highway"].map(C.CAPACITY_PER_LANE).fillna(600)
    edges["is_local"] = edges["highway"].isin(C.LOCAL_CLASSES)

    # ---- Neighborhoods: clusters of local streets bounded by major roads ----
    # Two local edges are in the same neighborhood if they share a node that does
    # NOT touch any major road. Crossing an arterial therefore starts a new cluster.
    major_nodes = set(edges.loc[~edges["is_local"], "u"]) | set(edges.loc[~edges["is_local"], "v"])
    # Only interior nodes (touching local streets only) enter the union-find, so a
    # major-road node can never glue together neighborhoods on opposite sides.
    local = edges[edges["is_local"]]
    parent = {}
    for u, v in zip(local["u"], local["v"]):
        for n in (u, v):
            if n not in major_nodes:
                parent.setdefault(n, n)
    for u, v in zip(local["u"], local["v"]):
        if u in parent and v in parent:
            ru, rv = find(parent, u), find(parent, v)
            if ru != rv:
                parent[ru] = rv
    roots = {n: find(parent, n) for n in parent}
    root_ids = {r: i for i, r in enumerate(sorted(set(roots.values())))}
    next_id = len(root_ids)

    hood = []
    for u, v, loc in zip(edges["u"], edges["v"], edges["is_local"]):
        if not loc:
            hood.append(-1)
        elif u in roots:
            hood.append(root_ids[roots[u]])
        elif v in roots:
            hood.append(root_ids[roots[v]])
        else:  # short local connector between two major roads: its own tiny cluster
            hood.append(next_id)
            next_id += 1
    edges["hood"] = hood
    nodes = nodes.reset_index()[["osmid", "x", "y"]]
    nodes["hood"] = [root_ids[roots[n]] if n in roots else -1 for n in nodes["osmid"]]

    hood_sizes = edges[edges.hood >= 0].groupby("hood").size()
    print(f"{len(nodes):,} nodes, {len(edges):,} edges, {edges.is_local.mean():.0%} local")
    print(f"{len(hood_sizes):,} neighborhoods; median {hood_sizes.median():.0f} edges, "
          f"largest {hood_sizes.max():,}")

    keep = ["u", "v", "key", "osmid", "name", "highway", "oneway", "length", "speed_kph",
            "travel_time", "lanes_n", "capacity", "is_local", "hood", "geometry"]
    edges["osmid"] = edges["osmid"].map(first).astype("int64")
    edges[keep].to_parquet(C.INTERIM / "edges.parquet")
    nodes.to_parquet(C.INTERIM / "nodes.parquet")
    print("Saved data/interim/edges.parquet and nodes.parquet")


if __name__ == "__main__":
    main()
