"""Data loading + what-if rerouting engine for the app (no Streamlit code here)."""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from routing import build_graph  # noqa: E402

PROC, INTERIM = ROOT / "data" / "processed", ROOT / "data" / "interim"

INTERVENTIONS = {
    "Speed humps (traffic calming, ~15 mph)": "calm",
    "Close to through traffic (diverter / barrier)": "close",
}
CALM_SPEED_KPH = 24.0


@dataclass
class Paths:
    indptr: np.ndarray
    eids: np.ndarray
    o: np.ndarray
    d: np.ndarray
    w: np.ndarray

    def trips_using(self, edge_ids):
        """Indices of trips whose path uses any of edge_ids."""
        pos = np.flatnonzero(np.isin(self.eids, edge_ids))
        return np.unique(np.searchsorted(self.indptr, pos, side="right") - 1)

    def path(self, t):
        return self.eids[self.indptr[t]:self.indptr[t + 1]]


class Model:
    def __init__(self):
        self.streets = gpd.read_parquet(PROC / "streets.parquet")
        self.nodes = pd.read_parquet(INTERIM / "nodes.parquet")
        edges = pd.read_parquet(INTERIM / "edges.parquet", columns=["u", "v", "length"])
        self.flows = pd.read_parquet(PROC / "edge_flows.parquet")
        self.metrics = json.load(open(PROC / "model_metrics.json"))
        self.g = build_graph(self.nodes, edges)
        self.hood_n = self.nodes.hood.values
        self.hood_e = self.streets.hood.values
        self.length = edges.length.values
        self.paths = {}
        for p in ("am", "pm"):
            z = np.load(PROC / f"paths_{p}.npz")
            self.paths[p] = Paths(z["indptr"], z["eids"], z["o"], z["d"], z["w"].astype(float))
        # reverse-direction lookup so a "street" selection covers both directions
        key = pd.Series(np.arange(len(edges)), index=pd.MultiIndex.from_arrays([edges.u, edges.v]))
        key = key[~key.index.duplicated()]
        rev = key.reindex(pd.MultiIndex.from_arrays([edges.v, edges.u])).values
        self.rev = np.where(np.isnan(rev), -1, rev).astype(int)

    def both_directions(self, edge_ids):
        e = np.asarray(edge_ids, dtype=int)
        r = self.rev[e]
        return np.unique(np.r_[e, r[r >= 0]])

    # ---------------------------------------------------------------- what-if
    def what_if(self, edge_ids, kind, period="am"):
        """Apply an intervention to edge_ids and reroute only the trips that used them.

        Congested travel times on every other road are held at their rush-hour values
        (a first-order estimate; a full re-equilibration would take minutes).
        Returns per-edge change in total and through flow, plus driver impact.
        """
        P = self.paths[period]
        edge_ids = self.both_directions(edge_ids)
        t = self.flows[f"{period}_time"].values.copy()
        if kind == "calm":
            t[edge_ids] = np.maximum(t[edge_ids], self.length[edge_ids] / (CALM_SPEED_KPH / 3.6))
        else:  # close to through traffic: residents of the street's own neighborhood keep access
            t[edge_ids] = 1e7

        trips = P.trips_using(edge_ids)
        d_flow = np.zeros(len(t))
        d_thr = np.zeros(len(t))
        old_time = new_time = 0.0
        moved = 0
        if kind == "close":
            local_hoods = set(self.hood_e[edge_ids]) - {-1}
            is_local_trip = np.isin(self.hood_n[P.o[trips]], list(local_hoods)) | \
                np.isin(self.hood_n[P.d[trips]], list(local_hoods))
            trips = trips[~is_local_trip]       # locals are exempt from a through-traffic closure
        t_base = self.flows[f"{period}_time"].values

        by_src = pd.Series(trips).groupby(P.o[trips]).apply(list) if len(trips) else {}
        for src, ts in (by_src.items() if len(trips) else []):
            ts = np.array(ts)
            new_paths = self.g.get_shortest_paths(int(src), to=P.d[ts].tolist(), weights=t, output="epath")
            for tr, newp in zip(ts, new_paths):
                oldp = P.path(tr)
                newp = np.asarray(newp, dtype=int)
                w = P.w[tr]
                hn_o, hn_d = self.hood_n[P.o[tr]], self.hood_n[P.d[tr]]
                for p, sign in ((oldp, -1), (newp, +1)):
                    np.add.at(d_flow, p, sign * w)
                    he = self.hood_e[p]
                    thr = p[(he >= 0) & (he != hn_o) & (he != hn_d)]
                    np.add.at(d_thr, thr, sign * w)
                old_time += w * t_base[oldp].sum()
                new_time += w * t[newp].sum() if t[newp].max(initial=0) < 1e6 else w * t_base[newp].sum()
                moved += w * (not np.array_equal(oldp, newp))
        affected = float(P.w[trips].sum()) if len(trips) else 0.0
        return {
            "edges": edge_ids, "d_flow": d_flow, "d_thr": d_thr,
            "affected_veh": affected, "rerouted_veh": float(moved),
            "added_sec_per_affected": (new_time - old_time) / affected if affected else 0.0,
        }

    def trip_endpoints(self, edge_ids, period="am", through_only=True):
        """Origins/destinations (lon/lat, weight) of trips that use edge_ids."""
        P = self.paths[period]
        edge_ids = self.both_directions(edge_ids)
        trips = P.trips_using(edge_ids)
        if through_only and len(trips):
            hoods = set(self.hood_e[edge_ids]) - {-1}
            loc = np.isin(self.hood_n[P.o[trips]], list(hoods)) | np.isin(self.hood_n[P.d[trips]], list(hoods))
            trips = trips[~loc]
        n = self.nodes
        return pd.DataFrame({
            "o_lon": n.x.values[P.o[trips]], "o_lat": n.y.values[P.o[trips]],
            "d_lon": n.x.values[P.d[trips]], "d_lat": n.y.values[P.d[trips]],
            "veh": P.w[trips],
        })
