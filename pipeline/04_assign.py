"""Step 4: simulate navigation-app routing in free-flow and rush-hour conditions.

1. Calibrate: scale commuter demand so modelled peak-hour volumes on FDOT-counted
   roads match the observed peak hour (AADT x K-factor).
2. Free-flow: everyone takes the fastest path at posted speeds (no traffic).
3. AM / PM peak: user-equilibrium assignment — arterials congest, and the fastest
   (app-recommended) path shifts onto side streets.

Outputs
  data/processed/edge_flows.parquet   per-edge flows and through-flows by scenario
  data/processed/paths_{am,pm}.npz    each trip's congested path (for the what-if tool)
  data/processed/meta.json            calibration numbers
"""
import json
import time

import numpy as np
import pandas as pd

import config as C
from routing import build_graph, equilibrium, route_all


def seg_two_way(flow, match, segs):
    """Modelled two-way volume on each FDOT section = sum(flow x overlap) / section length."""
    m = match.assign(fv=flow[match.edge_idx.values] * match.overlap_m.values)
    return m.groupby("seg_id").fv.sum() / segs.set_index("seg_id").seg_len


def main():
    t_start = time.time()
    nodes = pd.read_parquet(C.INTERIM / "nodes.parquet")
    edges = pd.read_parquet(C.INTERIM / "edges.parquet")
    od = pd.read_parquet(C.INTERIM / "od.parquet")
    match = pd.read_parquet(C.INTERIM / "fdot_match.parquet")
    segs = pd.read_parquet(C.INTERIM / "fdot_segments.parquet")

    g = build_graph(nodes, edges)
    t0 = edges.travel_time.values.astype(float)
    cap = edges.capacity.values.astype(float)
    hood_n, hood_e = nodes.hood.values, edges.hood.values
    o, d, w = od.o_node.values, od.d_node.values, od.workers.values.astype(float)

    # ---- 1. calibration on free-flow routes ----
    ff1, _ = route_all(g, t0, o, d, w, hood_n, hood_e)
    model = seg_two_way(ff1, match, segs)
    k = segs.set_index("seg_id").KFCTR
    k = (k / 100 if k.median() > 1 else k).fillna(0.09)
    target = segs.set_index("seg_id").AADT * k
    ok = model > 0
    scale = float(np.median(target[ok] / model[ok]))
    print(f"Calibration: peak-hour demand = {scale:.2f} x commuters "
          f"(median K-factor {k.median():.3f}); {time.time() - t_start:.0f}s")
    w_peak = w * scale

    # ---- 2. free-flow (no-congestion) routing ----
    ff, ff_thr = ff1 * scale, route_all(g, t0, o, d, w_peak, hood_n, hood_e)[1]

    # ---- 3. rush-hour equilibrium, AM (home->work) and PM (work->home) ----
    out = {}
    for period, (oo, dd) in {"am": (o, d), "pm": (d, o)}.items():
        print(f"  {period.upper()} peak equilibrium ...")
        flow, thr, t_cong = equilibrium(g, t0, cap, oo, dd, w_peak, hood_n, hood_e,
                                        iters=C.MSA_ITERATIONS, alpha=C.BPR_ALPHA, beta=C.BPR_BETA)
        # Paths a nav app would hand out given that congestion (used by the what-if tool)
        _, _, (indptr, eids) = route_all(g, t_cong, oo, dd, w_peak, hood_n, hood_e, keep_paths=True)
        np.savez_compressed(C.PROCESSED / f"paths_{period}.npz", indptr=indptr, eids=eids,
                            o=oo.astype(np.int32), d=dd.astype(np.int32), w=w_peak.astype(np.float32))
        out[period] = (flow, thr, t_cong)
        print(f"  {period.upper()} done; {time.time() - t_start:.0f}s")

    res = pd.DataFrame({
        "edge_idx": np.arange(len(edges)),
        "ff_vol": ff, "ff_thr": ff_thr,
        "am_vol": out["am"][0], "am_thr": out["am"][1], "am_time": out["am"][2],
        "pm_vol": out["pm"][0], "pm_thr": out["pm"][1], "pm_time": out["pm"][2],
        "t0": t0,
    })
    res.to_parquet(C.PROCESSED / "edge_flows.parquet")

    # quick sanity check against the counts
    am2 = seg_two_way(out["am"][0], match, segs)
    r = np.corrcoef(np.log1p(am2[ok]), np.log1p(target[ok]))[0, 1]
    loc = edges.is_local.values
    print(f"log-correlation of modelled vs observed peak hour: {r:.2f}")
    print(f"Local streets: through traffic free-flow {ff_thr[loc].sum():,.0f} veh-edges, "
          f"AM peak {out['am'][1][loc].sum():,.0f}, PM peak {out['pm'][1][loc].sum():,.0f}")
    json.dump({"demand_scale": scale, "median_k": float(k.median()), "peak_log_corr": float(r),
               "n_trips": int(len(od)), "n_commuters": int(w.sum())},
              open(C.PROCESSED / "meta.json", "w"), indent=2)
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
