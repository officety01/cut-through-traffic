"""Step 5: learn daily traffic volume (AADT) from simulation features, score every street.

Training rows are FDOT-counted road sections; features are the simulated flows for
the OSM edges on that section plus road attributes. Spatial cross-validation (whole
areas of the county held out) measures how well it generalises to uncounted streets.

Outputs
  data/processed/streets.parquet   every edge: predicted AADT (+80% interval), through-traffic
                                   shares, app-induced through traffic, cut-through risk score
  data/processed/model_metrics.json
  data/processed/model.pkl
"""
import json
import pickle

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import config as C

CLASS_RANK = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3,
              "unclassified": 2, "residential": 1, "living_street": 0, "service": 0}
CAPITOL = (-84.2816, 30.4381)
FEATURES = ["log_ff", "log_am", "log_pm", "log_am_thr", "log_pm_thr", "thr_share",
            "delay_am", "class_rank", "lanes", "speed", "oneway", "dist_downtown_km"]
MIN_RESIDENTS = 25   # resident commuters a street's neighborhood must have to be ranked
RISK_BINS = [0, 100, 500, 1500, np.inf]          # daily through vehicles
RISK_LABELS = ["Low", "Moderate", "High", "Severe"]
HGB = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=8,
           l2_regularization=1.0, random_state=0)


def edge_features(edges, flows):
    """Two-way features for each edge (its own flow + the reverse edge's, if any)."""
    key = pd.Series(np.arange(len(edges)), index=pd.MultiIndex.from_arrays([edges.u, edges.v]))
    key = key[~key.index.duplicated()]
    rev = key.reindex(pd.MultiIndex.from_arrays([edges.v, edges.u])).values
    has_rev = ~np.isnan(rev)
    rev_i = np.where(has_rev, rev, 0).astype(int)

    def two_way(col):
        x = flows[col].values
        return x + np.where(has_rev, x[rev_i], 0)

    f = pd.DataFrame(index=edges.index)
    for c in ["ff_vol", "am_vol", "pm_vol", "am_thr", "pm_thr", "ff_thr"]:
        f[c] = two_way(c)
    f["delay_am"] = flows.am_time / flows.t0
    f["class_rank"] = edges.highway.str.replace("_link", "").map(CLASS_RANK).fillna(1)
    f["lanes"] = edges.lanes_n * np.where(has_rev, 2, 1)
    f["speed"] = edges.speed_kph
    f["oneway"] = (~has_rev).astype(float)
    cen = gpd.GeoSeries(edges.geometry, crs="EPSG:4326").to_crs(C.PROJECTED_CRS).centroid
    cap = gpd.GeoSeries(gpd.points_from_xy([CAPITOL[0]], [CAPITOL[1]]), crs="EPSG:4326").to_crs(C.PROJECTED_CRS)[0]
    f["dist_downtown_km"] = cen.distance(cap) / 1000
    f["x"], f["y"] = cen.x, cen.y
    return finish(f)


def finish(f):
    for c in ["ff", "am", "pm"]:
        f[f"log_{c}"] = np.log1p(f[f"{c}_vol"])
    f["log_am_thr"], f["log_pm_thr"] = np.log1p(f.am_thr), np.log1p(f.pm_thr)
    f["thr_share"] = (f.am_thr + f.pm_thr) / (f.am_vol + f.pm_vol).clip(lower=1)
    return f


def section_features(ef, match, segs):
    """Aggregate edge features onto FDOT sections (flows: sum(flow*overlap)/length)."""
    m = match.join(ef, on="edge_idx")
    L = segs.set_index("seg_id").seg_len
    agg = {}
    for c in ["ff_vol", "am_vol", "pm_vol", "am_thr", "pm_thr", "ff_thr"]:
        # edge-level values are already two-way, so average over the length instead of summing
        agg[c] = (m[c] * m.overlap_m).groupby(m.seg_id).sum() / m.overlap_m.groupby(m.seg_id).sum()
    for c in ["delay_am", "class_rank", "lanes", "speed", "oneway", "dist_downtown_km", "x", "y"]:
        agg[c] = (m[c] * m.overlap_m).groupby(m.seg_id).sum() / m.overlap_m.groupby(m.seg_id).sum()
    s = finish(pd.DataFrame(agg))
    s = s.join(segs.set_index("seg_id")[["AADT", "seg_len"]])
    return s[s.index.isin(L.index)]


def metrics(y_true, y_pred):
    ape = np.abs(y_pred - y_true) / y_true
    lt, lp = np.log(y_true), np.log(y_pred)
    return {"median_ape": float(np.median(ape)), "r2_log": float(1 - ((lt - lp) ** 2).sum() / ((lt - lt.mean()) ** 2).sum()),
            "within_factor_1_5": float(np.mean(np.abs(lt - lp) < np.log(1.5))), "n": int(len(y_true))}


def main():
    edges = gpd.read_parquet(C.INTERIM / "edges.parquet")
    flows = pd.read_parquet(C.PROCESSED / "edge_flows.parquet")
    match = pd.read_parquet(C.INTERIM / "fdot_match.parquet")
    segs = pd.read_parquet(C.INTERIM / "fdot_segments.parquet")
    meta = json.load(open(C.PROCESSED / "meta.json"))

    ef = edge_features(edges, flows)
    S = section_features(ef, match, segs).dropna()
    X, y = S[FEATURES], np.log(S.AADT)

    # ---- spatial cross-validation: 8 geographic clusters, hold one out at a time ----
    groups = KMeans(n_clusters=8, n_init=10, random_state=0).fit_predict(S[["x", "y"]])
    oof = np.zeros(len(S))
    for tr, te in GroupKFold(n_splits=8).split(X, y, groups):
        mdl = HistGradientBoostingRegressor(**HGB).fit(X.iloc[tr], y.iloc[tr])
        oof[te] = mdl.predict(X.iloc[te])
    pred_cv = np.exp(oof)

    # Baselines: (a) raw simulation converted with K-factor; (b) median AADT of the road class
    sim = ((S.am_vol + S.pm_vol) / 2 / meta["median_k"]).clip(lower=50)
    cls = S.groupby(S.class_rank.round()).AADT.transform("median")
    low = S.AADT < 5000
    report = {
        "model_spatial_cv": metrics(S.AADT.values, pred_cv),
        "model_spatial_cv_low_volume": metrics(S.AADT[low].values, pred_cv[low.values]),
        "baseline_raw_simulation": metrics(S.AADT.values, sim.values),
        "baseline_road_class_median": metrics(S.AADT.values, cls.values),
        "n_sections": int(len(S)),
    }
    for k, v in report.items():
        print(f"{k:32s} {v}")

    # ---- final models: point estimate + 10th/90th percentile ----
    final = HistGradientBoostingRegressor(**HGB).fit(X, y)
    q = {a: HistGradientBoostingRegressor(loss="quantile", quantile=a, **HGB).fit(X, y) for a in (0.1, 0.9)}
    pickle.dump({"point": final, "q": q, "features": FEATURES}, open(C.PROCESSED / "model.pkl", "wb"))

    Xe = ef[FEATURES]
    aadt = np.exp(final.predict(Xe))
    lo, hi = np.exp(q[0.1].predict(Xe)), np.exp(q[0.9].predict(Xe))
    lo, hi = np.minimum(lo, aadt), np.maximum(hi, aadt)

    st = edges[["u", "v", "name", "highway", "length", "is_local", "hood", "geometry"]].copy()
    st["name"] = st["name"].fillna("(unnamed road)").astype(str)
    st["pred_aadt"], st["aadt_lo"], st["aadt_hi"] = aadt.round(), lo.round(), hi.round()
    for p in ["ff", "am", "pm"]:
        st[f"{p}_vol"] = flows[f"{p}_vol"].values.round(1)
        st[f"{p}_thr"] = flows[f"{p}_thr"].values.round(1)
        st[f"{p}_thr_share"] = (flows[f"{p}_thr"] / flows[f"{p}_vol"].clip(lower=1)).clip(0, 1).values
    st["am_delay"] = (flows.am_time / flows.t0).values
    st["pm_delay"] = (flows.pm_time / flows.t0).values
    # Peak-hour through vehicles that exist only because of congestion-aware rerouting
    st["app_induced_am"] = (flows.am_thr - flows.ff_thr).clip(lower=0).values.round(1)
    st["app_induced_pm"] = (flows.pm_thr - flows.ff_thr).clip(lower=0).values.round(1)
    # Daily through traffic straight from the simulation (busiest direction): the two rush
    # hours get congestion-aware routing, the remaining (1/K - 2) "hour-equivalents" of the
    # day get free-flow routing. Kept independent of the ML AADT, which is unreliable on
    # residential streets (see the domain check below).
    hours_rest = 1 / meta["median_k"] - 2
    # Domain check: the AADT model only saw FDOT-counted roads. Flag edges whose simulated
    # volume is below the 5th percentile of the training sections.
    peak_tr = np.maximum(S.log_am, S.log_pm)
    in_dom = np.maximum(ef.log_am, ef.log_pm).values >= np.percentile(peak_tr, 5)
    st["aadt_in_domain"] = in_dom
    # Two-way simulated daily through and total traffic
    sim_thr = (ef.am_thr + ef.pm_thr + hours_rest * ef.ff_thr).values
    sim_tot = (ef.am_vol + ef.pm_vol + hours_rest * ef.ff_vol).values
    share = np.clip(sim_thr / np.maximum(sim_tot, 1), 0, 1)
    st["through_share_daily"] = share
    # Where the count-trained model is reliable it anchors the total; elsewhere use the simulation.
    st["through_daily"] = (np.where(in_dom, share * aadt, sim_thr) * st.is_local).round()

    # A "neighborhood street" is a local street in a cluster where people actually live.
    # Local roads in clusters with (almost) no residents — mall ring roads, connector stubs —
    # are 100% "through" by definition, so they are excluded from the risk ranking.
    nodes = pd.read_parquet(C.INTERIM / "nodes.parquet")
    od = pd.read_parquet(C.INTERIM / "od.parquet")
    residents = od.groupby(nodes.hood.values[od.o_node.values]).workers.sum()
    st["hood_residents"] = st.hood.map(residents).fillna(0).astype(int)
    st.loc[st.hood < 0, "hood_residents"] = 0
    nb = st.highway.isin(["residential", "living_street", "unclassified"]) & (st.hood_residents >= MIN_RESIDENTS)
    st["is_neighborhood"] = nb
    # Risk level from absolute daily through vehicles (interpretable, comparable across
    # cities); risk_score = percentile among neighborhood streets carrying any through traffic.
    st["risk_score"] = 0.0
    has = nb & (st.through_daily >= 1)
    st.loc[has, "risk_score"] = (st.loc[has, "through_daily"].rank(pct=True) * 100).round(1)
    st["risk_level"] = pd.cut(st.through_daily, RISK_BINS, labels=RISK_LABELS, right=False).astype(str)
    st.loc[~nb, "risk_level"] = "Major road"
    st.loc[~nb & st.is_local, "risk_level"] = "Non-residential local"
    st.to_parquet(C.PROCESSED / "streets.parquet")

    imp = dict(zip(FEATURES, np.round(permutation_importance_quick(final, X, y), 3)))
    report["feature_importance"] = imp
    report["calibration"] = meta
    json.dump(report, open(C.PROCESSED / "model_metrics.json", "w"), indent=2)
    print("Feature importance:", sorted(imp.items(), key=lambda kv: -kv[1])[:6])
    print(f"Scored {nb.sum():,} neighborhood street edges -> data/processed/streets.parquet")


def permutation_importance_quick(model, X, y):
    from sklearn.inspection import permutation_importance
    return permutation_importance(model, X, y, n_repeats=5, random_state=0).importances_mean


if __name__ == "__main__":
    main()
