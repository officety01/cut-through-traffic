"""Step 2: build origin-destination commuter trips from Census LODES.

LODES gives the number of workers living in census block H and working in block W.
We keep pairs with at least one end in the study county and the other end in the
county or a neighbouring county, then snap each block to the nearest network node.

Output
  data/interim/od.parquet   o_node, d_node, workers   (node = row index into nodes.parquet)
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config as C

# Leon + adjacent Florida counties (Gadsden, Jefferson, Liberty, Wakulla)
REGION = {C.COUNTY_FIPS, "12039", "12065", "12077", "12129"}


def to_xy(lon, lat):
    """Equirectangular projection around Tallahassee — fine for nearest-node snapping."""
    lat0 = np.deg2rad(30.45)
    return np.c_[np.deg2rad(lon) * np.cos(lat0) * 6371000, np.deg2rad(lat) * 6371000]


def main():
    od_file = C.RAW / f"{C.STATE}_od_main_JT00_{C.LODES_YEAR}.csv.gz"
    chunks = []
    for ch in pd.read_csv(od_file, usecols=["w_geocode", "h_geocode", "S000"],
                          dtype={"w_geocode": str, "h_geocode": str}, chunksize=2_000_000):
        h, w = ch.h_geocode.str[:5], ch.w_geocode.str[:5]
        keep = ((h == C.COUNTY_FIPS) | (w == C.COUNTY_FIPS)) & h.isin(REGION) & w.isin(REGION)
        chunks.append(ch[keep])
    od = pd.concat(chunks)
    print(f"{len(od):,} block pairs, {od.S000.sum():,} workers")

    xw = pd.read_csv(C.RAW / f"{C.STATE}_xwalk.csv.gz", usecols=["tabblk2020", "blklatdd", "blklondd"],
                     dtype={"tabblk2020": str})
    xw = xw[xw.tabblk2020.str[:5].isin(REGION)].set_index("tabblk2020")

    nodes = pd.read_parquet(C.INTERIM / "nodes.parquet")
    tree = cKDTree(to_xy(nodes.x.values, nodes.y.values))
    blocks = pd.Index(pd.unique(pd.concat([od.h_geocode, od.w_geocode])))
    pts = xw.reindex(blocks)
    dist, idx = tree.query(to_xy(pts.blklondd.values, pts.blklatdd.values))
    snap = pd.Series(idx, index=blocks)
    print(f"Snapped {len(blocks):,} blocks; median snap distance {np.median(dist):.0f} m")

    od["o_node"] = snap.loc[od.h_geocode].values   # home -> work is the AM trip
    od["d_node"] = snap.loc[od.w_geocode].values
    od = od[od.o_node != od.d_node]
    out = od.groupby(["o_node", "d_node"], as_index=False)["S000"].sum().rename(columns={"S000": "workers"})
    out.to_parquet(C.INTERIM / "od.parquet")
    print(f"{len(out):,} node-level OD pairs, {out.workers.sum():,} commuters "
          f"from {out.o_node.nunique():,} origins -> data/interim/od.parquet")


if __name__ == "__main__":
    main()
