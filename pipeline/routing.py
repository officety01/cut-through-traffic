"""Routing engine shared by the pipeline and the app.

Navigation apps (Google, Apple, Waze) all return the *fastest* path given current
travel times; they differ only in how they estimate those times. We compute exact
fastest paths with Dijkstra (igraph, C implementation) and get realistic congested
travel times from a standard user-equilibrium traffic assignment.
"""
import igraph as ig
import numpy as np
import pandas as pd


def build_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> ig.Graph:
    """Directed igraph whose vertex i = nodes row i and edge j = edges row j."""
    pos = pd.Series(np.arange(len(nodes)), index=nodes.osmid.values)
    g = ig.Graph(n=len(nodes), edges=list(zip(pos[edges.u].values, pos[edges.v].values)), directed=True)
    return g


def bpr(t0, vol, cap, alpha=0.15, beta=4.0):
    """Bureau of Public Roads volume-delay function: congested travel time."""
    return t0 * (1 + alpha * (vol / cap) ** beta)


def route_all(g, weights, o, d, w, hood_node, hood_edge, keep_paths=False, sources=None):
    """All-or-nothing assignment of trips (o[i] -> d[i], weight w[i]) on fastest paths.

    Returns per-edge total flow, per-edge through flow (trips whose origin and
    destination are both outside that edge's neighborhood) and optionally the
    path of every trip as CSR arrays (indptr, edge_ids).
    """
    m = g.ecount()
    flow = np.zeros(m)
    through = np.zeros(m)
    paths = [None] * len(o) if keep_paths else None
    order = pd.Series(np.arange(len(o))).groupby(o).indices
    if sources is not None:
        order = {s: order[s] for s in sources if s in order}
    for src, trips in order.items():
        targets = d[trips]
        epaths = g.get_shortest_paths(int(src), to=targets.tolist(), weights=weights, output="epath")
        lens = np.fromiter((len(p) for p in epaths), dtype=np.int64, count=len(epaths))
        if lens.sum() == 0:
            continue
        flat = np.fromiter((e for p in epaths for e in p), dtype=np.int64, count=int(lens.sum()))
        trip_of = np.repeat(trips, lens)
        wt = w[trip_of]
        np.add.at(flow, flat, wt)
        he = hood_edge[flat]
        thr = (he >= 0) & (he != hood_node[src]) & (he != hood_node[d[trip_of]])
        np.add.at(through, flat[thr], wt[thr])
        if keep_paths:
            for t, p in zip(trips, epaths):
                paths[t] = p
    if keep_paths:
        lens = np.array([len(p) if p is not None else 0 for p in paths])
        indptr = np.r_[0, np.cumsum(lens)]
        eids = np.fromiter((e for p in paths if p for e in p), dtype=np.int32, count=int(lens.sum()))
        return flow, through, (indptr, eids)
    return flow, through


def equilibrium(g, t0, cap, o, d, w, hood_node, hood_edge, iters=6, alpha=0.15, beta=4.0, log=print):
    """User equilibrium via the method of successive averages (MSA).

    Each iteration routes everyone on the current congested times (what a nav app
    does), then averages the new flows in. Through-flows are averaged the same way.
    """
    x, xt = route_all(g, t0, o, d, w, hood_node, hood_edge)
    for k in range(1, iters + 1):
        t = bpr(t0, x, cap, alpha, beta)
        y, yt = route_all(g, t, o, d, w, hood_node, hood_edge)
        step = 1.0 / (k + 1)
        gap = np.abs(y - x).sum() / max(x.sum(), 1)
        x, xt = x + step * (y - x), xt + step * (yt - xt)
        log(f"    iter {k}: relative flow change {gap:.3f}")
    return x, xt, bpr(t0, x, cap, alpha, beta)
