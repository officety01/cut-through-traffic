"""Cut-Through Traffic Explorer — Tallahassee / Leon County.

Run:  streamlit run app/streamlit_app.py
"""
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

from engine import INTERVENTIONS, Model

st.set_page_config(page_title="Cut-Through Traffic Explorer", layout="wide")

PERIODS = {"AM rush hour (7–8 am)": "am", "PM rush hour (5–6 pm)": "pm", "No traffic (free-flow)": "ff"}
RISK_COLORS = {"Severe": [215, 25, 28], "High": [253, 141, 60], "Moderate": [254, 217, 118],
               "Low": [120, 180, 120], "Major road": [150, 150, 150],
               "Non-residential local": [170, 190, 215]}
DEFAULT_CENTER = (30.4381, -84.2816)  # State Capitol


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading road network and simulation results…")
def load_model():
    m = Model()
    s = m.streets
    s["path"] = [np.round(np.asarray(g.coords), 6).tolist() for g in s.geometry]
    c = s.geometry.to_crs("EPSG:32616").centroid.to_crs("EPSG:4326")
    s["clon"], s["clat"] = c.x.values, c.y.values
    # Demo areas = the model's top cut-through hotspots within the city (~10 km of downtown)
    nb = s[s.is_neighborhood & (np.hypot(s.clat - DEFAULT_CENTER[0], s.clon - DEFAULT_CENTER[1]) < 0.1)]
    top = nb.sort_values("through_daily", ascending=False).drop_duplicates("name").head(6)
    m.demo_places = {"— pick a demo hotspot —": None, **{
        f"{r.name_} ({r.through_daily:,.0f} through veh/day)": (r.clat, r.clon)
        for r in top.rename(columns={"name": "name_"}).itertuples()}}
    return m


@st.cache_data(show_spinner=False, ttl=86400)
def geocode(q):
    """Free OpenStreetMap Nominatim geocoder, limited to Leon County."""
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": q, "format": "json", "limit": 1, "countrycodes": "us",
                             "viewbox": "-84.72,30.70,-84.04,30.27", "bounded": 1},
                     headers={"User-Agent": "cut-through-traffic-explorer/1.0 (student project)"}, timeout=10)
    r.raise_for_status()
    js = r.json()
    return (float(js[0]["lat"]), float(js[0]["lon"]), js[0]["display_name"]) if js else None


def in_radius(df, lat, lon, radius_m):
    dlat = np.deg2rad(df.clat - lat)
    dlon = np.deg2rad(df.clon - lon) * np.cos(np.deg2rad(lat))
    return df[6371000 * np.hypot(dlat, dlon) <= radius_m]


def period_cols(p):
    return f"{p}_thr", f"{p}_vol", f"{p}_thr_share"


def color_scale(v, vmax):
    """Light yellow -> dark red ramp for continuous metrics."""
    x = np.clip(v / max(vmax, 1e-9), 0, 1)
    return np.c_[255 - 40 * x, 230 - 200 * x, 120 - 100 * x].astype(int).tolist()


# ------------------------------------------------------------------ sidebar
model = load_model()
S = model.streets
st.sidebar.title("Cut-Through Traffic Explorer")
st.sidebar.caption("How often are drivers routed through *your* neighborhood street? "
                   "Simulated navigation-app routing for Tallahassee / Leon County, FL.")

if "center" not in st.session_state:
    st.session_state.center = DEFAULT_CENTER
    st.session_state.place = "Florida State Capitol"

with st.sidebar.form("search"):
    q = st.text_input("Look up an address or place", placeholder="e.g. 1500 Miccosukee Rd, Tallahassee")
    if st.form_submit_button("Search") and q:
        try:
            hit = geocode(q)
        except Exception as e:  # network/geocoder problems shouldn't kill the app
            hit = None
            st.sidebar.error(f"Geocoder unavailable ({e.__class__.__name__}). Try a demo area.")
        if hit:
            st.session_state.center, st.session_state.place = hit[:2], hit[2]
            st.session_state.pop("street", None)
        elif hit is None:
            st.sidebar.warning("No match inside Leon County. Try adding 'Tallahassee'.")

DEMO_PLACES = model.demo_places
demo = st.sidebar.selectbox("…or jump to a demo hotspot", list(DEMO_PLACES))
if DEMO_PLACES[demo] and st.session_state.get("last_demo") != demo:
    st.session_state.center, st.session_state.place = DEMO_PLACES[demo], demo.split(" (")[0]
    st.session_state.last_demo = demo
    st.session_state.pop("street", None)

radius = st.sidebar.slider("Search radius (m)", 300, 3000, 1200, step=100)
period_label = st.sidebar.radio("Time of day", list(PERIODS))
period = PERIODS[period_label]
color_by = st.sidebar.selectbox("Color streets by", [
    "Cut-through risk (daily)", "Through traffic this hour (veh/hr)",
    "Extra through traffic from app rerouting (veh/hr)", "Predicted daily volume (AADT)"])

lat, lon = st.session_state.center
area = in_radius(S, lat, lon, radius).copy()
st.sidebar.caption(f"Showing: {st.session_state.place}")

# ------------------------------------------------------------------ main
tab_map, tab_report, tab_whatif, tab_board, tab_method = st.tabs(
    ["Map", "Street report", "What-if fixes", "Leaderboard", "Methodology"])

thr_c, vol_c, share_c = period_cols(period)
nb_area = area[area.is_neighborhood]

with tab_map:
    if area.empty:
        st.warning("No roads in this radius — the model covers Leon County only.")
    else:
        if color_by.startswith("Cut-through risk"):
            area["color"] = [RISK_COLORS[r] for r in area.risk_level]
            legend = " · ".join(f"<span style='color:rgb{tuple(c)}'>■</span> {k}" for k, c in RISK_COLORS.items())
        else:
            col = {"Through": thr_c, "Extra": "app_induced_am" if period != "pm" else "app_induced_pm",
                   "Predicted": "pred_aadt"}[color_by.split()[0]]
            all_roads = col == "pred_aadt"
            vals = area[col].where(area.is_neighborhood | all_roads, 0).values
            colors = color_scale(vals, np.nanpercentile(vals, 98) if vals.any() else 1)
            if not all_roads:  # through-traffic metrics only apply to neighborhood streets
                colors = [c if nb else [190, 190, 190] for c, nb in zip(colors, area.is_neighborhood)]
            area["color"] = colors
            legend = "light → dark red = low → high" + ("" if all_roads else " &nbsp;(gray = not a neighborhood street)")
        area["width"] = np.where(area.is_neighborhood, 4, 2.5)
        area["tip_thr"] = area[thr_c].round(0)
        area["tip_share"] = (area[share_c] * 100).round(0)
        area["tip_daily"] = area.through_daily.round(0)
        area["tip_aadt"] = [f"{a:,.0f} ({l:,.0f}–{h:,.0f})" + ("" if ok else " (low confidence: outside model training range)")
                            for a, l, h, ok in zip(area.pred_aadt, area.aadt_lo, area.aadt_hi, area.aadt_in_domain)]
        cols = ["path", "color", "width", "name", "highway", "tip_aadt", "tip_daily",
                "tip_thr", "tip_share", "risk_level"]
        layer = pdk.Layer("PathLayer", area[cols], id="streets", get_path="path", get_color="color",
                          get_width="width", width_units='"pixels"', pickable=True, auto_highlight=True)
        pin = pdk.Layer("ScatterplotLayer", pd.DataFrame({"lon": [lon], "lat": [lat]}),
                        get_position=["lon", "lat"], get_radius=25, get_fill_color=[30, 100, 220])
        tooltip = {"html": "<b>{name}</b> ({highway})<br/>Cut-through risk: <b>{risk_level}</b> "
                           "(~{tip_daily} through veh/day)<br/>"
                           "Through traffic this hour: {tip_thr} veh ({tip_share}% of simulated traffic)<br/>"
                           "Predicted total daily traffic: {tip_aadt}"}
        deck = pdk.Deck(layers=[layer, pin], tooltip=tooltip, map_style="light",
                        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=14.3 - np.log2(radius / 1000)))
        event = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key="map", height=620)
        st.markdown(f"<small>{legend}. Click a street to open its report.</small>", unsafe_allow_html=True)
        try:
            picked = event.selection["objects"].get("streets", [])
            if picked:
                st.session_state.street = picked[0]["name"]
                st.success(f"Selected **{picked[0]['name']}** — see the Street report and What-if tabs.")
        except (AttributeError, KeyError, TypeError):
            pass

        c1, c2, c3 = st.columns(3)
        c1.metric("Neighborhood streets in view", f"{nb_area.name.nunique():,}")
        c2.metric("High / Severe risk streets", f"{nb_area[nb_area.risk_level.isin(['High', 'Severe'])].name.nunique():,}")
        c3.metric(f"Through vehicles on local streets ({'free-flow' if period == 'ff' else period.upper()} hour)",
                  f"{nb_area.groupby('name')[thr_c].max().sum():,.0f}")

# ---------------------------------------------------------------- street report
street_names = sorted(nb_area.name.unique())
default_street = st.session_state.get("street")
if street_names:
    if default_street not in street_names:
        ranked = nb_area.groupby("name").through_daily.max().sort_values(ascending=False)
        default_street = ranked.index[0]
    st.session_state.street = default_street


def street_picker(key):
    return st.selectbox("Street", street_names, index=street_names.index(st.session_state.street), key=key)


with tab_report:
    if not street_names:
        st.info("No neighborhood streets in this area. Widen the radius or search somewhere else.")
    else:
        name = street_picker("report_street")
        seg = nb_area[nb_area.name == name]
        top = seg.loc[seg.through_daily.idxmax()]
        st.subheader(f"{name}")
        st.caption(f"{len(seg)} directed road segments within {radius} m of {st.session_state.place}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cut-through risk", f"{top.risk_level}",
                  f"{top.risk_score:.0f}th pct. of streets with through traffic" if top.risk_score else "no through traffic",
                  delta_color="off",
                  help="Low < 100, Moderate 100–499, High 500–1,499, Severe ≥ 1,500 through vehicles/day.")
        c2.metric("Est. daily through vehicles", f"{top.through_daily:,.0f}",
                  f"{100 * top.through_share_daily:.0f}% of all traffic · both directions", delta_color="off",
                  help="Simulated through-traffic share (2 rush hours with congestion-aware routing + the rest of "
                       "the day free-flow) × predicted daily traffic. On low-confidence streets the simulated "
                       "through volume is used directly.")
        c3.metric("Predicted total daily traffic (AADT)", f"{top.pred_aadt:,.0f}",
                  f"80% range {top.aadt_lo:,.0f}–{top.aadt_hi:,.0f}" + ("" if top.aadt_in_domain else " · low confidence"),
                  delta_color="off",
                  help="ML model trained on FDOT counts. 'Low confidence' means this street is quieter than any counted road the "
                       "model learned from, so the true volume is probably lower than shown.")
        c4.metric("Added at rush hour by app rerouting",
                  f"+{max(seg.app_induced_am.max(), seg.app_induced_pm.max()):,.0f} veh/hr",
                  help="Through vehicles in the peak hour beyond what would use this street with no traffic. "
                       "0 means the street is a shortcut even on empty roads.")

        comp = pd.DataFrame({
            "Scenario": ["No traffic", "AM rush", "PM rush"],
            "Through vehicles (busiest segment & direction, veh/hr)": [seg.ff_thr.max(), seg.am_thr.max(), seg.pm_thr.max()],
            "Share of traffic that is through (%)": [100 * seg.ff_thr_share.max(), 100 * seg.am_thr_share.max(),
                                                     100 * seg.pm_thr_share.max()],
        }).set_index("Scenario")
        a, b = st.columns([1, 1])
        a.markdown("**Through traffic by time of day**")
        a.bar_chart(comp.iloc[:, 0], horizontal=True, height=220)
        a.dataframe(comp.round(1))
        a.caption("Through traffic = trips whose origin AND destination are both outside this "
                  "neighborhood. The jump from 'No traffic' to rush hour is the rerouting effect: "
                  "arterials slow down and the fastest route (what Google/Apple/Waze recommend) moves onto this street.")

        p = "pm" if period == "pm" else "am"
        ends = model.trip_endpoints(seg.index.values, p)
        b.markdown(f"**Where the {p.upper()} through traffic is coming from → going to**")
        if ends.empty:
            b.info("No through trips in the simulation for this street.")
        else:
            agg = ends.round(3).groupby(["o_lon", "o_lat", "d_lon", "d_lat"], as_index=False).veh.sum()
            agg = agg.nlargest(300, "veh")
            arcs = pdk.Layer("ArcLayer", agg, get_source_position=["o_lon", "o_lat"],
                             get_target_position=["d_lon", "d_lat"], get_width="1 + veh / 3",
                             get_source_color=[40, 120, 220, 160], get_target_color=[220, 50, 50, 160])
            hl = pdk.Layer("PathLayer", seg[["path"]], get_path="path", get_color=[0, 0, 0],
                           get_width=6, width_units='"pixels"')
            b.pydeck_chart(pdk.Deck(layers=[arcs, hl], map_style="light",
                                    initial_view_state=pdk.ViewState(latitude=top.clat, longitude=top.clon, zoom=11.3, pitch=35)),
                           height=360)
            b.caption(f"{ends.veh.sum():,.0f} through vehicles in the peak hour · blue = origin, red = destination")

# ---------------------------------------------------------------- what-if
with tab_whatif:
    st.markdown("Test a fix before asking the city for it. The simulator closes or slows the street, "
                "re-routes every simulated driver who used it, and shows where they go instead.")
    if not street_names:
        st.info("No neighborhood streets in this area.")
    else:
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            wname = street_picker("whatif_street")
        kind_label = c2.selectbox("Intervention", list(INTERVENTIONS))
        wper = c3.radio("Period", ["AM", "PM"], horizontal=True).lower()
        wseg = nb_area[nb_area.name == wname]
        if st.button("Run simulation", type="primary"):
            with st.spinner("Re-routing affected drivers…"):
                res = model.what_if(wseg.index.values, INTERVENTIONS[kind_label], wper)
            st.session_state.whatif = (wname, kind_label, wper, res)
        if st.session_state.get("whatif") and st.session_state.whatif[0] == wname:
            _, kl, wp, res = st.session_state.whatif
            e = res["edges"]
            thr_before = S[f"{wp}_thr"].values
            before = thr_before[e].max()
            after = max((thr_before[e] + res["d_thr"][e]).max(), 0)
            # Spillover: biggest through-traffic increase on any OTHER neighborhood street
            others = S.is_neighborhood.values & ~np.isin(np.arange(len(S)), e) & (res["d_thr"] > 0)
            spill = (pd.Series(res["d_thr"][others], index=S.name.values[others]).groupby(level=0).max()
                     if others.any() else pd.Series(dtype=float))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Through traffic on {wname} ({wp.upper()} hr)", f"{after:,.0f} veh",
                      f"{after - before:+,.0f} veh", delta_color="inverse")
            m2.metric("Drivers whose route changes", f"{res['rerouted_veh']:,.0f}")
            m3.metric("Avg. delay for affected drivers", f"{res['added_sec_per_affected']:+.0f} s")
            m4.metric("Worst spillover onto another neighborhood street",
                      f"+{spill.max():,.0f} veh" if len(spill) else "none",
                      spill.idxmax() if len(spill) else None, delta_color="off",
                      help="Largest through-traffic increase on a different neighborhood street. "
                           "A big number means the fix just moves the problem next door.")
            changed = np.flatnonzero(np.abs(res["d_flow"]) >= 1)
            df = S.loc[changed, ["path", "name", "is_neighborhood"]].copy()
            df["delta"] = res["d_flow"][changed].round(0)
            df["color"] = [[220, 40, 40] if v > 0 else [40, 110, 220] for v in df.delta]
            df["w"] = 2 + np.sqrt(np.abs(df.delta))
            lay = pdk.Layer("PathLayer", df, get_path="path", get_color="color", get_width="w",
                            width_units='"pixels"', pickable=True)
            hl = pdk.Layer("PathLayer", wseg[["path"]], get_path="path", get_color=[0, 0, 0, 120],
                           get_width=10, width_units='"pixels"')
            st.pydeck_chart(pdk.Deck(layers=[hl, lay], map_style="light",
                                     tooltip={"text": "{name}: {delta} veh/hr"},
                                     initial_view_state=pdk.ViewState(latitude=wseg.clat.mean(), longitude=wseg.clon.mean(), zoom=13.2)),
                            height=480)
            st.caption("Red = traffic increases, blue = traffic decreases (vehicles in the peak hour). "
                       "Black outline = the street you changed. Other roads keep their rush-hour travel "
                       "times, so this is a first-order estimate.")
            moved_to = (S.loc[changed].assign(delta=res["d_flow"][changed])
                        .query("delta > 0").groupby("name").delta.max().nlargest(8).round(0))
            if len(moved_to):
                st.markdown("**Where the traffic goes instead (largest increases)**")
                st.dataframe(moved_to.rename("added veh/hr"))

# ---------------------------------------------------------------- leaderboard
with tab_board:
    scope = st.radio("Scope", ["Current search area", "All of Leon County"], horizontal=True)
    base = nb_area if scope.startswith("Current") else S[S.is_neighborhood]
    min_aadt = st.slider("Only streets with predicted daily traffic ≥", 0, 5000, 300, step=100)
    board = (base[base.pred_aadt >= min_aadt].groupby(["name", "hood"])
             .agg(risk=("risk_score", "max"), level=("risk_level", "first"),
                  through_daily=("through_daily", "max"), aadt=("pred_aadt", "max"),
                  am_thr=("am_thr", "max"), pm_thr=("pm_thr", "max"), ff_thr=("ff_thr", "max"),
                  lat=("clat", "mean"), lon=("clon", "mean"))
             .sort_values("through_daily", ascending=False).reset_index().head(25))
    board.index = board.index + 1
    st.dataframe(board.drop(columns=["hood", "lat", "lon"]).rename(columns={
        "name": "Street", "risk": "Risk score", "level": "Level", "through_daily": "Daily through veh",
        "aadt": "Predicted AADT", "am_thr": "AM through/hr", "pm_thr": "PM through/hr", "ff_thr": "No-traffic through/hr"}
    ).round(0), height=600)
    if len(board):
        pick = st.selectbox("Zoom the map to", board.name)
        if st.button("Go"):
            r = board[board.name == pick].iloc[0]
            st.session_state.center, st.session_state.place = (r.lat, r.lon), pick
            st.session_state.street = pick
            st.rerun()

# ---------------------------------------------------------------- methodology
with tab_method:
    M = model.metrics
    st.markdown(open(__file__.replace("streamlit_app.py", "methodology.md")).read())
    st.markdown("#### Model accuracy (spatial cross-validation on FDOT counts)")
    rows = {
        "ML model (all counted roads)": M["model_spatial_cv"],
        "ML model (roads < 5,000 veh/day)": M["model_spatial_cv_low_volume"],
        "Baseline: raw simulation × K-factor": M["baseline_raw_simulation"],
        "Baseline: median AADT of road class": M["baseline_road_class_median"],
    }
    st.dataframe(pd.DataFrame({k: {"Median % error": f"{100 * v['median_ape']:.0f}%",
                                   "R² (log scale)": f"{v['r2_log']:.2f}",
                                   "Within ±50%": f"{100 * v['within_factor_1_5']:.0f}%",
                                   "Sections": v["n"]} for k, v in rows.items()}).T)
    st.markdown("#### What drives the prediction (permutation importance)")
    st.bar_chart(pd.Series(M["feature_importance"]).sort_values(ascending=False), horizontal=True)
