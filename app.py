"""
Exoplanet Transit Hunter: interactive app.

    streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from exohunter.model import R_SUN_EARTH, transit_flux
from exohunter.pipeline import search
from exohunter.search import bls_search, in_transit
from exohunter.synthetic import Planet, make_lightcurve

st.set_page_config(page_title="Exoplanet Transit Hunter", page_icon="🪐", layout="wide")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.stApp {
  background:
    radial-gradient(1px 1px at 10% 20%, #ffffff 50%, transparent 51%),
    radial-gradient(1px 1px at 30% 80%, #c7d2fe 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 55% 35%, #ffffff 50%, transparent 51%),
    radial-gradient(1px 1px at 75% 60%, #fbcfe8 50%, transparent 51%),
    radial-gradient(1px 1px at 90% 15%, #ffffff 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 20% 55%, #a5f3fc 50%, transparent 51%),
    radial-gradient(1px 1px at 65% 90%, #ffffff 50%, transparent 51%),
    radial-gradient(1px 1px at 45% 5%, #ffffff 50%, transparent 51%),
    radial-gradient(ellipse at 80% 0%, rgba(139,92,246,0.25), transparent 55%),
    radial-gradient(ellipse at 0% 100%, rgba(34,211,238,0.18), transparent 55%),
    #060918;
  background-size: 300px 300px, 260px 260px, 340px 340px, 280px 280px, 320px 320px, 380px 380px, 240px 240px, 360px 360px, 100% 100%, 100% 100%, 100% 100%;
}
.hero h1 {font-size: 2.9rem; font-weight: 800; margin-bottom: 0;
  background: linear-gradient(90deg, #22d3ee, #8b5cf6 45%, #f472b6 80%, #fbbf24);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #aab3e6; font-size: 1.05rem; margin-top: .2rem;}
div[data-testid="stMetric"] {background: rgba(16,22,58,.75); border: 1px solid rgba(139,92,246,.35);
  border-radius: 14px; padding: 14px 16px; box-shadow: 0 0 18px rgba(139,92,246,.15);}
.card {border-radius: 16px; padding: 18px 20px; margin-bottom: 14px; background: rgba(16,22,58,.8);
  border: 1px solid rgba(255,255,255,.08);}
.card h3 {margin: 0 0 6px 0;}
.badge {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 700;}
.small {color:#aab3e6; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

PLANET_COLORS = ["#22d3ee", "#f472b6", "#fbbf24", "#a3e635"]
FP_COLOR = "#94a3b8"
PLOT_BG = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,14,40,0.6)",
               font=dict(color="#e6e9ff"), margin=dict(l=50, r=20, t=50, b=40))
GRID = dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.1)")

PRESETS = {
    "🔥 Hot Jupiter + super-Earth": dict(planets=[(3.52, 11.0), (9.7, 2.5)], eb=None, seed=1),
    "🪐 Three-planet system": dict(planets=[(2.8, 1.4), (7.3, 2.6), (16.1, 4.2)], eb=None, seed=11),
    "🎭 Impostor: eclipsing binary": dict(planets=[], eb=(4.0, 0.02, 0.004), seed=3),
    "🌑 Quiet star (no planets)": dict(planets=[], eb=None, seed=2),
}


def size_class(rp):
    if rp < 1.25: return "Earth-sized", "🌍"
    if rp < 2.0: return "Super-Earth", "🌎"
    if rp < 4.0: return "Mini-Neptune", "🔵"
    if rp < 8.0: return "Neptune-sized", "🧊"
    return "Gas giant", "🪐"


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🔭 Mission control")
mode = st.sidebar.radio("Data source", ["✨ Build a star system", "🛰️ Real NASA star (needs internet)"])
r_star, rho_star, t_star = 1.0, 1.41, 5772.0

if mode.startswith("✨"):
    preset = st.sidebar.selectbox("Start from", list(PRESETS) + ["🛠️ Custom"])
    if preset == "🛠️ Custom":
        n = st.sidebar.slider("Number of planets", 0, 3, 2)
        planets = []
        for i in range(n):
            with st.sidebar.expander(f"Planet {i + 1}", expanded=i == 0):
                p = st.slider("Orbital period (days)", 0.8, 25.0, [3.0, 8.0, 15.0][i], 0.1, key=f"p{i}")
                r = st.slider("Radius (Earth = 1)", 0.8, 14.0, [2.5, 4.0, 1.8][i], 0.1, key=f"r{i}")
                planets.append((p, r))
        eb = (st.sidebar.slider("Binary period (days)", 1.0, 12.0, 5.0), 0.02, 0.006) \
            if st.sidebar.toggle("Add an eclipsing-binary impostor") else None
        seed = st.sidebar.number_input("Random seed", 0, 9999, 7)
    else:
        planets, eb, seed = PRESETS[preset]["planets"], PRESETS[preset]["eb"], PRESETS[preset]["seed"]
    with st.sidebar.expander("⭐ Star and telescope"):
        noise = st.slider("Photometric noise (ppm per 30 min)", 50, 400, 150, 10)
        spots = st.slider("Star-spot variability (ppm)", 0, 6000, 2000, 250)
else:
    target = st.sidebar.text_input("Target star", "Kepler-10")
    mission = st.sidebar.selectbox("Mission", ["Kepler", "TESS"])
    periods_txt = st.sidebar.text_input("Quarters (Kepler) or sectors (TESS)", "3 4 5")
    r_star = st.sidebar.number_input("Star radius (Sun = 1)", 0.1, 5.0, 1.07, 0.01)
    rho_star = st.sidebar.number_input("Star density (g/cm³, Sun = 1.41)", 0.1, 30.0, 1.41, 0.05)
    t_star = st.sidebar.number_input("Star temperature (K)", 2500, 10000, 5700, 50)

max_planets = st.sidebar.slider("Max planets to search for", 1, 4, 3)
go_btn = st.sidebar.button("🚀 Hunt for planets", type="primary", width="stretch")


# ------------------------------------------------------------------ data + search
@st.cache_data(show_spinner=False)
def synthetic(planets, eb, seed, noise, spots):
    return make_lightcurve([Planet(p, r) for p, r in planets], seed=int(seed), white_ppm=noise,
                           spot_ppm=spots, eb=eb)[:2]


@st.cache_data(show_spinner=False)
def real(target, mission, nums):
    from real_data import load
    nums = [int(x) for x in nums.split()] or None
    return load(target, mission, nums if mission == "Kepler" else None, nums if mission == "TESS" else None)


@st.cache_data(show_spinner=False)
def run_search(t, f, max_planets, r_star, rho_star):
    res = search(t, f, max_planets=max_planets, r_star=r_star, rho_star=rho_star)
    per = bls_search(res["t"], res["flux"])
    return res, per["periods"], per["power"]


if go_btn or "res" not in st.session_state:
    try:
        with st.status("Scanning the star… 🔭", expanded=False) as s:
            if mode.startswith("✨"):
                t, f = synthetic(tuple(map(tuple, planets)), eb, seed, noise, spots)
                label = preset
            else:
                s.update(label=f"Downloading {target} from NASA MAST… 🛰️")
                t, f = real(target, mission, periods_txt)
                label = target
            s.update(label="Detrending, searching, fitting and vetting… 🧮")
            res, P_grid, power = run_search(t, f, max_planets, r_star, rho_star)
            s.update(label="Done ✨", state="complete")
        st.session_state.update(res=res, raw=(t, f), per=(P_grid, power), label=label,
                                star=(r_star, rho_star, t_star))
    except Exception as e:
        st.error(f"Could not run the search: {e}")
        st.stop()

res, (t_raw, f_raw), (P_grid, power) = st.session_state.res, st.session_state.raw, st.session_state.per
r_star, rho_star, t_star = st.session_state.star
cands = res["candidates"]
planets_found = [c for c in cands if c["vet"]["verdict"] == "PLANET CANDIDATE"]


def color_of(c):
    if c["vet"]["verdict"] != "PLANET CANDIDATE":
        return FP_COLOR
    return PLANET_COLORS[planets_found.index(c) % len(PLANET_COLORS)]


# ------------------------------------------------------------------ header
st.markdown('<div class="hero"><h1>Exoplanet Transit Hunter</h1>'
            '<p>Finding worlds around other stars from the tiny dips in their light, '
            'the same way NASA\'s Kepler and TESS missions do.</p></div>', unsafe_allow_html=True)
st.caption(f"Target: **{st.session_state.label}**")

m = st.columns(4)
m[0].metric("Data points", f"{len(t_raw):,}")
m[1].metric("Days observed", f"{t_raw.max() - t_raw.min():.0f}")
m[2].metric("Signals found", len(cands))
m[3].metric("Planet candidates 🪐", len(planets_found))

tabs = st.tabs(["🪐 Discoveries", "🎬 Transit animation", "📈 Light curve", "🌌 System view", "📖 How it works"])

# ------------------------------------------------------------------ discoveries
with tabs[0]:
    if not cands:
        st.info("No repeating dips found. This star looks quiet. Try another system! 🌑")
    for i, c in enumerate(cands):
        fit, v = c["fit"], c["vet"]
        col = color_of(c)
        is_planet = v["verdict"] == "PLANET CANDIDATE"
        cls, emoji = size_class(fit["rp_earth"]) if is_planet else ("Impostor", "🎭")
        a_au = fit["a_rs"] * r_star * 0.00465047
        t_eq = t_star * np.sqrt(1 / (2 * fit["a_rs"]))
        badge_bg = "rgba(34,197,94,.2)" if is_planet else "rgba(148,163,184,.2)"
        st.markdown(
            f'<div class="card" style="border-left: 6px solid {col}">'
            f'<h3>{emoji} Signal {i + 1}: {cls}</h3>'
            f'<span class="badge" style="background:{badge_bg}; color:{col}">{v["verdict"]}</span>'
            f'<p class="small" style="margin-top:8px">Orbit every <b>{fit["period"]:.3f} days</b> · '
            f'radius <b>{fit["rp_earth"]:.2f} × Earth</b> · distance <b>{a_au:.3f} AU</b> · '
            f'surface ≈ <b>{t_eq:.0f} K</b> ({t_eq - 273:.0f} °C) · transit depth {fit["depth_ppm"]:.0f} ppm · '
            f'SNR {fit["snr"]:.1f}</p></div>', unsafe_allow_html=True)
        checks = [("Strong enough (SNR ≥ 7.1)", v["snr_ok"]), ("At least 3 transits", v["transits_ok"]),
                  ("Odd & even dips equal", v["odd_even_ok"]), ("No secondary eclipse", v["secondary_ok"]),
                  ("Planet-sized (< 22 Earths)", v["size_ok"]), ("Every transit agrees", v["consistency_ok"]),
                  ("Fits the star's density", v["density_ok"])]
        if "eb_alias" in v["failed"]:
            checks.append(("Not an echo of a binary", False))
        cc = st.columns(len(checks))
        for col_, (name, ok) in zip(cc, checks):
            col_.markdown(f"<div style='text-align:center;font-size:.8rem'>{'✅' if ok else '❌'}<br>{name}</div>",
                          unsafe_allow_html=True)
        st.write("")

# ------------------------------------------------------------------ animation
with tabs[1]:
    if not cands:
        st.info("Nothing to animate yet.")
    else:
        names = [f"Signal {i + 1}: P = {c['fit']['period']:.2f} d" for i, c in enumerate(cands)]
        pick = st.selectbox("Choose a signal", range(len(cands)), format_func=lambda i: names[i])
        c = cands[pick]
        fit, col = c["fit"], color_of(c)
        k, a, b, P = fit["k"], fit["a_rs"], fit["b"], fit["period"]
        span = (1 + k) * 1.35
        xs = np.linspace(-span, span, 46)
        times = fit["t0"] + xs / (2 * np.pi * a / P)
        tt = np.linspace(times[0], times[-1], 400)
        lc = (transit_flux(tt, fit["t0"], P, k, a, fit["inc"]) - 1) * 1e6
        lc_at = (transit_flux(times, fit["t0"], P, k, a, fit["inc"]) - 1) * 1e6
        hrs, hrs_at = (tt - fit["t0"]) * 24, (times - fit["t0"]) * 24
        th = np.linspace(0, 2 * np.pi, 120)

        fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                            subplot_titles=("What the telescope would see up close", "What it actually measures"))
        for rr, cl in zip([1.0, 0.85, 0.68, 0.5, 0.32], ["#f97316", "#fb923c", "#fdba74", "#fde68a", "#fef9c3"]):
            fig.add_trace(go.Scatter(x=rr * np.cos(th), y=rr * np.sin(th), fill="toself", fillcolor=cl,
                                     line=dict(width=0), hoverinfo="skip", showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=xs[0] + k * np.cos(th), y=-b + k * np.sin(th), fill="toself",
                                 fillcolor="#0b1030", line=dict(color=col, width=3), showlegend=False), 1, 1)
        i_planet = len(fig.data) - 1
        fig.add_trace(go.Scatter(x=hrs, y=lc, line=dict(color=col, width=3), showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=[hrs_at[0]], y=[lc_at[0]], mode="markers",
                                 marker=dict(size=14, color="white", line=dict(color=col, width=3)),
                                 showlegend=False), 1, 2)
        i_marker = len(fig.data) - 1
        frames = [go.Frame(data=[go.Scatter(x=x + k * np.cos(th), y=-b + k * np.sin(th)),
                                 go.Scatter(x=[h], y=[y])], traces=[i_planet, i_marker], name=str(j))
                  for j, (x, h, y) in enumerate(zip(xs, hrs_at, lc_at))]
        fig.frames = frames
        fig.update_xaxes(range=[-span, span], visible=False, row=1, col=1)
        fig.update_yaxes(range=[-1.3, 1.3], visible=False, scaleanchor="x", row=1, col=1)
        fig.update_xaxes(title="Hours from mid-transit", **GRID, row=1, col=2)
        fig.update_yaxes(title="Brightness change (ppm)", range=[lc.min() * 1.25 - 20, max(60, -lc.min() * 0.25)],
                         **GRID, row=1, col=2)
        fig.update_layout(height=470, **PLOT_BG, updatemenus=[dict(
            type="buttons", x=0.0, y=-0.08, xanchor="left", bgcolor="#8b5cf6", font=dict(color="white"),
            buttons=[dict(label="▶ Play transit", method="animate",
                          args=[None, dict(frame=dict(duration=70, redraw=True), fromcurrent=True, mode="immediate")]),
                     dict(label="⏸ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"<p class='small'>The planet blocks <b>{fit['depth_ppm']:.0f} parts per million</b> of the "
                    f"star's light for <b>{fit['duration_hr']:.1f} hours</b>. The star looks dimmer at its edge "
                    f"(limb darkening), which is why the dip has a rounded bottom.</p>", unsafe_allow_html=True)

# ------------------------------------------------------------------ light curve
with tabs[2]:
    f1 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                       subplot_titles=("Raw brightness: star spots make it wobble",
                                       "Cleaned (detrended): the transits stand out"))
    f1.add_trace(go.Scattergl(x=t_raw, y=(f_raw / np.median(f_raw) - 1) * 1e6, mode="markers",
                              marker=dict(size=2, color="#818cf8"), showlegend=False), 1, 1)
    f1.add_trace(go.Scattergl(x=res["t"], y=(res["flux"] - 1) * 1e6, mode="markers",
                              marker=dict(size=2, color="#cbd5e1"), showlegend=False), 2, 1)
    for c in cands:
        fit = c["fit"]
        ep = np.arange(np.ceil((t_raw.min() - fit["t0"]) / fit["period"]),
                       np.floor((t_raw.max() - fit["t0"]) / fit["period"]) + 1)
        f1.add_trace(go.Scatter(x=fit["t0"] + ep * fit["period"], y=np.full(len(ep), -fit["depth_ppm"] * 1.4 - 150),
                                mode="markers", marker=dict(symbol="triangle-up", size=9, color=color_of(c)),
                                name=f"P = {fit['period']:.2f} d"), 2, 1)
    f1.update_layout(height=520, **PLOT_BG, legend=dict(orientation="h", y=-0.12))
    f1.update_xaxes(**GRID); f1.update_yaxes(title="ppm", **GRID)
    f1.update_xaxes(title="Time (days)", row=2, col=1)
    st.plotly_chart(f1, width="stretch")

    left, right = st.columns(2)
    with left:
        fp = go.Figure(go.Scatter(x=P_grid, y=power, line=dict(color="#8b5cf6", width=1.5), fill="tozeroy",
                                  fillcolor="rgba(139,92,246,0.15)", showlegend=False))
        for c in cands:
            fp.add_vline(x=c["fit"]["period"], line=dict(color=color_of(c), dash="dot"))
        fp.update_layout(title="Period search (Box Least Squares)", height=380, **PLOT_BG)
        fp.update_xaxes(title="Trial period (days)", type="log", **GRID); fp.update_yaxes(title="Signal power", **GRID)
        st.plotly_chart(fp, width="stretch")
        st.caption("Peaks are periods where a repeating dip fits well; dotted lines mark the signals found. Smaller peaks are echoes at fractions and multiples of those periods.")
    with right:
        ff = go.Figure()
        for c in cands:
            fit = c["fit"]
            ph = ((res["t"] - fit["t0"] + 0.5 * fit["period"]) % fit["period"] - 0.5 * fit["period"]) * 24
            w = max(3 * fit["duration_hr"], 6)
            msk = np.abs(ph) < w
            for o_ in cands:                       # hide the other signals' transits
                if o_ is not c:
                    fo = o_["fit"]
                    msk &= ~in_transit(res["t"], fo["period"], fo["t0"], max(fo["duration_hr"], 1.0), pad=1.5)
            o = np.argsort(ph[msk])
            xb = ph[msk][o]; yb = (res["flux"][msk][o] - 1) * 1e6
            bins = np.linspace(-w, w, 40); idx = np.digitize(xb, bins)
            bx = [xb[idx == j].mean() for j in range(1, 40) if (idx == j).sum() > 2]
            by = [yb[idx == j].mean() for j in range(1, 40) if (idx == j).sum() > 2]
            ff.add_trace(go.Scatter(x=bx, y=by, mode="lines+markers", line=dict(color=color_of(c), width=2),
                                    marker=dict(size=5), name=f"P = {fit['period']:.2f} d"))
        ff.update_layout(title="All transits stacked (folded on each period)", height=380, **PLOT_BG,
                         legend=dict(orientation="h", y=-0.2))
        ff.update_xaxes(title="Hours from mid-transit", **GRID); ff.update_yaxes(title="ppm", **GRID)
        st.plotly_chart(ff, width="stretch")

# ------------------------------------------------------------------ system view
with tabs[3]:
    fs = go.Figure()
    th = np.linspace(0, 2 * np.pi, 200)
    fs.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=20, color="#fbbf24",
                            line=dict(color="#f97316", width=4)), name="Star", hoverinfo="name"))
    merc = 0.387
    a_max = max([c["fit"]["a_rs"] * r_star * 0.00465047 for c in planets_found], default=merc)
    lim = a_max * 1.35 if a_max < merc * 0.6 else merc * 1.15     # zoom in on compact systems
    fs.add_trace(go.Scatter(x=merc * np.cos(th), y=merc * np.sin(th), line=dict(color="rgba(255,255,255,0.25)", dash="dot"),
                            name="Mercury's orbit (for scale)", hoverinfo="name",
                            visible=True if lim > merc else "legendonly"))
    rng = np.random.default_rng(0)
    for c in planets_found:
        fit = c["fit"]
        a_au = fit["a_rs"] * r_star * 0.00465047
        ang = rng.uniform(0, 2 * np.pi)
        col = color_of(c)
        fs.add_trace(go.Scatter(x=a_au * np.cos(th), y=a_au * np.sin(th), line=dict(color=col, width=1.5),
                                showlegend=False, hoverinfo="skip"))
        fs.add_trace(go.Scatter(x=[a_au * np.cos(ang)], y=[a_au * np.sin(ang)], mode="markers",
                                marker=dict(size=8 + 3 * np.sqrt(fit["rp_earth"]), color=col,
                                            line=dict(color="white", width=1)),
                                name=f"{size_class(fit['rp_earth'])[0]}: {fit['period']:.1f} d, {a_au:.3f} AU"))
    fs.update_layout(height=600, **PLOT_BG, title="Top-down view of the planetary system",
                     legend=dict(orientation="h", y=-0.08))
    fs.update_xaxes(range=[-lim, lim], title="AU", **GRID)
    fs.update_yaxes(range=[-lim, lim], scaleanchor="x", title="AU", **GRID)
    st.plotly_chart(fs, width="stretch")
    if planets_found:
        st.caption("Planet sizes are exaggerated so you can see them. Every planet found here orbits closer to its "
                   "star than Mercury does to the Sun: short orbits are the easiest to catch in 90 days of data.")
    else:
        st.caption("No confirmed planet candidates to draw.")

# ------------------------------------------------------------------ how it works
with tabs[4]:
    st.markdown("""
### How a planet gives itself away
When a planet passes in front of its star, the star dims very slightly. An Earth-sized planet crossing a
Sun-like star blocks only **84 parts per million** of its light, about the same as one bulb going out
in a stadium of 12,000.

| Step | What happens |
|---|---|
| 1. 🧹 **Detrend** | Remove the slow wobble from star spots with a sliding median, so only short dips remain |
| 2. 🔍 **Search** | *Box Least Squares* tries ~100,000 periods to find a dip that repeats |
| 3. 📐 **Fit** | A physical transit model measures the planet's size, orbit and the angle of its path |
| 4. 🕵️ **Vet** | Seven tests, like NASA's Kepler *Robovetter*, reject impostors such as eclipsing binary stars |
| 5. 🔁 **Repeat** | Hide the planet just found and search again for more |

**Impostors:** two stars orbiting each other can also make periodic dips. They give themselves away by
alternating deep and shallow eclipses, by a second dip halfway through the orbit, or by being far too large.
""")
