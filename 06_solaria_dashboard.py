"""SOLARIA-3U // RSOC Ground Control: telemetry and store-and-forward downlink simulator.

Orbit: 550 km circular dawn-dusk SSO. Station: RSOC Adelaide, 7 deg elevation mask.
Flux: NOAA SWPC GOES-R primary XRS, 0.1-0.8 nm. CSS and JavaScript are at the bottom of this file.
"""
import base64
import json
import math
import time
from contextlib import contextmanager

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier

R_EARTH_KM, SMA_KM = 6378.137, 6378.137 + 550.0
INC_DEG, MU, J2 = 97.6, 398600.4418, 1.08263e-3
MIN_ELEV_DEG = 7.0
GS_LAT, GS_LON, GS_ALT_KM = -34.9203, 138.6086, 0.05
STATION = "RSOC Adelaide (34.9203°S, 138.6086°E)"
GOES_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"
PRESETS = ["C2.5", "C7.0", "M1.8", "M5.4", "X1.5", "X4.2", "X8.5"]
BANDS = [  # letter, floor (W/m²), alert level, priority
    ("X", 1e-4, "CRITICAL / X-CLASS", "HIGH"),
    ("M", 1e-5, "WARNING / M-CLASS", "HIGH"),
    ("C", 1e-6, "ELEVATED / C-CLASS", "ROUTINE"),
    ("B", 1e-7, "NOMINAL / QUIET SUN", "ROUTINE"),
]
FLOOR = {letter: floor for letter, floor, *_ in BANDS}
WINDOWS = {"6 Hour": (6, 1), "3 Day": (72, 3), "6 Day": (144, 6)}  # hours, bin minutes

INFO = {  # text behind each info icon
    "clock": "**Clock**\n\n**UTC** is the standard world time that mission control uses. Under it is **Adelaide** local time, where our ground station is.\n\n**POLL** counts down to the next data update, about once a minute.",
    "demo": "**Demo controls**\n\nFor trying things out.\n\n**Inject Flare** adds a pretend solar flare so you can see how the dashboard reacts. It is not real data. **Flare Preset** sets how big it is. Switch it off to go back to real readings.\n\n**Simulate Adelaide Pass** pretends the satellite is overhead now, so it sends down its stored results.",
    "hero": "**What is the Sun doing right now?**\n\nThe big code is the flare strength. The letters go **B, C, M, X** from weakest to strongest, and each letter is 10 times stronger than the one before. The number fine-tunes it, so B6 is three times B2.\n\n**ROUTINE** means nothing serious. **HIGH PRIORITY** means a strong flare (M or X), or the onboard AI expects one.\n\n**Confidence** is the AI's own score of how sure it is. It is not a guarantee.",
    "flux": "**X-ray flux now**\n\nHow much X-ray energy from the Sun is arriving, in watts per square metre. More means more solar activity.\n\n`6.4e-07` is short for 0.00000064.\n\nThe readings come from a real US weather satellite (NOAA GOES), standing in for our satellite's own sensor.",
    "peak": "**24 h peak**\n\nThe strongest reading in the last 24 hours, and the time it happened (UTC).",
    "count": "**High-priority flares**\n\nHow many flares in the last 3 days were serious enough to be marked HIGH. **0** means a calm few days.",
    "chart": "**X-ray graph**\n\nThe line shows X-ray strength over time. Higher means stronger, and spikes are usually flares.\n\nEach step up the side is **10 times** stronger. The dashed lines mark where **C**, **M** and **X** class begin. The red dot is the newest reading.\n\nUse the buttons to show 6 hours, 3 days or 6 days.",
    "table": "**Flare list**\n\nOne row for each flare of C class or stronger in the last 3 days.\n\n**Peak**: when it was strongest. **Class** and **flux**: how strong. **Priority**: whether it matters. **Onboard AI**: what the satellite predicted from the readings just before the peak.\n\n**Downlink**: *Received* means it has been sent to the ground. *Awaiting pass* means it is stored on the satellite until it next flies near Adelaide. *In progress* means it is happening now. Downlinking is simulated.",
    "orbit": "**Where is the satellite?**\n\nThe orbit is simulated. On the flat map, the **red dot** is the satellite now, the **blue line** is where it has been and the **yellow line** is where it is going (red during a high-priority alert).\n\nThe **white diamond** is the Adelaide ground station. Inside the **dashed ring**, the satellite can talk to Adelaide.\n\nThe globe shows the same thing centred on the satellite.\n\n**Dawn-dusk orbit**: it flies above the line between day and night, so it can see the Sun almost all the time.",
    "link": "**Can we talk to the satellite?**\n\n**AOS** means yes, it is in range. **LOS** means no, it is out of range.\n\n**EL** is how high it is above Adelaide's horizon in degrees (negative means below it). It needs at least 7. **km** is how far away it is.\n\n**Next pass** is when it is next in range. **Awaiting downlink** counts flares still stored on board.",
    "packet": "**Downlink packet**\n\nThe short summary the satellite would send down instead of all its raw readings. **B** means bytes, a measure of size. Smaller is quicker to send.\n\nNothing is really transmitted. This is a simulation.",
    "health": "**Is the satellite OK?**\n\nThese are made-up example values.\n\n**Batt V**: battery voltage. **Batt SoC**: how full the battery is. **Solar**: power from the solar panels. **OBC Temp**: main computer temperature. **Payload Temp**: science instrument temperature. **CPU**: how busy the computer is (IDLE is resting, AI+TX is analysing and sending). **Storage**: onboard memory, out of 2 GB.\n\nAmber means working harder than usual.",
}


@contextmanager
def card(key):
    """Wraps an element and pins a small info icon to its top-right corner."""
    with st.container(key=f"card_{key}"):
        with st.container(key=f"tip_{key}"):
            with st.popover("More info"):
                st.markdown(INFO[key])
        yield


def asset(name):
    return ASSETS[name]


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(title, style=""):
    html(f'<div class="ops-section-hdr" style="{style}">{title}</div>')


def strip(cells):
    """Row of (label, value, css_class) cells; CSS covers 3 or 7."""
    body = "".join(f'<div class="cell"><div class="cell-k">{k}</div><div class="cell-v {c}">{v}</div></div>' for k, v, c in cells)
    html(f'<div class="strip-{len(cells)}">{body}</div>')


def classify_flux(value):
    for letter, floor, alert, priority in BANDS:
        if value >= floor or letter == "B":
            magnitude = value / floor if letter == "X" else min(value / floor, 9.9)
            return f"{letter}{magnitude:.1f}", alert, priority


def features(w):
    d1 = np.gradient(w)
    return [np.log10(w[-1]), np.log10(w[0]), d1.mean(), d1.max(), np.gradient(d1).mean(), w[-1] / w[0]]


def predict(model, w):
    x = np.array([features(w)])
    major = bool(model.predict(x)[0])
    return major, "MAJOR (M/X)" if major else "MINOR (B/C)", float(model.predict_proba(x)[0].max()) * 100


@st.cache_resource
def load_model():
    """Trained on the 5 samples before each flare peak, labelled by the peak's size."""
    flux = pd.read_csv("solaria_data/goes16_may2024_flares.csv")["flux"].values
    peaks = [i for i in range(6, len(flux) - 1) if flux[i] >= 2e-6 and flux[i] == flux[max(0, i - 10):i + 11].max()]
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    return model.fit([features(flux[i - 5:i]) for i in peaks], [int(flux[i] >= 1e-5) for i in peaks])


@st.cache_data(ttl=60)
def fetch_goes():
    response = requests.get(GOES_URL, timeout=15)
    response.raise_for_status()
    df = pd.DataFrame(response.json()).query("energy == '0.1-0.8nm'")
    df = df.assign(time=pd.to_datetime(df.time_tag, utc=True), flux=pd.to_numeric(df.flux, errors="coerce"))
    return df[df.flux > 0].sort_values("time").reset_index(drop=True)  # zeros would break log10


def inject_ramp(df, preset):
    """Copy of df with the last 8 samples replaced by a rise to the preset's peak."""
    df = df.copy()
    peak = float(preset[1:]) * FLOOR[preset[0]]
    start = max(df.flux.iat[-9], 1e-7)
    weights = np.array([0.04, 0.10, 0.20, 0.36, 0.56, 0.76, 0.91, 1.0])
    df.loc[df.index[-8:], "flux"] = start + (peak - start) * weights
    return df


def adelaide_look(epoch_s):
    """(elevation deg, slant range km) from Adelaide. Mirrors sat() in geo.html."""
    inc = math.radians(INC_DEG)
    t = epoch_s - 946728000.0  # seconds since J2000
    days = t / 86400.0
    # Dawn-dusk SSO: RAAN follows the mean Sun (this IS the J2 precession). Minus GMST gives ECEF.
    node = math.radians(280.460 + 0.9856474 * days + 90.0 - (280.46061837 + 360.98564736629 * days))
    n = math.sqrt(MU / SMA_KM**3)
    u = n * (1 + 1.5 * J2 * (R_EARTH_KM / SMA_KM) ** 2 * (3 - 4 * math.sin(inc) ** 2)) * t
    sat = SMA_KM * np.array([
        math.cos(node) * math.cos(u) - math.sin(node) * math.sin(u) * math.cos(inc),
        math.sin(node) * math.cos(u) + math.cos(node) * math.sin(u) * math.cos(inc),
        math.sin(u) * math.sin(inc),
    ])
    lat, lon = math.radians(GS_LAT), math.radians(GS_LON)
    zenith = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    rel = sat - (R_EARTH_KM + GS_ALT_KM) * zenith
    slant = float(np.linalg.norm(rel))
    return math.degrees(math.asin(rel @ zenith / slant)), slant


def verdict(flux, ai_major):
    """The mission's key question: is this high priority, and why?"""
    if flux >= 1e-5:
        return "HIGH", "X-ray flux is M-class or above"
    if ai_major:
        return "HIGH", "Onboard AI expects a major flare"
    return "ROUTINE", "Below M-class and the onboard AI sees no major flare"


def flare_events(df, model, days=3):
    """Flare peaks of C1 or above, each classified from the 5 samples before it."""
    f = df.flux
    peaks = df[(f >= 1e-6) & (f == f.rolling(21, center=True, min_periods=1).max())]
    peaks = peaks[peaks.time > df.time.iat[-1] - pd.Timedelta(days=days)]
    peaks = peaks[peaks.time.diff().fillna(pd.Timedelta("1D")) > pd.Timedelta("10min")]
    rows = []
    for i, peak in peaks.iterrows():
        if i >= 5:
            major, ai, _ = predict(model, f.values[i - 5:i])
            rows.append((peak.time, classify_flux(peak.flux)[0], peak.flux, ai, verdict(peak.flux, major)[0]))
    return pd.DataFrame(rows, columns=["time", "Class", "Flux", "Onboard AI", "Priority"])


def find_pass(start_s, step):
    """First time, stepping from start_s for up to 48 h, that Adelaide can see the satellite."""
    for k in range(2880):
        if adelaide_look(start_s + k * step)[0] >= MIN_ELEV_DEG:
            return start_s + k * step
    return None


@st.fragment
def flux_chart(df):
    head, control = st.columns([1.45, 1.0], vertical_alignment="center")
    with control:
        label = st.segmented_control("Time Window", list(WINDOWS), default="6 Hour", key="flux_time_window",
                                     label_visibility="collapsed") or "6 Hour"
    with head:
        section(f"X-Ray Flux Trace (0.1–0.8 nm, {label})", "margin-top:4px;")

    hours, step = WINDOWS[label]
    recent = df[df.time > df.time.iat[-1] - pd.Timedelta(hours=hours)]
    plot = recent.set_index("time").flux.resample(f"{step}min").max().dropna().rename_axis("UTC").reset_index(name="Flux")
    plot["Time"] = plot.UTC.dt.strftime("%Y-%m-%d %H:%M UTC")
    plot["Value"] = plot.Flux.map("{:.2e}".format)
    last_t, last_f = df.time.iat[-1], float(df.flux.iat[-1])
    injected = inject_flare

    axis = dict(gridColor="#1b1e24", domainColor="#2c303a", labelColor="#9ba3b2", titleColor="#9ba3b2")
    line = alt.Chart(plot).mark_line(color="#e07070" if injected else "#9bb0c1", strokeWidth=2).encode(
        x=alt.X("UTC:T", title="UTC", scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%H:%M" if label == "6 Hour" else "%b %d %H:%M", **axis)),
        y=alt.Y("Flux:Q", scale=alt.Scale(type="log", domain=[1e-8, 1e-3]), axis=alt.Axis(
            values=[10.0**e for e in range(-8, -2)], title="Flux (W/m²)",
            labelExpr="'10' + ['⁻⁸','⁻⁷','⁻⁶','⁻⁵','⁻⁴','⁻³'][round(log(datum.value) / LN10) + 8]", **axis)),
        tooltip=[alt.Tooltip("Time:N", title="UTC"), alt.Tooltip("Value:N", title="Flux (W/m²)")],
    )
    levels = alt.Chart(pd.DataFrame({
        "Level": ["X-CLASS (10⁻⁴)", "M-CLASS (10⁻⁵)", "C-CLASS (10⁻⁶)"],
        "Y": [1e-4, 1e-5, 1e-6], "Color": ["#c96a6a", "#d4a054", "#7fb08a"],
    })).encode(y="Y:Q", color=alt.Color("Color:N", scale=None))
    marker = alt.Chart(pd.DataFrame({"UTC": [last_t], "Flux": [last_f], "Label": [f"SAMPLE {last_t:%H:%M UTC}"]}))
    chart = alt.layer(
        line,
        levels.mark_rule(strokeDash=[3, 3], strokeWidth=1.1),
        levels.mark_text(align="left", dx=5, dy=-6, fontSize=11, font="monospace").encode(x=alt.value(0), text="Level:N"),
        marker.mark_rule(strokeDash=[3, 3], strokeWidth=1.3, color="#ff4d4d").encode(x="UTC:T"),
        marker.mark_point(size=90, filled=True, color="#ff4d4d", stroke="#fff", strokeWidth=1.5).encode(x="UTC:T", y="Flux:Q"),
        marker.mark_text(align="right", dx=-8, dy=-11, fontSize=11, font="monospace", fontWeight="bold",
                         color="#ff8585").encode(x="UTC:T", y="Flux:Q", text="Label:N"),
    ).properties(height=350, background="#111317", padding={"left": 6, "right": 10, "top": 8, "bottom": 6}
                 ).configure_view(stroke="#262a33", fill="#111317")
    st.altair_chart(chart, use_container_width=True, theme=None)


@st.fragment(run_every="60s")
def mission_console():
    t = time.time()
    elev, slant = adelaide_look(t)
    in_aos = elev >= MIN_ELEV_DEG
    try:
        data = fetch_goes()
    except Exception as err:  # keep the page up if NOAA is down
        st.error(f"GOES-R feed unavailable, retrying in 60 s. ({err})")
        return
    if inject_flare:
        data = inject_ramp(data, preset)

    flux, sampled = float(data.flux.iat[-1]), data.time.iat[-1]
    major, ai_state, conf = predict(model, data.flux.values[-5:])
    flare_class = classify_flux(flux)[0]
    priority, reason = verdict(flux, major)
    events = flare_events(data, model)
    day = data[data.time > sampled - pd.Timedelta(hours=24)]
    peak = day.loc[day.flux.idxmax()]

    # 1. The answer first
    high = priority == "HIGH"
    with card("hero"):
        html(f'<div class="hero {"hi" if high else ""}"><div><div class="hero-sub">{"Simulated flare" if inject_flare else "Latest reading"}</div>'
             f'<div class="hero-class">{flare_class}</div></div><div><div class="hero-flag">{"HIGH PRIORITY" if high else "ROUTINE"}</div>'
             f'<div>{reason}</div><div class="hero-sub">Onboard AI: {ai_state}, {conf:.0f}% confidence. Measured {sampled:%d %b %H:%M} UTC</div></div></div>')
    a, b, c = st.columns(3)
    with a, card("flux"):
        st.metric("X-ray flux now", f"{flux:.1e}", "W/m², 0.1–0.8 nm", delta_color="off")
    with b, card("peak"):
        st.metric("24 h peak", classify_flux(float(peak.flux))[0], f"{peak.time:%H:%M} UTC", delta_color="off")
    with c, card("count"):
        st.metric("High-priority flares", int((events.Priority == "HIGH").sum()), "last 3 days", delta_color="off")

    # 2. The data
    with card("chart"):
        flux_chart(data)

    # 3. The processed downlink product
    with card("table"):
        section("Flare data at the ground station, last 3 days")
        received_until = max(find_pass(t, -60) or 0, ss.sim_pass_at)
        status = events.time.map(lambda x: "In progress" if x > sampled - pd.Timedelta("10min")
                                 else "Received" if x.timestamp() <= received_until else "Awaiting pass")
        table = pd.DataFrame({
            "Peak (UTC)": events.time.map(lambda x: f"{x:%d %b %H:%M}"),
            "Class": events.Class,
            "Priority": events.Priority.map({"HIGH": "🔴 HIGH", "ROUTINE": "Routine"}),
            "X-ray flux (W/m²)": events.Flux.map("{:.1e}".format),
            "Onboard AI": events["Onboard AI"],
            "Downlink": status,
        }).iloc[::-1]
        if st.toggle("High priority only", key="high_only"):
            table = table[events.Priority.iloc[::-1] == "HIGH"]
        if len(table):
            st.dataframe(table, use_container_width=True, hide_index=True)
        else:
            st.caption("No matching flares in the last 3 days.")

    # 4. Everything else, one click away
    orbit_tab, link_tab, health_tab = st.tabs(["Orbit", "Ground station link", "Spacecraft health"])
    with link_tab:
        next_pass = find_pass(t, 60)
        next_text = "In progress" if in_aos else f"{pd.to_datetime(next_pass, unit='s'):%d %b %H:%M}" if next_pass else "None in 48 h"
        waiting = int((status == "Awaiting pass").sum())
        with card("link"):
            strip([
                ("Adelaide pass", f"{'AOS' if in_aos else 'LOS'} // EL {elev:+.1f}° ({slant:,.0f} km)", "st-nom" if in_aos else ""),
                ("Next pass (UTC)", next_text, ""),
                ("Flares awaiting downlink", waiting, "st-warn" if waiting else "st-nom"),
            ])
        packet = dict(mission_id="SOLARIA-3U", sample_utc=f"{sampled:%Y-%m-%dT%H:%MZ}", flare_class=flare_class,
                      flux_w_m2=f"{flux:.3e}", onboard_ai=ai_state, priority=priority)
        raw = data.tail(360)[["time", "flux"]].to_json(orient="records", date_format="iso")
        rows = "".join(f'<div class="pkt-row"><span class="pkt-k">{k}</span><span class="pkt-v">{v}</span></div>' for k, v in packet.items())
        with card("packet"):
            section(f"Latest downlink packet: {len(json.dumps(packet))} B (raw 6 h buffer: {len(raw):,} B)")
            html(f'<div class="pkt-box" style="min-height:0"><div>{rows}</div></div>')
    with health_tab:
        busy = inject_flare and high
        load = "st-warn" if busy else "st-nom"
        with card("health"):
            st.caption("Simulated values, not live hardware.")
            strip([
                ("Batt V", "7.94 V" if busy else "8.22 V", load),
                ("Batt SoC", "89%" if busy else "94%", "st-nom"),
                ("Solar", "11.4 W", ""),
                ("OBC Temp", "31.2 °C" if busy else "24.6 °C", ""),
                ("Payload Temp", "23.4 °C" if busy else "19.1 °C", ""),
                ("CPU", "68% (AI+TX)" if busy else "14% (IDLE)", load),
                ("Storage", "1.83 / 2.00 GB" if busy else "1.84 / 2.00 GB", ""),
            ])
    with orbit_tab:
        with card("orbit"):
            section("Ground track and globe")
            config = dict(re=R_EARTH_KM, a=SMA_KM, inc=INC_DEG, mu=MU, j2=J2, minEl=MIN_ELEV_DEG, gsLat=GS_LAT,
                          gsLon=GS_LON, gsAlt=GS_ALT_KM, alert=high, forceDl=t - ss.sim_pass_at < 60)
            components.html(asset("geo.html").replace("__CONFIG__", json.dumps(config)), height=640)


MISSION_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 720 250' font-family='monospace' font-size='14' text-anchor='middle'>
<rect width='720' height='250' fill='#0d1218'/>
<circle cx='80' cy='105' r='52' fill='#f4b740'/>
<path d='M122 74C178 30 200 112 132 112M108 62C132 14 162 42 127 80' fill='none' stroke='#ff7a45' stroke-width='6' stroke-linecap='round'/>
<path d='M170 112q12-12 24 0t24 0t24 0t24 0t24 0' fill='none' stroke='#ff9d6b' stroke-width='2.5'/>
<g fill='#2f5f8f' stroke='#9bc5ea'><path d='M298 100h40v40h-40zM374 100h40v40h-40z'/><path d='M318 100v40M394 100v40M298 120h40M374 120h40' fill='none'/></g>
<rect x='338' y='72' width='36' height='96' rx='3' fill='#cbd3e0'/><path d='M338 104h36M338 136h36' stroke='#515a6b'/>
<circle cx='690' cy='330' r='170' fill='#1b3a57' stroke='#5d87ad' stroke-width='2'/>
<path d='M598 164a15 15 0 0 0 24 17zM610 173l-5 10' fill='#eceff4' stroke='#eceff4' stroke-width='2'/>
<path d='M382 160Q480 215 592 180' fill='none' stroke='#7fb08a' stroke-width='2.5' stroke-dasharray='7 6'/>
<g fill='#e2e6ee'><text x='85' y='195'>Solar flare</text><text x='356' y='205'>SOLARIA-3U</text><text x='600' y='140'>Adelaide</text></g>
<g fill='#9ba3b2' font-size='12'><text x='232' y='92'>X-rays</text><text x='356' y='224'>measures and rates</text><text x='492' y='216' fill='#7fb08a'>downlink</text></g></svg>"""


def image(data, kind):
    return f'<img class="w-img" src="data:image/{kind};base64,{base64.b64encode(data).decode()}">'


def tiles(items):
    return '<div class="w-grid">' + "".join(f'<div class="w-card"><b>{a}</b><span>{b}</span></div>' for a, b in items) + "</div>"


WELCOME_STEPS = [  # (title, picture, text). screenshot data is near the bottom of this file
    ("Watching the Sun for flares", "mission",
     "Solar flares are bursts of energy from the Sun that can disrupt radio, GPS and satellites. <b>SOLARIA-3U</b>, a concept "
     "satellite about the size of a loaf of bread, spots them, rates them and sends the results to the ground."),
    ("How it works", tiles([
        ("1. Capture", "X-ray energy from the Sun is measured."),
        ("2. Classify", "The flux level and an onboard AI rate it High priority or Routine."),
        ("3. Downlink", "Results wait on board until the satellite passes over Adelaide."),
        ("4. Read", "The ground station shows them, ready to understand."),
    ]), "X-ray readings are real NOAA GOES data. The satellite, orbit, downlink and health values are simulated."),
    ("The headline", "headline",
     "Look here first. The big code is how strong the Sun's X-rays are right now, from <b>B</b> (weakest) through <b>C</b> "
     "and <b>M</b> to <b>X</b> (strongest). Beside it is the verdict: <b>Routine</b> or <b>High priority</b>."),
    ("The X-ray graph", "graph",
     "X-ray strength over time. Spikes are usually flares. The dashed lines show where <b>C</b>, <b>M</b> and <b>X</b> class begin."),
    ("The flare list", "flare_list",
     "Each flare of C class or stronger from the last 3 days, what the onboard AI made of it and whether it has reached the ground."),
    ("Orbit and extras", "orbit",
     "The <b>red dot</b> is the satellite, <b>blue</b> is where it has been, <b>yellow</b> is where it is going and the white "
     "diamond is Adelaide. Click any <b>i</b> icon for a plain explanation, or open <b>Demo controls</b> to add a pretend flare."),
]


def open_dashboard():
    ss.update(entered=True, step=0)


def welcome():
    step, last = ss.step, len(WELCOME_STEPS) - 1
    title, picture, text = WELCOME_STEPS[step]
    if picture == "mission":
        picture = image(MISSION_SVG.encode(), "svg+xml")
    elif picture in SCREENSHOTS:
        picture = f'<img class="w-img" src="data:image/webp;base64,{SCREENSHOTS[picture]}">'
    dots = "".join("<b>●</b>" if i == step else "●" for i in range(last + 1))
    _, middle, _ = st.columns([1, 4, 1])
    with middle, st.container(key="welcome_page"):
        html(f'<div class="welcome"><div class="w-eyebrow">SOLARIA-3U welcome guide, {step + 1} of {last + 1}</div>'
             f'<div class="w-title">{title}</div>{picture}<p>{text}</p><div class="w-dots">{dots}</div></div>')
        back_col, skip_col, next_col = st.columns(3)
        back_col.button("Back", key="back", use_container_width=True, disabled=step == 0,
                        on_click=lambda: ss.update(step=step - 1))
        skip_col.button("Skip to dashboard", key="skip", use_container_width=True, on_click=open_dashboard)
        if step < last:
            next_col.button("Next", key="next", use_container_width=True, on_click=lambda: ss.update(step=step + 1))
        else:
            next_col.button("Start", key="start", use_container_width=True, on_click=open_dashboard)


# ---------- Page styling, clock and globe (CSS / HTML / JavaScript) ----------
ASSETS = {
"style.css": r"""
:root { --mono: "JetBrains Mono", Consolas, monospace; }
*, *::before, *::after { box-sizing: border-box; }
.stApp { background: #0d0e11; color: #d8dce3; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; font-size: 15px; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.25rem; padding-bottom: 2.2rem; max-width: 1480px; }
[data-stale="true"] { opacity: 1 !important; transition: none !important; }
div[data-testid="stVerticalBlock"] > div { gap: .62rem; }
.title { font: 700 1.34rem/1.25 var(--mono); color: #f0f3f8; letter-spacing: .03em; }
.subtitle { font: .83rem var(--mono); color: #9ba3b2; margin-top: 5px; }

/* Equal-height simulation cards */
div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"],
div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div,
div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div > div[data-testid="stVerticalBlockBorderWrapper"] { height: 100%; }
.st-key-flare_sim_card > div[data-testid="stVerticalBlock"], .st-key-pass_sim_card > div[data-testid="stVerticalBlock"] { height: 100%; min-height: 120px; display: flex; flex-direction: column; justify-content: space-between; padding: 4px 2px; }

/* Controls */
div[data-testid="stToggle"], div[data-testid="stButton"] *, div[data-testid="stSegmentedControl"] label { user-select: none !important; }
div[data-testid="stButton"] button { position: relative; z-index: 5; border: 1px solid #323743; background: #171b23; color: #f0f3f8; font: 600 .88rem var(--mono); height: 46px; }
div[data-testid="stButton"] button:hover { border-color: #6b9ac4; background: #1f2530; }
.st-key-toggle_sim_bar_btn button { height: 28px !important; min-height: 28px !important; padding: 0 8px !important; font-size: .78rem !important; background: #141820 !important; border-color: #2b3240 !important; color: #b5bece !important; }
.st-key-toggle_sim_bar_btn button:hover { border-color: #6b9ac4 !important; color: #f0f3f8 !important; }
div[data-testid="stSegmentedControl"] > div { background: #131519 !important; border: 1px solid #262a33 !important; border-radius: 3px !important; padding: 2px !important; }
div[data-testid="stSegmentedControl"] label { color: #b5bece !important; font: .8rem var(--mono) !important; }
div[data-testid="stSegmentedControl"] label[data-selected="true"] { background: #202836 !important; color: #f0f3f8 !important; }
div[data-testid="stDataFrame"], div[data-testid="stDataFrame"] > div { background: #131519 !important; border-color: #262a33 !important; }
div:is([data-testid="stSelectbox"], [data-testid="stSlider"], [data-testid="stToggle"]) label p { font: .8rem var(--mono) !important; color: #aab2c0 !important; }

/* Metrics */
div[data-testid="stMetric"] { background: #131519; border: 1px solid #262a33; border-radius: 3px; padding: 14px 16px; }
div[data-testid="stMetricLabel"] p { color: #8c93a2 !important; font: .78rem var(--mono) !important; text-transform: uppercase; letter-spacing: .05em; }
div[data-testid="stMetricValue"] { color: #f0f3f8 !important; font: 600 1.62rem var(--mono) !important; font-variant-numeric: tabular-nums; }
div[data-testid="stMetricDelta"] svg { display: none; }
div[data-testid="stMetricDelta"] div { color: #9ba3b2 !important; font: .8rem var(--mono) !important; }

/* Headers and guide notes */
.ops-section-hdr, .sim-hdr-row { font: 600 .8rem var(--mono); color: #9ba3b2; text-transform: uppercase; letter-spacing: .08em; border-bottom: 1px solid #242832; padding-bottom: 6px; margin: 14px 0 8px; }
.ctrl-sub-hdr { font: .78rem var(--mono); color: #aab2c0; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 4px; }
.inline-guide { background: linear-gradient(90deg, rgba(107,154,196,.14), rgba(23,30,41,.92)); border: 1px dashed rgba(128,168,206,.35); border-left: 3px solid #6b9ac4; border-radius: 3px; padding: 11px 15px; margin: 6px 0 10px; font-size: .88rem; line-height: 1.58; color: #cbd3e0; }
.guide-pill { display: inline-block; background: rgba(107,154,196,.22); color: #9bc5ea; border: 1px solid rgba(107,154,196,.45); font: 700 .68rem var(--mono); letter-spacing: .07em; text-transform: uppercase; padding: 1px 6px; border-radius: 2px; margin-right: 8px; }
.inline-guide b { color: #f2f5fa; }
.inline-guide code { font: .79rem var(--mono); color: #e6ecf5; background: #202836; border: 1px solid #323e52; padding: 1px 5px; border-radius: 2px; }

/* Status strips */
.strip-3, .strip-7 { display: grid; border: 1px solid #262a33; background: #131519; border-radius: 3px; margin-bottom: 8px; }
.strip-3 { grid-template-columns: repeat(3, 1fr); }
.strip-7 { grid-template-columns: repeat(7, 1fr); }
.cell { padding: 11px 14px; border-right: 1px solid #232730; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.cell:last-child { border-right: none; }
.cell-k { color: #969dab; font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; }
.cell-v { color: #eef2f7; font-size: .94rem; font-weight: 600; margin-top: 4px; }
.st-nom { color: #7fb08a; } .st-warn { color: #d4a054; } .st-crit { color: #d96b6b; }

/* Downlink frame */
.pkt-box { min-height: 370px; background: #131519; border: 1px solid #262a33; border-radius: 3px; padding: 13px 16px; display: flex; flex-direction: column; justify-content: space-between; }
.pkt-top-bar, .pkt-row, .pkt-feed-line { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.pkt-top-bar { border-bottom: 1px solid #232730; padding-bottom: 8px; margin-bottom: 8px; font: .8rem var(--mono); }
.pkt-row { padding: 6px 0; border-bottom: 1px solid #1c2028; font-size: .85rem; }
.pkt-row:last-child { border-bottom: none; }
.pkt-k { color: #9ba3b2; }
.pkt-v { font-family: var(--mono); color: #eef2f7; font-weight: 500; text-align: right; }
.pkt-v.st-nom { color: #7fb08a; } .pkt-v.st-crit { color: #d96b6b; }
.pkt-feed { margin-top: 10px; padding-top: 8px; border-top: 1px solid #232730; max-height: 96px; overflow-y: auto; font: .75rem var(--mono); color: #9ba3b2; }
.pkt-feed-line { padding: 2px 0; }

@media (max-width: 768px) {
  .block-container { padding: .9rem .75rem 2.2rem; }
  div[data-testid="stMetric"] { padding: 11px 12px; }
  div[data-testid="stMetricValue"] { font-size: 1.32rem !important; }
  .strip-3 { grid-template-columns: 1fr; }
  .strip-3 .cell { border-right: none; border-bottom: 1px solid #232730; }
  .strip-3 .cell:last-child { border-bottom: none; }
  .strip-7 { grid-template-columns: repeat(2, 1fr); }
  .strip-7 .cell { border-bottom: 1px solid #232730; }
  .strip-7 .cell:nth-child(even) { border-right: none; }
  .strip-7 .cell:last-child { grid-column: 1 / -1; border-bottom: none; }
  .pkt-box { min-height: 0; }
}

/* Headline status */
.hero { display: flex; flex-wrap: wrap; align-items: center; gap: 14px 30px; background: #131519; border: 1px solid #262a33; border-left: 8px solid #7fb08a; border-radius: 3px; padding: 18px 22px; }
.hero.hi { background: #1d1416; border-left-color: #d96b6b; }
.hero-class { font: 700 3.4rem/1.1 var(--mono); color: #f0f3f8; }
.hero-flag { font: 700 1.5rem var(--mono); color: #7fb08a; }
.hi .hero-flag { color: #d96b6b; }
.hero-sub { color: #9ba3b2; font-size: .82rem; }
button[data-baseweb="tab"] p, div[data-testid="stExpander"] summary p, div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p, div[data-testid="stCaptionContainer"] p { color: #cbd3e0 !important; }

/* Info icons */
[class*="st-key-card_"] { position: relative; }
[class*="st-key-card_"] > [class*="st-key-tip_"], [class*="st-key-card_"] > div:has([class*="st-key-tip_"]) { position: absolute !important; top: 8px; right: 8px; z-index: 30; }
[class*="st-key-card_"] > div:has([class*="st-key-tip_"]), [class*="st-key-tip_"], [class*="st-key-tip_"] div:has(button) { width: 18px !important; min-width: 0 !important; height: 18px; }
[class*="st-key-tip_"] button { position: relative; display: block !important; width: 18px !important; min-width: 0 !important; height: 18px !important; min-height: 0 !important; padding: 0 !important; border: none !important; border-radius: 50% !important; box-shadow: none !important; background: url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2024%2024%27%3E%3Ccircle%20cx%3D%2712%27%20cy%3D%2712%27%20r%3D%2710.75%27%20fill%3D%27none%27%20stroke%3D%27%239bc5ea%27%20stroke-width%3D%271.9%27/%3E%3Ccircle%20cx%3D%2713%27%20cy%3D%276.7%27%20r%3D%271.75%27%20fill%3D%27%239bc5ea%27/%3E%3Cpath%20fill%3D%27%239bc5ea%27%20d%3D%27M9.6%2010.4%2014%2010%2012.1%2016.8C11.9%2017.6%2012.6%2017.8%2013.9%2016.2L14.6%2016.7C13.3%2018.7%2012%2019.4%2010.8%2019.4S9%2018.4%209.4%2017L10.9%2011.6%209.6%2011.4Z%27/%3E%3C/svg%3E") center / 18px no-repeat !important; opacity: .65; transition: opacity .2s ease, transform .2s ease; }
[class*="st-key-tip_"] button:hover, [class*="st-key-tip_"] button[aria-expanded="true"] { opacity: 1; transform: scale(1.15); }
[class*="st-key-tip_"] button:focus-visible { outline: 1px solid #9bc5ea; outline-offset: 2px; }
[class*="st-key-tip_"] button::before { content: ""; position: absolute; inset: -8px; }
[class*="st-key-tip_"] button > * { position: absolute; width: 0; height: 0; overflow: hidden; opacity: 0; }
[data-testid="stPopoverBody"] { background: #171b23 !important; border: 1px solid #2f3746 !important; border-radius: 12px !important; box-shadow: 0 10px 30px rgba(0,0,0,.45) !important; max-width: 340px; }
[data-testid="stPopoverBody"] :is(p, li, strong, em) { color: #e2e6ee !important; font-size: .88rem; line-height: 1.55; }

/* Welcome tour */
.st-key-welcome_page [data-testid="stElementContainer"], .st-key-welcome_page [data-testid="stMarkdownContainer"] { width: 100% !important; }
.welcome { width: 100%; text-align: center; padding-top: 1vh; }
.welcome p { font-size: 1.02rem; line-height: 1.65; color: #cbd3e0; max-width: 620px; margin: 16px auto !important; }
.welcome b { color: #f2f5fa; }
.w-eyebrow { font: 600 .76rem var(--mono); letter-spacing: .12em; text-transform: uppercase; color: #9bc5ea; }
.w-title { font: 700 1.8rem/1.25 var(--mono); color: #f0f3f8; margin: 8px 0 18px; }
.w-img { display: block; margin: 0 auto !important; max-width: 100%; max-height: 320px; border: 1px solid #262a33; border-radius: 12px; }
.w-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
.w-card { background: #131519; border: 1px solid #262a33; border-radius: 12px; padding: 18px 16px; }
.w-card b { display: block; font: 600 .98rem var(--mono); margin-bottom: 6px; }
.w-card span { font-size: .9rem; line-height: 1.55; color: #aab2c0; }
.w-dots { margin-bottom: 6px; letter-spacing: 8px; color: #3a4252; }
.welcome .w-dots b { color: #9bc5ea; }
div[data-testid="stButton"] button:disabled { opacity: .35; }
@media (max-width: 600px) { .w-grid { grid-template-columns: 1fr; } }
.st-key-show_welcome button { height: 30px !important; min-height: 30px !important; font-size: .75rem !important; }
""",
"clock.html": r"""
<style>
  #box { box-sizing:border-box; width:100%; background:#131519; border:1px solid #262a33; border-radius:3px; padding:12px 36px 12px 18px; font-family:'JetBrains Mono',Consolas,monospace; display:flex; justify-content:space-between; align-items:center; color:#d8dce3; font-variant-numeric:tabular-nums; user-select:none; }
  .k { color:#969dab; font-size:11px; letter-spacing:.06em; }
</style>
<div id="box">
  <div><div class="k">UTC / ADELAIDE</div>
    <div id="utc" style="font-weight:700;color:#f0f3f8;font-size:15px;margin-top:3px"></div>
    <div id="adl" style="font-weight:600;color:#9bb0c1;font-size:13px;margin-top:3px"></div></div>
  <div style="text-align:right"><div class="k">POLL</div>
    <div id="cd" style="font-weight:700;color:#7fb08a;font-size:17px;margin-top:4px"></div></div>
</div>
<script>
  const fmt = new Intl.DateTimeFormat('en-AU', { timeZone: 'Australia/Adelaide', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23', timeZoneName: 'short' });
  let sec = 60;
  function tick() {
    const now = new Date(), p = Object.fromEntries(fmt.formatToParts(now).map(x => [x.type, x.value]));
    utc.textContent = now.toISOString().slice(0, 19).replace('T', ' ') + ' UTC';
    adl.textContent = `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute}:${p.second} ${p.timeZoneName}`;
    cd.textContent = sec + 's';
    sec = sec > 1 ? sec - 1 : 60;
  }
  tick();
  setInterval(tick, 1000);
</script>
""",
"geo.html": r"""
<style>
  #bar { box-sizing:border-box; width:100%; background:#0d1218; border:1px solid #262a33; border-radius:3px; padding:10px 12px; font-family:'JetBrains Mono',Consolas,monospace; color:#cfd4dc; }
  #hdr { display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px; font-size:11.5px; padding-bottom:8px; margin-bottom:10px; border-bottom:1px solid #1e242e; font-variant-numeric:tabular-nums; }
  #split { display:flex; gap:14px; align-items:center; }
  canvas { display:block; border:1px solid #1d242e; }
</style>
<div id="bar">
  <div id="hdr"><span id="sub">SOLARIA-3U</span><span id="pass">RSOC ADL</span></div>
  <div id="split"><canvas id="map"></canvas><canvas id="globe"></canvas></div>
</div>
<script src="https://cdn.jsdelivr.net/npm/topojson-client@3/dist/topojson-client.min.js"></script>
<script>
const C = __CONFIG__;
const RAD = Math.PI / 180, inc = C.inc * RAD;
const uDot = Math.sqrt(C.mu / C.a ** 3) * (1 + 1.5 * C.j2 * (C.re / C.a) ** 2 * (3 - 4 * Math.sin(inc) ** 2));
const period = 2 * Math.PI / uDot;
const zenith = [Math.cos(C.gsLat * RAD) * Math.cos(C.gsLon * RAD), Math.cos(C.gsLat * RAD) * Math.sin(C.gsLon * RAD), Math.sin(C.gsLat * RAD)];
const BEHIND = 'rgba(120,205,235,0.76)', AHEAD = C.alert ? 'rgba(255,95,95,0.9)' : 'rgba(255,214,82,0.9)';
const map = document.getElementById('map'), globe = document.getElementById('globe');
const m = map.getContext('2d'), g = globe.getContext('2d');
let W, H, GW, GH, rings = [];

// Mirrors adelaide_look() in the Python file
function sat(epoch) {
  const t = epoch - 946728000, d = t / 86400, u = uDot * t;
  const node = (280.460 + 0.9856474 * d + 90 - (280.46061837 + 360.98564736629 * d)) * RAD;
  const x = C.a * (Math.cos(node) * Math.cos(u) - Math.sin(node) * Math.sin(u) * Math.cos(inc));
  const y = C.a * (Math.sin(node) * Math.cos(u) + Math.cos(node) * Math.sin(u) * Math.cos(inc));
  const z = C.a * Math.sin(u) * Math.sin(inc);
  const rel = [x, y, z].map((v, i) => v - (C.re + C.gsAlt) * zenith[i]);
  const slant = Math.hypot(...rel);
  const el = Math.asin(rel.reduce((s, v, i) => s + v * zenith[i], 0) / slant) / RAD;
  return { lat: Math.atan2(z, Math.hypot(x, y)) / RAD, lon: Math.atan2(y, x) / RAD, el, slant };
}
const X = lon => (lon + 180) / 360 * W, Y = lat => (90 - lat) / 180 * H;

function path(ctx, pts, maxJump) {          // null points and long jumps break the line
  ctx.beginPath();
  let prev = null;
  for (const p of pts) {
    if (p) (!prev || Math.hypot(p[0] - prev[0], p[1] - prev[1]) > maxJump) ? ctx.moveTo(...p) : ctx.lineTo(...p);
    prev = p;
  }
}
function stroke(ctx, colour, width) { ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke(); }
function circle(ctx, x, y, r) { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); }
function station(ctx, x, y, r) {
  path(ctx, [[x, y - r], [x + r, y], [x, y + r], [x - r, y]], 99);
  ctx.fillStyle = '#eceff4'; ctx.fill();
}
function marker(ctx, x, y) {
  circle(ctx, x, y, 8.9); stroke(ctx, 'rgba(12,17,24,0.85)', 2.2);
  circle(ctx, x, y, 6.5); ctx.fillStyle = '#ff4d4d'; ctx.fill(); stroke(ctx, '#fff', 1.7);
}
function track(now, from, to, point) {
  const pts = [];
  for (let dt = from; dt <= to; dt += 30) pts.push(point(sat(now + dt)));
  return pts;
}
function footprint() {
  const e = C.minEl * RAD, psi = Math.acos(C.re / C.a * Math.cos(e)) - e, la = C.gsLat * RAD, pts = [];
  for (let b = 0; b <= 360; b += 4) {
    const lat = Math.asin(Math.sin(la) * Math.cos(psi) + Math.cos(la) * Math.sin(psi) * Math.cos(b * RAD));
    const dLon = Math.atan2(Math.sin(b * RAD) * Math.sin(psi) * Math.cos(la), Math.cos(psi) - Math.sin(la) * Math.sin(lat));
    pts.push([X((C.gsLon + dLon / RAD + 540) % 360 - 180), Y(lat / RAD)]);
  }
  path(m, pts, W * 0.45);
  m.setLineDash([3, 3]); stroke(m, 'rgba(190,208,224,0.62)', 1.2); m.setLineDash([]);
}

function draw() {
  const now = Date.now() / 1000, cur = sat(now);
  // 2D map
  m.fillStyle = '#0d1520'; m.fillRect(0, 0, W, H);
  for (const ring of rings) {
    path(m, ring.map(([lon, lat]) => [X(lon), Y(lat)]), W * 0.5);
    m.fillStyle = 'rgba(72,98,86,0.48)'; m.fill(); stroke(m, 'rgba(205,224,214,0.82)', 1.15);
  }
  for (const [from, to, colour] of [[-period, 0, BEHIND], [0, period, AHEAD]]) {
    path(m, track(now, from, to, p => [X(p.lon), Y(p.lat)]), W * 0.45); stroke(m, colour, 1.55);
  }
  footprint();
  station(m, X(C.gsLon), Y(C.gsLat), 5.5);
  marker(m, X(cur.lon), Y(cur.lat));

  // Globe, centred on the satellite
  const cx = GW / 2, cy = GH / 2, r = Math.max(48, Math.min(GW, GH) * 0.42);
  const project = (lat, lon, radius) => {
    const a = lat * RAD, b = cur.lat * RAD, d = (lon - cur.lon) * RAD;
    if (Math.sin(b) * Math.sin(a) + Math.cos(b) * Math.cos(a) * Math.cos(d) <= -0.02) return null;
    return [cx + radius * Math.cos(a) * Math.sin(d), cy - radius * (Math.cos(b) * Math.sin(a) - Math.sin(b) * Math.cos(a) * Math.cos(d))];
  };
  g.fillStyle = '#0c1118'; g.fillRect(0, 0, GW, GH);
  const grad = g.createRadialGradient(cx - r * 0.32, cy - r * 0.32, r * 0.08, cx, cy, r);
  grad.addColorStop(0, '#1b2b3d'); grad.addColorStop(0.75, '#0f1926'); grad.addColorStop(1, '#080d14');
  circle(g, cx, cy, r); g.fillStyle = grad; g.fill(); stroke(g, 'rgba(145,175,200,0.42)', 1.2);
  g.save(); circle(g, cx, cy, r); g.clip();
  for (const ring of rings) {
    path(g, ring.map(([lon, lat]) => project(lat, lon, r)), r * 0.28); stroke(g, 'rgba(205,224,214,0.8)', 1.1);
  }
  g.restore();
  for (const [from, to, colour] of [[-1500, 0, BEHIND], [0, 1500, AHEAD]]) {
    path(g, track(now, from, to, p => project(p.lat, p.lon, r * 1.05)), r * 0.45); stroke(g, colour, 1.6);
  }
  const gs = project(C.gsLat, C.gsLon, r);
  if (gs) station(g, ...gs, 4.5);
  marker(g, cx, cy);

  const aos = cur.el >= C.minEl, signed = v => (v >= 0 ? '+' : '') + v.toFixed(1) + '°';
  document.getElementById('sub').textContent = `SOLARIA-3U // ${signed(cur.lat)}, ${signed(cur.lon)} // 550 km Dawn-Dusk J2 SSO`;
  const pass = document.getElementById('pass');
  pass.textContent = `RSOC ADL // ${aos ? 'AOS' : C.forceDl ? 'SIM RX' : 'LOS'} | EL ${signed(cur.el)} (${cur.slant.toFixed(0)} km)`;
  pass.style.color = aos || C.forceDl ? '#7fb08a' : '#cfd4dc';
}

function size(canvas, ctx, w, h) {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function resize() {
  const avail = Math.max(260, document.getElementById('bar').clientWidth - 28);
  const stacked = avail < 820;
  document.getElementById('split').style.flexDirection = stacked ? 'column' : 'row';
  W = stacked ? Math.min(480, avail) : Math.min(820, Math.floor(avail * 0.64));
  H = Math.round(W / 2);
  GW = stacked ? avail : Math.max(260, avail - W - 16);
  GH = stacked ? Math.min(300, Math.max(250, Math.round(avail * 0.85))) : H;
  size(map, m, W, H); size(globe, g, GW, GH);
  draw();
}

const KEY = 'solaria_world_rings_v1';
try { rings = JSON.parse(localStorage.getItem(KEY)) || []; } catch (e) {}
if (!rings.length) {
  fetch('https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json').then(r => r.json()).then(topo => {
    rings = topojson.feature(topo, topo.objects.countries).features.filter(f => f.geometry)
      .flatMap(f => f.geometry.type === 'Polygon' ? f.geometry.coordinates : f.geometry.coordinates.flat());
    try { localStorage.setItem(KEY, JSON.stringify(rings)); } catch (e) {}
    draw();
  }).catch(() => {});
}
resize();
new ResizeObserver(resize).observe(document.getElementById('bar'));  // also redraws when the tab opens
setInterval(draw, 1000);
</script>
""",
}


# ---------- Welcome guide screenshots (image data, no need to edit) ----------
SCREENSHOTS = {
"headline": (
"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"
"Dl2TLmiYWyQbDEjS9/Gi5RAA"
),
"graph": (
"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"
),
"flare_list": (
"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"
),
"orbit": (
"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"
),
}


# ---------- Page ----------
st.set_page_config(page_title="SOLARIA-3U // Mission Control", layout="wide")
html(f"<style>{asset('style.css')}</style>")
ss = st.session_state
ss.setdefault("sim_pass_at", 0.0)
ss.setdefault("entered", False)
ss.setdefault("step", 0)
if not ss.entered:
    welcome()
    st.stop()
model = load_model()

title_col, clock_col = st.columns([3.1, 1.65], vertical_alignment="center")
with title_col:
    html('<div class="title">SOLARIA-3U // MISSION CONTROL</div><div class="subtitle">Solar flare watch from a dawn-dusk orbit</div>')
    st.button("Welcome guide", key="show_welcome", on_click=lambda: ss.update(entered=False))
with clock_col, card("clock"):
    components.html(asset("clock.html"), height=94)

with card("demo"):
    with st.expander("Demo controls: inject a flare or simulate a pass"):
        a, b, c = st.columns([1, 2, 2], vertical_alignment="bottom")
        inject_flare = a.toggle("Inject Flare", key="inject_flare_toggle")
        preset = b.selectbox("Flare Preset", PRESETS, index=5, key="sim_flare_preset")
        c.button("Simulate Adelaide Pass", use_container_width=True, on_click=lambda: ss.update(sim_pass_at=time.time()))

mission_console()

with st.expander("About this mission"):
    st.markdown("SOLARIA-3U is a concept 3U CubeSat in a 550 km dawn-dusk Sun-synchronous orbit. An onboard Random Forest "
                "reads 5 X-ray flux samples and flags major (M/X) flares. Results are downlinked on passes over Adelaide "
                "(7° elevation mask). Flux is real NOAA GOES-R data standing in for the onboard sensor. The orbit, "
                "downlink and spacecraft health are simulated.")
