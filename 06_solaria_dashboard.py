"""SOLARIA-3U // RSOC Ground Control: telemetry and store-and-forward downlink simulator.

Orbit: 550 km circular dawn-dusk SSO. Station: RSOC Adelaide, 7 deg elevation mask.
Flux: NOAA SWPC GOES-R primary XRS, 0.1-0.8 nm. CSS and JavaScript live in solaria_ui/.
"""
import json
import math
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier

ASSETS = Path(__file__).parent / "solaria_ui"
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
    ("C", 1e-6, "ELEVATED / C-CLASS", "MEDIUM"),
    ("B", 1e-7, "NOMINAL / QUIET SUN", "LOW"),
]
FLOOR = {letter: floor for letter, floor, *_ in BANDS}
WINDOWS = {"6 Hour": (6, 1), "3 Day": (72, 3), "6 Day": (144, 6)}  # hours, bin minutes

GUIDES = {
    "header": "<b>SOLARIA-3U</b> models a 3U space-weather CubeSat in a <b>550 km dawn-dusk SSO</b> (97.6°), using live <b>GOES-R XRS</b> 0.1–0.8 nm flux and pass geometry for <b>RSOC Adelaide</b>. The clock shows UTC, Adelaide time and a 60 s countdown.",
    "sim": "The <code>▾</code>/<code>▸</code> arrow hides this bar. <b>Inject Flare</b> replaces the last 8 samples with a ramp to the chosen preset. <b>Simulate Adelaide Pass</b> downlinks all queued frames with <code>ACK</code>.",
    "queue": "<code>AOS</code> means elevation is at or above the <code>7°</code> mask, <code>LOS</code> below it. <code>EL</code> is elevation and <code>km</code> is slant range. One frame is queued per new sample until a real or simulated pass.",
    "cards": "<b>Class:</b> B (&lt;10⁻⁶), C, M, X (&ge;10⁻⁴ W/m²). <b>AI:</b> Random Forest (50 trees, depth 5) trained on May 2024 GOES-16 peaks, 6 features from 5 samples. <b>Priority:</b> HIGH for M/X or a major AI verdict, MEDIUM for C, LOW for quiet B. <b>Compression:</b> one packet against the 360-sample raw JSON buffer.",
    "bus": "Modelled values, not live hardware. They switch from idle to load when an injected flare raises an alert.",
    "chart": "Log-scale flux with C, M and X thresholds. The 3 and 6 day views show the peak of each 3 or 6 minute bin. The red marker is the latest sample.",
    "frame": "Latest packet: sample, flux, mean slope over 5 samples, AI verdict and size, then recent frames.",
    "geo": "Map: past track (blue), next orbit (yellow, red on alert), Adelaide station and its 7° footprint. Globe: centred on the satellite.",
    "log": "The archive lists acknowledged frames. The event log records regime shifts, ingests, injections, recoveries and downlinks.",
}


def asset(name):
    return (ASSETS / name).read_text(encoding="utf-8")


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(title, style=""):
    html(f'<div class="ops-section-hdr" style="{style}">{title}</div>')


def guide(key):
    if ss.show_guide:
        html(f'<div class="inline-guide"><span class="guide-pill">Guide Note</span>{GUIDES[key]}</div>')


def strip(cells):
    """Row of (label, value, css_class) cells; CSS covers 3 or 7."""
    body = "".join(f'<div class="cell"><div class="cell-k">{k}</div><div class="cell-v {c}">{v}</div></div>' for k, v, c in cells)
    html(f'<div class="strip-{len(cells)}">{body}</div>')


def flip(key):
    ss[key] = not ss[key]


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


def analyse(window, model, mode, seq):
    """Classify the latest sample and size its downlink packet."""
    flux = window.flux.values
    started = time.perf_counter()
    major, ai_state, conf = predict(model, flux[-5:])
    ms = round((time.perf_counter() - started) * 1000, 2)  # inference only

    current, slope = float(flux[-1]), float(np.gradient(flux[-5:]).mean())
    f_class, alert_level, priority = classify_flux(current)
    priority = "HIGH" if major else priority
    sample_utc = window.time.iat[-1].strftime("%Y-%m-%d %H:%M UTC")
    raw = [{"t": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "flux_wm2": round(float(f), 9)} for t, f in zip(window.time, flux)]
    packet = {
        "mission_id": "SOLARIA-3U", "orbit_baseline": "550KM_DAWN_DUSK_J2_SSO", "frame_seq": seq,
        "ground_station": "RSOC-ADELAIDE", "gs_coords": {"lat": GS_LAT, "lon": GS_LON, "elev_mask_deg": MIN_ELEV_DEG},
        "sample_utc": sample_utc, "mode": mode, "flare_class": f_class, "flux_w_m2": round(current, 8),
        "slope_wm2_min": round(slope, 10), "ai": {"class": ai_state, "conf": round(conf / 100, 3), "ms": ms},
        "priority": priority,
    }
    raw_bytes, size = len(json.dumps(raw).encode()), len(json.dumps(packet).encode())
    return dict(flux=current, slope=slope, sample_utc=sample_utc, f_class=f_class, alert_level=alert_level,
                priority=priority, ai_state=ai_state, conf=conf, ms=ms, raw_bytes=raw_bytes, bytes=size,
                saved=(1 - size / raw_bytes) * 100, alert=major or current >= 1e-5)


def event_row(ts, event, f_class, ai, priority, message):
    return {"Timestamp (UTC)": ts, "Event": event, "Class": f_class, "AI Output": ai,
            "Priority": priority, "Log Message": message}


def seed_events(window, model):
    events, prev = [], None
    for i in range(5, len(window), 5):
        value = float(window.flux.iat[i])
        ts = window.time.iat[i].strftime("%Y-%m-%d %H:%M UTC")
        f_class, _, priority = classify_flux(value)
        major, ai, _ = predict(model, window.flux.values[i - 4:i + 1])
        priority = "HIGH" if major else priority
        row = lambda name, msg: events.append(event_row(ts, name, f_class, ai, priority, msg))
        if prev is None:
            row("STREAM INIT", f"Ingesting GOES-R XRS 0.1–0.8 nm flux ({value:.2e} W/m²)")
        else:
            if f_class[0] != prev[0]:
                row("REGIME SHIFT", f"Flux transitioned {prev[0]}-class -> {f_class} ({value:.2e} W/m²)")
            if ai != prev[1]:
                row("AI / QUEUE", f"Classifier {ai}; queue priority {priority}")
        prev = (f_class[0], ai)
    return events[-6:]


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
    guide("chart")


@st.fragment(run_every="60s")
def mission_console():
    now = pd.Timestamp.now(tz="UTC")
    stamp = now.strftime("%Y-%m-%d %H:%M:%S UTC")
    elev, slant = adelaide_look(now.timestamp())
    in_aos = elev >= MIN_ELEV_DEG
    sim_pass, ss.sim_pass_active = ss.sim_pass_active, False
    link = in_aos or sim_pass

    try:
        data = fetch_goes()
    except Exception as err:  # keep the page up if NOAA is down
        st.error(f"GOES-R feed unavailable, retrying in 60 s. ({err})")
        return
    if inject_flare:
        data = inject_ramp(data, preset)
    window = data.tail(360)

    # One frame per new sample (or injection change), not one per rerun
    injection = preset if inject_flare else None
    key = (str(window.time.iat[-1]), injection)
    is_new = ss.last_key != key
    ss.seq += is_new
    mode = f"SIMULATED_{preset}_INJECTION" if inject_flare else "GOES-R_XRS_NOAA_NASA"
    res = analyse(window, model, mode, ss.seq)
    if is_new:
        ss.last_key = key
        ss.frames = ss.frames[-1439:] + [dict(seq=ss.seq, rx_utc=f"{now:%H:%M:%S}", f_class=res["f_class"],
                                              priority=res["priority"], bytes=res["bytes"], alert=res["alert"], ack=False)]

    def log(name, message, ts=stamp):
        ss.event_log.append(event_row(ts, name, res["f_class"], res["ai_state"], res["priority"], message))

    if "event_log" not in ss:
        ss.event_log = seed_events(window, model)
        ss.last_sample = res["sample_utc"]
    elif ss.last_sample != res["sample_utc"] and not inject_flare:
        log("FRAME INGEST", f"#{ss.seq:04d} {res['f_class']} ({res['flux']:.2e} W/m²)", res["sample_utc"])
        ss.last_sample = res["sample_utc"]

    if injection != ss.last_injection:
        if inject_flare:
            log(f"{preset} INJECTION", f"Flux {res['flux']:.2e} W/m² -> {res['ai_state']} ({res['conf']:.1f}%) -> {res['priority']}")
        else:
            log("RECOVERY", f"Baseline {res['f_class']} ({res['flux']:.2e} W/m²)")
        ss.last_injection = injection

    pending = [f for f in ss.frames if not f["ack"]]
    if link and pending:
        el = f"{elev:.1f}°" + ("" if in_aos else " (SIM)")
        for f in pending:
            f["ack"] = True
            ss.archive.append({"RX Timestamp (UTC)": stamp, "Frame": f"#{f['seq']:04d}", "Station": STATION, "Elev": el,
                               "Class": f["f_class"], "Priority": f["priority"], "Bytes": f["bytes"], "Status": "ACK"})
        log("ADELAIDE DOWNLINK", f"Downlinked {len(pending)} frame(s) ({sum(f['bytes'] for f in pending)} B) at EL {el}")
        pending = []
    ss.archive, ss.event_log = ss.archive[-10:], ss.event_log[-8:]

    section("Adelaide Pass &amp; Downlink Queue")
    queued = f"QUEUED ({len(pending)} PKT / {sum(f['bytes'] for f in pending)} B)"
    strip([
        ("Adelaide Pass (34.92°S, 138.61°E)", f"{'AOS' if in_aos else 'LOS'} // EL {elev:+.1f}° ({slant:,.0f} km)", "st-nom" if link else ""),
        ("Store &amp; Forward Buffer", f"TX -> RSOC ADELAIDE (EL {elev:.1f}°)" if link else queued,
         "st-nom" if link else "st-warn" if res["alert"] else ""),
        ("GOES-R XRS Sample (NOAA/NASA)", res["sample_utc"], ""),
    ])
    guide("queue")

    cards = [
        ("Solar X-Ray Class", res["f_class"], f"{res['flux']:.2e} W/m²"),
        ("Onboard Flare AI", res["ai_state"], f"{res['conf']:.1f}% | {res['ms']} ms"),
        ("Downlink Priority", res["priority"], res["alert_level"]),
        ("Payload Compression", f"{res['saved']:.1f}%", f"{res['bytes']} B / {res['raw_bytes']:,} B"),
    ]
    for column, card in zip(st.columns(4), cards):
        column.metric(*card, delta_color="off")
    guide("cards")

    section("Bus Telemetry [Simulated]")
    busy = inject_flare and res["alert"]
    load = "st-warn" if busy else "st-nom"
    strip([
        ("Batt V", "7.94 V" if busy else "8.22 V", load),
        ("Batt SoC", "89%" if busy else "94%", "st-nom"),
        ("Solar", "11.4 W", ""),
        ("OBC Temp", "31.2 °C" if busy else "24.6 °C", ""),
        ("Payload Temp", "23.4 °C" if busy else "19.1 °C", ""),
        ("CPU", "68% (AI+TX)" if busy else "14% (IDLE)", load),
        ("Storage", "1.83 / 2.00 GB" if busy else "1.84 / 2.00 GB", ""),
    ])
    guide("bus")

    chart_col, frame_col = st.columns([2, 1])
    with chart_col:
        flux_chart(data)
    with frame_col:
        section("Downlink Frame", "margin-top:4px;")
        severity = "st-crit" if res["alert"] else "st-nom"
        rows = "".join(f'<div class="pkt-row"><span class="pkt-k">{k}</span><span class="pkt-v {c}">{v}</span></div>' for k, v, c in [
            ("Sample", res["sample_utc"], ""),
            ("Flux", f"{res['f_class']} ({res['flux']:.2e})", severity),
            ("Mean slope (W/m²/min)", f"{res['slope']:+.2e}", ""),
            ("AI Verdict", f"{res['ai_state']} ({res['conf']:.1f}%)", ""),
            ("Packet", f"{res['bytes']} B ({res['saved']:.1f}% saved)", ""),
        ])
        feed = "".join(
            f'<div class="pkt-feed-line"><span>#{f["seq"]:04d} &bull; {f["rx_utc"]} [{"DOWNLINKED" if f["ack"] else "BUFFERED"}]</span>'
            f'<span class="{"st-crit" if f["alert"] else "st-nom"}">{f["f_class"]} &bull; {f["bytes"]} B</span></div>'
            for f in reversed(ss.frames[-6:]))
        state = "TX -> ADL" if link else f"BUFFERED ({len(pending)})"
        html(f'<div class="pkt-box"><div><div class="pkt-top-bar"><span style="color:#f0f3f8;font-weight:700">#{ss.seq:04d} ({state})</span>'
             f'<span class="{severity}" style="font-weight:700">{res["priority"]}</span></div>{rows}</div><div class="pkt-feed">{feed}</div></div>')
        guide("frame")

    section("550 km Dawn-Dusk J2 SSO Ground Track &amp; 3D Globe")
    config = dict(re=R_EARTH_KM, a=SMA_KM, inc=INC_DEG, mu=MU, j2=J2, minEl=MIN_ELEV_DEG, gsLat=GS_LAT,
                  gsLon=GS_LON, gsAlt=GS_ALT_KM, alert=res["alert"], forceDl=sim_pass)
    components.html(asset("geo.html").replace("__CONFIG__", json.dumps(config)), height=640)
    guide("geo")

    for title, table in (("Adelaide Downlink Archive", ss.archive), ("Event Log", ss.event_log)):
        if table:
            section(title)
            st.dataframe(pd.DataFrame(table[::-1]), use_container_width=True, hide_index=True)
    guide("log")


# ---------- Page ----------
st.set_page_config(page_title="SOLARIA-3U // RSOC Ground Control Telemetry", layout="wide")
html(f"<style>{asset('style.css')}</style>")
ss = st.session_state
for name, default in dict(show_guide=False, show_sim_bar=True, sim_pass_active=False, seq=0,
                          frames=[], archive=[], last_key=None, last_injection=None).items():
    ss.setdefault(name, default)
model = load_model()

title_col, guide_col, clock_col = st.columns([3.1, 0.9, 1.65], vertical_alignment="center")
with title_col:
    html('<div class="title">SOLARIA-3U // RSOC GROUND CONTROL</div><div class="subtitle">550 km Dawn-Dusk '
         'Sun-Synchronous Orbit &bull; NOAA/NASA GOES-R XRS Reference &amp; Adelaide Downlink</div>')
with guide_col:
    st.button("Hide Guide" if ss.show_guide else "Operator Guide", use_container_width=True,
              key="toggle_guide_btn", on_click=flip, args=("show_guide",))
with clock_col:
    components.html(asset("clock.html"), height=94)
guide("header")

arrow_col, bar_col = st.columns([0.06, 0.94], vertical_alignment="center")
with arrow_col:
    st.button("▾" if ss.show_sim_bar else "▸", help="Collapse or expand the simulation bar",
              use_container_width=True, key="toggle_sim_bar_btn", on_click=flip, args=("show_sim_bar",))
with bar_col:
    collapsed = "" if ss.show_sim_bar else " &nbsp;<span style='color:#7d8594;font-weight:400'>[COLLAPSED]</span>"
    html(f'<div class="sim-hdr-row"><span class="sim-hdr-title">Operator Simulation &amp; Fault Injection{collapsed}</span></div>')

inject_flare, preset = False, ss.get("sim_flare_preset", "X4.2")
if ss.show_sim_bar:
    flare_col, pass_col = st.columns([3.5, 1.5], vertical_alignment="top")
    with flare_col, st.container(border=True, key="flare_sim_card"):
        html('<div class="ctrl-sub-hdr">Solar Flare Injection</div>')
        toggle_col, preset_col = st.columns([1.1, 2.9], vertical_alignment="center")
        inject_flare = toggle_col.toggle("Inject Flare", key="inject_flare_toggle")
        preset = preset_col.selectbox("Flare Preset", PRESETS, index=5, key="sim_flare_preset")
    with pass_col, st.container(border=True, key="pass_sim_card"):
        html('<div class="ctrl-sub-hdr">Adelaide Ground Pass</div>')
        if st.button("Simulate Adelaide Pass", use_container_width=True, key="sim_adl_pass_btn"):
            ss.sim_pass_active = True
    guide("sim")

mission_console()
