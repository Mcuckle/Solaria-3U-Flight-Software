"""SOLARIA-3U // RSOC Ground Control: telemetry and store-and-forward downlink simulator.

Orbit: 550 km circular dawn-dusk SSO. Station: RSOC Adelaide, 7 deg elevation mask.
Flux: NOAA SWPC GOES-R primary XRS, 0.1-0.8 nm. CSS and JavaScript are at the bottom of this file.
"""
import base64
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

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
FLAT = 1 / 298.257223563  # WGS84 flattening of the Earth
LAUNCH = pd.Timestamp("2026-10-01T00:00:00Z").timestamp()  # "launch day": the orbit starts here
GS_LAT, GS_LON, GS_ALT_KM = -34.9203, 138.6086, 0.05
GOES_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"
PRESETS = ["C2.5", "C7.0", "M1.8", "M5.4", "X1.5", "X4.2", "X8.5"]
FLOOR = {"X": 1e-4, "M": 1e-5, "C": 1e-6, "B": 1e-7}  # GOES class floors in W/m², strongest first
AI_LABELS = ("MINOR (B/C)", "MAJOR (M/X)")
WINDOWS = {"6 Hour": (6, 1), "3 Day": (72, 3), "6 Day": (144, 6)}  # hours, bin minutes

INFO = {  # text behind each info icon
    "passes": "**Upcoming passes**\n\nWhen the satellite will next fly over Adelaide. **AOS** is when contact starts and **LOS** when it ends. **Peak elevation** is how high it climbs above the horizon. Higher passes give a better link.",
    "sun": "**The Sun and our next contact**\n\nThe Sun icon changes colour and pulses faster as the Sun gets more active. The **B C M X** meter shows the current level. **Click the Sun** for a space fact.\n\n**Next Adelaide pass** counts down to when the satellite is next in range to send its data to the ground station. The orbit and ground station are simulated.",
    "clock": "**Clock**\n\n**UTC** is the standard world time that mission control uses. Under it is **Adelaide** local time, where our ground station is.\n\n**POLL** counts down to the next data update, about once a minute.",
    "demo": "**Demo controls**\n\nFor trying things out.\n\n**Inject Flare** adds a pretend solar flare so you can see how the dashboard reacts. It is not real data. **Flare Preset** sets how big it is. Switch it off to go back to real readings.\n\n**Simulate Adelaide Pass** pretends the satellite is overhead now, so it sends down its stored results.",
    "hero": "**What is the Sun doing right now?**\n\nThe big code is the flare strength. The letters go **B, C, M, X** from weakest to strongest, and each letter is 10 times stronger than the one before. The number fine-tunes it, so B6 is three times B2.\n\n**ROUTINE** means nothing serious. **HIGH PRIORITY** means a strong flare (M or X), or the onboard AI expects one.\n\n**Confidence** is the AI's own score of how sure it is. It is not a guarantee.",
    "flux": "**X-ray flux now**\n\nHow much X-ray energy from the Sun is arriving, in watts per square metre. More means more solar activity.\n\n`6.4e-07` is short for 0.00000064.\n\nThe readings come from a real US weather satellite (NOAA GOES), standing in for our satellite's own sensor.",
    "peak": "**24 h peak**\n\nThe strongest reading in the last 24 hours, and the time it happened (UTC).",
    "count": "**High-priority flares**\n\nHow many flares in the last 3 days were serious enough to be marked HIGH. **0** means a calm few days.",
    "chart": "**X-ray graph**\n\nThe line shows X-ray strength over time. Higher means stronger, and spikes are usually flares.\n\nEach coloured band is a flare class, and each band up is **10 times** stronger: **B** quiet, **C** moderate, **M** strong, **X** extreme. The dot marked **NOW** is the newest reading. Hover or tap to read any point.\n\nUse the buttons to show 6 hours, 3 days or 6 days.",
    "table": "**Flare list**\n\nOne row for each flare of C class or stronger in the last 3 days.\n\n**Peak**: when it was strongest. **Class** and **flux**: how strong. **Priority**: whether it matters. **Onboard AI**: what the satellite predicted from the readings just before the peak.\n\n**Downlink**: *Received* means it has been sent to the ground. *Awaiting pass* means it is stored on the satellite until it next flies near Adelaide. *In progress* means it is happening now. Downlinking is simulated.",
    "orbit": "**Where is the satellite?**\n\nThe satellite is not real, but it moves like one: its position comes from the real clock, so it keeps flying while the page is closed. It heads south on one side of the Earth and north on the other, and each 96 minute orbit passes about 24° further west.\n\nOn the flat map, the **red dot** is the satellite now, the **blue line** is where it has been and the **yellow line** is where it is going (red during a high-priority alert).\n\nThe **white diamond** is the Adelaide ground station. Inside the **dashed ring**, the satellite can talk to Adelaide. The **darker area** is night and the **yellow dot** is where the Sun is overhead.\n\nThe globe shows the same thing centred on the satellite.\n\n**Dawn-dusk orbit**: it flies above the line between day and night, so it can see the Sun almost all the time.",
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


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(title, style=""):
    html(f'<div class="ops-section-hdr" style="{style}">{title}</div>')


def strip(cells):
    """Row of (label, value, css_class) cells; CSS covers 3 or 7."""
    body = "".join(f'<div class="cell"><div class="cell-k">{k}</div><div class="cell-v {c}">{v}</div></div>' for k, v, c in cells)
    html(f'<div class="strip-{len(cells)}">{body}</div>')


def classify_flux(value):
    """GOES flare class label, e.g. 6.4e-07 -> "B6.4"."""
    letter = next((letter for letter, floor in FLOOR.items() if value >= floor), "B")
    magnitude = value / FLOOR[letter]
    return f"{letter}{magnitude if letter == 'X' else min(magnitude, 9.9):.1f}"


def features(w):
    d1 = np.gradient(w)
    return [np.log10(w[-1]), np.log10(w[0]), d1.mean(), d1.max(), np.gradient(d1).mean(), w[-1] / w[0]]


def classify_windows(model, windows):
    """Major-flare flags and confidence (%) for many 5-sample windows in one model call."""
    proba = model.predict_proba(np.array([features(w) for w in windows]))
    return model.classes_[proba.argmax(axis=1)].astype(bool), proba.max(axis=1) * 100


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


# ---------- Orbit: one model drives the map, the pass predictions and the spacecraft health ----------
# Position comes from the real clock and a fixed launch time, so it carries on while the page is closed.
# Includes Earth's equatorial bulge (J2) and the WGS84 Earth shape. Atmospheric drag is not modelled.
def orbit_rates():
    """How fast the satellite travels round the orbit, and how fast the orbit plane turns (rad/s)."""
    inc = math.radians(INC_DEG)
    n = math.sqrt(MU / SMA_KM**3)
    k = 1.5 * J2 * (R_EARTH_KM / SMA_KM) ** 2
    return n * (1 + k * (3 - 4 * math.sin(inc) ** 2)), -n * k * math.cos(inc)


def sun_position(epoch_s):
    """Sun right ascension and declination (rad) and mean longitude (deg), Astronomical Almanac method."""
    days = (np.asarray(epoch_s, dtype=float) - 946728000.0) / 86400.0
    mean_lon = 280.460 + 0.9856474 * days
    anomaly = np.radians(357.528 + 0.9856003 * days)
    lon = np.radians(mean_lon + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    tilt = math.radians(23.439)
    return np.arctan2(math.cos(tilt) * np.sin(lon), np.cos(lon)), np.arcsin(math.sin(tilt) * np.sin(lon)), mean_lon


def greenwich(epoch_s):
    """How far the Earth has turned (Greenwich sidereal angle, rad)."""
    days = (np.asarray(epoch_s, dtype=float) - 946728000.0) / 86400.0
    return np.radians((280.46061837 + 360.98564736629 * days) % 360.0)


def orbit(epoch_s):
    """Earth-fixed position (km) and whether it is in Earth's shadow, for one time or many."""
    t = np.asarray(epoch_s, dtype=float)
    inc = math.radians(INC_DEG)
    along_rate, node_rate = orbit_rates()
    u = along_rate * (t - LAUNCH)
    # launched into a dawn-dusk orbit: crosses the equator northbound at 18:00 local time
    node = math.radians(sun_position(LAUNCH)[2] + 90.0) + node_rate * (t - LAUNCH)
    pos = SMA_KM * np.stack([
        np.cos(node) * np.cos(u) - np.sin(node) * np.sin(u) * math.cos(inc),
        np.sin(node) * np.cos(u) + np.cos(node) * np.sin(u) * math.cos(inc),
        np.sin(u) * math.sin(inc),
    ], axis=-1)
    ra, dec, _ = sun_position(t)
    sun = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    toward_sun = np.expand_dims((pos * sun).sum(axis=-1), -1)
    eclipse = (toward_sun[..., 0] < 0) & (np.linalg.norm(pos - toward_sun * sun, axis=-1) < R_EARTH_KM)
    g = greenwich(t)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    return np.stack([np.cos(g) * x + np.sin(g) * y, -np.sin(g) * x + np.cos(g) * y, z], axis=-1), eclipse


def geodetic(pos):
    """Latitude, longitude (deg) and height (km) above the WGS84 Earth (Bowring's method)."""
    e2, b = FLAT * (2 - FLAT), R_EARTH_KM * (1 - FLAT)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    p = np.hypot(x, y)
    th = np.arctan2(z * R_EARTH_KM, p * b)
    lat = np.arctan2(z + e2 / (1 - e2) * b * np.sin(th) ** 3, p - e2 * R_EARTH_KM * np.cos(th) ** 3)
    height = p / np.cos(lat) - R_EARTH_KM / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(np.arctan2(y, x)), height


def adelaide_look(epoch_s):
    """Elevation (deg) and distance (km) from the Adelaide station, for one time or many."""
    lat, lon = math.radians(GS_LAT), math.radians(GS_LON)
    e2 = FLAT * (2 - FLAT)
    radius = R_EARTH_KM / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    station = (radius + GS_ALT_KM) * up
    station[2] = (radius * (1 - e2) + GS_ALT_KM) * math.sin(lat)
    rel = orbit(epoch_s)[0] - station
    distance = np.linalg.norm(rel, axis=-1)
    return np.degrees(np.arcsin(rel @ up / distance)), distance


def next_passes(start_s, count=5):
    """Upcoming passes over Adelaide as (start, end, highest elevation)."""
    times = start_s + np.arange(-900, 4 * 86400, 10.0)
    elev = adelaide_look(times)[0]
    change = np.diff(np.concatenate(([0], (elev >= MIN_ELEV_DEG).astype(int), [0])))
    passes = [(times[a], times[b - 1], float(elev[a:b].max()))
              for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1))]
    return [item for item in passes if item[1] >= start_s][:count]


def map_data(t):
    """Positions every 30 s around now, so the map only has to draw them. Rebuilt each half hour."""
    start = t - t % 1800 - 6000
    times = start + 30.0 * np.arange(601)
    pos, eclipse = orbit(times)
    lat, lon, height = geodetic(pos)
    elev, distance = adelaide_look(times)
    ra, dec, _ = sun_position(start)
    period = 2 * math.pi / orbit_rates()[0]
    return dict(start=start, step=30, period=period, lap0=(start - LAUNCH) / period,
                lat=np.round(lat, 2).tolist(), lon=np.round(lon, 2).tolist(), alt=np.round(height, 1).tolist(),
                el=np.round(elev, 1).tolist(), range=np.round(distance).tolist(), eclipse=eclipse.astype(int).tolist(),
                sunLat=float(np.degrees(dec)), sunLon=float((np.degrees(ra - greenwich(start)) + 180) % 360 - 180))


def verdict(flux, ai_major):
    """The mission's key question: is this high priority, and why?"""
    if flux >= FLOOR["M"]:
        return "HIGH", "X-ray flux is M-class or above"
    if ai_major:
        return "HIGH", "Onboard AI expects a major flare"
    return "ROUTINE", "Below M-class and the onboard AI sees no major flare"


def flare_events(df, model, days=3):
    """Flare peaks of C1 or above, each classified from the 5 samples before it."""
    f = df.flux
    peaks = df[(f >= FLOOR["C"]) & (f == f.rolling(21, center=True, min_periods=1).max())
               & (df.time > df.time.iat[-1] - pd.Timedelta(days=days))]
    peaks = peaks[(peaks.time.diff().fillna(pd.Timedelta("1D")) > pd.Timedelta("10min")) & (peaks.index >= 5)]
    if peaks.empty:
        return pd.DataFrame(columns=["time", "Class", "Flux", "Onboard AI", "Priority"])
    major, _ = classify_windows(model, [f.values[i - 5:i] for i in peaks.index])
    return pd.DataFrame({
        "time": peaks.time, "Class": peaks.flux.map(classify_flux), "Flux": peaks.flux,
        "Onboard AI": np.where(major, AI_LABELS[1], AI_LABELS[0]),
        "Priority": np.where(major | (peaks.flux >= FLOOR["M"]), "HIGH", "ROUTINE"),
    })


def find_pass(start_s, step):
    """First time, searching up to 48 h from start_s, that Adelaide can see the satellite."""
    times = start_s + step * np.arange(48 * 3600 // abs(step))
    visible = np.flatnonzero(adelaide_look(times)[0] >= MIN_ELEV_DEG)
    return float(times[visible[0]]) if visible.size else None


@st.fragment
def flux_chart(df, height=350):
    head, control = st.columns([1.45, 1.0], vertical_alignment="center")
    with control:
        label = st.segmented_control("Time Window", list(WINDOWS), default="6 Hour", key="flux_time_window",
                                     label_visibility="collapsed") or "6 Hour"
    with head:
        section(f"X-Ray Flux Trace (0.1–0.8 nm, {label})", "margin-top:4px;")

    hours, step = WINDOWS[label]
    recent = df[df.time > df.time.iat[-1] - pd.Timedelta(hours=hours)]
    plot = recent.set_index("time").flux.resample(f"{step}min").max().dropna().rename_axis("UTC").reset_index(name="Flux")
    plot["Time"] = plot.UTC.dt.strftime("%d %b %H:%M")
    plot["Value"] = plot.Flux.map("{:.1e} W/m²".format)
    plot["Class"] = plot.Flux.map(classify_flux)
    now_t, now_f = df.time.iat[-1], float(df.flux.iat[-1])
    colour = "#ff6b6b" if ss.get("inject_flare_toggle", False) else "#f5b545"
    # zoom the log axis to what is happening, so the line is easy to follow
    low = 1e-8 if plot.Flux.min() < 1e-7 else 1e-7
    high = 1e-3 if plot.Flux.max() >= 3e-5 else 1e-4

    ink = dict(domain=False, labelColor="#9ba3b2", titleColor="#9ba3b2")
    x = alt.X("UTC:T", title="Time (UTC)", scale=alt.Scale(type="utc"), axis=alt.Axis(
        format="%H:%M" if label == "6 Hour" else "%d %b", tickCount=6, grid=False, labelPadding=8, **ink))
    y = alt.Y("Flux:Q", scale=alt.Scale(type="log", domain=[low, high]), axis=alt.Axis(
        values=[10.0**e for e in range(round(math.log10(low)), round(math.log10(high)) + 1)], title="X-ray flux (W/m²)",
        labelExpr="'10' + ['⁻⁸','⁻⁷','⁻⁶','⁻⁵','⁻⁴','⁻³'][round(log(datum.value) / LN10) + 8]", grid=False, **ink))
    bands = pd.DataFrame(
        [(low, 1e-6, "B  QUIET", "#6b9ac4"), (1e-6, 1e-5, "C  MODERATE", "#7fb08a"),
         (1e-5, 1e-4, "M  STRONG", "#e0a24a"), (1e-4, 1e-3, "X  EXTREME", "#e06a6a")],
        columns=["bottom", "top", "Label", "Color"])
    band = alt.Chart(bands[bands.bottom < high]).encode(color=alt.Color("Color:N", scale=None))
    hover = alt.selection_point(encodings=["x"], nearest=True, on="pointerover", empty=False)
    marker = alt.Chart(pd.DataFrame({"UTC": [now_t], "Flux": [now_f], "Label": [f"NOW {classify_flux(now_f)}"]}))
    fade = alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0, stops=[
        alt.GradientStop(color=colour + "00", offset=0), alt.GradientStop(color=colour + "66", offset=1)])
    chart = alt.layer(
        band.mark_rect(opacity=0.09).encode(y="bottom:Q", y2="top:Q"),
        band.mark_text(align="left", baseline="top", dx=8, dy=5, fontSize=11, fontWeight="bold", font="monospace",
                       opacity=0.85).encode(x=alt.value(0), y="top:Q", text="Label:N"),
        alt.Chart(plot).mark_area(color=fade, line={"color": colour, "strokeWidth": 2.2}).encode(x=x, y=y, y2=alt.datum(low)),
        alt.Chart(plot).mark_rule(color="#cbd3e0").encode(  # hover or tap to read any point
            x="UTC:T", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("Time:N", title="UTC"), alt.Tooltip("Class:N"), alt.Tooltip("Value:N", title="Flux")],
        ).add_params(hover),
        marker.mark_point(size=340, filled=True, color=colour, opacity=0.25).encode(x="UTC:T", y="Flux:Q"),
        marker.mark_point(size=90, filled=True, color=colour, stroke="#fff", strokeWidth=1.5, opacity=1).encode(x="UTC:T", y="Flux:Q"),
        marker.mark_text(align="right", dx=-2, dy=-18, fontSize=12, fontWeight="bold", font="monospace",
                         color="#fff").encode(x="UTC:T", y="Flux:Q", text="Label:N"),
    ).properties(height=height + 10, background="#12151d", padding={"left": 8, "right": 14, "top": 10, "bottom": 6}
                 ).configure_view(strokeWidth=0)
    st.altair_chart(chart, use_container_width=True, theme=None)


def status_panel(data, events, flux, sampled, ai_state, conf, priority, reason):
    flare_class = classify_flux(flux)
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
        st.metric("24 h peak", classify_flux(peak.flux), f"{peak.time:%H:%M} UTC", delta_color="off")
    with c, card("count"):
        st.metric("High-priority flares", int((events.Priority == "HIGH").sum()), "last 3 days", delta_color="off")


def events_table(events, sampled, t):
    """Draws the ground station table and returns each event's downlink status."""
    # 3. The processed downlink product
    with card("table"):
        section("Flare data at the ground station, last 3 days")
        received_until = max(find_pass(t, -60) or 0, ss.sim_pass_at)
        status = events.time.map(lambda x: "In progress" if x > sampled - pd.Timedelta("10min")
                                 else "Received" if x.timestamp() <= received_until else "Awaiting pass")
        table = pd.DataFrame({
            "Peak (UTC)": events.time.map(lambda x: f"{x:%d %b %H:%M}"),
            "Class": events.Class,
            "Priority": events.Priority.map({"HIGH": "HIGH", "ROUTINE": "Routine"}),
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
    return status


def detail_tabs(data, status, t, flux, sampled, ai_state, priority):
    flare_class, high = classify_flux(flux), priority == "HIGH"
    elev, slant = adelaide_look(t)
    in_aos = elev >= MIN_ELEV_DEG
    # 4. Everything else, one click away
    orbit_tab, link_tab, health_tab = st.tabs(["Orbit", "Ground station link", "Spacecraft health"])
    with link_tab:
        passes = next_passes(t)
        later = [item for item in passes if item[0] > t]
        next_text = "In progress" if in_aos else f"{pd.to_datetime(later[0][0], unit='s'):%d %b %H:%M}" if later else "None in 4 days"
        waiting = int((status == "Awaiting pass").sum())
        with card("link"):
            strip([
                ("Adelaide pass", f"{'AOS' if in_aos else 'LOS'} // EL {elev:+.1f}° ({slant:,.0f} km)", "st-nom" if in_aos else ""),
                ("Next pass (UTC)", next_text, ""),
                ("Flares awaiting downlink", waiting, "st-warn" if waiting else "st-nom"),
            ])
        with card("passes"):
            section("Upcoming Adelaide passes")
            utc = lambda seconds: pd.Timestamp(seconds, unit="s", tz="UTC")
            st.dataframe(pd.DataFrame([{
                "AOS (UTC)": f"{utc(rise):%d %b %H:%M:%S}", "LOS (UTC)": f"{utc(fall):%H:%M:%S}",
                "Adelaide time": f"{utc(rise).tz_convert('Australia/Adelaide'):%a %H:%M}",
                "Peak elevation": f"{top:.0f}°", "Minutes": f"{(fall - rise) / 60:.1f}",
            } for rise, fall, top in passes]), use_container_width=True, hide_index=True)
        packet = dict(mission_id="SOLARIA-3U", sample_utc=f"{sampled:%Y-%m-%dT%H:%MZ}", flare_class=flare_class,
                      flux_w_m2=f"{flux:.3e}", onboard_ai=ai_state, priority=priority)
        raw = data.tail(360)[["time", "flux"]].to_json(orient="records", date_format="iso")
        rows = "".join(f'<div class="pkt-row"><span class="pkt-k">{k}</span><span class="pkt-v">{v}</span></div>' for k, v in packet.items())
        with card("packet"):
            section(f"Latest downlink packet: {len(json.dumps(packet))} B (raw 6 h buffer: {len(raw):,} B)")
            html(f'<div class="pkt-box"><div>{rows}</div></div>')
    with health_tab:
        busy = inject_flare and high
        load = "st-warn" if busy else "st-nom"
        eclipse = bool(orbit(t)[1])
        with card("health"):
            st.caption("Simulated values. Solar power drops to zero while the satellite is in Earth's shadow.")
            strip([
                ("Batt V", "7.94 V" if busy else "8.22 V", load),
                ("Batt SoC", "89%" if busy else "94%", "st-nom"),
                ("Solar", "0.0 W" if eclipse else "11.4 W", "st-warn" if eclipse else ""),
                ("OBC Temp", "31.2 °C" if busy else "24.6 °C", ""),
                ("Payload Temp", "23.4 °C" if busy else "19.1 °C", ""),
                ("CPU", "68% (AI+TX)" if busy else "14% (IDLE)", load),
                ("Storage", "1.83 / 2.00 GB" if busy else "1.84 / 2.00 GB", ""),
            ])
    with orbit_tab:
        with card("orbit"):
            section("Ground track and globe")
            config = dict(map_data(t), re=R_EARTH_KM, a=SMA_KM, minEl=MIN_ELEV_DEG, gsLat=GS_LAT, gsLon=GS_LON,
                          alert=high, forceDl=t - ss.sim_pass_at < 60)
            components.html(ASSETS["geo.html"].replace("__CONFIG__", json.dumps(config)), height=640)


@st.fragment(run_every="60s")
def mission_console():
    t = time.time()
    try:
        data = fetch_goes()
    except Exception as err:  # keep the page up if NOAA is down
        st.error(f"GOES-R feed unavailable, retrying in 60 s. ({err})")
        return
    if inject_flare:
        data = inject_ramp(data, preset)

    flux, sampled = float(data.flux.iat[-1]), data.time.iat[-1]
    majors, confidences = classify_windows(model, [data.flux.values[-5:]])
    ai_state = AI_LABELS[int(majors[0])]
    priority, reason = verdict(flux, majors[0])
    events = flare_events(data, model)

    status_panel(data, events, flux, sampled, ai_state, confidences[0], priority, reason)
    with card("chart"):
        flux_chart(data)
    status = events_table(events, sampled, t)
    detail_tabs(data, status, t, flux, sampled, ai_state, priority)


@st.fragment(run_every="60s")
def sun_status():
    """Header widget: how lively the Sun is, and a countdown to the next Adelaide pass."""
    t = time.time()
    try:
        data = fetch_goes()
    except Exception:
        return  # the main panel already reports a feed outage
    if ss.get("inject_flare_toggle"):
        data = inject_ramp(data, ss.get("sim_flare_preset", "X4.2"))
    contact = bool(t - ss.sim_pass_at < 60 or adelaide_look(t)[0] >= MIN_ELEV_DEG)
    target = 0 if contact else find_pass(t - t % 10, 10) or 0
    config = dict(level=classify_flux(float(data.flux.iat[-1])), target=target, contact=contact)
    components.html(ASSETS["sun.html"].replace("__CONFIG__", json.dumps(config)), height=94)


def announce_flare():
    if ss.inject_flare_toggle:
        st.toast(f"{ss.get('sim_flare_preset', 'X4.2')} flare injected. Watch the headline and graph.")


def simulate_pass():
    ss.update(sim_pass_at=time.time())
    st.toast("Adelaide pass: flare results received.")


def picture_tag(name, css="w-img"):
    """An image from the guide_images folder (.svg preferred over .png), or nothing if neither is there."""
    folder = Path(__file__).parent / "guide_images"
    path = next((f for f in (folder / f"{name}.svg", folder / f"{name}.png") if f.exists()), None)
    if path is None:
        return ""
    kind = "svg+xml" if path.suffix == ".svg" else "png"
    tag = f'<img class="{css}" src="data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}">'
    if css != "w-img":
        return tag
    return f'<div class="w-scroll">{tag}</div><div class="w-hint">Swipe the picture sideways to see all of it</div>'


def tiles(items):
    return '<div class="w-grid">' + "".join(f'<div class="w-card"><b>{a}</b><span>{b}</span></div>' for a, b in items) + "</div>"


WELCOME_STEPS = [  # (title, picture, text). other names are PNG files in the guide_images folder
    ("Watching the Sun for flares", "mission",
     "Solar flares are bursts of energy from the Sun that can disrupt radio, GPS and satellites. <b>SOLARIA-3U</b>, a concept "
     "satellite about the size of a loaf of bread, spots them, rates them and sends the results to the ground."),
    ("How it works", tiles([
        ("1. Capture", "X-ray energy from the Sun is measured."),
        ("2. Classify", "The flux level and an onboard AI rate it High priority or Routine."),
        ("3. Downlink", "Results wait on board until the satellite passes over a ground station."),
        ("4. Read", "The ground station shows them, ready to understand."),
    ]), "X-ray readings are real NOAA GOES data. The satellite, orbit, downlink and health values are simulated."),
    ("The headline", "headline",
     "Look here first. The big code is how strong the Sun's X-rays are right now, from <b>B</b> (weakest) through <b>C</b> "
     "and <b>M</b> to <b>X</b> (strongest). Beside it is the verdict: <b>Routine</b> or <b>High priority</b>."),
    ("The X-ray graph", "graph",
     "X-ray strength over time. Spikes are usually flares. The coloured bands show the flare classes: <b>B</b>, <b>C</b>, <b>M</b> and <b>X</b>. This one is live, so try the buttons."),
    ("The flare list", "flare_list",
     "Each flare of C class or stronger from the last 3 days, what the onboard AI made of it and whether it has reached the ground."),
    ("Orbit and extras", "orbit",
     "The <b>red dot</b> is the satellite, <b>blue</b> is where it has been, <b>yellow</b> is where it is going and the white "
     "diamond is the ground station. Click any <b>i</b> icon for a plain explanation, or open <b>Demo controls</b> to add a pretend flare."),
]


def open_dashboard():
    ss.update(entered=True, step=0)


def mission_brief():
    """First screen: the logo and what the mission is for."""
    _, middle, _ = st.columns([1, 4, 1])
    with middle, st.container(key="welcome_page"):
        html(f'<div class="welcome">{picture_tag("logo", "w-logo")}'
             '<div class="w-title">Mission brief</div>'
             '<p>SOLARIA-3U is a space-weather CubeSat mission concept designed to detect and classify severe solar flares '
             'autonomously in orbit, helping deliver faster warnings before geomagnetic disturbances disrupt satellites, '
             'communications, and power grids.</p>'
             '<p>Instead of streaming heavy raw sensor data continuously, it uses lightweight onboard intelligence to filter '
             'incoming solar activity, prioritize critical alerts, and compress telemetry for efficient downlink during brief '
             'ground contact windows.</p></div>')
        skip_col, next_col = st.container(key="nav").columns(2)
        skip_col.button("Skip to dashboard", key="brief_skip", use_container_width=True, on_click=open_dashboard)
        next_col.button("Welcome guide", key="brief_next", use_container_width=True, on_click=lambda: ss.update(briefed=True))


def welcome():
    step, last = ss.step, len(WELCOME_STEPS) - 1
    title, picture, text = WELCOME_STEPS[step]
    live = None
    if picture == "graph":
        try:
            live = fetch_goes()
        except Exception:
            pass  # feed down: fall back to the screenshot
    if live is None and not picture.startswith("<"):
        picture = picture_tag(picture, "w-art" if picture == "mission" else "w-img")
    dots = "".join("<b>●</b>" if i == step else "●" for i in range(last + 1))
    _, middle, _ = st.columns([1, 14, 1])
    with middle, st.container(key="welcome_page"):
        head = f'<div class="w-eyebrow">SOLARIA-3U welcome guide, {step + 1} of {last + 1}</div><div class="w-title">{title}</div>'
        foot = f'<p>{text}</p><div class="w-dots">{dots}</div>'
        if live is None:
            html(f'<div class="welcome">{head}{picture}{foot}</div>')
        else:  # the real graph: bigger and sharper than a screenshot
            html(f'<div class="welcome">{head}</div>')
            flux_chart(live, height=440)
            html(f'<div class="welcome">{foot}</div>')
        _, back_col, skip_col, next_col, _ = st.container(key="nav").columns([1, 2, 2, 2, 1])
        back_col.button("Back", key="back", use_container_width=True, 
                        on_click=lambda: ss.update(step=step - 1) if step else ss.update(briefed=False))
        skip_col.button("Skip to dashboard", key="skip", use_container_width=True, on_click=open_dashboard)
        if step < last:
            next_col.button("Next", key="next", use_container_width=True, on_click=lambda: ss.update(step=step + 1))
        else:
            next_col.button("Start", key="start", use_container_width=True, on_click=open_dashboard)


# ---------- Page styling, clock and globe (CSS / HTML / JavaScript) ----------
ASSETS = {
"style.css": r"""
@import url("https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap");
:root { --mono: "JetBrains Mono", Consolas, monospace; }
*, *::before, *::after { box-sizing: border-box; }
.stApp { background: #0d0e11; color: #d8dce3; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; font-size: 15px; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3rem; padding-bottom: 2.2rem; max-width: 1480px; }
[data-stale="true"] { opacity: 1 !important; transition: none !important; }
div[data-testid="stVerticalBlock"] { gap: 1rem; }
div[data-testid="stMarkdownContainer"], div[data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0 !important; }
.title { font: 700 1.34rem/1.25 var(--mono); color: #f0f3f8; letter-spacing: .03em; }
.subtitle { font: .83rem var(--mono); color: #9ba3b2; margin-top: 5px; }

/* Controls */
div[data-testid="stToggle"], div[data-testid="stButton"] *, div[data-testid="stSegmentedControl"] label { user-select: none !important; }
div[data-testid="stButton"] button { position: relative; z-index: 5; border: 1px solid #323743; background: #171b23; color: #f0f3f8; font: 600 .88rem var(--mono); height: 46px; }
div[data-testid="stButton"] button:hover { border-color: #6b9ac4; background: #1f2530; }
div[data-testid="stSegmentedControl"] > div { background: #131519 !important; border: 1px solid #262a33 !important; border-radius: 3px !important; padding: 2px !important; }
div[data-testid="stSegmentedControl"] label { color: #b5bece !important; font: .8rem var(--mono) !important; }
div[data-testid="stSegmentedControl"] label[data-selected="true"] { background: #202836 !important; color: #f0f3f8 !important; }
div[data-testid="stDataFrame"], div[data-testid="stDataFrame"] > div { background: #131519 !important; border-color: #262a33 !important; }
div:is([data-testid="stSelectbox"], [data-testid="stToggle"]) label p { font: .8rem var(--mono) !important; color: #aab2c0 !important; }

/* Metrics */
div[data-testid="stMetric"] { background: #131519; border: 1px solid #262a33; border-radius: 3px; padding: 14px 16px; }
div[data-testid="stMetricLabel"] p { color: #8c93a2 !important; font: .78rem var(--mono) !important; text-transform: uppercase; letter-spacing: .05em; }
div[data-testid="stMetricValue"] { color: #f0f3f8 !important; font: 600 1.62rem var(--mono) !important; font-variant-numeric: tabular-nums; }
div[data-testid="stMetricDelta"] svg { display: none; }
div[data-testid="stMetricDelta"] div { color: #9ba3b2 !important; font: .8rem var(--mono) !important; }

/* Section headers */
.ops-section-hdr { font: 600 .8rem var(--mono); color: #9ba3b2; text-transform: uppercase; letter-spacing: .08em; border-bottom: 1px solid #242832; padding-bottom: 6px; margin: 14px 0 8px; }

/* Status strips */
.strip-3, .strip-7 { display: grid; border: 1px solid #262a33; background: #131519; border-radius: 3px; margin-bottom: 8px; }
.strip-3 { grid-template-columns: repeat(3, 1fr); }
.strip-7 { grid-template-columns: repeat(7, 1fr); }
.cell { padding: 11px 14px; border-right: 1px solid #232730; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.cell:last-child { border-right: none; }
.cell-k { color: #969dab; font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; }
.cell-v { color: #eef2f7; font-size: .94rem; font-weight: 600; margin-top: 4px; }
.st-nom { color: #7fb08a; } .st-warn { color: #d4a054; }

/* Downlink packet */
.pkt-box { background: #131519; border: 1px solid #262a33; border-radius: 3px; padding: 13px 16px; display: flex; flex-direction: column; justify-content: space-between; }
.pkt-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.pkt-row { padding: 6px 0; border-bottom: 1px solid #1c2028; font-size: .85rem; }
.pkt-row:last-child { border-bottom: none; }
.pkt-k { color: #9ba3b2; }
.pkt-v { font-family: var(--mono); color: #eef2f7; font-weight: 500; text-align: right; }

@media (max-width: 768px) {
  .block-container { padding: 3rem .75rem 2.2rem; }
  div[data-testid="stMetric"] { padding: 11px 12px; }
  div[data-testid="stMetricValue"] { font-size: 1.32rem !important; }
  .strip-3 { grid-template-columns: 1fr; }
  .strip-3 .cell { border-right: none; border-bottom: 1px solid #232730; }
  .strip-3 .cell:last-child { border-bottom: none; }
  .strip-7 { grid-template-columns: repeat(2, 1fr); }
  .strip-7 .cell { border-bottom: 1px solid #232730; }
  .strip-7 .cell:nth-child(even) { border-right: none; }
  .strip-7 .cell:last-child { grid-column: 1 / -1; border-bottom: none; }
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
.w-logo { display: block; width: 210px; max-width: 60%; margin: 0 auto 16px !important; }
.st-key-welcome_page [data-testid="stElementContainer"], .st-key-welcome_page [data-testid="stMarkdownContainer"] { width: 100% !important; }
.welcome { width: 100%; text-align: center; padding-top: 1vh; }
.welcome p { font-size: 1.02rem; line-height: 1.65; color: #cbd3e0; max-width: 620px; margin: 16px auto !important; }
.welcome b { color: #f2f5fa; }
.w-eyebrow { font: 600 .76rem var(--mono); letter-spacing: .12em; text-transform: uppercase; color: #9bc5ea; }
.w-title { font: 700 1.8rem/1.25 var(--mono); color: #f0f3f8; margin: 8px 0 18px; }
.w-art { display: block; width: 100%; max-width: 920px; margin: 0 auto !important; }
.w-img { display: block; width: 100%; margin: 0 auto !important; border: 1px solid #262a33; border-radius: 12px; }
.w-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; max-width: 760px; margin: 0 auto; }
.w-card { background: #131519; border: 1px solid #262a33; border-radius: 12px; padding: 18px 16px; }
.w-card b { display: block; font: 600 .98rem var(--mono); margin-bottom: 6px; }
.w-card span { font-size: .9rem; line-height: 1.55; color: #aab2c0; }
.w-dots { margin-bottom: 6px; letter-spacing: 8px; color: #3a4252; }
.welcome .w-dots b { color: #9bc5ea; }
div[data-testid="stButton"] button:disabled { opacity: .35; }
@media (max-width: 600px) { .w-grid { grid-template-columns: 1fr; } }
.st-key-show_welcome button { height: 42px !important; min-height: 42px !important; font-size: .8rem !important; }

/* Phones */
.ops-section-hdr { padding-right: 32px; }
div[data-testid="stExpander"] summary { padding-right: 40px; }
.w-scroll { overflow-x: auto; }
.w-hint { display: none; }
@media (max-width: 640px) {
  div[data-testid="stVerticalBlock"] { gap: .75rem; }
  .st-key-card_clock iframe { height: 64px !important; }
  .st-key-card_clock div:has(iframe) { height: auto !important; min-height: 0 !important; }
  .title { font-size: 1.1rem; }
  .hero { padding: 14px 16px; gap: 6px 20px; }
  .hero-class { font-size: 2.6rem; }
  .hero-flag { font-size: 1.15rem; }
  div[data-testid="stHorizontalBlock"]:has(.st-key-card_flux), .st-key-nav div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 6px !important; }
  div[data-testid="stHorizontalBlock"]:has(.st-key-card_flux) > div[data-testid="stColumn"], .st-key-nav div[data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
  .st-key-nav div[data-testid="stColumn"]:not(:has(button)) { display: none; }
  div[data-testid="stMetric"] { padding: 8px; height: 100%; }
  div[data-testid="stMetricValue"] { font-size: 1.05rem !important; }
  div[data-testid="stMetricLabel"] { padding-right: 16px; }
  div[data-testid="stMetricLabel"] p { font-size: .64rem !important; white-space: normal !important; letter-spacing: 0; }
  div[data-testid="stMetricDelta"] div { font-size: .62rem !important; white-space: normal !important; }
  button[data-baseweb="tab"] p { font-size: .8rem !important; }
  div[data-testid="stButton"] button p { font-size: .8rem; }
  [data-testid="stPopoverBody"] { max-width: 90vw; }
  .w-title { font-size: 1.35rem; }
  .welcome p { font-size: .95rem; }
  .w-scroll .w-img { width: 850px !important; max-width: none !important; }
  .w-hint { display: block; margin-top: 4px; font-size: .75rem; color: #8c93a2; }
}

/* Header logo */
.brand { display: flex; align-items: center; gap: 14px; }
.brand-logo { flex: none; width: 76px; height: 76px; }
@media (max-width: 640px) { .brand-logo { width: 54px; height: 54px; } }
/* keep the chart's hover toolbar clear of the info icon */
[class*="st-key-card_"] [data-testid="stElementToolbar"] { right: 30px !important; }

/* Sleek finish */
:root { --accent: #f0a629; --line: #262c38; --panel: linear-gradient(135deg, #171b24, #10131a); --head: "Space Grotesk", var(--mono); }
.stApp { background: radial-gradient(900px 420px at 8% -6%, rgba(240,166,41,.11), transparent 62%), radial-gradient(900px 520px at 96% -4%, rgba(86,140,200,.11), transparent 62%), #0b0d12; }
.title, .w-title, .hero-flag { font-family: var(--head) !important; }
.brand-logo { filter: drop-shadow(0 0 12px rgba(240,166,41,.35)); transition: transform .9s ease; }
.brand-logo:hover { transform: rotate(360deg); }
.hero { border-radius: 14px; background: linear-gradient(90deg, rgba(127,176,138,.16), #12151c 55%); }
.hero.hi { background: linear-gradient(90deg, rgba(217,107,107,.3), #171216 60%); animation: alert 1.4s ease-in-out infinite; }
@keyframes alert { 50% { box-shadow: 0 0 22px rgba(217,107,107,.5); } }
div[data-testid="stMetric"], .strip-3, .strip-7, .pkt-box { border-radius: 14px; border-color: var(--line); background: var(--panel); }
div[data-testid="stMetric"] { transition: transform .2s ease, border-color .2s ease; }
div[data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: var(--accent); }
div[data-testid="stExpander"] details { border-radius: 14px; border-color: var(--line); background: var(--panel); }
.ops-section-hdr { border-bottom: none; color: #cbd3e0; }
.ops-section-hdr::before { content: ""; display: inline-block; width: 4px; height: 13px; margin-right: 10px; border-radius: 4px; background: var(--accent); vertical-align: -2px; }
div[data-testid="stButton"] button { border-radius: 999px; }
div[data-testid="stButton"] button:hover { border-color: var(--accent); color: var(--accent); }
button[data-testid="stBaseButton-segmented_controlActive"] { color: var(--accent) !important; border-color: var(--accent) !important; background: rgba(240,166,41,.12) !important; }
div[data-baseweb="tab-highlight"] { background: var(--accent) !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--accent) !important; }
div[data-testid="stVegaLiteChart"], div[data-testid="stArrowVegaLiteChart"], div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
@media (prefers-reduced-motion: reduce) { .hero.hi { animation: none; } .brand-logo:hover { transform: none; } }

/* Even spacing; the map frame hugs its content (these heights are a fallback for the script in it) */
.ops-section-hdr { margin-top: 8px; }
.st-key-card_orbit div:has(iframe) { height: auto !important; min-height: 0 !important; }
.st-key-card_orbit iframe { height: calc(min(410px, (100vw - 170px) * .32) + 108px); }
@media (max-width: 959px) { .st-key-card_orbit iframe { height: 690px; } }
@media (max-width: 640px) { .st-key-card_orbit iframe { height: 610px; } }
""",
"sun.html": r"""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  body { margin:0; }
  #box { box-sizing:border-box; height:92px; display:flex; align-items:center; gap:14px; padding:8px 34px 8px 10px; border:1px solid #262c38; border-radius:14px; background:linear-gradient(135deg,#171b24,#10131a); font-family:'JetBrains Mono',Consolas,monospace; color:#e2e6ee; overflow:hidden; }
  #sun { flex:none; width:68px; height:68px; padding:0; border:0; background:none; cursor:pointer; }
  .fill { fill:var(--c); } .rays { stroke:var(--c); transform-origin:34px 34px; animation:spin 30s linear infinite; }
  .halo { fill:var(--c); opacity:.22; transform-origin:34px 34px; animation:pulse var(--s) ease-in-out infinite; }
  @keyframes pulse { 50% { transform:scale(1.18); opacity:.42; } }
  @keyframes spin { to { transform:rotate(360deg); } }
  @media (prefers-reduced-motion:reduce) { * { animation:none !important; } }
  .mid { flex:1; min-width:0; } .k { font-size:10px; letter-spacing:.08em; color:#8c93a2; }
  #mood { margin:3px 0 7px; font-size:14px; font-weight:700; color:var(--c); }
  .meter { display:flex; gap:4px; } .meter span { flex:1; max-width:34px; padding:2px 0; border-radius:4px; background:#222836; color:#6f7888; font-size:10px; text-align:center; }
  .meter span.on { background:var(--c); color:#10131a; font-weight:700; }
  #fact { display:none; font-size:11px; line-height:1.35; color:#cbd3e0; }
  .pass { flex:none; padding-left:14px; border-left:1px solid #262c38; text-align:right; } #cd { margin:3px 0; font-size:20px; font-weight:700; } #at { font-size:10px; color:#8c93a2; }
  @media (max-width:420px) { #box { gap:8px; padding-left:6px; } #sun { width:48px; height:48px; } #mood { font-size:11px; } #cd { font-size:14px; } .pass { padding-left:8px; } .k { font-size:8px; letter-spacing:0; } }
</style>
<div id="box">
  <button id="sun" title="Click me for a space fact" aria-label="Show a space fact">
    <svg viewBox="0 0 68 68" width="100%" height="100%">
      <circle class="halo" cx="34" cy="34" r="25"/>
      <path class="rays" stroke-width="3" stroke-linecap="round" d="M34 3v7M34 58v7M3 34h7M58 34h7M12 12l5 5M51 51l5 5M12 56l5-5M51 17l5-5"/>
      <circle class="fill" cx="34" cy="34" r="18"/>
    </svg>
  </button>
  <div class="mid">
    <div id="live"><div class="k">THE SUN RIGHT NOW</div><div id="mood"></div><div class="meter"><span>B</span><span>C</span><span>M</span><span>X</span></div></div>
    <div id="fact"></div>
  </div>
  <div class="pass"><div class="k">NEXT ADELAIDE PASS</div><div id="cd">--</div><div id="at"></div></div>
</div>
<script>
  const C = __CONFIG__, el = id => document.getElementById(id);
  const [colour, mood, speed] = { B:['#f5c542','Calm',4], C:['#f59a3c','Active',2.6], M:['#f06a4a','Strong flare',1.4], X:['#e8484f','Extreme flare',0.8] }[C.level[0]];
  document.documentElement.style.setProperty('--c', colour);
  document.documentElement.style.setProperty('--s', speed + 's');
  el('mood').textContent = mood + ' · ' + C.level;
  document.querySelectorAll('.meter span').forEach(x => x.classList.toggle('on', x.textContent === C.level[0]));

  const FACTS = ['A flare’s X-rays reach Earth in about 8 minutes.', 'Each flare class is 10 times stronger than the one before.',
    'SOLARIA-3U would circle Earth about every 96 minutes.', 'The Sun gets busier and quieter in a cycle of about 11 years.',
    'A 3U CubeSat is about 10 × 10 × 34 cm.', 'In 1859, astronomer Richard Carrington saw a huge flare as a bright flash.'];
  let next = Math.floor(Math.random() * FACTS.length), timer;
  el('sun').onclick = () => {
    el('fact').textContent = FACTS[next++ % FACTS.length];
    el('fact').style.display = 'block'; el('live').style.display = 'none';
    clearTimeout(timer);
    timer = setTimeout(() => { el('fact').style.display = 'none'; el('live').style.display = 'block'; }, 6000);
  };

  function tick() {
    const left = Math.round(C.target - Date.now() / 1000);
    if (C.contact || (C.target && left <= 0)) {
      el('cd').textContent = 'IN CONTACT'; el('cd').style.color = '#7fb08a'; el('at').textContent = 'receiving data';
    } else if (C.target) {
      el('cd').textContent = [left / 3600, left % 3600 / 60, left % 60].map(v => String(Math.floor(v)).padStart(2, '0')).join(':');
      el('at').textContent = 'at ' + new Date(C.target * 1000).toISOString().slice(11, 16) + ' UTC';
    }
  }
  tick();
  setInterval(tick, 1000);
</script>
""",
"clock.html": r"""
<style>
  body { margin:0; }
  #box { box-sizing:border-box; width:100%; height:92px; background:linear-gradient(135deg,#171b24,#10131a); border:1px solid #262c38; border-radius:14px; padding:12px 36px 12px 18px; font-family:'JetBrains Mono',Consolas,monospace; display:flex; justify-content:space-between; align-items:center; color:#d8dce3; font-variant-numeric:tabular-nums; user-select:none; }
  .k { color:#969dab; font-size:11px; letter-spacing:.06em; }
  @media (max-height:70px) { #box { height:62px; padding-top:5px; padding-bottom:5px; } #utc { font-size:13px !important; margin-top:1px !important; } #adl { font-size:11px !important; margin-top:1px !important; } #cd { font-size:14px !important; } }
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
  #bar { box-sizing:border-box; width:100%; background:#0d1218; border:1px solid #262a33; border-radius:14px; padding:10px 12px; font-family:'JetBrains Mono',Consolas,monospace; color:#cfd4dc; }
  #hdr { display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px; font-size:11.5px; padding-bottom:8px; margin-bottom:10px; border-bottom:1px solid #1e242e; font-variant-numeric:tabular-nums; }
  #split { display:flex; gap:14px; align-items:center; }
  canvas { display:block; border:1px solid #1d242e; border-radius:10px; }
  #legend { display:flex; flex-wrap:wrap; justify-content:center; gap:4px 18px; margin-top:9px; font-size:11px; color:#aab2c0; }
  #legend i { display:inline-block; width:16px; height:3px; margin-right:6px; vertical-align:middle; }
</style>
<div id="bar">
  <div id="hdr"><span id="sub">SOLARIA-3U</span><span id="pass">RSOC ADL</span></div>
  <div id="split"><canvas id="map"></canvas><canvas id="globe"></canvas></div>
  <div id="legend">
    <span><i style="background:#ff4d4d;width:9px;height:9px;border-radius:50%"></i>Satellite</span>
    <span><i style="background:repeating-linear-gradient(90deg,#78cdeb 0 4px,transparent 4px 7px)"></i>Past orbit</span>
    <span><i style="background:#ffd652"></i>Next orbit</span>
    <span><i style="background:#eceff4;width:8px;height:8px;transform:rotate(45deg)"></i>Adelaide</span>
    <span><i style="background:#ffc53d;width:9px;height:9px;border-radius:50%"></i>Sun overhead</span>
    <span><i style="background:#050a12;border:1px solid #3a4558;width:12px;height:9px"></i>Night</span>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/topojson-client@3.1.0/dist/topojson-client.min.js"></script>
<script>
const C = __CONFIG__;
const RAD = Math.PI / 180, period = C.period;
const BEHIND = 'rgba(120,205,235,0.76)', AHEAD = C.alert ? 'rgba(255,95,95,0.9)' : 'rgba(255,214,82,0.9)';
const map = document.getElementById('map'), globe = document.getElementById('globe');
const m = map.getContext('2d'), g = globe.getContext('2d');
let W, H, GW, GH, rings = [];

// Satellite state at a moment, interpolated between the 30 s samples calculated in Python
function at(time) {
  const f = Math.min(Math.max((time - C.start) / C.step, 0), C.lat.length - 1.001), i = Math.floor(f), w = f - i;
  const mix = list => list[i] + (list[i + 1] - list[i]) * w;
  const turn = ((C.lon[i + 1] - C.lon[i] + 540) % 360) - 180;
  return { lat: mix(C.lat), lon: ((C.lon[i] + turn * w + 540) % 360) - 180, alt: mix(C.alt), el: mix(C.el), slant: mix(C.range), eclipse: C.eclipse[i] };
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
  for (let dt = from; dt <= to; dt += 30) pts.push(point(at(now + dt)));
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

function graticule(ctx, point) {
  const line = pts => { path(ctx, pts, 1e6); stroke(ctx, 'rgba(160,190,220,0.10)', 1); };
  for (let lon = -180; lon < 180; lon += 30) line(Array.from({ length: 37 }, (_, i) => point(i * 5 - 90, lon)));
  for (let lat = -60; lat <= 60; lat += 30) line(Array.from({ length: 73 }, (_, i) => point(lat, i * 5 - 180)));
}
function label(ctx, text, x, y) {
  ctx.font = "600 11px 'JetBrains Mono',Consolas,monospace";
  const width = ctx.measureText(text).width;
  if (x + width > (ctx === m ? W : GW) - 4) x -= width + 22;
  ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(5,10,18,0.9)'; ctx.strokeText(text, x, y);
  ctx.fillStyle = '#eef2f8'; ctx.fillText(text, x, y);
}

function draw() {
  const now = Date.now() / 1000, cur = at(now);
  const s = { lat: C.sunLat, lon: ((C.sunLon - (now - C.start) / 240) % 360 + 540) % 360 - 180 };  // Earth turns 1° every 4 min
  // flat map: sea, grid, land, night, orbit, markers
  const sea = m.createLinearGradient(0, 0, 0, H);
  sea.addColorStop(0, '#112844'); sea.addColorStop(1, '#0b1a30');
  m.fillStyle = sea; m.fillRect(0, 0, W, H);
  graticule(m, (lat, lon) => [X(lon), Y(lat)]);
  for (const ring of rings) {
    for (const shift of ring.some(p => Math.abs(p[0]) > 180) ? [-360, 0, 360] : [0]) {
      path(m, ring.map(([lon, lat]) => [X(lon + shift), Y(lat)]), W * 0.5);
      m.fillStyle = '#35584f'; m.fill(); stroke(m, 'rgba(180,215,200,0.35)', 0.8);
    }
  }
  const tan = Math.tan((s.lat || 0.01) * RAD), night = [];
  for (let lon = -180; lon <= 180; lon += 3) night.push([X(lon), Y(Math.atan(-Math.cos((lon - s.lon) * RAD) / tan) / RAD)]);
  night.push([W, Y(s.lat > 0 ? -90 : 90)], [0, Y(s.lat > 0 ? -90 : 90)]);
  path(m, night, 1e6); m.fillStyle = 'rgba(2,6,16,0.48)'; m.fill();
  for (const [from, to, colour, dash] of [[-period, 0, BEHIND, [5, 5]], [0, period, AHEAD, []]]) {
    m.setLineDash(dash);
    path(m, track(now, from, to, p => [X(p.lon), Y(p.lat)]), W * 0.45); stroke(m, colour, dash.length ? 1.4 : 2.2);
  }
  m.setLineDash([]);
  footprint();
  circle(m, X(s.lon), Y(s.lat), 10); m.fillStyle = 'rgba(255,197,61,0.25)'; m.fill();
  circle(m, X(s.lon), Y(s.lat), 5); m.fillStyle = '#ffc53d'; m.fill();
  station(m, X(C.gsLon), Y(C.gsLat), 5.5);
  label(m, 'Adelaide', X(C.gsLon) + 10, Y(C.gsLat) - 6);
  marker(m, X(cur.lon), Y(cur.lat));
  label(m, 'SOLARIA-3U', X(cur.lon) + 12, Y(cur.lat) + 4);

  // globe, centred on the satellite
  const cx = GW / 2, cy = GH / 2, r = Math.max(48, Math.min(GW, GH) * 0.43);
  const project = (lat, lon, radius) => {
    const a = lat * RAD, b = cur.lat * RAD, d = (lon - cur.lon) * RAD;
    if (Math.sin(b) * Math.sin(a) + Math.cos(b) * Math.cos(a) * Math.cos(d) <= -0.02) return null;
    return [cx + radius * Math.cos(a) * Math.sin(d), cy - radius * (Math.cos(b) * Math.sin(a) - Math.sin(b) * Math.cos(a) * Math.cos(d))];
  };
  g.fillStyle = '#0a101b'; g.fillRect(0, 0, GW, GH);
  circle(g, cx, cy, r + 5); g.fillStyle = 'rgba(90,170,230,0.14)'; g.fill();   // atmosphere
  const grad = g.createRadialGradient(cx - r * 0.3, cy - r * 0.3, r * 0.1, cx, cy, r);
  grad.addColorStop(0, '#2a5580'); grad.addColorStop(1, '#10233c');
  circle(g, cx, cy, r); g.fillStyle = grad; g.fill(); stroke(g, 'rgba(150,200,240,0.5)', 1.2);
  g.save(); circle(g, cx, cy, r); g.clip();
  graticule(g, (lat, lon) => project(lat, lon, r));
  for (const ring of rings) {
    path(g, ring.map(([lon, lat]) => project(lat, lon, r)), r * 0.28); stroke(g, 'rgba(190,225,205,0.75)', 1);
  }
  // shade the half facing away from the Sun
  const a = s.lat * RAD, b = cur.lat * RAD, d = (s.lon - cur.lon) * RAD;
  const sx = Math.cos(a) * Math.sin(d), sy = Math.cos(b) * Math.sin(a) - Math.sin(b) * Math.cos(a) * Math.cos(d);
  const sz = Math.sin(b) * Math.sin(a) + Math.cos(b) * Math.cos(a) * Math.cos(d), len = Math.hypot(sx, sy) || 1;
  const u = [-sy / len, sx / len];
  let v = [-sz * u[1], sz * u[0], sx * u[1] - sy * u[0]];
  if (v[2] < 0) v = v.map(c => -c);
  const back = Math.atan2(-sy, -sx), shade = [];
  for (let i = 0; i <= 40; i++) { const t = i / 40 * Math.PI; shade.push([u[0] * Math.cos(t) + v[0] * Math.sin(t), u[1] * Math.cos(t) + v[1] * Math.sin(t)]); }
  for (let i = 0; i <= 40; i++) { const t = back + Math.PI / 2 - i / 40 * Math.PI; shade.push([Math.cos(t), Math.sin(t)]); }
  path(g, shade.map(([x, y]) => [cx + r * x, cy - r * y]), 1e6); g.fillStyle = 'rgba(2,6,16,0.5)'; g.fill();
  g.restore();
  for (const [from, to, colour, dash] of [[-1500, 0, BEHIND, [5, 5]], [0, 1500, AHEAD, []]]) {
    g.setLineDash(dash);
    path(g, track(now, from, to, p => project(p.lat, p.lon, r * 1.05)), r * 0.45); stroke(g, colour, dash.length ? 1.5 : 2.4);
  }
  g.setLineDash([]);
  const gs = project(C.gsLat, C.gsLon, r);
  if (gs) { station(g, ...gs, 4.5); label(g, 'Adelaide', gs[0] + 9, gs[1] - 6); }
  marker(g, cx, cy);
  label(g, 'SOLARIA-3U', cx + 12, cy + 4);

  const aos = cur.el >= C.minEl, signed = n => (n >= 0 ? '+' : '') + n.toFixed(1) + '°';
  document.getElementById('sub').textContent = `Orbit ${Math.floor(C.lap0 + (now - C.start) / period) + 1} | ${cur.alt.toFixed(0)} km up at 7.6 km/s | ${cur.eclipse ? 'in Earth’s shadow' : 'in sunlight'} | over ${signed(cur.lat)}, ${signed(cur.lon)}`;
  const pass = document.getElementById('pass');
  pass.textContent = `Adelaide: ${aos ? 'IN RANGE' : C.forceDl ? 'SIMULATED CONTACT' : 'OUT OF RANGE'} | EL ${signed(cur.el)} | ${cur.slant.toFixed(0)} km away`;
  pass.style.color = aos || C.forceDl ? '#7fb08a' : '#cfd4dc';
}

function size(canvas, ctx, w, h) {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function fit() {  // size the frame to the content so no blank space is left underneath
  const bar = document.getElementById('bar');
  if (!bar.clientWidth) return;
  try { window.frameElement.style.height = Math.ceil(bar.getBoundingClientRect().height) + 16 + 'px'; } catch (e) {}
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
  fit();
}

// Keep longitudes continuous so coastlines crossing the date line don't smear across the map.
// Antarctica is left alone because it really does span the whole width.
function unwrap(ring) {
  if (ring.some(p => p[1] < -80)) return ring;
  let prev = ring[0][0];
  return ring.map(([lon, lat]) => [prev = lon + Math.round((prev - lon) / 360) * 360, lat]);
}

const KEY = 'solaria_world_rings_v1';
try { rings = (JSON.parse(localStorage.getItem(KEY)) || []).map(unwrap); } catch (e) {}
if (!rings.length) {
  fetch('https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json').then(r => r.json()).then(topo => {
    rings = topojson.feature(topo, topo.objects.countries).features.filter(f => f.geometry)
      .flatMap(f => f.geometry.type === 'Polygon' ? f.geometry.coordinates : f.geometry.coordinates.flat());
    try { localStorage.setItem(KEY, JSON.stringify(rings)); } catch (e) {}
    rings = rings.map(unwrap);
    draw();
  }).catch(() => {});
}
resize();
new ResizeObserver(resize).observe(document.getElementById('bar'));  // also redraws when the tab opens
setInterval(() => document.hidden || draw(), 1000);
</script>
""",
}


# ---------- Page ----------
st.set_page_config(page_title="SOLARIA-3U // Mission Control", layout="wide")
html(f"<style>{ASSETS['style.css']}</style>")
ss = st.session_state
ss.setdefault("sim_pass_at", 0.0)
ss.setdefault("entered", False)
ss.setdefault("step", 0)
ss.setdefault("briefed", False)
if not ss.entered:
    if ss.briefed:
        welcome()
    else:
        mission_brief()
    st.stop()
model = load_model()

title_col, status_col, clock_col = st.columns([2.35, 2.05, 1.5], vertical_alignment="center")
with title_col:
    html(f'<div class="brand">{picture_tag("logo", "brand-logo")}<div class="brand-text"><div class="title">SOLARIA-3U // MISSION CONTROL</div>'
         '<div class="subtitle">Solar flare watch from a dawn-dusk orbit</div></div></div>')
with status_col, card("sun"):
    sun_status()
with clock_col, card("clock"):
    components.html(ASSETS["clock.html"], height=94)

demo_col, guide_col = st.columns([6, 1])
with demo_col, card("demo"):
    with st.expander("Demo controls: inject a flare or simulate a pass"):
        a, b, c = st.columns([1, 2, 2], vertical_alignment="bottom")
        inject_flare = a.toggle("Inject Flare", key="inject_flare_toggle", on_change=announce_flare)
        preset = b.selectbox("Flare Preset", PRESETS, index=5, key="sim_flare_preset")
        c.button("Simulate Adelaide Pass", use_container_width=True, on_click=simulate_pass)
guide_col.button("Welcome guide", key="show_welcome", use_container_width=True,
                 on_click=lambda: ss.update(entered=False, briefed=True))

mission_console()

with st.expander("About this mission"):
    st.markdown("SOLARIA-3U is a concept 3U CubeSat in a 550 km dawn-dusk Sun-synchronous orbit. An onboard Random Forest "
                "reads 5 X-ray flux samples and flags major (M/X) flares. Results are downlinked on passes over Adelaide "
                "(7° elevation mask). Flux is real NOAA GOES-R data standing in for the onboard sensor. The orbit, "
                "downlink and spacecraft health are simulated.")
