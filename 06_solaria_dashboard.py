import json
import math
import time
import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="SOLARIA-3U // RSOC Ground Control Telemetry",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #0d0e11;
        color: #d8dce3;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
        font-size: 15px;
    }
    header[data-testid="stHeader"] { background-color: transparent; }
    .block-container { padding-top: 1.35rem; padding-bottom: 2.2rem; max-width: 1480px; }

    /* Prevent Streamlit's dimming/ghosting on stale elements without breaking widget transitions */
    [data-stale="true"],
    div[data-testid="stVerticalBlock"] [data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }

    /* Clean vertical spacing */
    div[data-testid="stVerticalBlock"] > div {
        gap: 0.62rem;
    }

    /* Equal-height simulation cards */
    div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div,
    div[data-testid="stHorizontalBlock"]:has(.st-key-flare_sim_card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div > div[data-testid="stVerticalBlockBorderWrapper"] {
        height: 100%;
    }
    .st-key-flare_sim_card > div[data-testid="stVerticalBlock"],
    .st-key-pass_sim_card > div[data-testid="stVerticalBlock"] {
        height: 100%;
        min-height: 124px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 4px 2px;
    }

    /* Prevent accidental text selection/drag interception on controls */
    div[data-testid="stCheckbox"],
    div[data-testid="stToggle"],
    div[data-testid="stButton"],
    div[data-testid="stButton"] button,
    div[data-testid="stToggle"] label,
    div[data-testid="stSegmentedControl"] label {
        user-select: none !important;
        -webkit-user-select: none !important;
    }
    div[data-testid="stButton"] button {
        position: relative;
        z-index: 5;
        cursor: pointer;
        border: 1px solid #323743;
        background-color: #171b23;
        color: #f0f3f8;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.88rem;
        font-weight: 600;
        height: 46px;
        transition: background-color 0.12s ease, border-color 0.12s ease;
    }
    div[data-testid="stButton"] button:hover {
        border-color: #6b9ac4;
        background-color: #1f2530;
    }

    /* Compact top-left arrow button beside the simulation bar */
    .st-key-toggle_sim_bar_btn button {
        height: 26px !important;
        min-height: 26px !important;
        padding: 0 7px !important;
        font-size: 0.78rem !important;
        line-height: 1 !important;
        background-color: transparent !important;
        border: 1px solid #2a303c !important;
        color: #aab2c0 !important;
    }
    .st-key-toggle_sim_bar_btn button:hover {
        border-color: #6b9ac4 !important;
        color: #f0f3f8 !important;
        background-color: #171b23 !important;
    }

    div[data-testid="stSelectbox"] label p,
    div[data-testid="stSlider"] label p,
    div[data-testid="stToggle"] label p {
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.8rem !important;
        color: #aab2c0 !important;
    }

    div[data-testid="stMetric"] {
        background-color: #131519;
        border: 1px solid #262a33;
        border-radius: 3px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #8c93a2 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #f0f3f8 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 1.68rem !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] svg { display: none; }
    div[data-testid="stMetricDelta"] div {
        color: #939aa8 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.8rem !important;
    }

    .ops-section-hdr {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #8c93a2;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        border-bottom: 1px solid #242832;
        padding-bottom: 6px;
        margin-top: 14px;
        margin-bottom: 8px;
    }

    .sim-hdr-row {
        display: flex;
        align-items: center;
        border-bottom: 1px solid #242832;
        padding-bottom: 6px;
        margin-top: 14px;
        margin-bottom: 8px;
    }
    .sim-hdr-title {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #8c93a2;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .ctrl-sub-hdr {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.78rem;
        color: #9ba3b2;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }

    .inline-guide {
        background: linear-gradient(90deg, rgba(107, 154, 196, 0.14) 0%, rgba(23, 30, 41, 0.92) 100%);
        border-left: 3px solid #6b9ac4;
        border-top: 1px dashed rgba(128, 168, 206, 0.35);
        border-right: 1px dashed rgba(128, 168, 206, 0.35);
        border-bottom: 1px dashed rgba(128, 168, 206, 0.35);
        border-radius: 3px;
        padding: 11px 15px;
        margin-top: 6px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        line-height: 1.58;
        color: #cbd3e0;
    }
    .guide-pill {
        display: inline-block;
        background-color: rgba(107, 154, 196, 0.22);
        color: #9bc5ea;
        border: 1px solid rgba(107, 154, 196, 0.45);
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        padding: 1px 6px;
        border-radius: 2px;
        margin-right: 8px;
        vertical-align: 1px;
    }
    .inline-guide b { color: #f2f5fa; }
    .inline-guide code {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.79rem;
        color: #e6ecf5;
        background-color: #202836;
        border: 1px solid #323e52;
        padding: 1px 5px;
        border-radius: 2px;
    }

    .strip-3 {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        border: 1px solid #262a33;
        background-color: #131519;
        border-radius: 3px;
        margin-bottom: 8px;
    }
    .strip-7 {
        display: grid;
        grid-template-columns: repeat(7, 1fr);
        border: 1px solid #262a33;
        background-color: #131519;
        border-radius: 3px;
        margin-bottom: 8px;
    }
    .cell {
        padding: 11px 14px;
        border-right: 1px solid #232730;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-variant-numeric: tabular-nums;
    }
    .cell:last-child { border-right: none; }
    .cell-k {
        color: #888f9e;
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .cell-v {
        color: #eef2f7;
        font-size: 0.96rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .st-nom { color: #7fb08a; }
    .st-warn { color: #d4a054; }
    .st-crit { color: #d96b6b; }

    .pkt-box {
        height: 370px;
        background-color: #131519;
        border: 1px solid #262a33;
        border-radius: 3px;
        padding: 13px 16px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
    }
    .pkt-top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #232730;
        padding-bottom: 8px;
        margin-bottom: 8px;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.8rem;
    }
    .pkt-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid #1c2028;
        font-size: 0.86rem;
    }
    .pkt-row:last-child { border-bottom: none; }
    .pkt-k { color: #969dab; }
    .pkt-v {
        font-family: "JetBrains Mono", "Consolas", monospace;
        color: #eef2f7;
        font-weight: 500;
        font-variant-numeric: tabular-nums;
    }
    .pkt-feed {
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #232730;
        height: 88px;
        overflow-y: auto;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.76rem;
        color: #888f9e;
    }
    .pkt-feed-line {
        padding: 2px 0;
        display: flex;
        justify-content: space-between;
    }
    </style>
""", unsafe_allow_html=True)

# Committed Baseline Mission Orbit: 550 km Circular Dawn-Dusk Sun-Synchronous Orbit (SSO)
# Ground Station: RSOC Adelaide (-34.9203°S, 138.6086°E, 7° minimum elevation mask)
# Reference XRS Feed: NOAA / NASA GOES-R X-Ray Sensor (0.1-0.8 nm / 1-8 Å primary stream)
R_EARTH_KM = 6378.137
ALT_KM = 550.0
SMA_KM = R_EARTH_KM + ALT_KM
INC_DEG = 97.6
MU_KM3_S2 = 398600.4418
J2 = 1.08263e-3
MIN_ELEV_DEG = 7.0
GS_LAT_DEG = -34.9203
GS_LON_DEG = 138.6086
GS_ALT_KM = 0.05

GOES_7DAY_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"

FLARE_PRESETS = {
    "C2.5": ("C", 2.5),
    "C7.0": ("C", 7.0),
    "M1.8": ("M", 1.8),
    "M5.4": ("M", 5.4),
    "X1.5": ("X", 1.5),
    "X4.2": ("X", 4.2),
    "X8.5": ("X", 8.5),
}

SUPERSCRIPT_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def format_pow10(val: float) -> str:
    if val <= 0:
        return "0"
    exp = int(round(math.log10(val)))
    return f"10{str(exp).translate(SUPERSCRIPT_MAP)}"


def guide_note(text: str):
    if st.session_state.get("show_guide", False):
        st.markdown(
            f'<div class="inline-guide"><span class="guide-pill">Guide Note</span>{text}</div>',
            unsafe_allow_html=True
        )


def toggle_operator_guide():
    st.session_state.show_guide = not st.session_state.show_guide


def toggle_simulation_bar():
    st.session_state.show_sim_bar = not st.session_state.show_sim_bar


@st.cache_resource
def load_trained_ai():
    hist_df = pd.read_csv("solaria_data/goes16_may2024_flares.csv")
    hist_flux = hist_df["flux"].values
    peak_idx = [
        i for i in range(6, len(hist_flux) - 1)
        if hist_flux[i] >= 2e-6 and hist_flux[i] == np.max(hist_flux[max(0, i - 10) : i + 11])
    ]

    X_train, y_train = [], []
    for idx in peak_idx:
        if idx < 6:
            continue
        w = hist_flux[idx - 5 : idx]
        d1 = np.gradient(w)
        d2 = np.gradient(d1)
        X_train.append([
            np.log10(w[-1]), np.log10(w[0]),
            np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
        ])
        y_train.append(1 if hist_flux[idx] >= 1e-5 else 0)

    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    clf.fit(np.array(X_train), np.array(y_train))
    return clf


@st.cache_data(ttl=60)
def fetch_noaa_7day_stream() -> pd.DataFrame:
    r = requests.get(GOES_7DAY_URL, timeout=15)
    r.raise_for_status()
    raw = pd.DataFrame(r.json())
    raw = raw[raw["energy"] == "0.1-0.8nm"].copy()
    raw["time"] = pd.to_datetime(raw["time_tag"], utc=True)
    raw["flux"] = pd.to_numeric(raw["flux"], errors="coerce")
    return raw.dropna(subset=["flux"]).sort_values("time").reset_index(drop=True)


def slice_telemetry_window(full_df: pd.DataFrame, window_label: str) -> pd.DataFrame:
    if window_label == "6 Hour":
        return full_df.tail(360).copy()
    if window_label == "3 Day":
        cutoff = full_df["time"].max() - pd.Timedelta(days=3)
        sub = full_df[full_df["time"] >= cutoff]
        sampled = sub.iloc[::3]
        if sampled.index[-1] != sub.index[-1]:
            sampled = pd.concat([sampled, sub.tail(1)])
        return sampled.copy()
    cutoff = full_df["time"].max() - pd.Timedelta(days=6)
    sub = full_df[full_df["time"] >= cutoff]
    sampled = sub.iloc[::6]
    if sampled.index[-1] != sub.index[-1]:
        sampled = pd.concat([sampled, sub.tail(1)])
    return sampled.copy()


def classify_flux_level(val: float):
    if val >= 1e-4:
        return f"X{val / 1e-4:.1f}", "CRITICAL / X-CLASS", "HIGH"
    if val >= 1e-5:
        return f"M{min(val / 1e-5, 9.9):.1f}", "WARNING / M-CLASS", "HIGH"
    if val >= 1e-6:
        return f"C{min(val / 1e-6, 9.9):.1f}", "ELEVATED / C-CLASS", "MEDIUM"
    return f"B{min(val / 1e-7, 9.9):.1f}", "NOMINAL / QUIET SUN", "LOW"


def build_simulated_flare_ramp(baseline_flux: float, flare_letter: str, magnitude: float) -> np.ndarray:
    scale_map = {"C": 1e-6, "M": 1e-5, "X": 1e-4}
    peak_flux = magnitude * scale_map[flare_letter]
    start_flux = max(baseline_flux, 1e-7)
    weights = np.array([0.04, 0.10, 0.20, 0.36, 0.56, 0.76, 0.91, 1.00])
    return start_flux + (peak_flux - start_flux) * weights


def sso_state_at_epoch(epoch_s: float):
    inc = math.radians(INC_DEG)
    n_kep = math.sqrt(MU_KM3_S2 / (SMA_KM ** 3))
    raan_dot = -1.5 * n_kep * J2 * ((R_EARTH_KM / SMA_KM) ** 2) * math.cos(inc)
    u_dot = n_kep * (1.0 + 1.5 * J2 * ((R_EARTH_KM / SMA_KM) ** 2) * (4.0 - 5.0 * (math.sin(inc) ** 2)))
    period_s = (2.0 * math.pi) / u_dot

    dt_j2000 = epoch_s - 946728000.0
    days_j2000 = dt_j2000 / 86400.0
    raan0_deg = ((280.460 + 0.9856474 * days_j2000) + 90.0) % 360.0
    raan_eci = math.radians(raan0_deg) + raan_dot * dt_j2000
    u = (u_dot * dt_j2000) % (2.0 * math.pi)

    x_eci = SMA_KM * (math.cos(raan_eci) * math.cos(u) - math.sin(raan_eci) * math.sin(u) * math.cos(inc))
    y_eci = SMA_KM * (math.sin(raan_eci) * math.cos(u) + math.cos(raan_eci) * math.sin(u) * math.cos(inc))
    z_eci = SMA_KM * (math.sin(u) * math.sin(inc))

    gmst = math.radians((280.46061837 + 360.98564736629 * days_j2000) % 360.0)
    x_ecef = math.cos(gmst) * x_eci + math.sin(gmst) * y_eci
    y_ecef = -math.sin(gmst) * x_eci + math.cos(gmst) * y_eci
    z_ecef = z_eci

    lat_deg = math.degrees(math.atan2(z_ecef, math.hypot(x_ecef, y_ecef)))
    lon_deg = ((math.degrees(math.atan2(y_ecef, x_ecef)) + 180.0) % 360.0) - 180.0

    gs_lat, gs_lon = math.radians(GS_LAT_DEG), math.radians(GS_LON_DEG)
    gs_r = R_EARTH_KM + GS_ALT_KM
    dx = x_ecef - gs_r * math.cos(gs_lat) * math.cos(gs_lon)
    dy = y_ecef - gs_r * math.cos(gs_lat) * math.sin(gs_lon)
    dz = z_ecef - gs_r * math.sin(gs_lat)
    slant_km = math.sqrt(dx * dx + dy * dy + dz * dz)

    east = -math.sin(gs_lon) * dx + math.cos(gs_lon) * dy
    north = -math.sin(gs_lat) * math.cos(gs_lon) * dx - math.sin(gs_lat) * math.sin(gs_lon) * dy + math.cos(gs_lat) * dz
    up = math.cos(gs_lat) * math.cos(gs_lon) * dx + math.cos(gs_lat) * math.sin(gs_lon) * dy + math.sin(gs_lat) * dz
    elev_deg = math.degrees(math.atan2(up, math.hypot(east, north)))
    return lat_deg, lon_deg, slant_km, elev_deg, elev_deg >= MIN_ELEV_DEG, period_s


def run_onboard_pipeline(
    flux_arr: np.ndarray,
    times_arr: np.ndarray,
    model,
    simulated_injection: bool,
    sim_label: str,
    frame_seq: int
):
    t_start = time.perf_counter()

    raw_records = [
        {"t": pd.to_datetime(t).strftime("%Y-%m-%dT%H:%M:%SZ"), "flux_wm2": round(float(f), 9)}
        for t, f in zip(times_arr, flux_arr)
    ]
    raw_buffer_bytes = len(json.dumps(raw_records).encode("utf-8"))

    w = flux_arr[-5:]
    d1 = np.gradient(w)
    d2 = np.gradient(d1)
    features = np.array([[
        np.log10(w[-1]), np.log10(w[0]),
        np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
    ]])

    pred = int(model.predict(features)[0])
    conf = float(np.max(model.predict_proba(features)[0])) * 100.0

    current_flux = float(flux_arr[-1])
    sample_utc = pd.to_datetime(times_arr[-1]).strftime("%Y-%m-%d %H:%M UTC")
    f_class, alert_level, priority = classify_flux_level(current_flux)
    if pred == 1 and priority == "LOW":
        priority = "HIGH"

    ai_state = "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)"
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    packet = {
        "mission_id": "SOLARIA-3U",
        "orbit_baseline": "550KM_DAWN_DUSK_J2_SSO",
        "frame_seq": frame_seq,
        "ground_station": "RSOC-ADELAIDE",
        "gs_coords": {"lat": GS_LAT_DEG, "lon": GS_LON_DEG, "elev_mask_deg": MIN_ELEV_DEG},
        "sample_utc": sample_utc,
        "mode": f"SIMULATED_{sim_label}_INJECTION" if simulated_injection else "GOES-R_XRS_NOAA_NASA",
        "flare_class": f_class,
        "flux_w_m2": round(current_flux, 8),
        "slope_wm2_min": round(float(np.mean(d1)), 10),
        "ai": {"class": ai_state, "conf": round(conf / 100.0, 3), "ms": inference_ms},
        "priority": priority,
        "raw_bytes": raw_buffer_bytes,
        "pkt_bytes": 0
    }
    packet["pkt_bytes"] = len(json.dumps(packet).encode("utf-8"))
    compressed_bytes = packet["pkt_bytes"]
    reduction_pct = (1.0 - (compressed_bytes / raw_buffer_bytes)) * 100.0

    return {
        "current_flux": current_flux,
        "flux_grad": float(np.mean(d1)),
        "sample_utc": sample_utc,
        "f_class": f_class,
        "alert_level": alert_level,
        "priority": priority,
        "pred": pred,
        "ai_state": ai_state,
        "conf": conf,
        "inference_ms": inference_ms,
        "raw_bytes": raw_buffer_bytes,
        "compressed_bytes": compressed_bytes,
        "reduction_pct": reduction_pct,
    }


def build_seed_timeline(df: pd.DataFrame, model) -> list[dict]:
    events = []
    flux_arr = df["flux"].values
    time_arr = pd.to_datetime(df["time"]).values
    prev_band = None
    prev_ai = None

    for i in range(5, len(flux_arr), 5):
        val = float(flux_arr[i])
        ts = pd.to_datetime(time_arr[i]).strftime("%Y-%m-%d %H:%M UTC")
        f_cls, _, prio = classify_flux_level(val)
        band = f_cls[0]

        w = flux_arr[i - 4 : i + 1]
        d1 = np.gradient(w)
        d2 = np.gradient(d1)
        feats = np.array([[
            np.log10(w[-1]), np.log10(w[0]),
            np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
        ]])
        pred = int(model.predict(feats)[0])
        ai_label = "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)"

        if prev_band is None:
            events.append({
                "Timestamp (UTC)": ts,
                "Event": "STREAM INIT",
                "Class": f_cls,
                "AI Output": ai_label,
                "Priority": prio,
                "Log Message": f"Ingesting NOAA/NASA GOES-R XRS 0.1–0.8 nm flux ({val:.2e} W/m²)"
            })
        else:
            if band != prev_band:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event": "REGIME SHIFT",
                    "Class": f_cls,
                    "AI Output": ai_label,
                    "Priority": prio,
                    "Log Message": f"Flux transitioned {prev_band}-class -> {f_cls} ({val:.2e} W/m²)"
                })
            if ai_label != prev_ai:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event": "AI / QUEUE",
                    "Class": f_cls,
                    "AI Output": ai_label,
                    "Priority": prio,
                    "Log Message": f"Classifier {ai_label}; queue priority {prio}"
                })

        prev_band = band
        prev_ai = ai_label

    return events[-6:]


ai_model = load_trained_ai()

if "sim_pass_active" not in st.session_state:
    st.session_state.sim_pass_active = False
if "show_guide" not in st.session_state:
    st.session_state.show_guide = False
if "show_sim_bar" not in st.session_state:
    st.session_state.show_sim_bar = True

# Header: Title, Operator Guide Toggle & Live UTC / Adelaide Clock
col_title, col_guide_btn, col_clock = st.columns([3.1, 0.9, 1.65], vertical_alignment="center")
with col_title:
    st.markdown(
        "<div style='font-family:\"JetBrains Mono\",Consolas,monospace; font-size:1.38rem; font-weight:700; color:#f0f3f8; letter-spacing:0.03em; line-height:1.25;'>"
        "SOLARIA-3U // RSOC GROUND CONTROL</div>"
        "<div style='font-family:\"JetBrains Mono\",Consolas,monospace; font-size:0.84rem; color:#8c93a2; margin-top:5px;'>"
        "550 km Dawn-Dusk Sun-Synchronous Orbit &bull; NOAA/NASA GOES-R XRS Reference &amp; Adelaide Downlink"
        "</div>",
        unsafe_allow_html=True
    )

with col_guide_btn:
    guide_btn_label = "Hide Guide" if st.session_state.show_guide else "Operator Guide"
    st.button(
        guide_btn_label,
        use_container_width=True,
        key="toggle_guide_btn",
        on_click=toggle_operator_guide
    )

with col_clock:
    components.html("""
        <div style="
            background:#131519; border:1px solid #262a33; border-radius:3px;
            padding:12px 18px; font-family:'JetBrains Mono',Consolas,monospace;
            display:flex; justify-content:space-between; align-items:center;
            color:#d8dce3; font-variant-numeric:tabular-nums;
            pointer-events:none; user-select:none;
        ">
            <div>
                <div style="color:#8c93a2; font-size:11px; letter-spacing:0.06em;">UTC / ADELAIDE</div>
                <div id="utc_clock" style="font-weight:700; color:#f0f3f8; font-size:15px; margin-top:3px;">--:--:-- UTC</div>
                <div id="adl_clock" style="font-weight:600; color:#9bb0c1; font-size:13px; margin-top:3px;">--:--:-- ACDT</div>
            </div>
            <div style="text-align:right;">
                <div style="color:#8c93a2; font-size:11px; letter-spacing:0.06em;">POLL</div>
                <div id="poll_cd" style="font-weight:700; color:#7fb08a; font-size:17px; margin-top:4px;">60s</div>
            </div>
        </div>
        <script>
            let sec = 60;
            const adlFmt = new Intl.DateTimeFormat('en-CA', {
                timeZone: 'Australia/Adelaide',
                year: 'numeric', month: '2-digit', day: '2-digit',
                hour: '2-digit', minute: '2-digit', second: '2-digit',
                hour12: false, timeZoneName: 'short'
            });
            function tick() {
                const now = new Date();
                document.getElementById('utc_clock').textContent = now.toISOString().replace('T', ' ').substring(0, 19) + ' UTC';
                const parts = Object.fromEntries(adlFmt.formatToParts(now).map(p => [p.type, p.value]));
                document.getElementById('adl_clock').textContent = `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:${parts.second} ${parts.timeZoneName}`;
                sec = sec <= 1 ? 60 : sec - 1;
                document.getElementById('poll_cd').textContent = sec + 's';
            }
            tick();
            setInterval(tick, 1000);
        </script>
    """, height=92)

guide_note(
    "<b>Header &amp; Clocks:</b> <b>SOLARIA-3U</b> models a 3U space-weather CubeSat in a <b>550 km Dawn-Dusk Sun-Synchronous Orbit</b> (97.6° inclination, J2-perturbed) using live <b>NOAA/NASA GOES-R XRS</b> 0.1–0.8 nm X-ray flux and pass geometry for <b>RSOC Adelaide</b> (<code>-34.9203°S, 138.6086°E</code>). "
    "The clock displays live <b>UTC</b>, live <b>Adelaide</b> time (<code>Australia/Adelaide</code>), and a <code>60s</code> countdown while the telemetry fragment refreshes every 60 seconds."
)

# Operator Simulation Controls (collapsible via top-left arrow beside the bar)
sim_hdr_arrow, sim_hdr_right = st.columns([0.55, 11.45], vertical_alignment="center")
with sim_hdr_arrow:
    arrow_label = "▾" if st.session_state.show_sim_bar else "▸"
    arrow_help = "Collapse simulation bar" if st.session_state.show_sim_bar else "Expand simulation bar"
    st.button(
        arrow_label,
        help=arrow_help,
        use_container_width=True,
        key="toggle_sim_bar_btn",
        on_click=toggle_simulation_bar
    )
with sim_hdr_right:
    status_suffix = "" if st.session_state.show_sim_bar else " &nbsp;<span style='color:#6e7685; font-weight:400;'>[COLLAPSED]</span>"
    st.markdown(
        f'<div class="sim-hdr-row"><span class="sim-hdr-title">Operator Simulation &amp; Fault Injection{status_suffix}</span></div>',
        unsafe_allow_html=True
    )

if st.session_state.show_sim_bar:
    col_flare_box, col_pass_box = st.columns([3.5, 1.5], vertical_alignment="top")

    with col_flare_box:
        with st.container(border=True, key="flare_sim_card"):
            st.markdown('<div class="ctrl-sub-hdr">Solar Flare Injection</div>', unsafe_allow_html=True)
            c_tog, c_preset = st.columns([1.1, 2.9], vertical_alignment="center")
            with c_tog:
                inject_flare = st.toggle("Inject Flare", value=False, key="inject_flare_toggle")
            with c_preset:
                selected_preset = st.selectbox(
                    "Flare Preset",
                    options=list(FLARE_PRESETS.keys()),
                    index=5,
                    key="sim_flare_preset"
                )

    with col_pass_box:
        with st.container(border=True, key="pass_sim_card"):
            st.markdown('<div class="ctrl-sub-hdr">Adelaide Ground Pass</div>', unsafe_allow_html=True)
            if st.button("Simulate Adelaide Pass", use_container_width=True, key="sim_adl_pass_btn"):
                st.session_state.sim_pass_active = True

    guide_note(
        "<b>Simulation Controls:</b> The <code>▾</code>/<code>▸</code> arrow on the top-left hides or shows this bar. "
        "Turning <b>Inject Flare</b> ON overwrites the last 8 flux samples with a rising ramp up to the chosen <b>Flare Preset</b> (<code>C</code> = <code>10⁻⁶</code>, <code>M</code> = <code>10⁻⁵</code>, <code>X</code> = <code>10⁻⁴ W/m²</code> scale); turning it OFF returns to live GOES-R readings. "
        "Clicking <b>Simulate Adelaide Pass</b> forces an immediate pass downlink on the next refresh, flushing queued frames into the archive with <code>ACK</code>."
    )
else:
    inject_flare = False
    selected_preset = st.session_state.get("sim_flare_preset", "X4.2")

sim_class_letter, sim_magnitude = FLARE_PRESETS[selected_preset]
sim_flare_label = selected_preset


@st.fragment
def render_flux_chart_panel(full_df: pd.DataFrame, is_flare_injected: bool, flare_letter: str, flare_mag: float):
    selected_window = st.session_state.get("flux_time_window", "6 Hour")
    hdr_col, win_col = st.columns([1.45, 1.0], vertical_alignment="center")
    with hdr_col:
        st.markdown(
            f'<div class="ops-section-hdr" style="margin-top:4px;">X-Ray Flux Trace (0.1–0.8 nm, {selected_window})</div>',
            unsafe_allow_html=True
        )
    with win_col:
        st.segmented_control(
            "Time Window",
            options=["6 Hour", "3 Day", "6 Day"],
            default=selected_window,
            key="flux_time_window",
            label_visibility="collapsed"
        )

    active_window = st.session_state.get("flux_time_window", "6 Hour")
    chart_df = slice_telemetry_window(full_df, active_window)
    plot_times = pd.to_datetime(chart_df["time"], utc=True)
    plot_flux = chart_df["flux"].values.astype(float).copy()

    if is_flare_injected:
        sim_ramp = build_simulated_flare_ramp(float(plot_flux[-9]), flare_letter, flare_mag)
        plot_flux[-len(sim_ramp):] = sim_ramp

    latest_sample_t = plot_times.iloc[-1]
    latest_sample_f = float(plot_flux[-1])

    x_axis_fmt = "%H:%M" if active_window == "6 Hour" else "%b %d %H:%M"
    tick_vals = [10.0 ** exp for exp in range(-8, -2)]
    plot_df = pd.DataFrame({
        "UTC": plot_times,
        "Flux": plot_flux,
        "FluxLabel": [f"{f:.2e}" for f in plot_flux]
    })
    thresholds = pd.DataFrame([
        {"Level": f"X-CLASS ({format_pow10(1e-4)})", "Value": 1e-4, "Color": "#8c4646"},
        {"Level": f"M-CLASS ({format_pow10(1e-5)})", "Value": 1e-5, "Color": "#8a6d3b"},
        {"Level": f"C-CLASS ({format_pow10(1e-6)})", "Value": 1e-6, "Color": "#4c6b53"},
    ])
    latest_marker_df = pd.DataFrame([{
        "UTC": latest_sample_t,
        "Flux": latest_sample_f,
        "Label": f"SAMPLE {latest_sample_t.strftime('%H:%M UTC')}"
    }])

    flux_line = alt.Chart(plot_df).mark_line(
        color="#d96b6b" if is_flare_injected else "#9bb0c1",
        strokeWidth=2.0
    ).encode(
        x=alt.X(
            "UTC:T",
            title="UTC",
            axis=alt.Axis(
                format=x_axis_fmt,
                gridColor="#1b1e24",
                domainColor="#2c303a",
                labelColor="#8c93a2",
                titleColor="#8c93a2"
            )
        ),
        y=alt.Y(
            "Flux:Q",
            scale=alt.Scale(type="log", domain=[1e-8, 1e-3]),
            axis=alt.Axis(
                values=tick_vals,
                labelExpr="datum.value == 1e-8 ? '10⁻⁸' : datum.value == 1e-7 ? '10⁻⁷' : datum.value == 1e-6 ? '10⁻⁶' : datum.value == 1e-5 ? '10⁻⁵' : datum.value == 1e-4 ? '10⁻⁴' : '10⁻³'",
                title="Flux (W/m²)",
                gridColor="#1b1e24",
                domainColor="#2c303a",
                labelColor="#8c93a2",
                titleColor="#8c93a2"
            )
        ),
        tooltip=[
            alt.Tooltip("UTC:T", format="%Y-%m-%d %H:%M UTC"),
            alt.Tooltip("FluxLabel:N", title="Flux (W/m²)")
        ]
    )
    rules = alt.Chart(thresholds).mark_rule(strokeDash=[3, 3], strokeWidth=1.1).encode(y="Value:Q", color=alt.Color("Color:N", scale=None))
    labels = alt.Chart(thresholds).mark_text(align="left", dx=5, dy=-6, fontSize=11, font="monospace").encode(x=alt.value(0), y="Value:Q", text="Level:N", color=alt.Color("Color:N", scale=None))

    latest_rule = alt.Chart(latest_marker_df).mark_rule(strokeDash=[3, 3], strokeWidth=1.3, color="#ff4d4d").encode(x="UTC:T")
    latest_pt = alt.Chart(latest_marker_df).mark_point(
        size=90, filled=True,
        color="#ff4d4d",
        stroke="#ffffff", strokeWidth=1.5
    ).encode(x="UTC:T", y="Flux:Q")
    latest_txt = alt.Chart(latest_marker_df).mark_text(
        align="right", dx=-8, dy=-11, fontSize=11, font="monospace", fontWeight="bold", color="#ff7b7b"
    ).encode(x="UTC:T", y="Flux:Q", text="Label:N")

    layers = flux_line + rules + labels + latest_rule + latest_pt + latest_txt
    st.altair_chart(layers.properties(height=370).configure_view(stroke="#262a33", fill="#111317"), use_container_width=True)
    guide_note(
        f"<b>X-Ray Flux Trace ({active_window}):</b> Logarithmic trace (<code>10⁻⁸</code> to <code>10⁻³ W/m²</code>) of GOES-R XRS 0.1–0.8 nm flux over <b>{active_window}</b> (3-day and 6-day views subsample every 3rd and 6th reading plus the latest sample so chart switches stay fast). "
        f"Dashed horizontal lines mark <b>C</b> (<code>10⁻⁶</code>), <b>M</b> (<code>10⁻⁵</code>), and <b>X</b> (<code>10⁻⁴ W/m²</code>) flare thresholds; the red marker highlights the latest sample (<code>{latest_sample_t.strftime('%H:%M UTC')}</code>)."
    )


@st.fragment(run_every="60s")
def render_mission_console():
    if "frame_seq" not in st.session_state:
        st.session_state.frame_seq = 0
    st.session_state.frame_seq += 1

    now_utc = pd.Timestamp.now(tz="UTC")
    _, _, slant_km, elev_deg, in_aos, _ = sso_state_at_epoch(now_utc.timestamp())
    force_downlink = st.session_state.sim_pass_active
    link_active = in_aos or force_downlink

    full_7d_df = fetch_noaa_7day_stream()
    latest_6h_df = full_7d_df.tail(360).copy()

    flux_6h = latest_6h_df["flux"].values.copy()
    times_6h = latest_6h_df["time"].values

    if inject_flare:
        sim_ramp_6h = build_simulated_flare_ramp(float(flux_6h[-9]), sim_class_letter, sim_magnitude)
        flux_6h[-len(sim_ramp_6h):] = sim_ramp_6h

    res = run_onboard_pipeline(flux_6h, times_6h, ai_model, inject_flare, sim_flare_label, st.session_state.frame_seq)
    is_alert = res["pred"] == 1 or res["current_flux"] >= 1e-5

    if "tx_buffer" not in st.session_state:
        st.session_state.tx_buffer = []
    if "rx_archive" not in st.session_state:
        st.session_state.rx_archive = []
    if "last_buffered_seq" not in st.session_state:
        st.session_state.last_buffered_seq = -1

    if st.session_state.last_buffered_seq != st.session_state.frame_seq:
        st.session_state.tx_buffer.append({
            "seq": st.session_state.frame_seq,
            "sample_utc": res["sample_utc"],
            "f_class": res["f_class"],
            "priority": res["priority"],
            "bytes": res["compressed_bytes"],
            "alert": is_alert
        })
        st.session_state.last_buffered_seq = st.session_state.frame_seq

    if link_active and st.session_state.tx_buffer:
        rx_stamp = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
        elev_tag = f"{elev_deg:.1f}° (SIM)" if (force_downlink and not in_aos) else f"{elev_deg:.1f}°"
        flushed_bytes = 0
        flushed_count = len(st.session_state.tx_buffer)
        for item in st.session_state.tx_buffer:
            flushed_bytes += item["bytes"]
            st.session_state.rx_archive.append({
                "RX Timestamp (UTC)": rx_stamp,
                "Frame": f"#{item['seq']:04d}",
                "Station": "RSOC Adelaide (-34.9203°S, 138.6086°E)",
                "Elev": elev_tag,
                "Class": item["f_class"],
                "Priority": item["priority"],
                "Bytes": item["bytes"],
                "Status": "ACK"
            })
        st.session_state.tx_buffer = []
        st.session_state.rx_archive = st.session_state.rx_archive[-10:]

        if "event_log" in st.session_state:
            st.session_state.event_log.append({
                "Timestamp (UTC)": rx_stamp,
                "Event": "ADELAIDE DOWNLINK",
                "Class": res["f_class"],
                "AI Output": res["ai_state"],
                "Priority": res["priority"],
                "Log Message": f"Downlinked {flushed_count} frame(s) ({flushed_bytes} B) at EL {elev_tag}"
            })
            st.session_state.event_log = st.session_state.event_log[-8:]

        st.session_state.sim_pass_active = False

    if "packet_stream" not in st.session_state:
        st.session_state.packet_stream = []

    pkt_sig = (res["sample_utc"], res["f_class"], res["priority"], inject_flare, link_active)
    if not st.session_state.packet_stream or st.session_state.packet_stream[-1]["sig"] != pkt_sig:
        st.session_state.packet_stream.append({
            "sig": pkt_sig,
            "seq": st.session_state.frame_seq,
            "rx_utc": now_utc.strftime("%H:%M:%S"),
            "f_class": res["f_class"],
            "priority": res["priority"],
            "bytes": res["compressed_bytes"],
            "alert": is_alert,
            "downlinked": link_active
        })
        st.session_state.packet_stream = st.session_state.packet_stream[-6:]

    if "event_log" not in st.session_state:
        st.session_state.event_log = build_seed_timeline(latest_6h_df, ai_model)
        st.session_state.last_sig = None
        st.session_state.last_sample_ts = res["sample_utc"]

    if st.session_state.last_sample_ts != res["sample_utc"] and not inject_flare:
        st.session_state.event_log.append({
            "Timestamp (UTC)": res["sample_utc"],
            "Event": "FRAME INGEST",
            "Class": res["f_class"],
            "AI Output": res["ai_state"],
            "Priority": res["priority"],
            "Log Message": f"#{st.session_state.frame_seq:04d} {res['f_class']} ({res['current_flux']:.2e} W/m²)"
        })
        st.session_state.event_log = st.session_state.event_log[-8:]
        st.session_state.last_sample_ts = res["sample_utc"]

    current_sig = (res["f_class"], res["ai_state"], res["priority"], inject_flare)
    if st.session_state.last_sig != current_sig:
        if st.session_state.last_sig is not None:
            if inject_flare:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Event": f"{sim_flare_label} INJECTION",
                    "Class": res["f_class"],
                    "AI Output": res["ai_state"],
                    "Priority": res["priority"],
                    "Log Message": f"Flux {res['current_flux']:.2e} W/m² -> {res['ai_state']} ({res['conf']:.1f}%) -> {res['priority']}"
                })
            else:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Event": "RECOVERY",
                    "Class": res["f_class"],
                    "AI Output": res["ai_state"],
                    "Priority": res["priority"],
                    "Log Message": f"Baseline {res['f_class']} ({res['current_flux']:.2e} W/m²)"
                })
            st.session_state.event_log = st.session_state.event_log[-8:]
        st.session_state.last_sig = current_sig

    buffered_count = len(st.session_state.tx_buffer)
    buffered_bytes = sum(x["bytes"] for x in st.session_state.tx_buffer)

    # Adelaide Pass & Downlink Queue
    st.markdown('<div class="ops-section-hdr">Adelaide Pass &amp; Downlink Queue</div>', unsafe_allow_html=True)
    pass_label = (
        f"AOS // EL {elev_deg:+.1f}° ({slant_km:,.0f} km)"
        if in_aos else f"LOS // EL {elev_deg:+.1f}° ({slant_km:,.0f} km)"
    )
    pass_cls = "st-nom" if link_active else "cell-v"
    queue_label = (
        f"TX -> RSOC ADELAIDE (EL {elev_deg:.1f}°)"
        if link_active else f"QUEUED ({buffered_count} PKT / {buffered_bytes} B)"
    )
    queue_cls = "st-nom" if link_active else ("st-warn" if is_alert else "cell-v")

    st.markdown(f"""
        <div class="strip-3">
            <div class="cell">
                <div class="cell-k">Adelaide Pass (-34.92°S, 138.61°E)</div>
                <div class="cell-v {pass_cls}">{pass_label}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Store &amp; Forward Buffer</div>
                <div class="cell-v {queue_cls}">{queue_label}</div>
            </div>
            <div class="cell">
                <div class="cell-k">GOES-R XRS Sample (NOAA/NASA)</div>
                <div class="cell-v">{res["sample_utc"]}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    guide_note(
        "<b>Adelaide Pass &amp; Queue:</b> <code>AOS</code> (Acquisition of Signal) means elevation is at or above the <code>7.0°</code> horizon mask at Adelaide; <code>LOS</code> (Loss of Signal) means it is below that mask. "
        "<code>EL</code> is signed elevation in degrees from Adelaide and the distance in <code>km</code> is 3D slant range. "
        "<b>Store &amp; Forward Buffer</b> shows <code>QUEUED (N PKT / M B)</code>—<code>N</code> frames and <code>M</code> bytes held until a real or simulated pass downlinks them (<code>TX -> RSOC ADELAIDE</code>). "
        "<b>GOES-R XRS Sample</b> is the UTC timestamp of the newest 0.1–0.8 nm reading in the NOAA/NASA stream."
    )

    # Core Payload & AI KPI Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Solar X-Ray Class", res["f_class"], f"{res['current_flux']:.2e} W/m²", delta_color="off")
    m2.metric("Onboard Flare AI", res["ai_state"], f"{res['conf']:.1f}% | {res['inference_ms']} ms", delta_color="off")
    m3.metric("Downlink Priority", res["priority"], res["alert_level"], delta_color="off")
    m4.metric("Payload Compression", f"{res['reduction_pct']:.1f}%", f"{res['compressed_bytes']} B / {res['raw_bytes']:,} B", delta_color="off")

    guide_note(
        "<b>Payload &amp; AI Cards:</b> "
        "<b>Solar X-Ray Class</b> classifies the latest flux (<code>W/m²</code>) into <b>B</b> (&lt;10⁻⁶), <b>C</b> (10⁻⁶–&lt;10⁻⁵), <b>M</b> (10⁻⁵–&lt;10⁻⁴), or <b>X</b> (&ge;10⁻⁴ W/m²). "
        "<b>Onboard Flare AI</b> runs a <code>RandomForestClassifier</code> (50 trees, depth 5, trained on May 2024 GOES-16 peaks with a <code>10⁻⁵ W/m²</code> major-flare label) on 6 trend/log/gradient features from the last 5 samples, outputting <code>MINOR (B/C)</code> or <code>MAJOR (M/X)</code>, probability confidence (<code>%</code>), and inference time (<code>ms</code>). "
        "<b>Downlink Priority</b> sets <code>HIGH</code> (M/X or major AI), <code>MEDIUM</code> (C), or <code>LOW</code> (quiet B) plus the flare severity label. "
        "<b>Payload Compression</b> is <code>(1 - compressed_bytes / raw_bytes) * 100%</code>, comparing one compact packet against the full 360-point 6-hour raw JSON buffer."
    )

    # Bus Telemetry [Simulated]
    st.markdown('<div class="ops-section-hdr">Bus Telemetry [Simulated]</div>', unsafe_allow_html=True)
    if inject_flare and is_alert:
        v_bat, soc, p_sol, t_obc, t_pay, cpu, stor = (
            "7.94 V", "89%", "11.4 W", "31.2 °C", "23.4 °C", "68% (AI+TX)", "1.83 / 2.00 GB"
        )
        v_cls, cpu_cls = "st-warn", "st-warn"
    else:
        v_bat, soc, p_sol, t_obc, t_pay, cpu, stor = (
            "8.22 V", "94%", "11.4 W", "24.6 °C", "19.1 °C", "14% (IDLE)", "1.84 / 2.00 GB"
        )
        v_cls, cpu_cls = "st-nom", "st-nom"

    st.markdown(f"""
        <div class="strip-7">
            <div class="cell"><div class="cell-k">Batt V</div><div class="cell-v {v_cls}">{v_bat}</div></div>
            <div class="cell"><div class="cell-k">Batt SoC</div><div class="cell-v st-nom">{soc}</div></div>
            <div class="cell"><div class="cell-k">Solar</div><div class="cell-v">{p_sol}</div></div>
            <div class="cell"><div class="cell-k">OBC Temp</div><div class="cell-v">{t_obc}</div></div>
            <div class="cell"><div class="cell-k">Payload Temp</div><div class="cell-v">{t_pay}</div></div>
            <div class="cell"><div class="cell-k">CPU</div><div class="cell-v {cpu_cls}">{cpu}</div></div>
            <div class="cell"><div class="cell-k">Storage</div><div class="cell-v">{stor}</div></div>
        </div>
    """, unsafe_allow_html=True)

    guide_note(
        "<b>Bus Telemetry [Simulated]:</b> Modeled spacecraft bus values (not live hardware)—switching between nominal idle and active flare-injection load: "
        "<b>Batt V</b> (bus voltage, <code>8.22 V</code> nominal / <code>7.94 V</code> on flare alert), <b>Batt SoC</b> (battery charge %, <code>94%</code> / <code>89%</code>), "
        "<b>Solar</b> (array power, <code>11.4 W</code>), <b>OBC Temp</b> (on-board computer temp, <code>24.6 °C</code> / <code>31.2 °C</code>), "
        "<b>Payload Temp</b> (<code>19.1 °C</code> / <code>23.4 °C</code>), <b>CPU</b> load &amp; mode (<code>14% (IDLE)</code> / <code>68% (AI+TX)</code>), and <b>Storage</b> flash usage out of <code>2.00 GB</code>."
    )

    # X-Ray Flux Trace (isolated fragment) & Downlink Frame
    col_chart, col_json = st.columns([2, 1])

    with col_chart:
        render_flux_chart_panel(full_7d_df, inject_flare, sim_class_letter, sim_magnitude)

    with col_json:
        st.markdown('<div class="ops-section-hdr" style="margin-top:4px;">Downlink Frame</div>', unsafe_allow_html=True)
        prio_cls = "st-crit" if is_alert else "st-nom"
        tx_state_str = "TX -> ADL" if link_active else f"BUFFERED ({buffered_count})"

        feed_lines = []
        for item in reversed(st.session_state.packet_stream):
            c_cls = "st-crit" if item["alert"] else "st-nom"
            dl_tag = "DOWNLINKED" if item["downlinked"] else "BUFFERED"
            feed_lines.append(
                f'<div class="pkt-feed-line">'
                f'<span>#{item["seq"]:04d} &bull; {item["rx_utc"]} [{dl_tag}]</span>'
                f'<span class="{c_cls}">{item["f_class"]} &bull; {item["bytes"]} B</span>'
                f'</div>'
            )

        st.markdown(f"""
            <div class="pkt-box">
                <div>
                    <div class="pkt-top-bar">
                        <span style="color:#f0f3f8; font-weight:700;">#{st.session_state.frame_seq:04d} ({tx_state_str})</span>
                        <span class="{prio_cls}" style="font-weight:700;">{res["priority"]}</span>
                    </div>
                    <div class="pkt-row"><span class="pkt-k">Sample</span><span class="pkt-v">{res["sample_utc"]}</span></div>
                    <div class="pkt-row"><span class="pkt-k">Flux</span><span class="pkt-v {prio_cls}">{res["f_class"]} ({res["current_flux"]:.2e})</span></div>
                    <div class="pkt-row"><span class="pkt-k">5-Min Flux Change</span><span class="pkt-v">{res["flux_grad"]:+.2e}</span></div>
                    <div class="pkt-row"><span class="pkt-k">AI Verdict</span><span class="pkt-v">{res["ai_state"]} ({res["conf"]:.1f}%)</span></div>
                    <div class="pkt-row"><span class="pkt-k">Packet</span><span class="pkt-v">{res["compressed_bytes"]} B ({res["reduction_pct"]:.1f}% saved)</span></div>
                </div>
                <div class="pkt-feed">{"".join(feed_lines)}</div>
            </div>
        """, unsafe_allow_html=True)
        guide_note(
            "<b>Downlink Frame:</b> Shows the latest packet header (<code>#SEQ</code>, <code>BUFFERED</code> or <code>TX -> ADL</code>, and priority), "
            "<b>Sample</b> UTC, <b>Flux</b> class &amp; irradiance, <b>5-Min Flux Change</b> (mean gradient across the last 5 samples), "
            "<b>AI Verdict</b> &amp; confidence, <b>Packet</b> byte size &amp; compression savings, and recent packet stream entries below."
        )

    # Adelaide Downlink Archive (when frames received) & Event Log
    if st.session_state.rx_archive:
        st.markdown('<div class="ops-section-hdr">Adelaide Downlink Archive</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state.rx_archive[::-1]), use_container_width=True, hide_index=True)

    st.markdown('<div class="ops-section-hdr">Event Log</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.event_log[::-1]), use_container_width=True, hide_index=True)
    guide_note(
        "<b>Archive &amp; Event Log:</b> <b>Adelaide Downlink Archive</b> appears once packets are acknowledged (<code>ACK</code>) during a real or simulated pass, logging timestamp, frame ID, station, elevation, class, priority, and byte count. "
        "<b>Event Log</b> records stream init, flare class regime shifts, AI/queue state changes, sample ingests, simulated injections, recoveries, and Adelaide downlinks."
    )


render_mission_console()
