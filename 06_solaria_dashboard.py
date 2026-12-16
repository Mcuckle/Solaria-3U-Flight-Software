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
    *, *::before, *::after { box-sizing: border-box; }

    .stApp {
        background-color: #0d0e11;
        color: #d8dce3;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
        font-size: 15px;
    }
    header[data-testid="stHeader"] { background-color: transparent; }
    .block-container { padding-top: 1.25rem; padding-bottom: 2.2rem; max-width: 1480px; }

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
        min-height: 120px;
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
        height: 28px !important;
        min-height: 28px !important;
        padding: 0 8px !important;
        font-size: 0.78rem !important;
        line-height: 1 !important;
        background-color: #141820 !important;
        border: 1px solid #2b3240 !important;
        color: #b5bece !important;
    }
    .st-key-toggle_sim_bar_btn button:hover {
        border-color: #6b9ac4 !important;
        color: #f0f3f8 !important;
        background-color: #1c222e !important;
    }

    /* Dark theme styling for segmented controls & dataframes across mobile/desktop */
    div[data-testid="stSegmentedControl"] > div {
        background-color: #131519 !important;
        border: 1px solid #262a33 !important;
        border-radius: 3px !important;
        padding: 2px !important;
    }
    div[data-testid="stSegmentedControl"] label {
        color: #b5bece !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.8rem !important;
    }
    div[data-testid="stSegmentedControl"] label[data-selected="true"] {
        background-color: #202836 !important;
        color: #f0f3f8 !important;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stDataFrame"] > div {
        background-color: #131519 !important;
        border-color: #262a33 !important;
        color: #d8dce3 !important;
    }
    div[data-testid="stDataFrame"] [role="columnheader"] {
        background-color: #181c24 !important;
        color: #b5bece !important;
        border-bottom: 1px solid #2a303d !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
    }
    div[data-testid="stDataFrame"] [role="gridcell"] {
        background-color: #131519 !important;
        color: #e2e6ee !important;
        border-bottom: 1px solid #1e222b !important;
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
        font-size: 1.62rem !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] svg { display: none; }
    div[data-testid="stMetricDelta"] div {
        color: #9ba3b2 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.8rem !important;
    }

    .ops-section-hdr {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #9ba3b2;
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
        color: #9ba3b2;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .ctrl-sub-hdr {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.78rem;
        color: #aab2c0;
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
        border-bottom: 1px solid #232730;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-variant-numeric: tabular-nums;
    }
    .strip-3 .cell { border-bottom: none; }
    .strip-3 .cell:last-child { border-right: none; }
    .strip-7 .cell { border-bottom: none; }
    .strip-7 .cell:last-child { border-right: none; }

    .cell-k {
        color: #969dab;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .cell-v {
        color: #eef2f7;
        font-size: 0.94rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .st-nom { color: #7fb08a; }
    .st-warn { color: #d4a054; }
    .st-crit { color: #d96b6b; }

    .pkt-box {
        min-height: 370px;
        background-color: #131519;
        border: 1px solid #262a33;
        border-radius: 3px;
        padding: 13px 16px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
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
        gap: 10px;
        padding: 6px 0;
        border-bottom: 1px solid #1c2028;
        font-size: 0.85rem;
    }
    .pkt-row:last-child { border-bottom: none; }
    .pkt-k { color: #9ba3b2; }
    .pkt-v {
        font-family: "JetBrains Mono", "Consolas", monospace;
        color: #eef2f7;
        font-weight: 500;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    .pkt-feed {
        margin-top: 10px;
        padding-top: 8px;
        border-top: 1px solid #232730;
        max-height: 96px;
        overflow-y: auto;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.75rem;
        color: #9ba3b2;
    }
    .pkt-feed-line {
        padding: 2px 0;
        display: flex;
        justify-content: space-between;
        gap: 8px;
    }

    @media (max-width: 768px) {
        .block-container { padding-top: 0.9rem; padding-left: 0.75rem; padding-right: 0.75rem; }
        div[data-testid="stMetric"] { padding: 11px 12px; }
        div[data-testid="stMetricValue"] { font-size: 1.32rem !important; }
        .strip-3 { grid-template-columns: 1fr; }
        .strip-3 .cell { border-right: none; border-bottom: 1px solid #232730; }
        .strip-3 .cell:last-child { border-bottom: none; }
        .strip-7 { grid-template-columns: repeat(2, 1fr); }
        .strip-7 .cell:nth-child(odd) { border-right: 1px solid #232730; }
        .strip-7 .cell:nth-child(even) { border-right: none; }
        .strip-7 .cell:not(:nth-last-child(-n+2)) { border-bottom: 1px solid #232730; }
        .strip-7 .cell:last-child { grid-column: 1 / -1; border-right: none; }
        .pkt-box { min-height: 0; height: auto; }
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
        "<div style='font-family:\"JetBrains Mono\",Consolas,monospace; font-size:1.34rem; font-weight:700; color:#f0f3f8; letter-spacing:0.03em; line-height:1.25;'>"
        "SOLARIA-3U // RSOC GROUND CONTROL</div>"
        "<div style='font-family:\"JetBrains Mono\",Consolas,monospace; font-size:0.83rem; color:#9ba3b2; margin-top:5px;'>"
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
            box-sizing:border-box; width:100%;
            background:#131519; border:1px solid #262a33; border-radius:3px;
            padding:12px 18px; font-family:'JetBrains Mono',Consolas,monospace;
            display:flex; justify-content:space-between; align-items:center;
            color:#d8dce3; font-variant-numeric:tabular-nums;
            pointer-events:none; user-select:none;
        ">
            <div>
                <div style="color:#969dab; font-size:11px; letter-spacing:0.06em;">UTC / ADELAIDE</div>
                <div id="utc_clock" style="font-weight:700; color:#f0f3f8; font-size:15px; margin-top:3px;">--:--:-- UTC</div>
                <div id="adl_clock" style="font-weight:600; color:#9bb0c1; font-size:13px; margin-top:3px;">--:--:-- ACDT</div>
            </div>
            <div style="text-align:right;">
                <div style="color:#969dab; font-size:11px; letter-spacing:0.06em;">POLL</div>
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
    """, height=94)

guide_note(
    "<b>Header &amp; Clocks:</b> <b>SOLARIA-3U</b> models a 3U space-weather CubeSat in a <b>550 km Dawn-Dusk Sun-Synchronous Orbit</b> (97.6° inclination, J2-perturbed) using live <b>NOAA/NASA GOES-R XRS</b> 0.1–0.8 nm X-ray flux and pass geometry for <b>RSOC Adelaide</b> (<code>-34.9203°S, 138.6086°E</code>). "
    "The clock displays live <b>UTC</b>, live <b>Adelaide</b> time (<code>Australia/Adelaide</code>), and a <code>60s</code> countdown while the telemetry fragment refreshes every 60 seconds."
)

# Operator Simulation Controls (collapsible via top-left arrow beside the bar)
sim_hdr_arrow, sim_hdr_right = st.columns([0.06, 0.94], vertical_alignment="center")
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
    status_suffix = "" if st.session_state.show_sim_bar else " &nbsp;<span style='color:#7d8594; font-weight:400;'>[COLLAPSED]</span>"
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
        {"Level": f"X-CLASS ({format_pow10(1e-4)})", "Value": 1e-4, "Color": "#c96a6a"},
        {"Level": f"M-CLASS ({format_pow10(1e-5)})", "Value": 1e-5, "Color": "#d4a054"},
        {"Level": f"C-CLASS ({format_pow10(1e-6)})", "Value": 1e-6, "Color": "#7fb08a"},
    ])
    latest_marker_df = pd.DataFrame([{
        "UTC": latest_sample_t,
        "Flux": latest_sample_f,
        "Label": f"SAMPLE {latest_sample_t.strftime('%H:%M UTC')}"
    }])

    flux_line = alt.Chart(plot_df).mark_line(
        color="#e07070" if is_flare_injected else "#9bb0c1",
        strokeWidth=2.0
    ).encode(
        x=alt.X(
            "UTC:T",
            title="UTC",
            axis=alt.Axis(
                format=x_axis_fmt,
                gridColor="#1b1e24",
                domainColor="#2c303a",
                labelColor="#9ba3b2",
                titleColor="#9ba3b2"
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
                labelColor="#9ba3b2",
                titleColor="#9ba3b2"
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
        align="right", dx=-8, dy=-11, fontSize=11, font="monospace", fontWeight="bold", color="#ff8585"
    ).encode(x="UTC:T", y="Flux:Q", text="Label:N")

    layers = (
        (flux_line + rules + labels + latest_rule + latest_pt + latest_txt)
        .properties(height=350, background="#111317", padding={"left": 6, "right": 10, "top": 8, "bottom": 6})
        .configure_view(stroke="#262a33", fill="#111317")
    )
    st.altair_chart(layers, use_container_width=True, theme=None)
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

    # 550 km Dawn-Dusk J2 SSO Ground Track + 3D Globe
    st.markdown('<div class="ops-section-hdr">550 km Dawn-Dusk J2 SSO Ground Track &amp; 3D Globe</div>', unsafe_allow_html=True)
    alert_js = "true" if is_alert else "false"
    force_dl_js = "true" if force_downlink else "false"
    components.html(f"""
        <div id="geo_bar" style="
            box-sizing:border-box; width:100%;
            background:#0d1218; border:1px solid #262a33; border-radius:3px; padding:10px 12px;
            font-family:'JetBrains Mono',Consolas,monospace; color:#cfd4dc;
        ">
            <div id="geo_hdr" style="
                display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px;
                font-size:11.5px; padding-bottom:8px; margin-bottom:10px;
                border-bottom:1px solid #1e242e; font-variant-numeric:tabular-nums;
            ">
                <span id="gtrack_subsat">SOLARIA-3U // --.-°, ---.-°</span>
                <span id="gtrack_pass">RSOC ADL (-34.9203°S, 138.6086°E) // EL --.-°</span>
            </div>
            <div id="geo_split" style="display:flex; gap:14px; align-items:flex-start; width:100%;">
                <div id="map_wrap" style="flex:0 0 auto; max-width:100%;">
                    <canvas id="map_canvas" style="display:block; max-width:100%; border:1px solid #1d242e;"></canvas>
                </div>
                <div id="globe_wrap" style="flex:1 1 0; width:100%; min-width:0;">
                    <canvas id="globe_canvas" style="display:block; width:100%; border:1px solid #1d242e;"></canvas>
                </div>
            </div>
        </div>

        <script src="https://cdn.jsdelivr.net/npm/topojson-client@3/dist/topojson-client.min.js"></script>
        <script>
            const mapCanvas = document.getElementById('map_canvas');
            const mapCtx = mapCanvas.getContext('2d');
            const globeCanvas = document.getElementById('globe_canvas');
            const globeCtx = globeCanvas.getContext('2d');
            const subsatEl = document.getElementById('gtrack_subsat');
            const passEl = document.getElementById('gtrack_pass');

            const R_EARTH = {R_EARTH_KM};
            const SMA = {SMA_KM};
            const INC = {INC_DEG} * Math.PI / 180;
            const MU = {MU_KM3_S2};
            const J2_C = {J2};
            const MIN_EL = {MIN_ELEV_DEG};
            const GS_LAT = {GS_LAT_DEG};
            const GS_LON = {GS_LON_DEG};
            const GS_ALT = {GS_ALT_KM};
            const IS_ALERT = {alert_js};
            const FORCE_DL = {force_dl_js};
            const SAT_FILL = '#ff4d4d';

            const N_KEP = Math.sqrt(MU / Math.pow(SMA, 3));
            const RAAN_DOT = -1.5 * N_KEP * J2_C * Math.pow(R_EARTH / SMA, 2) * Math.cos(INC);
            const U_DOT = N_KEP * (1.0 + 1.5 * J2_C * Math.pow(R_EARTH / SMA, 2) * (4.0 - 5.0 * Math.pow(Math.sin(INC), 2)));
            const PERIOD_S = (2.0 * Math.PI) / U_DOT;

            const FALLBACK_RINGS = [
                [[114.1,-22.0],[115.2,-20.8],[117.1,-20.5],[119.2,-20.2],[121.4,-18.8],[122.3,-17.9],[123.5,-16.5],[124.8,-15.3],[126.2,-14.1],[127.8,-14.3],[129.0,-14.8],[130.3,-12.5],[131.3,-11.4],[132.8,-11.7],[134.8,-12.1],[136.3,-12.3],[136.9,-13.9],[136.1,-15.4],[137.4,-16.6],[139.2,-17.4],[140.8,-17.5],[141.6,-16.3],[141.5,-14.2],[141.8,-12.4],[142.5,-10.7],[143.3,-12.1],[144.8,-14.2],[145.6,-15.8],[146.3,-18.0],[148.2,-19.8],[149.6,-21.4],[151.2,-23.4],[152.8,-25.5],[153.5,-28.0],[153.1,-30.8],[151.8,-33.2],[150.8,-35.2],[149.9,-37.4],[148.2,-38.5],[146.2,-38.6],[144.4,-38.3],[142.4,-38.5],[140.2,-38.0],[138.6,-35.6],[137.8,-35.1],[137.3,-34.2],[136.1,-34.9],[135.2,-33.6],[133.5,-32.2],[131.4,-31.6],[129.0,-31.8],[126.2,-32.4],[123.6,-33.9],[121.2,-34.0],[118.4,-35.0],[116.1,-34.5],[115.1,-33.5],[115.6,-31.5],[114.6,-28.8],[113.6,-26.1],[114.1,-22.0]],
                [[144.7,-40.8],[148.3,-41.2],[148.1,-42.7],[146.9,-43.5],[145.3,-42.9],[144.7,-40.8]],
                [[172.7,-34.4],[175.8,-36.8],[178.4,-38.7],[176.1,-40.5],[174.8,-41.4],[173.8,-40.2],[172.8,-38.2],[172.7,-34.4]],
                [[174.1,-41.3],[172.8,-42.9],[170.3,-44.4],[168.4,-46.3],[166.8,-45.2],[168.8,-43.2],[171.6,-41.9],[174.1,-41.3]],
                [[131.2,-1.0],[136.8,-2.2],[142.6,-3.1],[147.8,-6.5],[150.5,-8.6],[148.6,-10.3],[143.5,-8.3],[138.0,-8.2],[132.4,-2.4],[131.2,-1.0]],
                [[26.5,41.0],[29.0,41.0],[35.8,36.2],[35.0,33.8],[32.5,31.2],[34.5,29.5],[38.2,24.2],[43.2,12.8],[47.5,14.2],[54.5,17.2],[59.5,20.5],[56.5,25.5],[48.5,29.8],[61.5,25.1],[66.8,24.8],[72.8,19.0],[77.5,8.2],[80.3,13.2],[87.8,21.8],[92.2,20.8],[94.5,16.2],[99.8,7.0],[101.3,3.2],[103.8,1.3],[100.5,13.5],[105.0,8.6],[109.2,13.8],[106.5,20.5],[114.2,22.3],[119.8,26.2],[121.8,30.8],[122.0,35.0],[119.2,39.0],[126.5,37.5],[129.2,35.2],[131.5,42.8],[140.5,51.5],[156.5,51.2],[162.5,59.5],[178.0,66.5],[168.0,69.5],[135.0,71.5],[100.0,73.0],[68.0,68.5],[42.0,66.0],[30.0,60.0],[28.0,52.0],[26.5,41.0]],
                [[-17.2,14.8],[-14.5,10.5],[-8.2,4.6],[-4.0,5.2],[2.5,6.2],[9.5,4.2],[10.0,-1.0],[11.8,-4.5],[12.2,-12.5],[16.5,-25.0],[18.4,-33.9],[20.0,-34.8],[26.0,-33.6],[32.8,-26.5],[35.2,-22.0],[40.5,-11.0],[40.2,-3.5],[43.5,11.8],[51.2,11.8],[42.5,15.5],[37.0,22.0],[32.3,31.2],[25.0,32.5],[15.0,35.5],[10.0,37.0],[5.0,35.8],[-5.6,35.9],[-12.0,28.0],[-17.2,14.8]],
                [[43.5,-25.0],[47.2,-25.0],[49.5,-15.5],[48.5,-12.2],[46.0,-16.5],[43.8,-22.0],[43.5,-25.0]],
                [[-9.2,38.7],[-9.0,43.5],[-1.8,43.4],[-4.5,48.4],[1.5,51.0],[8.5,53.6],[8.2,56.5],[12.5,55.5],[18.0,54.5],[28.0,60.2],[25.0,65.5],[16.5,62.0],[5.0,59.5],[14.0,67.5],[31.0,70.5],[42.0,66.0],[30.0,60.0],[28.0,45.0],[36.5,45.0],[41.0,41.5],[29.0,41.0],[23.5,40.0],[22.2,37.2],[18.0,40.5],[15.2,40.8],[12.5,42.0],[14.5,45.5],[8.8,44.2],[3.0,42.5],[-5.6,36.0],[-9.2,38.7]],
                [[-166.5,54.5],[-152.0,59.5],[-139.0,59.5],[-125.0,49.0],[-124.2,40.5],[-117.2,32.5],[-110.5,24.2],[-105.2,20.5],[-97.0,18.8],[-91.0,18.5],[-87.0,21.3],[-83.5,14.5],[-78.0,8.2],[-86.5,12.5],[-92.5,15.0],[-97.0,25.8],[-89.0,29.2],[-82.5,27.5],[-80.2,25.3],[-77.0,34.8],[-74.0,40.5],[-67.0,44.8],[-53.0,47.5],[-56.0,51.5],[-64.5,60.5],[-79.0,55.0],[-88.0,56.5],[-94.5,58.8],[-82.0,68.5],[-110.0,68.5],[-140.0,69.5],[-165.0,68.5],[-168.0,65.5],[-166.5,54.5]],
                [[-71.5,11.8],[-61.5,10.5],[-51.5,2.5],[-44.5,-2.5],[-35.0,-5.8],[-38.8,-13.0],[-43.2,-22.9],[-53.5,-33.5],[-62.0,-39.0],[-67.5,-48.5],[-66.5,-54.5],[-73.5,-53.0],[-75.0,-47.0],[-71.6,-33.0],[-70.5,-20.0],[-81.2,-4.5],[-77.5,5.0],[-71.5,11.8]]
            ];

            let worldRings = FALLBACK_RINGS;
            try {{
                const cached = localStorage.getItem('solaria_world_rings_v1');
                if (cached) {{
                    const parsed = JSON.parse(cached);
                    if (Array.isArray(parsed) && parsed.length > 20) worldRings = parsed;
                }}
            }} catch (e) {{}}

            if (worldRings === FALLBACK_RINGS && typeof topojson !== 'undefined') {{
                fetch('https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json')
                    .then(r => r.ok ? r.json() : Promise.reject())
                    .then(topo => {{
                        const geo = topojson.feature(topo, topo.objects.countries);
                        const rings = [];
                        for (const feat of geo.features) {{
                            const g = feat.geometry;
                            if (!g) continue;
                            if (g.type === 'Polygon') for (const ring of g.coordinates) rings.push(ring);
                            else if (g.type === 'MultiPolygon') for (const poly of g.coordinates) for (const ring of poly) rings.push(ring);
                        }}
                        if (rings.length > 20) {{
                            worldRings = rings;
                            try {{ localStorage.setItem('solaria_world_rings_v1', JSON.stringify(rings)); }} catch (e) {{}}
                        }}
                    }})
                    .catch(() => {{}});
            }}

            let mapW = 840, mapH = 420, globeW = 390, globeH = 420;
            let lastFrameH = 0;

            function syncFrameHeight() {{
                const wrap = document.getElementById('geo_bar');
                if (!wrap) return;
                const needed = Math.ceil(wrap.getBoundingClientRect().height) + 16;
                if (Math.abs(needed - lastFrameH) > 4) {{
                    lastFrameH = needed;
                    if (window.Streamlit && typeof window.Streamlit.setFrameHeight === 'function') {{
                        window.Streamlit.setFrameHeight(needed);
                    }}
                }}
            }}

            function resize() {{
                const wrap = document.getElementById('geo_bar');
                const availW = Math.max(260, (wrap ? wrap.clientWidth - 26 : window.innerWidth - 40));
                const isStacked = availW < 820;
                const splitEl = document.getElementById('geo_split');
                const mapWrap = document.getElementById('map_wrap');
                const globeWrap = document.getElementById('globe_wrap');

                splitEl.style.flexDirection = isStacked ? 'column' : 'row';

                if (isStacked) {{
                    mapW = availW;
                    mapH = Math.round(availW * 0.5);
                    globeW = availW;
                    globeH = Math.min(340, Math.max(250, Math.round(availW * 0.85)));
                    mapWrap.style.width = mapW + 'px';
                    globeWrap.style.width = globeW + 'px';
                }} else {{
                    const maxH = 410;
                    mapW = Math.min(maxH * 2, Math.floor(availW * 0.64));
                    mapH = Math.floor(mapW / 2);
                    globeW = Math.max(260, availW - mapW - 16);
                    globeH = mapH;
                    mapWrap.style.width = mapW + 'px';
                    globeWrap.style.width = globeW + 'px';
                }}

                mapCanvas.style.width = mapW + 'px'; mapCanvas.style.height = mapH + 'px';
                globeCanvas.style.width = globeW + 'px'; globeCanvas.style.height = globeH + 'px';

                const dpr = window.devicePixelRatio || 1;
                mapCanvas.width = Math.floor(mapW * dpr); mapCanvas.height = Math.floor(mapH * dpr);
                mapCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
                globeCanvas.width = Math.floor(globeW * dpr); globeCanvas.height = Math.floor(globeH * dpr);
                globeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
                lastFrameH = 0;
                syncFrameHeight();
            }}
            resize();
            window.addEventListener('resize', resize);

            function lonToX(lon) {{ return ((lon + 180) / 360) * mapW; }}
            function latToY(lat) {{ return ((90 - lat) / 180) * mapH; }}

            function satStateAt(epochSec) {{
                const dtJ2000 = epochSec - 946728000.0;
                const daysJ2000 = dtJ2000 / 86400.0;
                const raan0Deg = ((280.460 + 0.9856474 * daysJ2000) + 90.0) % 360.0;
                const raanEci = (raan0Deg * Math.PI / 180) + RAAN_DOT * dtJ2000;
                const u = (U_DOT * dtJ2000) % (2.0 * Math.PI);

                const xEci = SMA * (Math.cos(raanEci) * Math.cos(u) - Math.sin(raanEci) * Math.sin(u) * Math.cos(INC));
                const yEci = SMA * (Math.sin(raanEci) * Math.cos(u) + Math.cos(raanEci) * Math.sin(u) * Math.cos(INC));
                const zEci = SMA * (Math.sin(u) * Math.sin(INC));

                const gmst = ((280.46061837 + 360.98564736629 * daysJ2000) % 360.0) * Math.PI / 180;
                const xEcef = Math.cos(gmst) * xEci + Math.sin(gmst) * yEci;
                const yEcef = -Math.sin(gmst) * xEci + Math.cos(gmst) * yEci;
                const zEcef = z_eci;

                const rXy = Math.hypot(xEcef, yEcef);
                const lat = Math.atan2(zEcef, rXy) * 180 / Math.PI;
                const lon = (((Math.atan2(yEcef, xEcef) * 180 / Math.PI + 180) % 360) + 360) % 360 - 180;

                const gsLat = GS_LAT * Math.PI / 180;
                const gsLon = GS_LON * Math.PI / 180;
                const gsR = R_EARTH + GS_ALT;
                const gsX = gsR * Math.cos(gsLat) * Math.cos(gsLon);
                const gsY = gsR * Math.cos(gsLat) * Math.sin(gsLon);
                const gsZ = gsR * Math.sin(gsLat);

                const dx = xEcef - gsX, dy = yEcef - gsY, dz = zEcef - gsZ;
                const slantKm = Math.hypot(dx, dy, dz);
                const east = -Math.sin(gsLon) * dx + Math.cos(gsLon) * dy;
                const north = -Math.sin(gsLat) * Math.cos(gsLon) * dx - Math.sin(gsLat) * Math.sin(gsLon) * dy + Math.cos(gsLat) * dz;
                const up = Math.cos(gsLat) * Math.cos(gsLon) * dx + Math.cos(gsLat) * Math.sin(gsLon) * dy + Math.sin(gsLat) * dz;

                const elevDeg = Math.atan2(up, Math.hypot(east, north)) * 180 / Math.PI;
                return {{ lat: lat, lon: lon, slantKm: slantKm, elevDeg: elevDeg, inAos: elevDeg >= MIN_EL }};
            }}

            function drawSphericalFootprint(minElDeg) {{
                const elRad = minElDeg * Math.PI / 180;
                const psi = Math.acos((R_EARTH / SMA) * Math.cos(elRad)) - elRad;
                const lat1 = GS_LAT * Math.PI / 180;
                const lon1 = GS_LON * Math.PI / 180;

                mapCtx.save();
                mapCtx.setLineDash([3, 3]);
                mapCtx.strokeStyle = 'rgba(190, 208, 224, 0.62)';
                mapCtx.lineWidth = 1.2;

                let prev = null;
                mapCtx.beginPath();
                for (let brgDeg = 0; brgDeg <= 360; brgDeg += 4) {{
                    const brg = brgDeg * Math.PI / 180;
                    const sinLat2 = Math.sin(lat1) * Math.cos(psi) + Math.cos(lat1) * Math.sin(psi) * Math.cos(brg);
                    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
                    const y = Math.sin(brg) * Math.sin(psi) * Math.cos(lat1);
                    const x = Math.cos(psi) - Math.sin(lat1) * Math.sin(lat2);
                    const lon2 = (((lon1 + Math.atan2(y, x)) * 180 / Math.PI + 180) % 360 + 360) % 360 - 180;
                    const px = lonToX(lon2);
                    const py = latToY(lat2 * 180 / Math.PI);
                    if (!prev || Math.abs(px - prev.x) > mapW * 0.45) mapCtx.moveTo(px, py);
                    else mapCtx.lineTo(px, py);
                    prev = {{ x: px, y: py }};
                }}
                mapCtx.stroke();
                mapCtx.restore();
            }}

            function draw2DTrack(startDt, endDt, stepSec, color, width, nowSec) {{
                mapCtx.strokeStyle = color;
                mapCtx.lineWidth = width;
                let prev = null;
                for (let dt = startDt; dt <= endDt; dt += stepSec) {{
                    const p = satStateAt(nowSec + dt);
                    const x = lonToX(p.lon), y = latToY(p.lat);
                    if (prev && Math.abs(x - prev.x) < mapW * 0.45) {{
                        mapCtx.beginPath(); mapCtx.moveTo(prev.x, prev.y); mapCtx.lineTo(x, y); mapCtx.stroke();
                    }}
                    prev = {{ x: x, y: y }};
                }}
            }}

            function drawSatMarker(ctx, x, y, radius) {{
                ctx.save();
                ctx.beginPath();
                ctx.arc(x, y, radius + 2.4, 0, Math.PI * 2);
                ctx.strokeStyle = 'rgba(12, 17, 24, 0.85)';
                ctx.lineWidth = 2.2;
                ctx.stroke();

                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                ctx.fillStyle = SAT_FILL;
                ctx.fill();
                ctx.lineWidth = 1.7;
                ctx.strokeStyle = '#ffffff';
                ctx.stroke();
                ctx.restore();
            }}

            function project3D(latDeg, lonDeg, centerLatDeg, centerLonDeg, cx, cy, r, altScale) {{
                const lat = latDeg * Math.PI / 180, lon = lonDeg * Math.PI / 180;
                const lat0 = centerLatDeg * Math.PI / 180, lon0 = centerLonDeg * Math.PI / 180;
                const dLon = lon - lon0;
                const cosC = Math.sin(lat0) * Math.sin(lat) + Math.cos(lat0) * Math.cos(lat) * Math.cos(dLon);
                const x = r * altScale * Math.cos(lat) * Math.sin(dLon);
                const y = -r * altScale * (Math.cos(lat0) * Math.sin(lat) - Math.sin(lat0) * Math.cos(lat) * Math.cos(dLon));
                return {{ x: cx + x, y: cy + y, visible: cosC > -0.02 }};
            }}

            function draw3DGlobe(cur, nowSec) {{
                globeCtx.clearRect(0, 0, globeW, globeH);
                globeCtx.fillStyle = '#0c1118';
                globeCtx.fillRect(0, 0, globeW, globeH);

                const cx = globeW * 0.5;
                const cy = globeH * 0.5;
                const r = Math.max(48, Math.min(globeW, globeH) * 0.42);

                const grad = globeCtx.createRadialGradient(cx - r * 0.32, cy - r * 0.32, r * 0.08, cx, cy, r);
                grad.addColorStop(0, '#1b2b3d'); grad.addColorStop(0.75, '#0f1926'); grad.addColorStop(1, '#080d14');
                globeCtx.fillStyle = grad;
                globeCtx.beginPath(); globeCtx.arc(cx, cy, r, 0, Math.PI * 2); globeCtx.fill();
                globeCtx.strokeStyle = 'rgba(145, 175, 200, 0.42)'; globeCtx.lineWidth = 1.2; globeCtx.stroke();

                globeCtx.save();
                globeCtx.beginPath();
                globeCtx.arc(cx, cy, r, 0, Math.PI * 2);
                globeCtx.clip();

                globeCtx.strokeStyle = 'rgba(205, 224, 214, 0.80)';
                globeCtx.lineWidth = 1.1;
                for (const ring of worldRings) {{
                    let prev = null;
                    globeCtx.beginPath();
                    for (let i = 0; i < ring.length; i++) {{
                        const [lon, lat] = ring[i];
                        const pt = project3D(lat, lon, cur.lat, cur.lon, cx, cy, r, 1.0);
                        if (!pt.visible) {{
                            prev = null;
                            continue;
                        }}
                        if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) > r * 0.28) {{
                            globeCtx.moveTo(pt.x, pt.y);
                        }} else {{
                            globeCtx.lineTo(pt.x, pt.y);
                        }}
                        prev = pt;
                    }}
                    globeCtx.stroke();
                }}
                globeCtx.restore();

                let prevArc = null;
                for (let dt = -1500; dt <= 1500; dt += 30) {{
                    const p = satStateAt(nowSec + dt);
                    const pt = project3D(p.lat, p.lon, cur.lat, cur.lon, cx, cy, r, 1.05);
                    if (!pt.visible) {{
                        prevArc = null;
                        continue;
                    }}
                    if (prevArc && Math.hypot(pt.x - prevArc.x, pt.y - prevArc.y) < r * 0.45) {{
                        globeCtx.strokeStyle = dt <= 0 ? 'rgba(120, 205, 235, 0.78)' : (IS_ALERT ? 'rgba(255, 95, 95, 0.90)' : 'rgba(255, 214, 82, 0.90)');
                        globeCtx.lineWidth = 1.6;
                        globeCtx.beginPath(); globeCtx.moveTo(prevArc.x, prevArc.y); globeCtx.lineTo(pt.x, pt.y); globeCtx.stroke();
                    }}
                    prevArc = pt;
                }}

                const gsPt = project3D(GS_LAT, GS_LON, cur.lat, cur.lon, cx, cy, r, 1.0);
                if (gsPt.visible) {{
                    globeCtx.fillStyle = '#eceff4';
                    globeCtx.beginPath();
                    globeCtx.moveTo(gsPt.x, gsPt.y - 4.5); globeCtx.lineTo(gsPt.x + 4.5, gsPt.y);
                    globeCtx.lineTo(gsPt.x, gsPt.y + 4.5); globeCtx.lineTo(gsPt.x - 4.5, gsPt.y);
                    globeCtx.closePath(); globeCtx.fill();
                }}

                const satPt = project3D(cur.lat, cur.lon, cur.lat, cur.lon, cx, cy, r, 1.06);
                drawSatMarker(globeCtx, satPt.x, satPt.y, 6.5);
            }}

            function draw() {{
                mapCtx.clearRect(0, 0, mapW, mapH);
                try {{
                    mapCtx.fillStyle = '#0d1520';
                    mapCtx.fillRect(0, 0, mapW, mapH);

                    for (const ring of worldRings) {{
                        mapCtx.beginPath();
                        let prevPt = null;
                        for (let i = 0; i < ring.length; i++) {{
                            const [lon, lat] = ring[i];
                            const x = lonToX(lon), y = latToY(lat);
                            if (!prevPt || Math.abs(x - prevPt.x) > mapW * 0.5) mapCtx.moveTo(x, y);
                            else mapCtx.lineTo(x, y);
                            prevPt = {{ x: x, y: y }};
                        }}
                        mapCtx.fillStyle = 'rgba(72, 98, 86, 0.48)'; mapCtx.fill();
                        mapCtx.strokeStyle = 'rgba(205, 224, 214, 0.82)'; mapCtx.lineWidth = 1.15; mapCtx.stroke();
                    }}

                    const nowSec = Date.now() / 1000;
                    const cur = satStateAt(nowSec);
                    const activePass = cur.inAos || FORCE_DL;

                    draw2DTrack(-PERIOD_S * 1.0, 0, 30, 'rgba(120, 205, 235, 0.75)', 1.5, nowSec);
                    draw2DTrack(0, PERIOD_S * 1.0, 30, IS_ALERT ? 'rgba(255, 95, 95, 0.90)' : 'rgba(255, 214, 82, 0.90)', 1.6, nowSec);
                    drawSphericalFootprint(MIN_EL);

                    const gsX = lonToX(GS_LON), gsY = latToY(GS_LAT);
                    mapCtx.fillStyle = '#eceff4';
                    mapCtx.beginPath();
                    mapCtx.moveTo(gsX, gsY - 5.5); mapCtx.lineTo(gsX + 5.5, gsY);
                    mapCtx.lineTo(gsX, gsY + 5.5); mapCtx.lineTo(gsX - 5.5, gsY);
                    mapCtx.closePath(); mapCtx.fill();

                    const satX = lonToX(cur.lon), satY = latToY(cur.lat);
                    drawSatMarker(mapCtx, satX, satY, 6.5);

                    const latStr = (cur.lat >= 0 ? '+' : '') + cur.lat.toFixed(1) + '°';
                    const lonStr = (cur.lon >= 0 ? '+' : '') + cur.lon.toFixed(1) + '°';
                    subsatEl.textContent = `SOLARIA-3U // ${{latStr}}, ${{lonStr}} // 550 km Dawn-Dusk J2 SSO`;
                    passEl.textContent = `RSOC ADL // ${{cur.inAos ? 'AOS' : (FORCE_DL ? 'SIM RX' : 'LOS')}} | EL ${{cur.elevDeg >= 0 ? '+' : ''}}${{cur.elevDeg.toFixed(1)}}° (${{cur.slantKm.toFixed(0)}} km)`;
                    passEl.style.color = activePass ? '#7fb08a' : '#cfd4dc';

                    draw3DGlobe(cur, nowSec);
                    syncFrameHeight();
                }} catch (err) {{
                    mapCtx.fillStyle = '#d96b6b';
                    mapCtx.font = '12px "JetBrains Mono", Consolas, monospace';
                    mapCtx.fillText('GROUND TRACK ERROR: ' + err.message, 12, 24);
                }}
                requestAnimationFrame(draw);
            }}
            requestAnimationFrame(draw);
        </script>
    """, height=640)

    guide_note(
        "<b>Ground Track &amp; 3D Globe:</b> Left 2D map shows the past ground track (blue), forward track (yellow, or red when in alert), Adelaide's dashed <code>7°</code> elevation footprint, Adelaide's white diamond marker, and the satellite's red/white marker. "
        "Right 3D globe centers on SOLARIA-3U's live latitude/longitude and shows the satellite, Adelaide ground station, and local orbital arc."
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
