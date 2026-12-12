import html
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
    }
    header[data-testid="stHeader"] { background-color: transparent; }
    .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; max-width: 1480px; }

    div[data-testid="stMetric"] {
        background-color: #131519;
        border: 1px solid #252830;
        border-radius: 2px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #848a96 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #eceff4 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 1.45rem !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] svg { display: none; }
    div[data-testid="stMetricDelta"] div {
        color: #848a96 !important;
        font-family: "JetBrains Mono", "Consolas", monospace !important;
        font-size: 0.74rem !important;
    }

    .ops-section-hdr {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.72rem;
        color: #7c828e;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        border-bottom: 1px solid #22252c;
        padding-bottom: 4px;
        margin-top: 10px;
        margin-bottom: 8px;
    }

    .strip-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        border: 1px solid #252830;
        background-color: #131519;
        border-radius: 2px;
        margin-bottom: 10px;
    }
    .strip-7 {
        display: grid;
        grid-template-columns: repeat(7, 1fr);
        border: 1px solid #252830;
        background-color: #131519;
        border-radius: 2px;
        margin-bottom: 12px;
    }
    .cell {
        padding: 8px 12px;
        border-right: 1px solid #22252c;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-variant-numeric: tabular-nums;
    }
    .cell:last-child { border-right: none; }
    .cell-k {
        color: #7c828e;
        font-size: 0.67rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .cell-v {
        color: #e2e6ed;
        font-size: 0.84rem;
        font-weight: 600;
        margin-top: 2px;
    }
    .st-nom { color: #7fb08a; }
    .st-warn { color: #d4a054; }
    .st-crit { color: #d96b6b; }

    .ops-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #131519;
        border: 1px solid #252830;
        border-left: 3px solid #6b7280;
        border-radius: 2px;
        padding: 7px 14px;
        margin-bottom: 12px;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.8rem;
        color: #cfd4dc;
    }
    .ops-bar-alert {
        border-left: 3px solid #c95656;
        background-color: #1a1315;
        color: #f0d4d4;
    }

    /* Fixed-height scrolling telemetry frame window (matches 330px chart) */
    .pkt-terminal {
        height: 330px;
        overflow-y: auto;
        background-color: #111317;
        border: 1px solid #252830;
        border-radius: 2px;
        padding: 10px 12px;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.72rem;
        line-height: 1.42;
        color: #cfd4dc;
        display: flex;
        flex-direction: column-reverse;
    }
    .pkt-entry {
        border-top: 1px solid #22252c;
        padding-top: 8px;
        margin-top: 8px;
    }
    .pkt-entry:last-child {
        border-top: none;
        padding-top: 0;
        margin-top: 0;
    }
    .pkt-hdr {
        color: #7c828e;
        font-size: 0.68rem;
        margin-bottom: 3px;
    }
    .pkt-hdr-alert {
        color: #d96b6b;
        font-weight: 700;
    }
    .pkt-pre {
        margin: 0;
        white-space: pre-wrap;
        word-break: break-word;
        color: #b8c0cc;
        font-family: inherit;
        font-size: inherit;
    }
    </style>
""", unsafe_allow_html=True)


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
def get_noaa_reference_telemetry():
    url = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    raw = pd.DataFrame(r.json())
    raw = raw[raw["energy"] == "0.1-0.8nm"].copy()
    raw["time"] = pd.to_datetime(raw["time_tag"])
    return raw.sort_values("time").tail(360)


def classify_flux_level(val: float):
    if val >= 1e-4:
        return f"X{val / 1e-4:.1f}", "CRITICAL / X-CLASS", "HIGH", "SEVERE_IONOSPHERIC_D_REGION"
    if val >= 1e-5:
        return f"M{min(val / 1e-5, 9.9):.1f}", "WARNING / M-CLASS", "HIGH", "MODERATE_GEOEFFECTIVE"
    if val >= 1e-6:
        return f"C{min(val / 1e-6, 9.9):.1f}", "ELEVATED / C-CLASS", "MEDIUM", "SUB_FLARE_MONITORING"
    return f"B{min(val / 1e-7, 9.9):.1f}", "NOMINAL / QUIET SUN", "LOW", "BACKGROUND_SOLAR_MINIMUM"


def compute_sso_ephemeris(now_utc: pd.Timestamp):
    """Compute instantaneous 550 km Dawn-Dusk SSO sub-satellite position & RSOC Lot 14 slant range."""
    period_s = 5739.0
    inc_rad = math.radians(97.6)
    epoch_s = now_utc.timestamp()
    arg_lat = (2.0 * math.pi * (epoch_s % period_s)) / period_s

    lat_deg = math.degrees(math.asin(math.sin(inc_rad) * math.sin(arg_lat)))
    utc_hours = now_utc.hour + now_utc.minute / 60.0 + now_utc.second / 3600.0
    raan_deg = (90.0 - utc_hours * 15.0) % 360.0
    lon_node = math.degrees(math.atan2(math.cos(inc_rad) * math.sin(arg_lat), math.cos(arg_lat)))
    lon_deg = ((raan_deg + lon_node + 180.0) % 360.0) - 180.0

    # Great-circle distance to Saber RSOC, McEwin Building, Lot Fourteen (-34.9203 S, 138.6086 E)
    gs_lat, gs_lon = math.radians(-34.9203), math.radians(138.6086)
    s_lat, s_lon = math.radians(lat_deg), math.radians(lon_deg)
    dlat, dlon = s_lat - gs_lat, s_lon - gs_lon
    a = math.sin(dlat / 2) ** 2 + math.cos(gs_lat) * math.cos(s_lat) * math.sin(dlon / 2) ** 2
    ground_km = 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(a)))
    slant_km = math.sqrt(ground_km ** 2 + 550.0 ** 2)
    in_aos = ground_km <= 2350.0
    return lat_deg, lon_deg, slant_km, in_aos


def run_onboard_pipeline(flux_arr: np.ndarray, times_arr: np.ndarray, model, simulated_injection: bool, frame_seq: int):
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
        np.mean(d1), np.max(d1), np.mean(
