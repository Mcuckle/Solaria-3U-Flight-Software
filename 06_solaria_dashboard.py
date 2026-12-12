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

    /* Clean Decoded Telemetry Packet Inspector (330px fixed height) */
    .pkt-box {
        height: 330px;
        background-color: #131519;
        border: 1px solid #252830;
        border-radius: 2px;
        padding: 10px 14px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
    }
    .pkt-top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #22252c;
        padding-bottom: 6px;
        margin-bottom: 6px;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.72rem;
    }
    .pkt-group-title {
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.64rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 5px;
        margin-bottom: 2px;
    }
    .pkt-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 2px 0;
        border-bottom: 1px solid #1b1e24;
        font-size: 0.77rem;
    }
    .pkt-row:last-child { border-bottom: none; }
    .pkt-k { color: #8b909a; }
    .pkt-v {
        font-family: "JetBrains Mono", "Consolas", monospace;
        color: #e2e6ed;
        font-weight: 500;
        font-variant-numeric: tabular-nums;
    }
    .pkt-feed {
        margin-top: 6px;
        padding-top: 5px;
        border-top: 1px solid #22252c;
        height: 62px;
        overflow-y: auto;
        font-family: "JetBrains Mono", "Consolas", monospace;
        font-size: 0.69rem;
        color: #7c828e;
    }
    .pkt-feed-line {
        padding: 1px 0;
        display: flex;
        justify-content: space-between;
    }
    </style>
""", unsafe_allow_html=True)

# Real J2-perturbed 550 km Dawn-Dusk SSO parameters & RSOC Adelaide Lot 14 ground station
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
        return f"X{val / 1e-4:.1f}", "CRITICAL / X-CLASS", "HIGH", "Severe Ionospheric D-Region"
    if val >= 1e-5:
        return f"M{min(val / 1e-5, 9.9):.1f}", "WARNING / M-CLASS", "HIGH", "Moderate Geoeffective"
    if val >= 1e-6:
        return f"C{min(val / 1e-6, 9.9):.1f}", "ELEVATED / C-CLASS", "MEDIUM", "Sub-Flare Monitoring"
    return f"B{min(val / 1e-7, 9.9):.1f}", "NOMINAL / QUIET SUN", "LOW", "Background Solar Minimum"


def sso_state_at_epoch(epoch_s: float):
    """
    Propagate a circular 550 km Dawn-Dusk Sun-Synchronous Orbit with J2 nodal regression
    and Earth rotation (GMST / sub-solar RAAN lock), returning sub-satellite lat/lon,
    slant range (km), elevation angle (deg), and azimuth (deg) from RSOC Adelaide Lot 14.
    """
    inc = math.radians(INC_DEG)
    # Nodal orbital period including first-order J2 secular correction
    n_kep = math.sqrt(MU_KM3_S2 / (SMA_KM ** 3))
    p_over_a = 1.0  # circular orbit e = 0
    raan_dot_rad_s = (
        -1.5 * n_kep * J2 * ((R_EARTH_KM / (SMA_KM * p_over_a)) ** 2) * math.cos(inc)
    )
    arg_lat_dot_rad_s = n_kep * (
        1.0 + 1.5 * J2 * ((R_EARTH_KM / (SMA_KM * p_over_a)) ** 2) * (4.0 - 5.0 * (math.sin(inc) ** 2))
    )
    nodal_period_s = (2.0 * math.pi) / arg_lat_dot_rad_s

    # Anchor epoch at J2000.0 (2000-01-01T12:00:00Z = 946728000 s) with Dawn-Dusk RAAN aligned to Sun
    dt_j2000 = epoch_s - 946728000.0
    # Approximate solar ecliptic longitude & RAAN for dawn-dusk plane (+90 deg quadrature)
    days_j2000 = dt_j2000 / 86400.0
    sun_lon_deg = (280.460 + 0.9856474 * days_j2000) % 360.0
    raan0_deg = (sun_lon_deg + 90.0) % 360.0
    raan_eci_deg = (raan0_deg + math.degrees(raan_dot_rad_s * dt_j2000)) % 360.0

    # Greenwich Mean Sidereal Time (approx) to convert ECI longitude to ECEF / geodetic longitude
    gmst_deg = (280.46061837 + 360.98564736629 * days_j2000) % 360.0

    u = (arg_lat_dot_rad_s * dt_j2000) % (2.0 * math.pi)
    raan_eci = math.radians(raan_eci_deg)

    # Position in ECI (km)
    x_eci = SMA_KM * (math.cos(raan_eci) * math.cos(u) - math.sin(raan_eci) * math.sin(u) * math.cos(inc))
    y_eci = SMA_KM * (math.sin(raan_eci) * math.cos(u) + math.cos(raan_eci) * math.sin(u) * math.cos(inc))
    z_eci = SMA_KM * (math.sin(u) * math.sin(inc))

    # Rotate ECI -> ECEF around Z by -GMST
    gmst = math.radians(gmst_deg)
    x_ecef = math.cos(gmst) * x_eci + math.sin(gmst) * y_eci
    y_ecef = -math.sin(gmst) * x_eci + math.cos(gmst) * y_eci
    z_ecef = z_eci

    r_xy = math.hypot(x_ecef, y_ecef)
    lat_deg = math.degrees(math.atan2(z_ecef, r_xy))
    lon_deg = ((math.degrees(math.atan2(y_ecef, x_ecef)) + 180.0) % 360.0) - 180.0

    # Ground station ECEF (km)
    gs_lat = math.radians(GS_LAT_DEG)
    gs_lon = math.radians(GS_LON_DEG)
    gs_r = R_EARTH_KM + GS_ALT_KM
    gs_x = gs_r * math.cos(gs_lat) * math.cos(gs_lon)
    gs_y = gs_r * math.cos(gs_lat) * math.sin(gs_lon)
    gs_z = gs_r * math.sin(gs_lat)

    # Topocentric ENU vector from Adelaide ground station to spacecraft
    dx, dy, dz = x_ecef - gs_x, y_ecef - gs_y, z_ecef - gs_z
    slant_km = math.sqrt(dx * dx + dy * dy + dz * dz)

    east = -math.sin(gs_lon) * dx + math.cos(gs_lon) * dy
    north = -math.sin(gs_lat) * math.cos(gs_lon) * dx - math.sin(gs_lat) * math.sin(gs_lon) * dy + math.cos(gs_lat) * dz
    up = math.cos(gs_lat) * math.cos(gs_lon) * dx + math.cos(gs_lat) * math.sin(gs_lon) * dy + math.sin(gs_lat) * dz

    horiz_km = math.hypot(east, north)
    elev_deg = math.degrees(math.atan2(up, horiz_km))
    az_deg = math.degrees(math.atan2(east, north)) % 360.0
    in_aos = elev_deg >= MIN_ELEV_DEG

    return lat_deg, lon_deg, slant_km, elev_deg, az_deg, in_aos, nodal_period_s


def compute_sso_ephemeris(now_utc: pd.Timestamp):
    return sso_state_at_epoch(now_utc.timestamp())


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
        np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
    ]])

    pred = int(model.predict(features)[0])
    conf = float(np.max(model.predict_proba(features)[0])) * 100.0

    current_flux = float(flux_arr[-1])
    sample_utc = pd.to_datetime(times_arr[-1]).strftime("%Y-%m-%d %H:%M UTC")
    f_class, alert_level, priority, sci_tag = classify_flux_level(current_flux)
    if pred == 1 and priority == "LOW":
        priority = "HIGH"

    ai_state = "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)"
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    packet = {
        "mission_id": "SOLARIA-3U",
        "frame_seq": frame_seq,
        "ground_station": "RSOC-ADELAIDE-LOT14",
        "ground_station_coords": {"lat": GS_LAT_DEG, "lon": GS_LON_DEG, "elev_mask_deg": MIN_ELEV_DEG},
        "sample_timestamp_utc": sample_utc,
        "data_source_provenance": {
            "reference_feed": "NOAA GOES-19 XRS (0.1-0.8 nm)",
            "payload_mode": "SIMULATED_X4.2_INJECTION" if simulated_injection else "SIMULATED_ONBOARD_SENSOR_EMULATION"
        },
        "science_summary": {
            "noaa_flare_class": f_class,
            "peak_flux_w_m2": round(current_flux, 8),
            "5min_flux_gradient_wm2_min": round(float(np.mean(d1)), 10),
            "scientific_significance": sci_tag
        },
        "onboard_ai": {
            "model": "RandomForest-50T-D5 (53.5 KB)",
            "classification": ai_state,
            "major_flare_flag": bool(pred == 1),
            "confidence": round(conf / 100.0, 3),
            "pipeline_latency_ms": inference_ms
        },
        "downlink_control": {
            "priority": priority,
            "raw_buffer_bytes": raw_buffer_bytes,
            "compressed_packet_bytes": 0
        }
    }

    packet["downlink_control"]["compressed_packet_bytes"] = len(json.dumps(packet).encode("utf-8"))
    compressed_bytes = packet["downlink_control"]["compressed_packet_bytes"]
    reduction_pct = (1.0 - (compressed_bytes / raw_buffer_bytes)) * 100.0

    return {
        "current_flux": current_flux,
        "flux_grad": float(np.mean(d1)),
        "sample_utc": sample_utc,
        "f_class": f_class,
        "alert_level": alert_level,
        "priority": priority,
        "sci_tag": sci_tag,
        "pred": pred,
        "ai_state": ai_state,
        "conf": conf,
        "inference_ms": inference_ms,
        "raw_bytes": raw_buffer_bytes,
        "compressed_bytes": compressed_bytes,
        "reduction_pct": reduction_pct,
        "packet": packet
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
        f_cls, _, prio, _ = classify_flux_level(val)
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
                "Event": "GROUND LINK LOCK",
                "Class": f_cls,
                "AI Output": ai_label,
                "Priority": prio,
                "Log Message": f"RSOC Lot 14 ingesting NOAA GOES-19 reference stream ({val:.2e} W/m²)"
            })
        else:
            if band != prev_band:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event": "SOLAR REGIME SHIFT",
                    "Class": f_cls,
                    "AI Output": ai_label,
                    "Priority": prio,
                    "Log Message": f"X-ray flux transitioned {prev_band}-class -> {f_cls} ({val:.2e} W/m²)"
                })
            if ai_label != prev_ai:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event": "AI / QUEUE UPDATE",
                    "Class": f_cls,
                    "AI Output": ai_label,
                    "Priority": prio,
                    "Log Message": f"Classifier state {ai_label}; downlink queue set to {prio}"
                })

        prev_band = band
        prev_ai = ai_label

    return events[-8:]


ai_model = load_trained_ai()

# Header + Real-Time 1 Hz Browser UTC & Adelaide Local Clock + Controls
col_title, col_clock, col_demo = st.columns([3.0, 2.0, 1.0])
with col_title:
    st.markdown(
        "<div style='font-family:monospace; font-size:1.12rem; font-weight:700; color:#eceff4; letter-spacing:0.03em;'>"
        "SOLARIA-3U // RSOC GROUND CONTROL &amp; FLIGHT TELEMETRY</div>"
        "<div style='font-family:monospace; font-size:0.74rem; color:#7c828e; margin-top:2px;'>"
        "550 km J2 SSO (97.6°) | RSOC LOT 14 (-34.9203°S, 138.6086°E, 7° MASK) | STORE &amp; FORWARD DOWNLINK"
        "</div>",
        unsafe_allow_html=True
    )

with col_clock:
    components.html("""
        <div style="
            background:#131519; border:1px solid #252830; border-radius:2px;
            padding:6px 12px; font-family:'JetBrains Mono',Consolas,monospace;
            display:flex; justify-content:space-between; align-items:center;
            color:#d8dce3; font-size:12px; font-variant-numeric:tabular-nums;
        ">
            <div>
                <div style="color:#7c828e; font-size:9px; letter-spacing:0.04em;">MISSION UTC / ADELAIDE LOCAL</div>
                <div id="utc_clock" style="font-weight:700; color:#eceff4; font-size:12px; margin-top:1px;">--:--:-- UTC</div>
                <div id="adl_clock" style="font-weight:600; color:#9bb0c1; font-size:11px; margin-top:1px;">--:--:-- ACDT</div>
            </div>
            <div style="text-align:right;">
                <div style="color:#7c828e; font-size:9px; letter-spacing:0.04em;">NEXT POLL</div>
                <div id="poll_cd" style="font-weight:700; color:#7fb08a; font-size:13px; margin-top:2px;">60s</div>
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
                const utcIso = now.toISOString().replace('T', ' ').substring(0, 19) + ' UTC';
                document.getElementById('utc_clock').textContent = utcIso;

                const parts = Object.fromEntries(adlFmt.formatToParts(now).map(p => [p.type, p.value]));
                const adlStr = `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:${parts.second} ${parts.timeZoneName}`;
                document.getElementById('adl_clock').textContent = adlStr;

                sec = sec <= 1 ? 60 : sec - 1;
                document.getElementById('poll_cd').textContent = sec + 's';
            }
            tick();
            setInterval(tick, 1000);
        </script>
    """, height=66)

with col_demo:
    inject_flare = st.toggle("Inject X4.2 Flare", value=False)
    force_downlink = st.button("Simulate Adelaide Pass RX", use_container_width=True)


@st.fragment(run_every="60s")
def render_mission_console():
    if "frame_seq" not in st.session_state:
        st.session_state.frame_seq = 0
    st.session_state.frame_seq += 1

    now_utc = pd.Timestamp.now(tz="UTC")
    lat_deg, lon_deg, slant_km, elev_deg, az_deg, in_aos, period_s = compute_sso_ephemeris(now_utc)
    link_active = in_aos or force_downlink

    base_df = get_noaa_reference_telemetry().copy()
    flux = base_df["flux"].values.copy()
    times = base_df["time"].values

    if inject_flare:
        sim_ramp = np.array([2.4e-6, 8.5e-6, 1.8e-5, 6.5e-5, 1.9e-4, 3.1e-4, 3.8e-4, 4.2e-4])
        flux[-len(sim_ramp):] = sim_ramp

    res = run_onboard_pipeline(flux, times, ai_model, inject_flare, st.session_state.frame_seq)
    is_alert = res["pred"] == 1 or res["current_flux"] >= 1e-5

    # Store-and-forward queue: buffer frames onboard until Adelaide AOS (or forced pass test)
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
        elev_tag = f"{elev_deg:.1f}° (SIM PASS)" if (force_downlink and not in_aos) else f"{elev_deg:.1f}°"
        flushed_bytes = 0
        flushed_count = len(st.session_state.tx_buffer)
        for item in st.session_state.tx_buffer:
            flushed_bytes += item["bytes"]
            st.session_state.rx_archive.append({
                "RX Timestamp (UTC)": rx_stamp,
                "Frame": f"#{item['seq']:04d}",
                "Ground Station": "RSOC Adelaide Lot 14 (-34.9203°S, 138.6086°E)",
                "Elev": elev_tag,
                "Class": item["f_class"],
                "Priority": item["priority"],
                "Size (B)": item["bytes"],
                "Status": "DOWNLINKED / ACK"
            })
        st.session_state.tx_buffer = []
        st.session_state.rx_archive = st.session_state.rx_archive[-12:]

        if "event_log" in st.session_state:
            st.session_state.event_log.append({
                "Timestamp (UTC)": rx_stamp,
                "Event": "ADELAIDE PASS DOWNLINK",
                "Class": res["f_class"],
                "AI Output": res["ai_state"],
                "Priority": res["priority"],
                "Log Message": f"Downlinked {flushed_count} buffered frame(s) ({flushed_bytes} B) to RSOC Lot 14 at EL {elev_tag}"
            })
            st.session_state.event_log = st.session_state.event_log[-10:]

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
        st.session_state.packet_stream = st.session_state.packet_stream[-8:]

    if "event_log" not in st.session_state:
        st.session_state.event_log = build_seed_timeline(base_df, ai_model)
        st.session_state.last_sig = None
        st.session_state.last_sample_ts = res["sample_utc"]

    if st.session_state.last_sample_ts != res["sample_utc"] and not inject_flare:
        st.session_state.event_log.append({
            "Timestamp (UTC)": res["sample_utc"],
            "Event": "NOAA FRAME INGEST",
            "Class": res["f_class"],
            "AI Output": res["ai_state"],
            "Priority": res["priority"],
            "Log Message": f"Frame #{st.session_state.frame_seq:04d} ingested: {res['f_class']} ({res['current_flux']:.2e} W/m²)"
        })
        st.session_state.event_log = st.session_state.event_log[-10:]
        st.session_state.last_sample_ts = res["sample_utc"]

    current_sig = (res["f_class"][0], res["ai_state"], res["priority"], inject_flare)
    if st.session_state.last_sig != current_sig:
        if st.session_state.last_sig is not None:
            if inject_flare:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Event": "X4.2 FLARE INJECTION",
                    "Class": res["f_class"],
                    "AI Output": res["ai_state"],
                    "Priority": res["priority"],
                    "Log Message": (
                        f"Flux spike {res['current_flux']:.2e} W/m² -> RF {res['ai_state']} "
                        f"({res['conf']:.1f}%) -> Packet {res['compressed_bytes']} B ({res['reduction_pct']:.1f}% saved) -> {res['priority']}"
                    )
                })
            else:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Event": "NOMINAL RECOVERY",
                    "Class": res["f_class"],
                    "AI Output": res["ai_state"],
                    "Priority": res["priority"],
                    "Log Message": f"Reverted to NOAA GOES-19 baseline {res['f_class']} ({res['current_flux']:.2e} W/m²)"
                })
            st.session_state.event_log = st.session_state.event_log[-10:]
        st.session_state.last_sig = current_sig

    buffered_count = len(st.session_state.tx_buffer)
    buffered_bytes = sum(x["bytes"] for x in st.session_state.tx_buffer)

    # 01 // Ground Segment & Orbital Pass Geometry
    st.markdown('<div class="ops-section-hdr">01 // Ground Segment, RF Link &amp; J2 SSO Ephemeris</div>', unsafe_allow_html=True)
    if link_active:
        rx_label = f"DOWNLINKING -> RSOC ADL (EL {elev_deg:.1f}°)"
        rx_cls = "st-nom"
    else:
        rx_label = f"BUFFERED ONBOARD ({buffered_count} PKT / {buffered_bytes} B)"
        rx_cls = "st-warn" if is_alert else "cell-v"

    pass_label = (
        f"AOS ACTIVE (EL {elev_deg:+.1f}°, {slant_km:,.0f} km)"
        if in_aos else f"LOS / EL {elev_deg:+.1f}° ({slant_km:,.0f} km)"
    )
    pass_cls = "st-nom" if in_aos else "cell-v"

    st.markdown(f"""
        <div class="strip-4">
            <div class="cell">
                <div class="cell-k">Adelaide Ground Link</div>
                <div class="cell-v {pass_cls}">{"AOS LOCK (S-BAND)" if link_active else "STORE &amp; FORWARD"}</div>
            </div>
            <div class="cell">
                <div class="cell-k">RSOC Lot 14 (-34.92°S, 138.61°E)</div>
                <div class="cell-v {pass_cls}">{pass_label}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Downlink Queue</div>
                <div class="cell-v {rx_cls}">{rx_label}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Latest NOAA Sample</div>
                <div class="cell-v">{res["sample_utc"]}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 02 // Spacecraft Bus Health [SIM]
    st.markdown(
        '<div class="ops-section-hdr">02 // Spacecraft Bus Telemetry [Simulated Hardware State]</div>',
        unsafe_allow_html=True
    )
    if inject_flare:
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
            <div class="cell">
                <div class="cell-k">Batt Voltage [SIM]</div>
                <div class="cell-v {v_cls}">{v_bat}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Batt SoC [SIM]</div>
                <div class="cell-v st-nom">{soc}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Solar Gen [SIM]</div>
                <div class="cell-v">{p_sol}</div>
            </div>
            <div class="cell">
                <div class="cell-k">OBC Temp [SIM]</div>
                <div class="cell-v">{t_obc}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Payload Temp [SIM]</div>
                <div class="cell-v">{t_pay}</div>
            </div>
            <div class="cell">
                <div class="cell-k">CPU Load [SIM]</div>
                <div class="cell-v {cpu_cls}">{cpu}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Storage [SIM]</div>
                <div class="cell-v">{stor}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Status Line
    bar_cls = "ops-bar ops-bar-alert" if is_alert else "ops-bar"
    status_txt = (
        f"ALERT // {res['f_class']} EVENT — {'DOWNLINKING TO RSOC ADELAIDE' if link_active else f'QUEUED ONBOARD ({buffered_count} PKT)'}"
        if is_alert else (
            "NOMINAL // DOWNLINKING TO RSOC ADELAIDE LOT 14"
            if link_active else f"NOMINAL // J2 SSO PROPAGATION ({buffered_count} PKT BUFFERED FOR NEXT ADELAIDE PASS)"
        )
    )
    prov_txt = (
        "INPUT: SIMULATED X4.2 INJECTION"
        if inject_flare else "INPUT: NOAA GOES-19 EXT REF -> SIM PAYLOAD"
    )
    st.markdown(f"""
        <div class="{bar_cls}">
            <span>{status_txt}</span>
            <span>{prov_txt}</span>
        </div>
    """, unsafe_allow_html=True)

    # 03 // Payload & AI KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Solar X-Ray Class", res["f_class"], f"{res['current_flux']:.2e} W/m²", delta_color="off")
    m2.metric("Onboard AI Output", res["ai_state"], f"{res['conf']:.1f}% conf | {res['inference_ms']} ms", delta_color="off")
    m3.metric("Downlink Priority", res["priority"], res["alert_level"], delta_color="off")
    m4.metric(
        "Bandwidth Reduction",
        f"{res['reduction_pct']:.1f}%",
        f"{res['compressed_bytes']} B pkt / {res['raw_bytes']:,} B raw",
        delta_color="off"
    )

    # 04 // Time-Series Trace & Clean Decoded Downlink Frame Inspector
    col_chart, col_json = st.columns([2, 1])

    with col_chart:
        st.markdown('<div class="ops-section-hdr">03 // X-Ray Flux Trace (0.1–0.8 nm, 6h Window)</div>', unsafe_allow_html=True)
        plot_df = pd.DataFrame({
            "UTC": pd.to_datetime(times),
            "Flux": flux
        })
        thresholds = pd.DataFrame([
            {"Level": "X-CLASS (1e-4)", "Value": 1e-4, "Color": "#8c4646"},
            {"Level": "M-CLASS (1e-5)", "Value": 1e-5, "Color": "#8a6d3b"},
            {"Level": "C-CLASS (1e-6)", "Value": 1e-6, "Color": "#4c6b53"},
        ])

        flux_line = alt.Chart(plot_df).mark_line(
            color="#d96b6b" if inject_flare else "#9bb0c1",
            strokeWidth=1.8
        ).encode(
            x=alt.X(
                "UTC:T",
                title="UTC",
                axis=alt.Axis(gridColor="#1b1e24", domainColor="#2c303a", labelColor="#7c828e", titleColor="#7c828e")
            ),
            y=alt.Y(
                "Flux:Q",
                scale=alt.Scale(type="log", domain=[1e-8, 1e-3]),
                axis=alt.Axis(
                    format=".0e",
                    title="Flux (W/m²)",
                    gridColor="#1b1e24",
                    domainColor="#2c303a",
                    labelColor="#7c828e",
                    titleColor="#7c828e"
                )
            ),
            tooltip=[alt.Tooltip("UTC:T", format="%H:%M UTC"), alt.Tooltip("Flux:Q", format=".2e")]
        )

        rules = alt.Chart(thresholds).mark_rule(strokeDash=[3, 3], strokeWidth=1.0).encode(
            y="Value:Q",
            color=alt.Color("Color:N", scale=None)
        )

        labels = alt.Chart(thresholds).mark_text(
            align="left", dx=4, dy=-5, fontSize=10, font="monospace"
        ).encode(
            x=alt.value(0),
            y="Value:Q",
            text="Level:N",
            color=alt.Color("Color:N", scale=None)
        )

        layers = flux_line + rules + labels

        if inject_flare:
            peak_pt = pd.DataFrame([{
                "UTC": pd.to_datetime(times[-1]),
                "Flux": res["current_flux"],
                "Tag": f"SIM {res['f_class']} PEAK"
            }])
            marker = alt.Chart(peak_pt).mark_point(
                size=75, filled=True, color="#d96b6b", stroke="#eceff4", strokeWidth=1.2
            ).encode(x="UTC:T", y="Flux:Q")
            marker_text = alt.Chart(peak_pt).mark_text(
                align="right", dx=-8, dy=-8, fontSize=10, font="monospace", fontWeight="bold", color="#e5a3a3"
            ).encode(x="UTC:T", y="Flux:Q", text="Tag:N")
            layers = layers + marker + marker_text

        st.altair_chart(
            layers.properties(height=330).configure_view(stroke="#252830", fill="#111317"),
            use_container_width=True
        )

    with col_json:
        st.markdown('<div class="ops-section-hdr">04 // Decoded Downlink Telemetry Frame</div>', unsafe_allow_html=True)
        prio_cls = "st-crit" if is_alert else "st-nom"
        mode_short = "SIMULATED X4.2 INJECTION" if inject_flare else "SIM PAYLOAD (GOES-19 REF)"
        tx_state_str = "TX -> RSOC ADELAIDE" if link_active else f"QUEUED ({buffered_count} PKT)"

        feed_lines = []
        for item in reversed(st.session_state.packet_stream):
            c_cls = "st-crit" if item["alert"] else "st-nom"
            dl_tag = "RX-ADL" if item["downlinked"] else "BUF"
            feed_lines.append(
                f'<div class="pkt-feed-line">'
                f'<span>#{item["seq"]:04d} &bull; {item["rx_utc"]} [{dl_tag}]</span>'
                f'<span class="{c_cls}">{item["f_class"]} &bull; {item["priority"]} &bull; {item["bytes"]} B</span>'
                f'</div>'
            )

        st.markdown(f"""
            <div class="pkt-box">
                <div>
                    <div class="pkt-top-bar">
                        <span style="color:#eceff4; font-weight:700;">FRAME #{st.session_state.frame_seq:04d} ({tx_state_str})</span>
                        <span class="{prio_cls}" style="font-weight:700;">PRIORITY: {res["priority"]}</span>
                    </div>
                    <div class="pkt-group-title">Routing &amp; Provenance</div>
                    <div class="pkt-row"><span class="pkt-k">Target Station</span><span class="pkt-v">RSOC-ADELAIDE-LOT14</span></div>
                    <div class="pkt-row"><span class="pkt-k">Sample Epoch</span><span class="pkt-v">{res["sample_utc"]}</span></div>
                    <div class="pkt-row"><span class="pkt-k">Input Mode</span><span class="pkt-v">{mode_short}</span></div>
                    <div class="pkt-group-title">Payload &amp; Edge AI</div>
                    <div class="pkt-row"><span class="pkt-k">Flare Class / Flux</span><span class="pkt-v {prio_cls}">{res["f_class"]} ({res["current_flux"]:.2e} W/m²)</span></div>
                    <div class="pkt-row"><span class="pkt-k">5-Min Flux Slope</span><span class="pkt-v">{res["flux_grad"]:+.2e} W/m²/m</span></div>
                    <div class="pkt-row"><span class="pkt-k">Significance</span><span class="pkt-v">{res["sci_tag"]}</span></div>
                    <div class="pkt-row"><span class="pkt-k">AI Output / Latency</span><span class="pkt-v">{res["ai_state"]} ({res["conf"]:.1f}% | {res["inference_ms"]} ms)</span></div>
                    <div class="pkt-row"><span class="pkt-k">Packet Footprint</span><span class="pkt-v">{res["compressed_bytes"]} B (from {res["raw_bytes"]:,} B)</span></div>
                </div>
                <div class="pkt-feed">
                    {"".join(feed_lines)}
                </div>
            </div>
        """, unsafe_allow_html=True)

    # 05 // Left-Aligned 2:1 Ground-Track Map + Live 3D Globe View Side-by-Side (J2 SSO + Adelaide Elevation Mask)
    st.markdown(
        '<div class="ops-section-hdr">05 // Live J2 SSO Ground Track &amp; 3D Orbital View (550 km, 97.6°, RSOC Adelaide -34.9203°S, 138.6086°E)</div>',
        unsafe_allow_html=True
    )
    alert_js = "true" if is_alert else "false"
    force_dl_js = "true" if force_downlink else "false"
    components.html(f"""
        <div id="geo_bar" style="
            background:#0d1218; border:1px solid #252830; border-radius:2px; padding:8px 10px;
            font-family:'JetBrains Mono',Consolas,monospace; color:#cfd4dc;
        ">
            <div style="
                display:flex; justify-content:space-between; align-items:center;
                font-size:11px; padding-bottom:6px; margin-bottom:8px;
                border-bottom:1px solid #1e242e; font-variant-numeric:tabular-nums;
            ">
                <span id="gtrack_subsat">SOLARIA-3U // SUB-SAT: --.-°, ---.-°</span>
                <span id="gtrack_pass">RSOC ADELAIDE (-34.9203°S, 138.6086°E) // EL --.-°</span>
            </div>
            <div id="geo_split" style="display:flex; gap:12px; align-items:flex-start; width:100%;">
                <div style="flex:0 0 auto;">
                    <div style="font-size:10px; color:#7c828e; margin-bottom:4px;">2D GROUND TRACK (2:1 EQUIRECTANGULAR, 7° EL MASK)</div>
                    <canvas id="map_canvas" style="display:block; border:1px solid #1d242e;"></canvas>
                </div>
                <div style="flex:1 1 0; min-width:220px;">
                    <div style="font-size:10px; color:#7c828e; margin-bottom:4px;">3D ORBITAL GLOBE VIEW (SOLARIA-3U)</div>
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
            const ALT = {ALT_KM};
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

            if (typeof topojson !== 'undefined') {{
                fetch('https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json')
                    .then(r => r.ok ? r.json() : Promise.reject())
                    .then(topo => {{
                        const geo = topojson.feature(topo, topo.objects.countries);
                        const rings = [];
                        for (const feat of geo.features) {{
                            const g = feat.geometry;
                            if (!g) continue;
                            if (g.type === 'Polygon') {{
                                for (const ring of g.coordinates) rings.push(ring);
                            }} else if (g.type === 'MultiPolygon') {{
                                for (const poly of g.coordinates) {{
                                    for (const ring of poly) rings.push(ring);
                                }}
                            }}
                        }}
                        if (rings.length > 20) worldRings = rings;
                    }})
                    .catch(() => {{}});
            }}

            let mapW = 780;
            let mapH = 390;
            let globeW = 360;
            let globeH = 390;

            function resize() {{
                const wrap = document.getElementById('geo_bar');
                const availW = Math.max(360, (wrap ? wrap.clientWidth - 22 : 1200));
                const isStacked = availW < 780;
                const split = document.getElementById('geo_split');
                split.style.flexDirection = isStacked ? 'column' : 'row';

                if (isStacked) {{
                    const maxH = 380;
                    if (availW >= maxH * 2) {{ mapH = maxH; mapW = maxH * 2; }}
                    else {{ mapW = availW; mapH = Math.floor(availW / 2); }}
                    globeW = availW;
                    globeH = 340;
                }} else {{
                    const maxH = 390;
                    const desiredMapW = Math.min(maxH * 2, Math.floor(availW * 0.64));
                    mapW = desiredMapW;
                    mapH = Math.floor(mapW / 2);
                    globeW = Math.max(240, availW - mapW - 14);
                    globeH = mapH;
                }}

                mapCanvas.style.width = mapW + 'px';
                mapCanvas.style.height = mapH + 'px';
                globeCanvas.style.width = globeW + 'px';
                globeCanvas.style.height = globeH + 'px';

                const dpr = window.devicePixelRatio || 1;
                mapCanvas.width = Math.floor(mapW * dpr);
                mapCanvas.height = Math.floor(mapH * dpr);
                mapCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

                globeCanvas.width = Math.floor(globeW * dpr);
                globeCanvas.height = Math.floor(globeH * dpr);
                globeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
            }}
            resize();
            window.addEventListener('resize', resize);

            function lonToX(lon) {{ return ((lon + 180) / 360) * mapW; }}
            function latToY(lat) {{ return ((90 - lat) / 180) * mapH; }}

            function satStateAt(epochSec) {{
                const dtJ2000 = epochSec - 946728000.0;
                const daysJ2000 = dtJ2000 / 86400.0;
                const sunLonDeg = (280.460 + 0.9856474 * daysJ2000) % 360.0;
                const raan0Deg = (sunLonDeg + 90.0) % 360.0;
                const raanEci = (raan0Deg * Math.PI / 180) + RAAN_DOT * dtJ2000;
                const u = (U_DOT * dtJ2000) % (2.0 * Math.PI);

                const xEci = SMA * (Math.cos(raanEci) * Math.cos(u) - Math.sin(raanEci) * Math.sin(u) * Math.cos(INC));
                const yEci = SMA * (Math.sin(raanEci) * Math.cos(u) + Math.cos(raanEci) * Math.sin(u) * Math.cos(INC));
                const zEci = SMA * (Math.sin(u) * Math.sin(INC));

                const gmst = ((280.46061837 + 360.98564736629 * daysJ2000) % 360.0) * Math.PI / 180;
                const xEcef = Math.cos(gmst) * xEci + Math.sin(gmst) * y_eci;
                const yEcef = -Math.sin(gmst) * xEci + Math.cos(gmst) * yEci;
                const zEcef = zEci;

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
                const azDeg = ((Math.atan2(east, north) * 180 / Math.PI) % 360 + 360) % 360;
                return {{ lat: lat, lon: lon, slantKm: slantKm, elevDeg: elevDeg, azDeg: azDeg, inAos: elevDeg >= MIN_EL }};
            }}

            function draw2DTrack(startDt, endDt, stepSec, color, width, drawTicks, nowSec) {{
                mapCtx.strokeStyle = color;
                mapCtx.lineWidth = width;
                let prev = null;
                let idx = 0;
                for (let dt = startDt; dt <= endDt; dt += stepSec) {{
                    const p = satStateAt(nowSec + dt);
                    const x = lonToX(p.lon);
                    const y = latToY(p.lat);
                    if (prev && Math.abs(x - prev.x) < mapW * 0.45) {{
                        mapCtx.beginPath();
                        mapCtx.moveTo(prev.x, prev.y);
                        mapCtx.lineTo(x, y);
                        mapCtx.stroke();

                        if (drawTicks && (idx % 6 === 0)) {{
                            const dx = x - prev.x;
                            const dy = y - prev.y;
                            const len = Math.hypot(dx, dy) || 1;
                            const nx = (-dy / len) * 3.2;
                            const ny = (dx / len) * 3.2;
                            mapCtx.beginPath();
                            mapCtx.moveTo(x - nx, y - ny);
                            mapCtx.lineTo(x + nx, y + ny);
                            mapCtx.stroke();
                        }}
                    }}
                    prev = {{ x: x, y: y }};
                    idx++;
                }}
            }}

            function project3D(latDeg, lonDeg, centerLatDeg, centerLonDeg, cx, cy, r, altScale) {{
                const lat = latDeg * Math.PI / 180;
                const lon = lonDeg * Math.PI / 180;
                const lat0 = centerLatDeg * Math.PI / 180;
                const lon0 = centerLonDeg * Math.PI / 180;
                const dLon = lon - lon0;

                const cosC = Math.sin(lat0) * Math.sin(lat) + Math.cos(lat0) * Math.cos(lat) * Math.cos(dLon);
                const x = r * altScale * Math.cos(lat) * Math.sin(dLon);
                const y = -r * altScale * (Math.cos(lat0) * Math.sin(lat) - Math.sin(lat0) * Math.cos(lat) * Math.cos(dLon));
                return {{ x: cx + x, y: cy + y, visible: cosC > 0 }};
            }}

            function draw3DGlobe(cur, nowSec) {{
                globeCtx.clearRect(0, 0, globeW, globeH);
                globeCtx.fillStyle = '#0c1118';
                globeCtx.fillRect(0, 0, globeW, globeH);

                const cx = globeW * 0.5;
                const cy = globeH * 0.52;
                const r = Math.max(52, Math.min(globeW, globeH) * 0.36);

                const orbR = r * (SMA / R_EARTH);
                globeCtx.save();
                globeCtx.strokeStyle = 'rgba(130, 175, 205, 0.22)';
                globeCtx.setLineDash([3, 4]);
                globeCtx.lineWidth = 1.0;
                globeCtx.beginPath();
                globeCtx.ellipse(cx, cy, orbR, orbR * 0.36, -0.32, 0, Math.PI * 2);
                globeCtx.stroke();
                globeCtx.restore();

                const grad = globeCtx.createRadialGradient(cx - r * 0.32, cy - r * 0.32, r * 0.08, cx, cy, r);
                grad.addColorStop(0, '#1b2b3d');
                grad.addColorStop(0.75, '#0f1926');
                grad.addColorStop(1, '#080d14');
                globeCtx.fillStyle = grad;
                globeCtx.beginPath();
                globeCtx.arc(cx, cy, r, 0, Math.PI * 2);
                globeCtx.fill();
                globeCtx.strokeStyle = 'rgba(145, 175, 200, 0.42)';
                globeCtx.lineWidth = 1.2;
                globeCtx.stroke();

                globeCtx.strokeStyle = 'rgba(130, 155, 180, 0.14)';
                globeCtx.lineWidth = 0.75;
                for (let lat = -60; lat <= 60; lat += 30) {{
                    let prev = null;
                    for (let lon = -180; lon <= 180; lon += 6) {{
                        const pt = project3D(lat, lon, cur.lat, cur.lon, cx, cy, r, 1.0);
                        if (pt.visible && prev && prev.visible && Math.hypot(pt.x - prev.x, pt.y - prev.y) < r * 0.5) {{
                            globeCtx.beginPath(); globeCtx.moveTo(prev.x, prev.y); globeCtx.lineTo(pt.x, pt.y); globeCtx.stroke();
                        }}
                        prev = pt;
                    }}
                }}
                for (let lon = -150; lon <= 180; lon += 30) {{
                    let prev = null;
                    for (let lat = -85; lat <= 85; lat += 6) {{
                        const pt = project3D(lat, lon, cur.lat, cur.lon, cx, cy, r, 1.0);
                        if (pt.visible && prev && prev.visible && Math.hypot(pt.x - prev.x, pt.y - prev.y) < r * 0.5) {{
                            globeCtx.beginPath(); globeCtx.moveTo(prev.x, prev.y); globeCtx.lineTo(pt.x, pt.y); globeCtx.stroke();
                        }}
                        prev = pt;
                    }}
                }}

                for (const ring of worldRings) {{
                    let prev = null;
                    globeCtx.beginPath();
                    for (let i = 0; i < ring.length; i++) {{
                        const [lon, lat] = ring[i];
                        const pt = project3D(lat, lon, cur.lat, cur.lon, cx, cy, r, 1.0);
                        if (pt.visible) {{
                            if (!prev || !prev.visible || Math.hypot(pt.x - prev.x, pt.y - prev.y) > r * 0.45) {{
                                globeCtx.moveTo(pt.x, pt.y);
                            }} else {{
                                globeCtx.lineTo(pt.x, pt.y);
                            }}
                        }}
                        prev = pt;
                    }}
                    globeCtx.strokeStyle = 'rgba(200, 222, 212, 0.78)';
                    globeCtx.lineWidth = 1.1;
                    globeCtx.stroke();
                }}

                let prevArc = null;
                for (let dt = -1500; dt <= 1500; dt += 30) {{
                    const p = satStateAt(nowSec + dt);
                    const pt = project3D(p.lat, p.lon, cur.lat, cur.lon, cx, cy, r, 1.05);
                    if (prevArc && Math.hypot(pt.x - prevArc.x, pt.y - prevArc.y) < r * 0.6) {{
                        globeCtx.strokeStyle = dt <= 0
                            ? 'rgba(120, 205, 235, 0.78)'
                            : (IS_ALERT ? 'rgba(225, 115, 115, 0.88)' : 'rgba(218, 205, 92, 0.85)');
                        globeCtx.lineWidth = 1.5;
                        globeCtx.beginPath(); globeCtx.moveTo(prevArc.x, prevArc.y); globeCtx.lineTo(pt.x, pt.y); globeCtx.stroke();
                    }}
                    prevArc = pt;
                }}

                const gsPt = project3D(GS_LAT, GS_LON, cur.lat, cur.lon, cx, cy, r, 1.0);
                if (gsPt.visible) {{
                    globeCtx.fillStyle = '#eceff4';
                    globeCtx.beginPath();
                    globeCtx.moveTo(gsPt.x, gsPt.y - 4); globeCtx.lineTo(gsPt.x + 4, gsPt.y);
                    globeCtx.lineTo(gsPt.x, gsPt.y + 4); globeCtx.lineTo(gsPt.x - 4, gsPt.y);
                    globeCtx.closePath(); globeCtx.fill();
                    globeCtx.font = '9px "JetBrains Mono", Consolas, monospace';
                    globeCtx.fillText('RSOC ADL', gsPt.x + 6, gsPt.y + 3);
                }}

                const satPt = project3D(cur.lat, cur.lon, cur.lat, cur.lon, cx, cy, r, 1.06);
                globeCtx.fillStyle = IS_ALERT ? '#d96b6b' : '#7fb08a';
                globeCtx.beginPath();
                globeCtx.arc(satPt.x, satPt.y, 5.5, 0, Math.PI * 2);
                globeCtx.fill();
                globeCtx.strokeStyle = '#ffffff';
                globeCtx.lineWidth = 1.4;
                globeCtx.stroke();

                globeCtx.fillStyle = '#cfd4dc';
                globeCtx.font = '10px "JetBrains Mono", Consolas, monospace';
                globeCtx.fillText(`EL: ${{cur.elevDeg >= 0 ? '+' : ''}}${{cur.elevDeg.toFixed(1)}}° | RNG: ${{cur.slantKm.toFixed(0)}} km`, 8, globeH - 8);
            }}

            function draw() {{
                mapCtx.clearRect(0, 0, mapW, mapH);

                try {{
                    mapCtx.fillStyle = '#0d1520';
                    mapCtx.fillRect(0, 0, mapW, mapH);

                    mapCtx.font = '9px "JetBrains Mono", Consolas, monospace';
                    for (let lon = -150; lon <= 150; lon += 30) {{
                        const x = lonToX(lon);
                        mapCtx.strokeStyle = lon === 0 ? 'rgba(165, 185, 210, 0.25)' : 'rgba(130, 152, 178, 0.14)';
                        mapCtx.lineWidth = lon === 0 ? 1.0 : 0.8;
                        mapCtx.beginPath(); mapCtx.moveTo(x, 0); mapCtx.lineTo(x, mapH); mapCtx.stroke();
                        mapCtx.fillStyle = 'rgba(145, 162, 182, 0.55)';
                        mapCtx.fillText((lon > 0 ? '+' : '') + lon + '°', x + 3, mapH - 5);
                    }}
                    for (let lat = -60; lat <= 60; lat += 30) {{
                        const y = latToY(lat);
                        mapCtx.strokeStyle = lat === 0 ? 'rgba(175, 195, 215, 0.32)' : 'rgba(130, 152, 178, 0.14)';
                        mapCtx.lineWidth = lat === 0 ? 1.0 : 0.8;
                        mapCtx.beginPath(); mapCtx.moveTo(0, y); mapCtx.lineTo(mapW, y); mapCtx.stroke();
                        mapCtx.fillStyle = 'rgba(145, 162, 182, 0.55)';
                        mapCtx.fillText((lat > 0 ? '+' : '') + lat + '°', 4, y - 3);
                    }}

                    for (const ring of worldRings) {{
                        mapCtx.beginPath();
                        let prevPt = null;
                        for (let i = 0; i < ring.length; i++) {{
                            const [lon, lat] = ring[i];
                            const x = lonToX(lon);
                            const y = latToY(lat);
                            if (!prevPt || Math.abs(x - prevPt.x) > mapW * 0.5) {{
                                mapCtx.moveTo(x, y);
                            }} else {{
                                mapCtx.lineTo(x, y);
                            }}
                            prevPt = {{ x: x, y: y }};
                        }}
                        mapCtx.fillStyle = 'rgba(72, 98, 86, 0.48)';
                        mapCtx.fill();
                        mapCtx.strokeStyle = 'rgba(205, 224, 214, 0.82)';
                        mapCtx.lineWidth = 1.1;
                        mapCtx.lineJoin = 'round';
                        mapCtx.stroke();
                    }}

                    const nowSec = Date.now() / 1000;
                    draw2DTrack(-PERIOD_S * 2.0, -PERIOD_S * 1.0, 45, 'rgba(90, 175, 215, 0.42)', 1.15, false, nowSec);
                    draw2DTrack(-PERIOD_S * 1.0, 0, 30, 'rgba(120, 205, 235, 0.75)', 1.45, true, nowSec);
                    draw2DTrack(0, PERIOD_S * 1.0, 30, IS_ALERT ? 'rgba(225, 115, 115, 0.90)' : 'rgba(218, 205, 92, 0.88)', 1.55, true, nowSec);

                    // 7-degree elevation mask ground footprint around RSOC Adelaide (-34.9203°S, 138.6086°E)
                    const gsX = lonToX(GS_LON);
                    const gsY = latToY(GS_LAT);
                    const elRad = MIN_EL * Math.PI / 180;
                    const eta = Math.acos((R_EARTH / SMA) * Math.cos(elRad)) - elRad;
                    const maskGroundKm = R_EARTH * eta;
                    const rxPx = (maskGroundKm / 111.32) * (mapW / 360);
                    const ryPx = (maskGroundKm / 110.57) * (mapH / 180);

                    const cur = satStateAt(nowSec);
                    const activePass = cur.inAos || FORCE_DL;

                    mapCtx.save();
                    mapCtx.setLineDash([3, 3]);
                    mapCtx.strokeStyle = activePass ? '#7fb08a' : 'rgba(190, 208, 224, 0.55)';
                    mapCtx.lineWidth = 1.2;
                    mapCtx.beginPath();
                    mapCtx.ellipse(gsX, gsY, Math.max(10, rxPx), Math.max(8, ryPx), 0, 0, Math.PI * 2);
                    mapCtx.stroke();
                    mapCtx.restore();

                    mapCtx.fillStyle = '#eceff4';
                    mapCtx.beginPath();
                    mapCtx.moveTo(gsX, gsY - 5); mapCtx.lineTo(gsX + 5, gsY);
                    mapCtx.lineTo(gsX, gsY + 5); mapCtx.lineTo(gsX - 5, gsY);
                    mapCtx.closePath(); mapCtx.fill();

                    mapCtx.fillStyle = '#eceff4';
                    mapCtx.font = 'bold 10px "JetBrains Mono", Consolas, monospace';
                    mapCtx.fillText('RSOC ADELAIDE (-34.92°S, 138.61°E)', Math.min(mapW - 220, gsX + 8), Math.max(14, gsY - 5));

                    const satX = lonToX(cur.lon);
                    const satY = latToY(cur.lat);

                    mapCtx.fillStyle = IS_ALERT ? '#d96b6b' : '#7fb08a';
                    mapCtx.beginPath();
                    mapCtx.arc(satX, satY, 5.5, 0, Math.PI * 2);
                    mapCtx.fill();
                    mapCtx.strokeStyle = '#ffffff';
                    mapCtx.lineWidth = 1.3;
                    mapCtx.stroke();

                    const latStr = (cur.lat >= 0 ? '+' : '') + cur.lat.toFixed(1) + '°';
                    const lonStr = (cur.lon >= 0 ? '+' : '') + cur.lon.toFixed(1) + '°';
                    const tagText = `SOLARIA-3U (${{latStr}}, ${{lonStr}})`;
                    mapCtx.font = 'bold 10px "JetBrains Mono", Consolas, monospace';
                    const labelX = satX > mapW * 0.72 ? satX - 165 : satX + 9;
                    const labelY = satY < 24 ? satY + 14 : satY - 6;
                    mapCtx.fillStyle = 'rgba(13, 14, 17, 0.84)';
                    mapCtx.fillRect(labelX - 2, labelY - 10, mapCtx.measureText(tagText).width + 4, 13);
                    mapCtx.fillStyle = '#eceff4';
                    mapCtx.fillText(tagText, labelX, labelY);

                    subsatEl.textContent = `SOLARIA-3U // SUB-SAT: ${{latStr}}, ${{lonStr}} // 550 km J2 SSO (97.6°)`;
                    passEl.textContent = `RSOC ADL (-34.9203°S, 138.6086°E) // ${{cur.inAos ? 'AOS IN RANGE' : (FORCE_DL ? 'SIM PASS RX' : 'LOS')}} | EL ${{cur.elevDeg >= 0 ? '+' : ''}}${{cur.elevDeg.toFixed(1)}}° (${{cur.slantKm.toFixed(0)}} km)`;
                    passEl.style.color = activePass ? '#7fb08a' : '#cfd4dc';

                    draw3DGlobe(cur, nowSec);
                }} catch (err) {{
                    mapCtx.fillStyle = '#d96b6b';
                    mapCtx.font = '11px "JetBrains Mono", Consolas, monospace';
                    mapCtx.fillText('GROUND TRACK ERROR: ' + err.message, 12, 24);
                }}

                requestAnimationFrame(draw);
            }}
            requestAnimationFrame(draw);
        </script>
    """, height=462)

    # 06 // Adelaide Ground Station Downlink Archive & Mission Event Log
    if st.session_state.rx_archive:
        st.markdown('<div class="ops-section-hdr">06A // RSOC Adelaide Lot 14 Downlinked Telemetry Archive</div>', unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(st.session_state.rx_archive[::-1]),
            use_container_width=True,
            hide_index=True
        )

    st.markdown('<div class="ops-section-hdr">06 // Mission Event Log</div>', unsafe_allow_html=True)
    timeline_df = pd.DataFrame(st.session_state.event_log[::-1])
    st.dataframe(
        timeline_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Timestamp (UTC)": st.column_config.TextColumn(width="medium"),
            "Event": st.column_config.TextColumn(width="medium"),
            "Class": st.column_config.TextColumn(width="small"),
            "AI Output": st.column_config.TextColumn(width="small"),
            "Priority": st.column_config.TextColumn(width="small"),
            "Log Message": st.column_config.TextColumn(width="large"),
        }
    )


render_mission_console()
