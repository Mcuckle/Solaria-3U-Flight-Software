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


def compute_sso_ephemeris(now_utc: pd.Timestamp):
    period_s = 5739.0
    inc_rad = math.radians(97.6)
    epoch_s = now_utc.timestamp()
    arg_lat = (2.0 * math.pi * (epoch_s % period_s)) / period_s

    lat_deg = math.degrees(math.asin(math.sin(inc_rad) * math.sin(arg_lat)))
    utc_hours = now_utc.hour + now_utc.minute / 60.0 + now_utc.second / 3600.0
    raan_deg = (90.0 - utc_hours * 15.0) % 360.0
    lon_node = math.degrees(math.atan2(math.cos(inc_rad) * math.sin(arg_lat), math.cos(arg_lat)))
    lon_deg = ((raan_deg + lon_node + 180.0) % 360.0) - 180.0

    # Saber RSOC, McEwin Building, Lot Fourteen (-34.9203 S, 138.6086 E)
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
        "ground_station_coords": {"lat": -34.9203, "lon": 138.6086},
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

# Header + Real-Time 1 Hz Browser UTC & Adelaide Local Clock + Poll Countdown
col_title, col_clock, col_demo = st.columns([3.0, 2.0, 1.0])
with col_title:
    st.markdown(
        "<div style='font-family:monospace; font-size:1.12rem; font-weight:700; color:#eceff4; letter-spacing:0.03em;'>"
        "SOLARIA-3U // RSOC GROUND CONTROL &amp; FLIGHT TELEMETRY</div>"
        "<div style='font-family:monospace; font-size:0.74rem; color:#7c828e; margin-top:2px;'>"
        "550 km DAWN-DUSK SSO | RSOC LOT 14 (-34.9203°S, 138.6086°E) | NOAA GOES-19 REF -> SIM PAYLOAD"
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
    st.write("")
    inject_flare = st.toggle("Inject X4.2 Flare", value=False)


@st.fragment(run_every="60s")
def render_mission_console():
    if "frame_seq" not in st.session_state:
        st.session_state.frame_seq = 0
    st.session_state.frame_seq += 1

    now_utc = pd.Timestamp.now(tz="UTC")
    lat_deg, lon_deg, slant_km, in_aos = compute_sso_ephemeris(now_utc)

    base_df = get_noaa_reference_telemetry().copy()
    flux = base_df["flux"].values.copy()
    times = base_df["time"].values

    if inject_flare:
        sim_ramp = np.array([2.4e-6, 8.5e-6, 1.8e-5, 6.5e-5, 1.9e-4, 3.1e-4, 3.8e-4, 4.2e-4])
        flux[-len(sim_ramp):] = sim_ramp

    res = run_onboard_pipeline(flux, times, ai_model, inject_flare, st.session_state.frame_seq)
    is_alert = res["pred"] == 1 or res["current_flux"] >= 1e-5

    if "packet_stream" not in st.session_state:
        st.session_state.packet_stream = []

    pkt_sig = (res["sample_utc"], res["f_class"], res["priority"], inject_flare)
    if not st.session_state.packet_stream or st.session_state.packet_stream[-1]["sig"] != pkt_sig:
        st.session_state.packet_stream.append({
            "sig": pkt_sig,
            "seq": st.session_state.frame_seq,
            "rx_utc": now_utc.strftime("%H:%M:%S"),
            "f_class": res["f_class"],
            "priority": res["priority"],
            "bytes": res["compressed_bytes"],
            "alert": is_alert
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

    # 01 // Ground Segment & Orbital Pass Geometry
    st.markdown('<div class="ops-section-hdr">01 // Ground Segment, RF Link &amp; SSO Ephemeris</div>', unsafe_allow_html=True)
    rx_label = "PRIORITY QUEUE" if is_alert else f"HEALTHY (FRAME #{st.session_state.frame_seq:04d})"
    rx_cls = "st-warn" if is_alert else "st-nom"
    pass_label = f"AOS ACTIVE ({slant_km:,.0f} km)" if in_aos else f"PROPAGATING ({lat_deg:+.1f}°, {lon_deg:+.1f}°)"
    pass_cls = "st-nom" if in_aos else "cell-v"

    st.markdown(f"""
        <div class="strip-4">
            <div class="cell">
                <div class="cell-k">Spacecraft Link</div>
                <div class="cell-v st-nom">ONLINE (S-BAND / UHF)</div>
            </div>
            <div class="cell">
                <div class="cell-k">Ground Station / Pass</div>
                <div class="cell-v {pass_cls}">RSOC LOT 14 | {pass_label}</div>
            </div>
            <div class="cell">
                <div class="cell-k">Packet Reception</div>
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
        f"ALERT // {res['f_class']} EVENT DETECTED — HIGH-PRIORITY RSOC LOT 14 PASS QUEUED"
        if is_alert else "NOMINAL // AUTONOMOUS ONBOARD MONITORING ACTIVE"
    )
    prov_txt = (
        "INPUT: SIMULATED X4.2 INJECTION"
        if inject_flare else "INPUT: NOAA GOES-19 EXT REF -> SIMULATED PAYLOAD"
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

        feed_lines = []
        for item in reversed(st.session_state.packet_stream):
            c_cls = "st-crit" if item["alert"] else "st-nom"
            feed_lines.append(
                f'<div class="pkt-feed-line">'
                f'<span>#{item["seq"]:04d} &bull; {item["rx_utc"]} UTC</span>'
                f'<span class="{c_cls}">{item["f_class"]} &bull; {item["priority"]} &bull; {item["bytes"]} B</span>'
                f'</div>'
            )

        st.markdown(f"""
            <div class="pkt-box">
                <div>
                    <div class="pkt-top-bar">
                        <span style="color:#eceff4; font-weight:700;">FRAME #{st.session_state.frame_seq:04d}</span>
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

    # 05 // 3D Orthographic Earth & SOLARIA-3U 550 km SSO Orbit Model
    st.markdown(
        '<div class="ops-section-hdr">05 // 3D Earth &amp; SOLARIA-3U Orbit Model (550 km SSO, 97.6° Inclination)</div>',
        unsafe_allow_html=True
    )
    alert_js = "true" if is_alert else "false"
    components.html(f"""
        <div style="background:#111317; border:1px solid #252830; border-radius:2px; padding:6px 10px;">
            <canvas id="globe_canvas" style="width:100%; height:290px; display:block;"></canvas>
        </div>
        <script>
            const canvas = document.getElementById('globe_canvas');
            const ctx = canvas.getContext('2d');
            const GS_LAT = -34.9203;
            const GS_LON = 138.6086;
            const INC = 97.6 * Math.PI / 180;
            const PERIOD_S = 5739.0;
            const R_EARTH = 6371.0;
            const R_ORB = R_EARTH + 550.0;
            const IS_ALERT = {alert_js};

            // Simplified continent polygons [lat, lon]
            const LANDMASSES = [
                // Australia
                [[-12.5,131.0],[-11.2,136.5],[-16.5,141.5],[-10.7,142.5],[-18.0,146.5],[-25.0,153.2],[-33.8,151.3],[-37.8,149.9],[-38.8,146.0],[-37.9,140.5],[-35.2,137.0],[-34.8,135.8],[-31.6,131.0],[-34.9,117.5],[-33.8,115.0],[-22.0,114.0],[-17.0,122.2],[-14.0,126.5],[-12.5,131.0]],
                // Tasmania
                [[-40.8,144.8],[-41.2,148.3],[-43.4,147.0],[-42.8,145.3],[-40.8,144.8]],
                // New Zealand (North & South)
                [[-34.4,172.7],[-37.7,178.5],[-41.3,174.8],[-38.0,174.5],[-34.4,172.7]],
                [[-41.5,174.0],[-44.0,172.5],[-46.6,168.3],[-45.0,166.8],[-41.5,174.0]],
                // Maritime SE Asia & Indonesia
                [[1.2,103.8],[6.2,100.3],[-5.9,105.8],[-8.7,115.2],[-8.5,127.0],[-1.5,119.0],[1.5,109.0],[1.2,103.8]],
                [[-0.5,101.0],[-5.8,105.5],[-7.6,114.3],[-6.0,106.5],[-0.5,101.0]],
                [[5.5,116.0],[1.0,117.8],[-3.5,115.8],[1.5,109.5],[5.5,116.0]],
                [[18.3,120.5],[14.5,121.0],[7.0,125.5],[12.5,124.0],[18.3,120.5]],
                // Mainland Asia
                [[22.2,114.2],[31.2,121.5],[37.5,127.0],[40.0,122.0],[35.0,136.5],[43.0,145.0],[55.0,137.0],[66.0,170.0],[71.0,130.0],[72.0,70.0],[60.0,30.0],[41.0,29.0],[36.5,36.0],[26.0,56.5],[23.0,69.0],[8.0,77.5],[21.5,92.0],[13.5,100.5],[8.5,104.8],[21.0,107.5],[22.2,114.2]],
                // Africa
                [[37.0,10.0],[32.0,32.5],[12.0,43.5],[11.5,51.2],[-11.0,40.5],[-26.0,32.8],[-34.8,20.0],[-33.9,18.4],[-17.0,11.8],[-4.0,9.5],[5.0,-4.0],[14.7,-17.5],[21.0,-17.0],[35.8,-5.9],[37.0,10.0]],
                // Europe
                [[36.0,-5.6],[43.5,-9.0],[48.5,-4.5],[53.5,8.5],[57.5,10.5],[60.0,5.0],[71.0,25.0],[65.0,42.0],[45.0,38.0],[41.0,29.0],[37.5,22.5],[40.5,18.0],[44.5,12.5],[43.0,5.0],[36.0,-5.6]],
                // North America
                [[15.0,-92.5],[21.0,-87.0],[29.5,-95.0],[25.5,-80.2],[35.0,-75.5],[44.5,-66.0],[51.5,-55.5],[60.0,-64.0],[70.0,-82.0],[71.0,-156.0],[60.0,-148.0],[48.5,-124.8],[32.5,-117.2],[23.0,-110.0],[15.0,-92.5]],
                // South America
                [[11.5,-71.5],[8.5,-60.0],[0.0,-50.0],[-8.0,-35.0],[-23.0,-43.0],[-35.0,-57.5],[-54.8,-68.3],[-53.0,-74.0],[-41.0,-73.8],[-18.0,-70.5],[-4.0,-81.0],[11.5,-71.5]],
                // Antarctica (rim)
                [[-65.0,-180.0],[-67.0,-120.0],[-66.5,-60.0],[-68.0,0.0],[-66.5,60.0],[-66.0,120.0],[-67.5,180.0],[-89.5,180.0],[-89.5,-180.0],[-65.0,-180.0]]
            ];

            function resize() {{
                const rect = canvas.getBoundingClientRect();
                const dpr = window.devicePixelRatio || 1;
                canvas.width = Math.max(300, Math.floor(rect.width * dpr));
                canvas.height = Math.max(220, Math.floor(rect.height * dpr));
                ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            }}
            resize();
            window.addEventListener('resize', resize);

            // Convert [latDeg, lonDeg, altKm] in ECEF-like frame to 3D rotated view
            function llaTo3D(latDeg, lonDeg, altKm, rotY, tiltX) {{
                const lat = latDeg * Math.PI / 180;
                const lon = lonDeg * Math.PI / 180;
                const r = (R_EARTH + altKm) / R_EARTH;
                let x = r * Math.cos(lat) * Math.cos(lon);
                let y = r * Math.sin(lat);
                let z = r * Math.cos(lat) * Math.sin(lon);

                // Rotate around Y (longitude camera framing)
                const cy = Math.cos(rotY), sy = Math.sin(rotY);
                const x1 = x * cy + z * sy;
                const z1 = -x * sy + z * cy;

                // Slight X tilt for natural 3D perspective
                const cx = Math.cos(tiltX), sx = Math.sin(tiltX);
                const y2 = y * cx - z1 * sx;
                const z2 = y * sx + z1 * cx;
                return {{ x: x1, y: y2, z: z2 }};
            }}

            function project(pt3, cx, cy, radPx) {{
                return {{
                    sx: cx + pt3.x * radPx,
                    sy: cy - pt3.y * radPx,
                    z: pt3.z
                }};
            }}

            function satPosAt(epochSec) {{
                const argLat = (2 * Math.PI * (((epochSec % PERIOD_S) + PERIOD_S) % PERIOD_S)) / PERIOD_S;
                const lat = Math.asin(Math.sin(INC) * Math.sin(argLat)) * 180 / Math.PI;
                const d = new Date(epochSec * 1000);
                const utcHrs = d.getUTCHours() + d.getUTCMinutes() / 60 + d.getUTCSeconds() / 3600 + d.getUTCMilliseconds() / 3600000;
                const raan = ((90 - utcHrs * 15) % 360 + 360) % 360;
                const lonNode = Math.atan2(Math.cos(INC) * Math.sin(argLat), Math.cos(argLat)) * 180 / Math.PI;
                const lon = (((raan + lonNode + 180) % 360) + 360) % 360 - 180;
                return {{ lat: lat, lon: lon }};
            }}

            function haversineKm(lat1, lon1, lat2, lon2) {{
                const p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
                const dp = (lat2 - lat1) * Math.PI / 180, dl = (lon2 - lon1) * Math.PI / 180;
                const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
                return R_EARTH * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
            }}

            function draw() {{
                const w = canvas.clientWidth || 900;
                const h = canvas.clientHeight || 290;
                ctx.clearRect(0, 0, w, h);

                try {{
                    const cx = w * 0.5;
                    const cy = h * 0.52;
                    const radPx = Math.min(w * 0.24, h * 0.36);
                    const nowSec = Date.now() / 1000;
                    const cur = satPosAt(nowSec);

                    // Center camera longitude smoothly between Adelaide and sub-satellite longitude
                    const rotY = -((GS_LON * 0.55 + cur.lon * 0.45) * Math.PI / 180) + Math.PI * 0.5;
                    const tiltX = 0.34;

                    // Subtle starfield / grid ticks
                    ctx.fillStyle = '#262a33';
                    for (let i = 0; i < 24; i++) {{
                        const sx = ((i * 173 + 37) % Math.max(100, Math.floor(w)));
                        const sy = ((i * 89 + 19) % Math.max(80, Math.floor(h)));
                        ctx.fillRect(sx, sy, 1, 1);
                    }}

                    // Earth sphere base & shading
                    const grad = ctx.createRadialGradient(
                        cx - radPx * 0.3, cy - radPx * 0.3, radPx * 0.1,
                        cx, cy, radPx * 1.05
                    );
                    grad.addColorStop(0, '#1e2733');
                    grad.addColorStop(0.75, '#131820');
                    grad.addColorStop(1, '#0c0f14');

                    ctx.fillStyle = grad;
                    ctx.beginPath();
                    ctx.arc(cx, cy, radPx, 0, Math.PI * 2);
                    ctx.fill();

                    ctx.strokeStyle = '#333b48';
                    ctx.lineWidth = 1.2;
                    ctx.stroke();

                    // Clip inside Earth sphere for surface graticule & continents
                    ctx.save();
                    ctx.beginPath();
                    ctx.arc(cx, cy, radPx, 0, Math.PI * 2);
                    ctx.clip();

                    // Lat/Lon grid lines on sphere
                    ctx.strokeStyle = 'rgba(130, 145, 165, 0.13)';
                    ctx.lineWidth = 0.8;
                    for (let lat = -60; lat <= 60; lat += 30) {{
                        ctx.beginPath();
                        for (let lon = -180; lon <= 180; lon += 6) {{
                            const p = project(llaTo3D(lat, lon, 0, rotY, tiltX), cx, cy, radPx);
                            if (lon === -180) ctx.moveTo(p.sx, p.sy);
                            else ctx.lineTo(p.sx, p.sy);
                        }}
                        ctx.stroke();
                    }}
                    for (let lon = -180; lon < 180; lon += 30) {{
                        ctx.beginPath();
                        for (let lat = -90; lat <= 90; lat += 6) {{
                            const p = project(llaTo3D(lat, lon, 0, rotY, tiltX), cx, cy, radPx);
                            if (lat === -90) ctx.moveTo(p.sx, p.sy);
                            else ctx.lineTo(p.sx, p.sy);
                        }}
                        ctx.stroke();
                    }}

                    // Continents (front-facing segments)
                    ctx.fillStyle = 'rgba(95, 118, 138, 0.24)';
                    ctx.strokeStyle = 'rgba(155, 176, 193, 0.55)';
                    ctx.lineWidth = 1.0;
                    for (const poly of LANDMASSES) {{
                        ctx.beginPath();
                        let started = false;
                        for (const [lat, lon] of poly) {{
                            const p = project(llaTo3D(lat, lon, 0, rotY, tiltX), cx, cy, radPx);
                            if (p.z > -0.1) {{
                                if (!started) {{ ctx.moveTo(p.sx, p.sy); started = true; }}
                                else ctx.lineTo(p.sx, p.sy);
                            }} else {{
                                started = false;
                            }}
                        }}
                        ctx.fill();
                        ctx.stroke();
                    }}

                    // RSOC Adelaide Lot 14 marker on Earth surface
                    const gs3 = llaTo3D(GS_LAT, GS_LON, 0, rotY, tiltX);
                    const gsP = project(gs3, cx, cy, radPx);
                    if (gs3.z > -0.05) {{
                        ctx.fillStyle = '#9bb0c1';
                        ctx.beginPath();
                        ctx.arc(gsP.sx, gsP.sy, 3.5, 0, Math.PI * 2);
                        ctx.fill();
                        ctx.font = 'bold 10px "JetBrains Mono", Consolas, monospace';
                        ctx.fillText('RSOC LOT 14', gsP.sx + 6, gsP.sy - 4);
                    }}

                    ctx.restore();

                    // Full 550 km SSO orbital ring around 3D Earth (back half dashed, front half solid)
                    const orbPts = [];
                    for (let i = 0; i <= 180; i++) {{
                        const tSample = nowSec + (i / 180) * PERIOD_S;
                        const sp = satPosAt(tSample);
                        const pt = project(llaTo3D(sp.lat, sp.lon, 550, rotY, tiltX), cx, cy, radPx);
                        orbPts.push(pt);
                    }}

                    // Back half
                    ctx.save();
                    ctx.setLineDash([3, 3]);
                    ctx.strokeStyle = 'rgba(120, 135, 155, 0.28)';
                    ctx.lineWidth = 1.0;
                    ctx.beginPath();
                    for (let i = 0; i < orbPts.length; i++) {{
                        const p = orbPts[i];
                        if (p.z < 0) {{
                            if (i === 0 || orbPts[i - 1].z >= 0) ctx.moveTo(p.sx, p.sy);
                            else ctx.lineTo(p.sx, p.sy);
                        }}
                    }}
                    ctx.stroke();
                    ctx.restore();

                    // Front half
                    ctx.strokeStyle = IS_ALERT ? '#d96b6b' : '#7fb08a';
                    ctx.lineWidth = 1.6;
                    ctx.beginPath();
                    for (let i = 0; i < orbPts.length; i++) {{
                        const p = orbPts[i];
                        if (p.z >= 0) {{
                            if (i === 0 || orbPts[i - 1].z < 0) ctx.moveTo(p.sx, p.sy);
                            else ctx.lineTo(p.sx, p.sy);
                        }}
                    }}
                    ctx.stroke();

                    // Live SOLARIA-3U CubeSat position & nadir drop line
                    const sat3 = llaTo3D(cur.lat, cur.lon, 550, rotY, tiltX);
                    const satP = project(sat3, cx, cy, radPx);
                    const nadP = project(llaTo3D(cur.lat, cur.lon, 0, rotY, tiltX), cx, cy, radPx);

                    ctx.save();
                    ctx.setLineDash([2, 2]);
                    ctx.strokeStyle = 'rgba(236, 239, 244, 0.35)';
                    ctx.lineWidth = 0.9;
                    ctx.beginPath();
                    ctx.moveTo(satP.sx, satP.sy);
                    ctx.lineTo(nadP.sx, nadP.sy);
                    ctx.stroke();
                    ctx.restore();

                    ctx.fillStyle = IS_ALERT ? '#d96b6b' : '#7fb08a';
                    ctx.beginPath();
                    ctx.arc(satP.sx, satP.sy, 5, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.strokeStyle = '#eceff4';
                    ctx.lineWidth = 1.2;
                    ctx.stroke();

                    ctx.fillStyle = '#eceff4';
                    ctx.font = 'bold 10px "JetBrains Mono", Consolas, monospace';
                    const latStr = (cur.lat >= 0 ? '+' : '') + cur.lat.toFixed(1) + '°';
                    const lonStr = (cur.lon >= 0 ? '+' : '') + cur.lon.toFixed(1) + '°';
                    ctx.fillText(`SOLARIA-3U (${{latStr}}, ${{lonStr}})`, satP.sx + 8, satP.sy - 4);

                    // Left & right telemetry readouts flanking the globe
                    const gndKm = haversineKm(cur.lat, cur.lon, GS_LAT, GS_LON);
                    const slantKm = Math.sqrt(gndKm * gndKm + 550 * 550);
                    const inAOS = gndKm <= 2350;

                    ctx.fillStyle = '#8b909a';
                    ctx.font = '10px "JetBrains Mono", Consolas, monospace';
                    ctx.fillText('ORBIT: 550 km SSO (97.6°)', 12, 20);
                    ctx.fillText('PERIOD: 95.65 min', 12, 36);
                    ctx.fillText(`SUB-SAT: ${{latStr}}, ${{lonStr}}`, 12, 52);

                    ctx.fillStyle = inAOS ? '#7fb08a' : '#8b909a';
                    ctx.fillText(`LINK: ${{inAOS ? 'AOS IN RANGE' : 'OUT OF RANGE'}}`, 12, h - 28);
                    ctx.fillStyle = '#8b909a';
                    ctx.fillText(`SLANT: ${{slantKm.toFixed(0)}} km`, 12, h - 12);

                }} catch (err) {{
                    ctx.fillStyle = '#d96b6b';
                    ctx.font = '11px "JetBrains Mono", Consolas, monospace';
                    ctx.fillText('3D ORBIT ERROR: ' + err.message, 12, 24);
                }}

                requestAnimationFrame(draw);
            }}
            requestAnimationFrame(draw);
        </script>
    """, height=310)

    # 06 // Event Log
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
