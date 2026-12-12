import json
import time
import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="SOLARIA-3U — Ground Station Telemetry Console",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp { background-color: #090d16; color: #f1f5f9; }
    header[data-testid="stHeader"] { background-color: transparent; }
    .block-container { padding-top: 2.0rem; padding-bottom: 1.5rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        padding: 14px 16px;
        border-radius: 8px;
    }
    .section-tag {
        font-family: monospace;
        font-size: 0.74rem;
        color: #94a3b8;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 6px;
        margin-top: 4px;
    }
    .health-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-bottom: 12px;
    }
    .bus-grid-7 {
        display: grid;
        grid-template-columns: repeat(7, 1fr);
        gap: 8px;
        margin-bottom: 14px;
    }
    .health-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 9px 12px;
        font-family: monospace;
    }
    .bus-card {
        background-color: #0c1322;
        border: 1px solid #1e293b;
        border-top: 2px solid #334155;
        border-radius: 6px;
        padding: 8px 10px;
        font-family: monospace;
    }
    .health-label {
        color: #94a3b8;
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .val-ok { color: #22c55e; font-size: 0.88rem; font-weight: 700; margin-top: 2px; }
    .val-info { color: #38bdf8; font-size: 0.88rem; font-weight: 700; margin-top: 2px; }
    .val-warn { color: #f59e0b; font-size: 0.88rem; font-weight: 700; margin-top: 2px; }
    .val-crit { color: #ef4444; font-size: 0.88rem; font-weight: 700; margin-top: 2px; }
    .status-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #111827;
        border: 1px solid #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 10px 16px;
        border-radius: 6px;
        margin-bottom: 14px;
        font-family: monospace;
        font-size: 0.86rem;
    }
    .status-alert {
        border-left: 4px solid #ef4444;
        background-color: #1c1117;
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
    """Fetch external NOAA GOES-19 XRS reference data used as simulated payload input."""
    url = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    raw = pd.DataFrame(r.json())
    raw = raw[raw["energy"] == "0.1-0.8nm"].copy()
    raw["time"] = pd.to_datetime(raw["time_tag"])
    return raw.sort_values("time").tail(360)


def classify_flux_level(val: float):
    if val >= 1e-4:
        return f"X{val / 1e-4:.1f}", "CRITICAL — X-CLASS", "HIGH", "SEVERE_IONOSPHERIC_D_REGION"
    if val >= 1e-5:
        return f"M{val / 1e-5:.1f}", "WARNING — M-CLASS", "HIGH", "MODERATE_GEOEFFECTIVE"
    if val >= 1e-6:
        return f"C{val / 1e-6:.1f}", "ELEVATED — C-CLASS", "MEDIUM", "SUB_FLARE_MONITORING"
    return f"B{val / 1e-7:.1f}", "NOMINAL — QUIET SUN", "LOW", "BACKGROUND_SOLAR_MINIMUM"


def run_onboard_pipeline(flux_arr: np.ndarray, times_arr: np.ndarray, model, simulated_injection: bool):
    """Execute the 9-stage SOLARIA-3U onboard flight-software processing sequence."""
    t_start = time.perf_counter()

    # 1–2. Acquire & preprocess raw 6-hour sensor window (360 samples @ 1-min cadence)
    raw_records = [
        {"t": pd.to_datetime(t).strftime("%Y-%m-%dT%H:%M:%SZ"), "flux_wm2": round(float(f), 9)}
        for t, f in zip(times_arr, flux_arr)
    ]
    raw_buffer_bytes = len(json.dumps(raw_records).encode("utf-8"))

    # 3. Extract 6 kinematic & logarithmic features from trailing 5-minute window
    w = flux_arr[-5:]
    d1 = np.gradient(w)
    d2 = np.gradient(d1)
    features = np.array([[
        np.log10(w[-1]), np.log10(w[0]),
        np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
    ]])

    # 4–6. Random Forest inference & probability confidence
    pred = int(model.predict(features)[0])
    conf = float(np.max(model.predict_proba(features)[0])) * 100.0

    # 7–8. Determine scientific significance & assign downlink priority
    current_flux = float(flux_arr[-1])
    latest_utc = pd.to_datetime(times_arr[-1]).strftime("%Y-%m-%d %H:%M UTC")
    f_class, alert_level, priority, sci_tag = classify_flux_level(current_flux)
    if pred == 1 and priority == "LOW":
        priority = "HIGH"

    ai_state = "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)"
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    # 9. Generate structured downlink telemetry packet & measure exact byte size
    packet = {
        "mission_id": "SOLARIA-3U",
        "ground_station": "ADELAIDE-GS01",
        "timestamp_utc": latest_utc,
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
            "compressed_packet_bytes": 0  # populated immediately below
        }
    }

    # Measure exact serialized UTF-8 byte footprint of final packet
    packet["downlink_control"]["compressed_packet_bytes"] = len(json.dumps(packet).encode("utf-8"))
    packet["downlink_control"]["compressed_packet_bytes"] = len(json.dumps(packet).encode("utf-8"))
    compressed_bytes = packet["downlink_control"]["compressed_packet_bytes"]
    reduction_pct = (1.0 - (compressed_bytes / raw_buffer_bytes)) * 100.0

    return {
        "current_flux": current_flux,
        "latest_utc": latest_utc,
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
    """Scan the 6-hour reference window to log historical regime and AI transitions."""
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
                "Stage / Event": "GROUND LINK LOCK",
                "Solar Class": f_cls,
                "AI State": ai_label,
                "Priority": prio,
                "Telemetry Detail": f"Adelaide GS01 ingesting NOAA GOES-19 reference stream ({val:.2e} W/m²)"
            })
        else:
            if band != prev_band:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Stage / Event": "SOLAR REGIME SHIFT",
                    "Solar Class": f_cls,
                    "AI State": ai_label,
                    "Priority": prio,
                    "Telemetry Detail": f"X-ray flux crossed from {prev_band}-class into {f_cls} ({val:.2e} W/m²)"
                })
            if ai_label != prev_ai:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Stage / Event": "AI / QUEUE UPDATE",
                    "Solar Class": f_cls,
                    "AI State": ai_label,
                    "Priority": prio,
                    "Telemetry Detail": f"Onboard RF classifier set {ai_label}; downlink queue set to {prio}"
                })

        prev_band = band
        prev_ai = ai_label

    return events[-8:]


ai_model = load_trained_ai()

col_title, col_demo = st.columns([3, 1])
with col_title:
    st.markdown("### SOLARIA-3U // GROUND STATION TELEMETRY & ONBOARD AI CONSOLE")
    st.caption(
        "550 km Dawn–Dusk SSO • Adelaide Ground Station (-34.03° S, 138.60° E) • "
        "Input Source: NOAA GOES-19 External Reference Feed → Simulated Onboard Payload"
    )
with col_demo:
    st.write("")
    inject_flare = st.toggle("Inject Simulated X4.2 Flare", value=False)


@st.fragment(run_every="60s")
def render_mission_console():
    base_df = get_noaa_reference_telemetry().copy()
    flux = base_df["flux"].values.copy()
    times = base_df["time"].values

    if inject_flare:
        sim_ramp = np.array([2.4e-6, 8.5e-6, 1.8e-5, 6.5e-5, 1.9e-4, 3.1e-4, 3.8e-4, 4.2e-4])
        flux[-len(sim_ramp):] = sim_ramp

    res = run_onboard_pipeline(flux, times, ai_model, inject_flare)
    is_alert = res["pred"] == 1 or res["current_flux"] >= 1e-5

    # Track end-to-end state transitions in Mission Event Timeline
    if "event_log" not in st.session_state:
        st.session_state.event_log = build_seed_timeline(base_df, ai_model)
        st.session_state.last_sig = None

    current_sig = (res["f_class"][0], res["ai_state"], res["priority"], inject_flare)
    if st.session_state.last_sig != current_sig:
        if st.session_state.last_sig is not None:
            if inject_flare:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": res["latest_utc"],
                    "Stage / Event": "X4.2 FLARE INJECTION",
                    "Solar Class": res["f_class"],
                    "AI State": res["ai_state"],
                    "Priority": res["priority"],
                    "Telemetry Detail": (
                        f"Sensor input spiked to {res['current_flux']:.2e} W/m² → RF classified {res['ai_state']} "
                        f"({res['conf']:.1f}%) → Packetized {res['compressed_bytes']} B ({res['reduction_pct']:.1f}% saved) → Priority {res['priority']}"
                    )
                })
            else:
                st.session_state.event_log.append({
                    "Timestamp (UTC)": res["latest_utc"],
                    "Stage / Event": "NOMINAL RECOVERY",
                    "Solar Class": res["f_class"],
                    "AI State": res["ai_state"],
                    "Priority": res["priority"],
                    "Telemetry Detail": f"Returned to NOAA GOES-19 reference baseline {res['f_class']} ({res['current_flux']:.2e} W/m²)"
                })
            st.session_state.event_log = st.session_state.event_log[-10:]
        st.session_state.last_sig = current_sig

    # 1. Ground Link & Communications Health
    st.markdown('<div class="section-tag">01 // Ground Segment &amp; Link Status</div>', unsafe_allow_html=True)
    rx_label = "HEALTHY // PRIORITY QUEUE" if is_alert else "HEALTHY"
    rx_css = "val-warn" if is_alert else "val-ok"

    st.markdown(f"""
        <div class="health-grid-4">
            <div class="health-card">
                <div class="health-label">Satellite Connection</div>
                <div class="val-ok">● ONLINE (S-BAND / UHF)</div>
            </div>
            <div class="health-card">
                <div class="health-label">Ground Station</div>
                <div class="val-info">ADELAIDE (-34.03° S, 138.60° E)</div>
            </div>
            <div class="health-card">
                <div class="health-label">Packet Reception</div>
                <div class="{rx_css}">{rx_label}</div>
            </div>
            <div class="health-card">
                <div class="health-label">Last Contact</div>
                <div class="val-info">{res["latest_utc"]}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 2. Simulated Spacecraft Bus Health Telemetry (Section 6)
    st.markdown(
        '<div class="section-tag">02 // Spacecraft Bus Health Telemetry [SIMULATED HARDWARE TELEMETRY]</div>',
        unsafe_allow_html=True
    )
    if inject_flare:
        v_bat, soc, p_sol, t_obc, t_pay, cpu, stor = (
            "7.94 V (-0.28 V TX)", "89%", "11.4 W (SSO)", "31.2 °C", "23.4 °C", "68% (AI+TX)", "1.83 / 2.00 GB"
        )
        cpu_css, v_css = "val-warn", "val-warn"
    else:
        v_bat, soc, p_sol, t_obc, t_pay, cpu, stor = (
            "8.22 V (NOMINAL)", "94%", "11.4 W (SSO)", "24.6 °C", "19.1 °C", "14% (IDLE)", "1.84 / 2.00 GB"
        )
        cpu_css, v_css = "val-ok", "val-ok"

    st.markdown(f"""
        <div class="bus-grid-7">
            <div class="bus-card">
                <div class="health-label">Battery Voltage [SIM]</div>
                <div class="{v_css}">{v_bat}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">Battery SoC [SIM]</div>
                <div class="val-ok">{soc}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">Solar Generation [SIM]</div>
                <div class="val-info">{p_sol}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">OBC Temp [SIM]</div>
                <div class="val-info">{t_obc}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">Payload Temp [SIM]</div>
                <div class="val-info">{t_pay}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">CPU Utilisation [SIM]</div>
                <div class="{cpu_css}">{cpu}</div>
            </div>
            <div class="bus-card">
                <div class="health-label">Available Storage [SIM]</div>
                <div class="val-info">{stor}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 3. Mission Status & Provenance Strip
    strip_class = "status-strip status-alert" if is_alert else "status-strip"
    status_label = (
        f"ALERT: {res['f_class']} FLARE DETECTED — HIGH-PRIORITY ADELAIDE DOWNLINK QUEUED"
        if is_alert else "LINK ACTIVE // NOMINAL ONBOARD PROCESSING"
    )
    source_badge = (
        "SOURCE: SIMULATED X4.2 PAYLOAD INJECTION"
        if inject_flare else "SOURCE: NOAA GOES-19 REFERENCE FEED → SIMULATED PAYLOAD"
    )

    st.markdown(f"""
        <div class="{strip_class}">
            <span><strong>{status_label}</strong></span>
            <span>{source_badge}</span>
        </div>
    """, unsafe_allow_html=True)

    # 4. Payload & Compression KPI Row (Measured Bytes)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Solar X-Ray Class", res["f_class"], f"{res['current_flux']:.2e} W/m²", delta_color="off")
    m2.metric("Onboard AI Classification", res["ai_state"], f"{res['conf']:.1f}% Conf • {res['inference_ms']} ms", delta_color="off")
    m3.metric("Downlink Priority", res["priority"], res["alert_level"], delta_color="off")
    m4.metric(
        "Measured Bandwidth Reduction",
        f"{res['reduction_pct']:.1f}%",
        f"{res['compressed_bytes']} B pkt vs {res['raw_bytes']:,} B buffer",
        delta_color="off"
    )

    # 5. X-Ray Flux Chart + Downlink Packet Viewer
    col_chart, col_json = st.columns([2, 1])

    with col_chart:
        st.markdown("##### Solar X-Ray Flux (0.1–0.8 nm) — NOAA Reference & Simulated Payload Window")
        plot_df = pd.DataFrame({
            "UTC": pd.to_datetime(times),
            "Flux": flux
        })
        thresholds = pd.DataFrame([
            {"Level": "X-Class (1e-4)", "Value": 1e-4, "Color": "#ef4444"},
            {"Level": "M-Class (1e-5)", "Value": 1e-5, "Color": "#f59e0b"},
            {"Level": "C-Class (1e-6)", "Value": 1e-6, "Color": "#22c55e"},
        ])

        flux_line = alt.Chart(plot_df).mark_line(
            color="#ef4444" if inject_flare else "#38bdf8",
            strokeWidth=2.4 if inject_flare else 2.2
        ).encode(
            x=alt.X("UTC:T", title="UTC Time"),
            y=alt.Y(
                "Flux:Q",
                scale=alt.Scale(type="log", domain=[1e-8, 1e-3]),
                axis=alt.Axis(format=".0e", title="X-Ray Flux (W/m²)")
            ),
            tooltip=[alt.Tooltip("UTC:T", format="%H:%M UTC"), alt.Tooltip("Flux:Q", format=".2e")]
        )

        rules = alt.Chart(thresholds).mark_rule(strokeDash=[5, 4], strokeWidth=1.3).encode(
            y="Value:Q",
            color=alt.Color("Color:N", scale=None)
        )

        labels = alt.Chart(thresholds).mark_text(
            align="left", dx=6, dy=-6, fontSize=11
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
                "Tag": f"SIMULATED {res['f_class']} PEAK"
            }])
            marker = alt.Chart(peak_pt).mark_point(
                size=110, filled=True, color="#ef4444", stroke="#ffffff", strokeWidth=1.5
            ).encode(x="UTC:T", y="Flux:Q")
            marker_text = alt.Chart(peak_pt).mark_text(
                align="right", dx=-10, dy=-10, fontSize=11, fontWeight="bold", color="#fca5a5"
            ).encode(x="UTC:T", y="Flux:Q", text="Tag:N")
            layers = layers + marker + marker_text

        st.altair_chart(layers.properties(height=350), use_container_width=True)

    with col_json:
        st.markdown("##### Prioritised Downlink Telemetry Packet")
        st.json(res["packet"])

    # 6. End-to-End Mission Event Timeline
    st.markdown("##### Mission Event Timeline (Payload Ingest, AI Inference & Downlink Queue)")
    timeline_df = pd.DataFrame(st.session_state.event_log[::-1])
    st.dataframe(
        timeline_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Timestamp (UTC)": st.column_config.TextColumn(width="medium"),
            "Stage / Event": st.column_config.TextColumn(width="medium"),
            "Solar Class": st.column_config.TextColumn(width="small"),
            "AI State": st.column_config.TextColumn(width="small"),
            "Priority": st.column_config.TextColumn(width="small"),
            "Telemetry Detail": st.column_config.TextColumn(width="large"),
        }
    )


render_mission_console()
