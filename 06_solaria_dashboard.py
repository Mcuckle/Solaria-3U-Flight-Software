import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="SOLARIA 3U — Telemetry Console",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp { background-color: #090d16; color: #f1f5f9; }
    header[data-testid="stHeader"] { background-color: transparent; }
    .block-container { padding-top: 2.2rem; padding-bottom: 1.5rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        padding: 14px 18px;
        border-radius: 8px;
    }
    .health-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 14px;
    }
    .health-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 10px 14px;
        font-family: monospace;
    }
    .health-label {
        color: #94a3b8;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .health-val-ok {
        color: #22c55e;
        font-size: 0.92rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .health-val-info {
        color: #38bdf8;
        font-size: 0.92rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .health-val-warn {
        color: #f59e0b;
        font-size: 0.92rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .status-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #111827;
        border: 1px solid #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 10px 18px;
        border-radius: 6px;
        margin-bottom: 16px;
        font-family: monospace;
        font-size: 0.9rem;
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
def get_live_telemetry():
    url = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    raw = pd.DataFrame(r.json())
    raw = raw[raw["energy"] == "0.1-0.8nm"].copy()
    raw["time"] = pd.to_datetime(raw["time_tag"])
    return raw.sort_values("time").tail(360)


def classify_flux_level(val: float):
    if val >= 1e-4:
        return f"X{val / 1e-4:.1f}", "CRITICAL — X-CLASS", "HIGH"
    if val >= 1e-5:
        return f"M{val / 1e-5:.1f}", "WARNING — M-CLASS", "HIGH"
    if val >= 1e-6:
        return f"C{val / 1e-6:.1f}", "ELEVATED — C-CLASS", "MEDIUM"
    return f"B{val / 1e-7:.1f}", "NOMINAL — QUIET SUN", "LOW"


def build_seed_timeline(df: pd.DataFrame, model) -> list[dict]:
    """Scan the 6-hour telemetry window to populate historical state transitions."""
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
                "Event Type": "LINK INITIALIZED",
                "Solar Class": f_cls,
                "AI Classification": ai_label,
                "Downlink Priority": prio,
                "Detail": f"Adelaide downlink lock established at {val:.2e} W/m²"
            })
        else:
            if band != prev_band:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event Type": "SOLAR REGIME SHIFT",
                    "Solar Class": f_cls,
                    "AI Classification": ai_label,
                    "Downlink Priority": prio,
                    "Detail": f"X-ray flux transitioned from {prev_band}-class to {f_cls} ({val:.2e} W/m²)"
                })
            if ai_label != prev_ai:
                events.append({
                    "Timestamp (UTC)": ts,
                    "Event Type": "AI / PRIORITY CHANGE",
                    "Solar Class": f_cls,
                    "AI Classification": ai_label,
                    "Downlink Priority": prio,
                    "Detail": f"Classifier switched to {ai_label}; queue set to {prio}"
                })

        prev_band = band
        prev_ai = ai_label

    return events[-8:]


ai_model = load_trained_ai()

col_title, col_demo = st.columns([3, 1])
with col_title:
    st.markdown("### SOLARIA 3U // GROUND STATION TELEMETRY")
    st.caption("550 km Dawn–Dusk SSO • Adelaide Ground Station • Edge AI Classifier (53.5 KB Random Forest)")
with col_demo:
    st.write("")
    inject_flare = st.toggle("Inject Simulated X4.2 Flare", value=False)


@st.fragment(run_every="60s")
def render_mission_console():
    df = get_live_telemetry().copy()
    flux = df["flux"].values.copy()
    times = df["time"].values

    if inject_flare:
        # Multi-step impulsive X4.2 eruption profile over the final 8 minutes
        sim_ramp = np.array([2.4e-6, 8.5e-6, 1.8e-5, 6.5e-5, 1.9e-4, 3.1e-4, 3.8e-4, 4.2e-4])
        flux[-len(sim_ramp):] = sim_ramp
        df["flux"] = flux

    current_flux = float(flux[-1])
    latest_utc = pd.to_datetime(times[-1]).strftime("%Y-%m-%d %H:%M UTC")

    w = flux[-5:]
    d1 = np.gradient(w)
    d2 = np.gradient(d1)
    features = np.array([[
        np.log10(w[-1]), np.log10(w[0]),
        np.mean(d1), np.max(d1), np.mean(d2), w[-1] / w[0]
    ]])

    pred = int(ai_model.predict(features)[0])
    conf = float(np.max(ai_model.predict_proba(features)[0])) * 100
    f_class, alert_level, priority = classify_flux_level(current_flux)
    ai_state = "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)"

    # Initialize and update live Event Timeline in session state
    if "event_log" not in st.session_state:
        st.session_state.event_log = build_seed_timeline(get_live_telemetry(), ai_model)
        st.session_state.last_sig = None

    current_sig = (f_class[0], ai_state, priority, inject_flare)
    if st.session_state.last_sig != current_sig:
        if st.session_state.last_sig is not None:
            if inject_flare:
                ev_type = "SIMULATED X4.2 ERUPTION"
                detail = f"Injected impulsive X4.2 profile ({current_flux:.2e} W/m²) → AI triggered {ai_state}, priority {priority}"
            else:
                ev_type = "LIVE STATE TRANSITION"
                detail = f"Telemetry returned to {f_class} ({current_flux:.2e} W/m²) → AI {ai_state}, priority {priority}"
            st.session_state.event_log.append({
                "Timestamp (UTC)": latest_utc,
                "Event Type": ev_type,
                "Solar Class": f_cls if (f_cls := f_class) else f_class,
                "AI Classification": ai_state,
                "Downlink Priority": priority,
                "Detail": detail
            })
            st.session_state.event_log = st.session_state.event_log[-10:]
        st.session_state.last_sig = current_sig

    # Priority 1: System Health Panel
    rx_status = "HEALTHY // PRIORITY QUEUE" if (pred == 1 or current_flux >= 1e-5) else "HEALTHY"
    rx_class = "health-val-warn" if (pred == 1 or current_flux >= 1e-5) else "health-val-ok"

    st.markdown(f"""
        <div class="health-grid">
            <div class="health-card">
                <div class="health-label">Satellite Connection</div>
                <div class="health-val-ok">● ONLINE (S-BAND / UHF)</div>
            </div>
            <div class="health-card">
                <div class="health-label">Ground Station</div>
                <div class="health-val-info">ADELAIDE (-34.03° S, 138.60° E)</div>
            </div>
            <div class="health-card">
                <div class="health-label">Packet Reception</div>
                <div class="{rx_class}">{rx_status}</div>
            </div>
            <div class="health-card">
                <div class="health-label">Last Contact</div>
                <div class="health-val-info">{latest_utc}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Alert Banner
    is_alert = pred == 1 or current_flux >= 1e-5
    strip_class = "status-strip status-alert" if is_alert else "status-strip"
    status_label = (
        f"ALERT: {f_class} EVENT DETECTED — QUEUED FOR ADELAIDE PASS"
        if is_alert else "LINK ACTIVE // NOMINAL TELEMETRY"
    )

    st.markdown(f"""
        <div class="{strip_class}">
            <span><strong>{status_label}</strong></span>
            <span>CADENCE: 60s POLL • MODE: {"HIL FLARE INJECTION" if inject_flare else "LIVE NOAA GOES-19"}</span>
        </div>
    """, unsafe_allow_html=True)

    # KPI Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("NOAA Flare Class", f_class, f"{current_flux:.2e} W/m²", delta_color="off")
    m2.metric("AI Classification", ai_state, f"{conf:.1f}% Confidence", delta_color="off")
    m3.metric("Downlink Priority", priority, alert_level, delta_color="off")
    raw_bytes = len(flux) * 16
    saved_pct = (1 - (312 / raw_bytes)) * 100
    m4.metric("Bandwidth Reduction", f"{saved_pct:.1f}%", f"312 B vs {raw_bytes:,} B raw", delta_color="off")

    # Main Chart + Adelaide Downlink Packet
    col_chart, col_json = st.columns([2, 1])

    with col_chart:
        st.markdown("##### Live 6-Hour Solar X-Ray Flux (0.1–0.8 nm)")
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
                "Flux": current_flux,
                "Tag": f"SIMULATED {f_class} PEAK"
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
        st.markdown("##### Adelaide Downlink Packet")
        st.json({
            "mission": "SOLARIA-3U",
            "ground_station": "ADELAIDE-GS01",
            "timestamp_utc": latest_utc,
            "simulated_event": bool(inject_flare),
            "noaa_class": f_class,
            "peak_flux_w_m2": round(current_flux, 8),
            "ai_major_flare": bool(pred == 1),
            "ai_confidence": round(conf / 100, 3),
            "downlink_priority": priority.lower(),
            "packet_size_bytes": 312
        })

    # Priority 2: Event Timeline
    st.markdown("##### Mission Event Timeline (Solar Activity, AI State & Downlink Queue)")
    timeline_df = pd.DataFrame(st.session_state.event_log[::-1])
    st.dataframe(
        timeline_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Timestamp (UTC)": st.column_config.TextColumn(width="medium"),
            "Event Type": st.column_config.TextColumn(width="medium"),
            "Solar Class": st.column_config.TextColumn(width="small"),
            "AI Classification": st.column_config.TextColumn(width="small"),
            "Downlink Priority": st.column_config.TextColumn(width="small"),
            "Detail": st.column_config.TextColumn(width="large"),
        }
    )


render_mission_console()
