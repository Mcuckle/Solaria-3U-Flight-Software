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
    .block-container { padding-top: 2.5rem; padding-bottom: 1.5rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        padding: 16px 20px;
        border-radius: 8px;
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
        margin-bottom: 18px;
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


ai_model = load_trained_ai()

col_title, col_demo = st.columns([3, 1])
with col_title:
    st.markdown("### SOLARIA 3U // GROUND STATION TELEMETRY")
    st.caption("550 km Dawn–Dusk SSO • Adelaide Downlink • Edge AI Classifier (53.5 KB Random Forest)")
with col_demo:
    st.write("")
    inject_flare = st.toggle("Inject Simulated X4.2 Flare", value=False)


@st.fragment(run_every="60s")
def render_mission_console():
    df = get_live_telemetry().copy()
    flux = df["flux"].values.copy()
    times = df["time"].values

    if inject_flare:
        flux[-5:] = np.array([1.2e-5, 4.5e-5, 1.4e-4, 2.9e-4, 4.2e-4])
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

    if current_flux >= 1e-4:
        f_class = f"X{current_flux / 1e-4:.1f}"
        alert_level = "CRITICAL — X-CLASS"
        priority = "HIGH"
    elif current_flux >= 1e-5:
        f_class = f"M{current_flux / 1e-5:.1f}"
        alert_level = "WARNING — M-CLASS"
        priority = "HIGH"
    elif current_flux >= 1e-6:
        f_class = f"C{current_flux / 1e-6:.1f}"
        alert_level = "ELEVATED — C-CLASS"
        priority = "MEDIUM"
    else:
        f_class = f"B{current_flux / 1e-7:.1f}"
        alert_level = "NOMINAL — QUIET SUN"
        priority = "LOW"

    is_alert = pred == 1 or current_flux >= 1e-5
    strip_class = "status-strip status-alert" if is_alert else "status-strip"
    status_label = f"ALERT: {f_class} EVENT DETECTED — QUEUED FOR ADELAIDE PASS" if is_alert else "LINK ACTIVE // NOMINAL TELEMETRY"

    st.markdown(f"""
        <div class="{strip_class}">
            <span><strong>{status_label}</strong></span>
            <span>LATEST SAMPLE: {latest_utc} (60s POLL)</span>
        </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("NOAA Flare Class", f_class, f"{current_flux:.2e} W/m²", delta_color="off")
    m2.metric("AI Classification", "MAJOR (M/X)" if pred == 1 else "MINOR (B/C)", f"{conf:.1f}% Confidence", delta_color="off")
    m3.metric("Downlink Priority", priority, alert_level, delta_color="off")
    raw_bytes = len(flux) * 16
    saved_pct = (1 - (312 / raw_bytes)) * 100
    m4.metric("Bandwidth Reduction", f"{saved_pct:.1f}%", f"312 B vs {raw_bytes:,} B raw", delta_color="off")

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

        flux_line = alt.Chart(plot_df).mark_line(color="#38bdf8", strokeWidth=2.2).encode(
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

        st.altair_chart((flux_line + rules + labels).properties(height=360), use_container_width=True)

    with col_json:
        st.markdown("##### Adelaide Downlink Packet")
        st.json({
            "mission": "SOLARIA-3U",
            "timestamp_utc": latest_utc,
            "noaa_class": f_class,
            "peak_flux_w_m2": round(current_flux, 8),
            "ai_major_flare": bool(pred == 1),
            "ai_confidence": round(conf / 100, 3),
            "downlink_priority": priority.lower(),
            "packet_size_bytes": 312
        })


render_mission_console()
