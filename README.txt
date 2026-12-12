# SOLARIA 3U // Autonomous Space Weather & Edge AI Flight Software

![Solaria Ground Station Telemetry Console](dashboard_preview.png)

## Mission Overview
**Solaria** is a 3U CubeSat mission concept designed for a 550 km Dawn–Dusk Sun-Synchronous Orbit (SSO) to continuously monitor solar X-ray emissions (`0.1–0.8 nm`) and autonomously classify solar flares onboard before transmitting compact, prioritised telemetry packets to an Adelaide ground station.

To validate the flight-software architecture prior to hardware integration, this repository implements a **Hardware-in-the-Loop / Data Replay simulation**:
1. **Onboard AI Training:** Trains a compact Random Forest classifier (`53.49 KB` memory footprint) on historical NOAA GOES-16 XRS telemetry from the May 2024 AR3664 solar storm (`98` flare events).
2. **Real-Time Telemetry & Edge Inference:** Polls NOAA's live solar X-ray stream every 60 seconds, evaluates 5-minute rising-phase derivatives (`log10` flux, first/second temporal gradients, flux ratio), flags M/X-class eruptions, and compresses raw telemetry into compact JSON downlink packets.
3. **Ground Station Telemetry Console:** Displays live X-ray flux on a logarithmic `1e-8` to `1e-3 W/m²` scale alongside downlink priority, bandwidth savings, and an interactive **X4.2 synthetic flare injection toggle** for demonstration and fault testing.

---

## Key Engineering Benchmarks

| Metric | Validated Performance | Operational Significance |
| :--- | :--- | :--- |
| **Unseen Test Accuracy** | `96.7%` | Discriminates C-class vs. M/X-class events from 5-minute rising slope |
| **Inference Latency** | `0.283 ms / event` | Real-time deterministic execution on resource-constrained OBC hardware |
| **Model Memory Footprint** | `53.49 KB` | Fits comfortably within ISISPACE iOBC SRAM limits |
| **Downlink Compression** | `94.6% – 97.7%` | Reduces `547.3 KB` raw storm telemetry to `12.4 KB` (`312 B` per event packet) |

---

## Quick Start (Windows)

**Prerequisites:** Python 3.10+ installed with **Add Python to PATH** enabled.

1. Clone or download this repository and extract the folder.
2. Double-click **`RUN_SOLARIA.bat`**.
3. The launcher automatically installs required dependencies (`altair`, `matplotlib`, `numpy`, `pandas`, `requests`, `scikit-learn`, `scipy`, `streamlit`) and opens the dark-mode Ground Station Telemetry Console in your default browser at `http://localhost:8501`.

### Manual Terminal Launch
```bash
pip install -r requirements.txt
streamlit run 06_solaria_dashboard.py --theme.base="dark" --theme.backgroundColor="#090d16" --theme.secondaryBackgroundColor="#111827" --theme.primaryColor="#38bdf8" --theme.textColor="#f1f5f9"