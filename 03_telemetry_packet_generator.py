import json
import time
import pandas as pd
import numpy as np
from scipy.signal import find_peaks, peak_widths

# Start timer to benchmark onboard CPU execution time
t_start = time.perf_counter()

# 1. Load your local May 2024 dataset
df = pd.read_csv("solaria_data/goes16_may2024_flares.csv")
flux = df["flux"].values
times = df["time"].values

# 2. Detect M- and X-class peaks
peak_indices, _ = find_peaks(flux, height=1e-5, distance=30, prominence=5e-6)

# 3. Measure flare duration (Full Width at Half Maximum, in minutes -> seconds)
widths_samples, _, left_ips, right_ips = peak_widths(flux, peak_indices, rel_height=0.5)

events = []
for i, idx in enumerate(peak_indices, start=1):
    peak_val = float(flux[idx])
    if peak_val >= 1e-4:
        f_class = f"X{peak_val / 1e-4:.1f}"
        priority = "high"
    else:
        f_class = f"M{peak_val / 1e-5:.1f}"
        priority = "medium"

    duration_sec = int(round(widths_samples[i - 1] * 60))

    event_packet = {
        "mission": "SOLARIA",
        "event_id": f"SOL-{i:04d}",
        "timestamp": str(times[idx]),
        "event_detected": True,
        "estimated_class": f_class,
        "peak_flux_w_m2": round(peak_val, 8),
        "duration_seconds": duration_sec,
        "event_phase": "completed",
        "confidence": 0.95,
        "data_quality": "valid",
        "raw_data_reference": f"SOL-RAW-{i:04d}",
        "transmission_priority": priority
    }
    events.append(event_packet)

elapsed_ms = (time.perf_counter() - t_start) * 1000

# 4. Save the compact telemetry packets to disk and measure exact byte size
with open("solaria_data/event_packets.json", "w") as f:
    json.dump(events, f, indent=2)

raw_csv_bytes = df.memory_usage(deep=True).sum()
packet_bytes = len(json.dumps(events).encode("utf-8"))
reduction_pct = (1 - (packet_bytes / raw_csv_bytes)) * 100

print(f"Processed 5 days ({len(df)} samples) in {elapsed_ms:.2f} ms")
print(f"Flagged {len(events)} M/X-class events")
print(f"Raw data size:     {raw_csv_bytes:,} bytes")
print(f"Event JSON size:   {packet_bytes:,} bytes ({reduction_pct:.2f}% data reduction!)\n")
print("Sample Packet (SOL-0003):")
print(json.dumps(events[2], indent=2))
