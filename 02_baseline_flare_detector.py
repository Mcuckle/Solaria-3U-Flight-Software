import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# 1. Load the local CSV file you just downloaded
df = pd.read_csv("solaria_data/goes16_may2024_flares.csv")
df["time"] = pd.to_datetime(df["time"])

flux = df["flux"].values
times = df["time"].values

# 2. Baseline Flare Detection Algorithm:
# Find peaks above M-class threshold (1e-5 W/m²), separated by at least 30 minutes (30 samples),
# with a prominence of at least 5e-6 W/m² so minor noise wiggles aren't double-counted.
peak_indices, properties = find_peaks(
    flux,
    height=1e-5,       # Minimum M1.0 class flare
    distance=30,       # Minimum 30 minutes between distinct flare peaks
    prominence=5e-6    # Must rise significantly above surrounding background
)

# 3. Helper function to classify peak flux into official NOAA scale (M1.0, X8.7, etc.)
def classify_flare(peak_flux):
    if peak_flux >= 1e-4:
        return f"X{peak_flux / 1e-4:.1f}", "HIGH"
    elif peak_flux >= 1e-5:
        return f"M{peak_flux / 1e-5:.1f}", "MEDIUM"
    else:
        return f"C{peak_flux / 1e-6:.1f}", "LOW"

# 4. Print detected events in your Solaria JSON-style summary
print(f"Total M/X-Class Flares Flagged: {len(peak_indices)}\n")
for i, idx in enumerate(peak_indices, start=1):
    flare_class, priority = classify_flare(flux[idx])
    print(f"SOL-{i:04d} | Time: {times[idx]} | Class: {flare_class:<5} | Peak: {flux[idx]:.2e} W/m² | Priority: {priority}")

# 5. Plot the data with red dots marking every flagged flare
plt.figure(figsize=(12, 6))
plt.plot(df["time"], df["flux"], color="#1f77b4", linewidth=1, label="GOES-16 0.1–0.8 nm Flux")
plt.scatter(df["time"].iloc[peak_indices], df["flux"].iloc[peak_indices], color="red", zorder=5, label="Flagged M/X Flares")
plt.axhline(1e-4, color="red", linestyle="--", alpha=0.6, label="X-Class (1e-4)")
plt.axhline(1e-5, color="orange", linestyle="--", alpha=0.6, label="M-Class (1e-5)")
plt.yscale("log")
plt.ylim(1e-7, 2e-3)
plt.title("Solaria Step 2 — Automated Flare Flagging Baseline")
plt.xlabel("UTC Time")
plt.ylabel("X-Ray Flux (W/m²)")
plt.legend()
plt.tight_layout()
plt.show()
