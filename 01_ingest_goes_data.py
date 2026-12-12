import os
import re
import requests
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("solaria_data", exist_ok=True)

base_url = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/2024/05/"
print("Checking NOAA directory for exact May 2024 filenames...")
html = requests.get(base_url, timeout=30).text

# Automatically match the exact filenames for May 10-14, 2024 regardless of version tag
dates = ["20240510", "20240511", "20240512", "20240513", "20240514"]
dfs = []

for d in dates:
    match = re.search(rf'(sci_xrsf-l2-avg1m_g16_d{d}_v[\d-]+\.nc)', html)
    if not match:
        print(f"Could not find file for {d}")
        continue
    fname = match.group(1)
    fpath = os.path.join("solaria_data", fname)
    if not os.path.exists(fpath):
        print(f"Downloading {fname}...")
        r = requests.get(base_url + fname, timeout=30)
        r.raise_for_status()
        with open(fpath, "wb") as f:
            f.write(r.content)
    ds = xr.open_dataset(fpath)
    sub = pd.DataFrame({
        "time": pd.to_datetime(ds["time"].values),
        "flux": ds["xrsb_flux"].values
    })
    dfs.append(sub)

df = pd.concat(dfs, ignore_index=True).dropna()
df.to_csv("solaria_data/goes16_may2024_flares.csv", index=False)
print("Done! Saved CSV to solaria_data/goes16_may2024_flares.csv")

plt.figure(figsize=(12, 6))
plt.plot(df["time"], df["flux"], color="#1f77b4", linewidth=1, label="GOES-16 0.1–0.8 nm Flux")
plt.axhline(1e-4, color="red", linestyle="--", label="X-Class (1e-4)")
plt.axhline(1e-5, color="orange", linestyle="--", label="M-Class (1e-5)")
plt.axhline(1e-6, color="green", linestyle="--", label="C-Class (1e-6)")
plt.yscale("log")
plt.ylim(1e-7, 2e-3)
plt.title("Solaria — GOES-16 Solar Flares (May 10–14, 2024)")
plt.xlabel("UTC Time")
plt.ylabel("X-Ray Flux (W/m²)")
plt.legend()
plt.tight_layout()
plt.show()
