import json
import pickle
import time
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load your cleaned May 2024 GOES-16 dataset
df = pd.read_csv("solaria_data/goes16_may2024_flares.csv")
flux = df["flux"].values
times = df["time"].values

# 2. Extract every flare event (C, M, and X class above 2e-6 W/m²)
# For each flare, look ONLY at the first 5 minutes of its rising phase BEFORE peak
peak_indices, _ = find_peaks(flux, height=2e-6, distance=20, prominence=1e-6)

X_features = []
y_labels = []
event_records = []

for idx in peak_indices:
    if idx < 6:
        continue
    # Grab the 5-minute rising window leading up to the flare trigger
    window = flux[idx - 5 : idx]
    d1 = np.gradient(window)          # First derivative (rate of flux rise)
    d2 = np.gradient(d1)              # Second derivative (acceleration of flare)
    
    features = [
        np.log10(window[-1]),         # Current log flux level
        np.log10(window[0]),          # Baseline log flux 5 mins earlier
        np.mean(d1),                  # Average rise slope
        np.max(d1),                   # Steepest 1-minute jump
        np.mean(d2),                  # Rise acceleration
        window[-1] / window[0]        # Flux amplification ratio
    ]
    
    # Ground-truth label based on actual peak reached later: 0 = C-class, 1 = M/X-class
    peak_val = flux[idx]
    label = 1 if peak_val >= 1e-5 else 0
    
    X_features.append(features)
    y_labels.append(label)
    event_records.append((idx, times[idx], peak_val))

X = np.array(X_features)
y = np.array(y_labels)

# 3. Split into Training (70%) and Unseen Test (30%) sets (per MCR Section 13.4)
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, range(len(event_records)), test_size=0.3, random_state=42, stratify=y
)

# 4. Train a compact Random Forest classifier (ideal for embedded CubeSat OBCs)
clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# 5. Benchmark onboard inference latency, accuracy, and RAM footprint
t0 = time.perf_counter()
preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)
inference_ms = ((time.perf_counter() - t0) * 1000) / len(X_test)

model_bytes = len(pickle.dumps(clf))
acc = accuracy_score(y_test, preds) * 100

print("=== SOLARIA ONBOARD AI BENCHMARK ===")
print(f"Total Flare Events Extracted: {len(X)} (C-class vs M/X-class)")
print(f"Unseen Test Set Accuracy:     {acc:.1f}%")
print(f"Per-Event Inference Latency:  {inference_ms:.4f} ms")
print(f"Model Memory Footprint:       {model_bytes / 1024:.2f} KB (fits easily in OBC RAM)\n")

# 6. Generate AI-enriched JSON packets for the unseen test flares
ai_packets = []
for i, test_i in enumerate(idx_test, start=1):
    orig_idx, t_stamp, peak_val = event_records[test_i]
    is_major = int(preds[i - 1]) == 1
    confidence = float(np.max(probs[i - 1]))
    
    ai_packets.append({
        "mission": "SOLARIA",
        "event_id": f"SOL-AI-{i:03d}",
        "timestamp": str(t_stamp),
        "ai_predicted_major_flare": is_major,
        "predicted_class_group": "M/X-Class" if is_major else "C-Class",
        "actual_peak_flux_w_m2": round(float(peak_val), 8),
        "ai_confidence": round(confidence, 3),
        "transmission_priority": "high" if is_major else "low"
    })

with open("solaria_data/ai_event_packets.json", "w") as f:
    json.dump(ai_packets, f, indent=2)

print("Sample AI Telemetry Packet (Saved to solaria_data/ai_event_packets.json):")
print(json.dumps(ai_packets[0], indent=2))
