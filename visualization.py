import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import neurokit2 as nk

FS = 1000
ecg = np.load("output/ecg_filtered.npy")
hrv = pd.read_csv("output/hrv_metrics.csv")

_, info = nk.ecg_process(ecg, sampling_rate=FS)
r_peaks = info["ECG_R_Peaks"]
rr_ms = np.diff(r_peaks) / FS * 1000

#Plot: Time-domain HRV bar chart
time_metrics = {
    "MeanNN\n(ms)"  : "HRV_MeanNN",
    "SDNN\n(ms)"    : "HRV_SDNN",
    "RMSSD\n(ms)"   : "HRV_RMSSD",
    "pNN50\n(%)"    : "HRV_pNN50",
}
labels = list(time_metrics.keys())
values = [hrv[col].values[0] if col in hrv.columns else 0
          for col in time_metrics.values()]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values, color="steelblue", edgecolor="white", width=0.5)
for bar, val in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{val:.2f}", ha="center", va="bottom", fontsize=10)
plt.ylabel("Value")
plt.title("Time-Domain HRV Metrics")
plt.tight_layout()
plt.savefig("output/04_bar_time_domain.png", dpi=150)
plt.show()
print("Saved: output/04_bar_time_domain.png")

#Plot: Frequency-domain bar chart

freq_metrics = {
    "LF\n(ms²)"  : "HRV_LF",
    "HF\n(ms²)"  : "HRV_HF",
    "LF/HF\n(ratio)" : "HRV_LFHF",
}
labels_f = list(freq_metrics.keys())
values_f = [hrv[col].values[0] if col in hrv.columns else 0
            for col in freq_metrics.values()]
colors_f = ["coral", "mediumseagreen", "mediumpurple"]

plt.figure(figsize=(7, 5))
bars_f = plt.bar(labels_f, values_f, color=colors_f, edgecolor="white", width=0.5)
for bar, val in zip(bars_f, values_f):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=10)
plt.ylabel("Value")
plt.title("Frequency-Domain HRV Metrics")
plt.tight_layout()
plt.savefig("output/04_bar_freq_domain.png", dpi=150)
plt.show()
print("Saved: output/04_bar_freq_domain.png")

#Plot: RR interval histogram

plt.figure(figsize=(8, 5))
plt.hist(rr_ms, bins=30, color="steelblue", edgecolor="white")
plt.axvline(rr_ms.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean = {rr_ms.mean():.1f} ms")
plt.xlabel("RR Interval (ms)")
plt.ylabel("Count (beats)")
plt.title("RR Interval Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("output/04_rr_histogram.png", dpi=150)
plt.show()
print("Saved: output/04_rr_histogram.png")

#Plot: Poincaré plot 

rr_n  = rr_ms[:-1] 
rr_n1 = rr_ms[1:]   

plt.figure(figsize=(6, 6))
plt.scatter(rr_n, rr_n1, alpha=0.5, s=15, color="steelblue")
plt.xlabel("RR$_n$ (ms)")
plt.ylabel("RR$_{n+1}$ (ms)")
plt.title("Poincaré Plot")
plt.axis("equal")
plt.tight_layout()
plt.savefig("output/04_poincare.png", dpi=150)
plt.show()
print("Saved: output/04_poincare.png")
