import numpy as np
import matplotlib.pyplot as plt
import neurokit2 as nk

FS = 1000 
OFFSET_SEC = 74.0 

ecg = np.load("output/ecg_filtered.npy")
print(f"\nLoaded filtered ECG: {len(ecg):,} samples ({len(ecg)/FS:.1f} s)\n")

#R-peak detection
signals, info = nk.ecg_process(ecg, sampling_rate=FS)
r_peaks = info["ECG_R_Peaks"]
print(f"R-peaks detected: {len(r_peaks)}")

#RR interval analysis
rr_ms = np.diff(r_peaks) / FS * 1000
print(f"\nRR intervals (ms):")
print(f"  Mean    : {rr_ms.mean():.1f} ms  → HR ≈ {60000/rr_ms.mean():.1f} bpm")
print(f"  Std     : {rr_ms.std():.1f} ms")
print(f"  Min/Max : {rr_ms.min():.1f} / {rr_ms.max():.1f} ms")

#HRV metrics
hrv = nk.hrv(info, sampling_rate=FS, show=False)

print("\n── Time-domain HRV ──────────────────────")
time_cols = ["HRV_MeanNN", "HRV_SDNN", "HRV_RMSSD", "HRV_pNN50"]
for col in time_cols:
    if col in hrv.columns:
        print(f"  {col:<20}: {hrv[col].values[0]:.3f}")

print("\n── Frequency-domain HRV ─────────────────")
freq_cols = ["HRV_LF", "HRV_HF", "HRV_LFHF"]
for col in freq_cols:
    if col in hrv.columns:
        print(f"  {col:<20}: {hrv[col].values[0]:.4f}")

hrv.to_csv("output/hrv_metrics.csv", index=False)
print("\nSaved: output/hrv_metrics.csv")

#Plot: ECG with R-peaks (zoom + full)
zoom_start_plot = 70 * FS
zoom_end = zoom_start_plot + 10 * FS
time = np.arange(len(ecg)) / FS + OFFSET_SEC  

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle("Filtered ECG with Detected R-peaks", fontsize=14)

#full recording
axes[0].plot(time, ecg, linewidth=0.3, color="steelblue", label="ECG")
axes[0].scatter(r_peaks / FS+ OFFSET_SEC, ecg[r_peaks], color="red", zorder=5, s=10, label="R-peaks")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("mV")
axes[0].set_title("Full Recording")
axes[0].legend()

#zoom 70–80s
r_in_zoom = r_peaks[(r_peaks >= zoom_start_plot) & (r_peaks < zoom_end)]
axes[1].plot(time[zoom_start_plot:zoom_end], ecg[zoom_start_plot:zoom_end], linewidth=0.8, color="steelblue", label="ECG")
axes[1].scatter(r_in_zoom / FS+ OFFSET_SEC, ecg[r_in_zoom],
                color="red", zorder=5, s=60, label="R-peaks")
axes[1].set_ylabel("mV")
axes[1].set_title("Zoom: 70–80 s")
axes[1].legend()


plt.tight_layout()
plt.savefig("output/03_r_peaks.png", dpi=150)
plt.show()
print("Saved: output/03_r_peaks.png")
#Plot: RR interval tachogram 
beat_times = r_peaks[1:] / FS+ OFFSET_SEC

fig, axes = plt.subplots(2, 1, figsize=(14, 7))
fig.suptitle("RR Interval Tachogram", fontsize=14)

#full recording
axes[0].plot(beat_times, rr_ms, linewidth=0.8, marker="o", markersize=2, color="steelblue")
axes[0].axhline(rr_ms.mean(), color="red", linestyle="--", linewidth=1, label=f"Mean = {rr_ms.mean():.1f} ms")
axes[0].set_ylabel("RR interval (ms)")
axes[0].set_title("Full Recording")
axes[0].legend()

#zoom into 374-424 seconds
zoom_mask = (beat_times >= 374) & (beat_times <= 424)  
axes[1].plot(beat_times[zoom_mask], rr_ms[zoom_mask], linewidth=1, marker="o", markersize=4, color="steelblue")
axes[1].axhline(rr_ms.mean(), color="red", linestyle="--", linewidth=1, label=f"Mean = {rr_ms.mean():.1f} ms")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("RR interval (ms)")
axes[1].set_title("ZZoom: 374–424 s")
axes[1].legend()

plt.tight_layout()
plt.savefig("output/03_rr_tachogram.png", dpi=150)
plt.show()
print("Saved: output/03_rr_tachogram.png")