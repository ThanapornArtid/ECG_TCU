import numpy as np
import matplotlib.pyplot as plt

FILE_PATH = "data/opensignals_84ba203f4bc3_2026-06-02_13-45-45.txt"
FS = 1000         
SIGNAL_COL = 5      #ECG is in column A1(5)

#Load ECG data

def load_opensignals(filepath, col=SIGNAL_COL):
    data = []
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) > col:
                try:
                    data.append(int(parts[col]))
                except ValueError:
                    pass
    return np.array(data)


raw = load_opensignals(FILE_PATH)

duration_sec = len(raw) / FS
print("\n  --- ECG File Summary ---")
print(f"  Total samples  : {len(raw):,}")
print(f"  Duration       : {duration_sec:.1f} s  ({duration_sec / 60:.2f} min)")
print(f"  Sampling rate  : {FS} Hz")
print(f"  Min / Max      : {raw.min()} / {raw.max()}")
print(f"  Mean / Std     : {raw.mean():.1f} / {raw.std():.1f}")

signal_start = int(np.argmax(raw > 10))
print(f"  Signal starts  : sample {signal_start:,}  ({signal_start / FS:.1f} s) \n")
STABLE_START = 14403 + (60 * FS)

#Plot raw ECG signal
time = np.arange(len(raw)) / FS

fig, axes = plt.subplots(3, 1, figsize=(14, 7))
fig.suptitle("ECG Raw Signal (ADC counts)", fontsize=14)

axes[0].plot(time, raw, linewidth=0.4, color="steelblue")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("ADC value")
axes[0].set_title("Full Recording")
axes[0].axvline(signal_start / FS, color="red", linestyle="--", linewidth=1, label=f"Signal start (~{signal_start / FS:.0f} s)")
axes[0].axvline(STABLE_START / FS, color="orange", linestyle="--", linewidth=1,label=f"Stable start (~{STABLE_START / FS:.0f} s)") 
axes[0].legend()

#zoom into 10 seconds of real signal
zoom_start = signal_start
zoom_end = zoom_start + 10 * FS   # 10 seconds
axes[1].plot(time[zoom_start:zoom_end], raw[zoom_start:zoom_end], linewidth=0.8, color="steelblue")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("ADC value")
axes[1].set_title("Zoom: First 10 Seconds of Signal")

#zoom into 10 seconds of stable signal
zoom_start = STABLE_START
zoom_end = zoom_start + 10 * FS   # 10 seconds
axes[2].plot(time[zoom_start:zoom_end], raw[zoom_start:zoom_end], linewidth=0.8, color="steelblue")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("ADC value")
axes[2].set_title("Zoom: First 10 Seconds of Stable Signal")


plt.tight_layout()
plt.savefig("output/01_raw_signal.png", dpi=150)
plt.show()
print("Saved: output/01_raw_signal.png")