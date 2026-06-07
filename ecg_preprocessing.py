import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

FILE_PATH = "data/opensignals_84ba203f4bc3_2026-06-02_13-45-45.txt"
FS = 1000          
SIGNAL_COL = 5   

# BITalino ECG hardware specs for mV conversion
VCC = 3.3          
GAIN = 1100    
N_BITS = 10       
FILTER_LOW  = 0.5
FILTER_HIGH = 40.0
SIGNAL_START = 14403
STABLE_START = SIGNAL_START + (60 * FS) 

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

def adc_to_mv(raw, vcc=VCC, gain=GAIN, n_bits=N_BITS):
    return ((raw / (2 ** n_bits)) - 0.5) * vcc / gain * 1000

def bandpass_filter(signal, fs, low=FILTER_LOW, high=FILTER_HIGH, order=4):
    b, a = butter(order, [low, high], btype="band", fs=fs)
    return filtfilt(b, a, signal)


raw_full = load_opensignals(FILE_PATH)
raw = raw_full[STABLE_START:] 

#convert ADC → mV
ecg_mv = adc_to_mv(raw)

#bandpass filter
ecg_filtered = bandpass_filter(ecg_mv, FS)
np.save("output/ecg_filtered.npy", ecg_filtered)
print(f"\nSaved: output/ecg_filtered.npy  ({len(ecg_filtered):,} samples)\n")

#Plot before and after filter

OFFSET_SEC = STABLE_START / FS  

zoom = slice(0, 5 * FS)  
time_zoom = np.arange(5 * FS) / FS + OFFSET_SEC
time_full = np.arange(len(raw)) / FS + OFFSET_SEC  

fig, axes = plt.subplots(3, 1, figsize=(14, 9))
fig.suptitle("ECG Preprocessing: ADC → mV → Filtered", fontsize=14)

# Raw ADC (trimmed)
axes[0].plot(time_zoom, raw[zoom], linewidth=0.7, color="gray")
axes[0].set_ylabel("ADC counts")
axes[0].set_title("Raw ADC")

# Converted to mV (unfiltered)
axes[1].plot(time_zoom, ecg_mv[zoom], linewidth=0.7, color="orange")
axes[1].set_ylabel("mV")
axes[1].set_title("Converted to mV (unfiltered)")

# After bandpass filter
axes[2].plot(time_zoom, ecg_filtered[zoom], linewidth=0.7, color="steelblue")
axes[2].set_ylabel("mV")
axes[2].set_xlabel("Time (s)")
axes[2].set_title(f"After Bandpass Filter ({FILTER_LOW}–{FILTER_HIGH} Hz)")

plt.tight_layout()
plt.savefig("output/02_preprocessing.png", dpi=150)
plt.show()
print("Saved: output/02_preprocessing.png")


fig, axes = plt.subplots(3, 1, figsize=(18, 9))
fig.suptitle("ECG Full Recording", fontsize=14)

axes[0].plot(time_full, raw, linewidth=0.3, color="gray")
axes[0].set_ylabel("ADC counts")
axes[0].set_title("Raw ADC")

axes[1].plot(time_full, ecg_mv, linewidth=0.3, color="orange")
axes[1].set_ylabel("mV")
axes[1].set_title("Converted to mV (unfiltered)")

axes[2].plot(time_full, ecg_filtered, linewidth=0.3, color="steelblue")
axes[2].set_ylabel("mV")
axes[2].set_xlabel("Time (s)")
axes[2].set_title(f"After Bandpass Filter ({FILTER_LOW}–{FILTER_HIGH} Hz)")

plt.tight_layout()
plt.savefig("output/02_preprocessing_full.png", dpi=150)
plt.show()
print("Saved: output/02_preprocessing_full.png")