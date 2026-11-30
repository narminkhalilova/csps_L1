"""PW5: all the figures of the README (steps 1-9), seismogram A (and B in step 9)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, find_peaks
from analyse import bandpass, envelope, analyse, A_HZ, B_HZ

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
fs = 1 / (t[1] - t[0])
res = analyse("data/seismogram_A.csv")
tP, tS = res["tP_s"], res["tS_s"]


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png")
    plt.close()


# step 1: the record, in mm/s, and a zoom on the first 60 s
for name, mask in [("step1_record", t >= 0), ("step1_zoom_first60s", t < 60)]:
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
    for a, x, lab in zip(ax, (Z, N, E), "ZNE"):
        a.plot(t[mask], x[mask] * 1000, lw=0.5)
        a.set_ylabel(f"{lab} (mm/s)")
    ax[-1].set_xlabel("time (s)")
    save(name)

# step 2a: spectrum of Z against the index, then against fftfreq
X = np.fft.fft(Z)
f = np.fft.fftfreq(len(Z), 1 / fs)
amp = np.abs(X) / len(Z) * 2
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(amp, lw=0.5)
ax[0].set(xlabel="index of the array", ylabel="amplitude (m/s)", title="against the index")
ax[1].plot(f, amp, lw=0.5)
ax[1].set(xlabel="frequency (Hz)", title="against fftfreq")
save("step2a_spectrum")

# step 2b: log-log spectrum, quiet part (first 60 s) and whole record, positive frequencies only
def spectrum(x):
    fq = np.fft.fftfreq(len(x), 1 / fs)
    am = np.abs(np.fft.fft(x)) / len(x) * 2
    return fq[fq > 0], am[fq > 0]

fq_q, am_q = spectrum(Z[t < 60])
fq_a, am_a = spectrum(Z)
plt.figure(figsize=(8, 4.5))
plt.loglog(fq_a, am_a, lw=0.6, label="whole record")
plt.loglog(fq_q, am_q, lw=0.6, label="quiet part (first 60 s)")
plt.axvline(A_HZ, color="k", ls="--", lw=0.8)
plt.axvline(B_HZ, color="k", ls="--", lw=0.8, label="cut-offs 0.5 and 10 Hz")
plt.xlabel("frequency (Hz)")
plt.ylabel("amplitude (m/s)")
plt.legend()
save("step2b_loglog")

# step 3: filter, check of the inverse transform, what was removed
print("ifft(fft(Z)) == Z :", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
Zf, Nf, Ef = (bandpass(x, fs, A_HZ, B_HZ) for x in (Z, N, E))
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
ax[0].plot(t, Z * 1000, lw=0.5, label="raw Z")
ax[0].plot(t, Zf * 1000, lw=0.5, label="filtered 0.5-10 Hz")
ax[0].set_ylabel("mm/s")
ax[0].legend()
ax[1].plot(t, (Z - Zf) * 1000, lw=0.5, color="C3")
ax[1].set(xlabel="time (s)", ylabel="Z - clean (mm/s)")
save("step3_filter_removed")

# step 4: envelopes with 0.05 s, 0.5 s and 5 s windows (Z), and the horizontal one
H = np.sqrt(Nf**2 + Ef**2)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
for w_s in (0.05, 0.5, 5):
    ax[0].plot(t, envelope(Zf, int(w_s * fs)) * 1000, lw=0.8, label=f"window {w_s} s")
ax[0].set_ylabel("Z envelope (mm/s)")
ax[0].legend()
ax[1].plot(t, envelope(H, int(0.5 * fs)) * 1000, color="C3", lw=0.8)
ax[1].set(xlabel="time (s)", ylabel="horizontal envelope (mm/s)")
save("step4_envelopes")

# step 5: arrivals marked on the three channels, and the maximum of the horizontal envelope
env_h = envelope(H, int(0.5 * fs))
peaks, _ = find_peaks(env_h, height=0.5 * env_h.max())
tmax = t[peaks[np.argmax(env_h[peaks])]]
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
for a, x, lab in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t, x * 1000, lw=0.5)
    a.axvline(tP, color="g", label=f"tP = {tP:.2f} s")
    a.axvline(tS, color="r", label=f"tS = {tS:.2f} s")
    a.axvline(tmax, color="k", ls=":", label=f"max of envelope = {tmax:.2f} s")
    a.set_ylabel(f"{lab} (mm/s)")
ax[0].legend(loc="upper left")
ax[-1].set_xlabel("time (s)")
save("step5_arrivals")

# step 7: spectrogram of the raw Z channel, up to 10 Hz
fz, ts, S = spectrogram(Z, fs=fs, nperseg=256)
plt.figure(figsize=(9, 4.5))
plt.pcolormesh(ts, fz, 10 * np.log10(S), shading="auto")
plt.ylim(0, 10)
plt.colorbar(label="power (dB)")
plt.xlabel("time (s)")
plt.ylabel("frequency (Hz)")
save("step7_spectrogram")

# numbers for the README
R = res["R_km"]
print("tP, tS, tmax:", tP, tS, tmax, " R:", R, " origin:", res["origin_s"])
print("dR for 1 s error on tS:", 1 / (1 / 3.6 - 1 / 6.2), "km")
print("PGV, M:", res["PGV_cm_s"], res["M"], " factor for +1 magnitude:", 10**0.55)
print("max |Z|, max H raw mm/s:", abs(Z).max() * 1000, np.sqrt(N**2 + E**2).max() * 1000)
