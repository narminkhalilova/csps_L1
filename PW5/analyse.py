"""PW5: find P and S arrivals, distance and magnitude of an earthquake."""
import numpy as np
import pandas as pd

VP = 6.2   # km/s, P-wave speed in this region
VS = 3.6   # km/s, S-wave speed in this region
A_HZ = 0.5   # band-pass: lower cut-off (Hz)
B_HZ = 10.0  # band-pass: upper cut-off (Hz)


def bandpass(x, fs, a, b):
    """Keep only the frequencies between a and b Hz (manual filter with the FFT)."""
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0   # delete everything outside a..b Hz
    return np.fft.ifft(X).real


def envelope(x, w):
    """Moving average of |x| over w samples."""
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    """Steps 3-8: filter, envelopes, tP, tS, R, PGV, M. Returns a dict."""
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    # step 3: filter the three channels
    Zf = bandpass(Z, fs, A_HZ, B_HZ)
    Nf = bandpass(N, fs, A_HZ, B_HZ)
    Ef = bandpass(E, fs, A_HZ, B_HZ)

    # step 4: envelopes with a 0.5 s window
    w = int(0.5 * fs)
    env_z = envelope(Zf, w)
    env_h = envelope(np.sqrt(Nf**2 + Ef**2), w)

    # step 5: arrival times = start of the shaking
    tP = t[np.argmax(env_z > 0.05 * env_z.max())]
    after = (t > tP + 2) & (env_h > 0.10 * env_h.max())
    tS = t[np.argmax(after)]

    # step 6: distance and origin time
    R = (tS - tP) / (1 / VS - 1 / VP)
    origin = tP - R / VP

    # step 8: magnitude from the peak ground velocity of the RAW record, in cm/s
    PGV = np.sqrt(N**2 + E**2).max() * 100
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {"record": csv_file.split("/")[-1].replace(".csv", ""),
            "tP_s": tP, "tS_s": tS, "R_km": R, "origin_s": origin,
            "PGV_cm_s": PGV, "M": M}


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    rows = [analyse("data/seismogram_A.csv"), analyse("data/seismogram_B.csv")]
    pd.DataFrame(rows).round(3).to_csv("results/events.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
