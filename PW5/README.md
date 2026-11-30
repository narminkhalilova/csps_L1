# PW5: Where was the earthquake, and how strong?

Files: `analyse.py` (function `analyse(csv_file)`, steps 3-8), `report.py` (summary), `Snakefile` (pipeline), `figures.py` (all the figures below), `data/`, `results/` (`events.csv`, `report.txt`), `figures/`.

Run everything: `conda activate cspc`, then `cd PW5` and `snakemake --cores 1`. The figures: `python figures.py`.
Constants: vP = 6.2 km/s, vS = 3.6 km/s, sampling fs = 100 Hz (from `1 / (t[1] - t[0])`).

## 1. Look at the record
![record](figures/step1_record.png)
![zoom](figures/step1_zoom_first60s.png)

The first, weaker shaking starts at about 108 s and is clearest on **Z** (the P-wave). The later, stronger shaking starts at about 144 s and is largest on the horizontal channels **N and E** (about 15 mm/s, against about 5.7 mm/s on Z): this is the S-wave. On Z there are also big, slow oscillations at 150-180 s (surface waves). In the first 60 s the station is not perfectly still: there is a tiny background signal (RMS about 0.002 mm/s), thousands of times smaller than the earthquake, so it is invisible at the scale of the whole record. It is the microseism noise seen in step 2.

## 2. The spectrum
![spectrum](figures/step2a_spectrum.png)

(a) `fftfreq` gives the frequency in Hz of every element of the FFT. The index alone means nothing physical; with `fftfreq` the horizontal axis is in Hz (index k corresponds to k * fs / N). The spectrum is mirrored around 0 Hz because the signal is real: the negative frequency is the complex conjugate of the positive one, so it carries no new information (that is also why the amplitude is multiplied by 2).

![loglog](figures/step2b_loglog.png)

(b) The quiet part (first 60 s) is strongest at about 0.1-0.4 Hz (amplitude around 1e-6 m/s), this is the microseism from ocean waves. Above 1 Hz the noise is flat and very low (about 1e-8 m/s). The earthquake raises the spectrum by two to three orders of magnitude over the whole band 0.05-10 Hz; its largest amplitudes are at low frequency (below about 0.5 Hz) and it decreases slowly toward high frequencies.

## 3. Inverse transform and manual band-pass
(a) `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` gives `True`. Filtering in the frequency domain relies on it: we change the spectrum, then go back to time, and the inverse transform loses nothing, so only the frequencies we deleted disappear.

(b) `bandpass(x, fs, a, b)` is in `analyse.py`, used with a = 0.5 Hz and b = 10 Hz. The lower cut-off 0.5 Hz removes the microseism peak (0.1-0.4 Hz) that dominates the quiet record. The upper cut-off 10 Hz is where the earthquake spectrum has become small and only high-frequency noise is left, while the P and S waves that we need for the arrival times are between 0.5 and 10 Hz.

![filter](figures/step3_filter_removed.png)

(c) `Z - clean` is not just noise: it contains slow oscillations (periods of 5-20 s) during 145-200 s, the long-period surface waves of the earthquake, plus a little high-frequency shaking at the P onset. Before 100 s it is almost zero. So the filter is a choice for picking arrivals; this is why the PGV in step 8 is taken from the raw record.

## 4. Envelopes
![envelopes](figures/step4_envelopes.png)

Window too short (0.05 s): the envelope follows every single oscillation, it is jagged with many spikes, and one spike can cross a threshold and give a wrong arrival. Window too long (5 s): the envelope is smooth, but it starts rising before the real arrival (the window already sees the shaking about 2.5 s earlier) and it flattens and blurs P and S, so the arrival times are biased. 0.5 s is a compromise.

## 5. Arrival times
![arrivals](figures/step5_arrivals.png)

tP = 108.42 s (Z envelope above 5 % of its maximum), tS = 144.08 s (horizontal envelope above 10 % of its maximum, after tP + 2 s). The maximum of the horizontal envelope (`find_peaks`) is at 152.03 s, 7.95 s after tS. Using the maximum as the arrival time would give R = (152.03 - 108.42) / (1/3.6 - 1/6.2) = 374 km instead of 306 km, 68 km too far. The distance formula needs the moments when the two waves *start*, which left the earthquake at the same time. The maximum depends on the shape of the wave train, not on the travel time.

## 6. Distance
R = (tS - tP) / (1/vS - 1/vP) = 35.66 s / 0.1165 s/km = **306.1 km**. An error of 1 s on tS changes R by 1 / 0.1165 = **8.6 km** (about 3 %). Origin time = tP - R / vP = 108.42 - 49.38 = **59.04 s** on the record's time axis.

## 7. Spectrogram
![spectrogram](figures/step7_spectrogram.png)

The P-wave (about 108 s) has the highest frequencies, it is broadband up to 10 Hz. The S-wave (about 144 s) is stronger and has lower frequencies, mostly below 3 Hz. The slow surface waves come last (about 150-200 s) with the lowest frequencies, below about 1 Hz, and they last longest. The spectrogram shows *when* each frequency is present; the single spectrum of step 2 mixes the whole record and gives no time information.

## 8. Magnitude
PGV = max sqrt(N² + E²) of the raw record = 15.1 mm/s = **1.51 cm/s**, so M = (log10(1.51) + log10(306.1) + 1.0) / 0.55 = **6.66**.

Why log10 R: ground motion gets smaller with distance. The same earthquake recorded twice as far has a smaller PGV, so without the log10 R term its magnitude would be underestimated, and one earthquake would get a different magnitude at each station. The term compensates the distance (twice as far adds log10 2 / 0.55 = 0.55 to M). With this formula, an earthquake one magnitude unit larger at the same distance has log10 PGV larger by 0.55, so PGV is 10^0.55 = **3.5 times larger** (the "10 times" in the introduction is the general rule for the classical scale; this calibrated formula gives 3.5).

## 9. The whole system
| record | tP (s) | tS (s) | R (km) | PGV (cm/s) | M |
|---|---|---|---|---|---|
| seismogram_A | 108.42 | 144.08 | 306.1 | 1.51 | 6.66 |
| seismogram_B | 84.25 | 102.43 | 156.1 | 0.57 | 5.36 |

The function `analyse` is the same for both records, nothing was changed between them. **B was closer** (156 km against 306 km), **A was stronger** (M 6.7 against 5.4). Both have the same origin time (about 59 s), which is a good consistency check. `results/report.txt` has the summary.

## 10. Snakemake
Rules: `analyse` (data + `analyse.py` -> `results/events.csv`), `report` (`events.csv` + `report.py` -> `results/report.txt`), `all`.

(a) I deleted `results/` and ran `snakemake --cores 1`: both rules ran, then `all`.
(b) Second run: Snakemake says "Nothing to be done (all requested files are present and up to date)", because every output exists and is newer than its inputs.
(c) Changing only the wording in `report.py`: only `report` reruns, `analyse` does not, because its inputs did not change.
(d) Changing the cut-off b in `analyse.py`: `analyse` reruns, and then `report` reruns too because `events.csv` has been rewritten. This is what we want from a pipeline: only what depends on the change is recomputed, so it saves time, and the results are never out of date.

## Bonus
Not done.
