"""PW5 step 9: read results/events.csv and write a short summary per earthquake."""
import pandas as pd

ev = pd.read_csv("results/events.csv")

lines = []
for _, r in ev.iterrows():
    lines.append(f"{r.record}: P-wave at {r.tP_s:.2f} s, S-wave at {r.tS_s:.2f} s, "
                 f"distance {r.R_km:.0f} km, origin time {r.origin_s:.1f} s, "
                 f"PGV {r.PGV_cm_s:.2f} cm/s, magnitude {r.M:.1f}.")

closer = ev.loc[ev["R_km"].idxmin(), "record"]
stronger = ev.loc[ev["M"].idxmax(), "record"]
lines.append(f"The closer earthquake is {closer}, the stronger one is {stronger}.")

with open("results/report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
