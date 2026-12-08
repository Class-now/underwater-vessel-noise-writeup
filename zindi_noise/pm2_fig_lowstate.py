"""Draw the recorder 2 low-state figure for 2024-05 (no inference); input m14_rec2_minutes/m11_windows, output fig_lowstate.png.
図 3（新、方針 11-28 夜の 5）。推論なし。
rec 2（7005）の 2024-05-14〜05-25 の 1 分ごとの帯域和（316 Hz〜7.9 kHz、M14 の m14_rec2_minutes.csv）と、
その下に見ていないモデル（cnnloso_richards、1 シード目）が T_match を超えた窓の印（m11_windows.csv の om）。
出力: out/zindi_explore10/pressure2/fig_lowstate.png
使い方: py -3 zindi_noise/pm2_fig_lowstate.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parent.parent
O = R / "out" / "zindi_explore10" / "pressure2"
mn = pd.read_csv(O / "m14_rec2_minutes.csv", parse_dates=["t"])
w = pd.read_csv(O / "m11_windows.csv", parse_dates=["t0"])
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
w = w[(w.rec == 2) & (w.t0 >= mn.t.min()) & (w.t0 <= mn.t.max())].copy()
w["low"] = w.widx.map(fl.low_min) > 0
fig, (a, b) = plt.subplots(2, 1, figsize=(6.9, 1.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08))
a.plot(mn.t, mn.bb, lw=0.3, color="0.25")
lo = mn[mn.low]
a.scatter(lo.t, lo.bb, s=0.6, color="tab:red", lw=0, label="low state (screened out)")
a.set_ylabel("316 Hz–7.9 kHz\nsum (dB)", fontsize=6)
a.tick_params(labelsize=6)
a.legend(fontsize=6, loc="lower left", frameon=False, markerscale=6)
for _, r in w.iterrows():
    if r.om:
        b.axvspan(r.t0, r.t0 + pd.Timedelta(minutes=15), ymin=0.55 if r.low else 0.05, ymax=0.95 if r.low else 0.45,
                  color="tab:red" if r.low else "tab:blue", lw=0)
b.set_yticks([0.25, 0.75])
b.set_yticklabels(["other", "low state"], fontsize=6)
b.set_ylim(0, 1)
b.set_ylabel("crossing\nwindows", fontsize=6)
b.tick_params(labelsize=6)
b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
fig.savefig(O / "fig_lowstate.png", dpi=200, bbox_inches="tight")
print("windows in range", len(w), "crossing", int(w.om.sum()), "of which low", int((w.om & w.low).sum()))
