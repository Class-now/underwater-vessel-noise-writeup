"""M18: recorder 0 read by a second model (policy 11-28 late night, 4). No inference.

Recorder 0 (Richards Bay) is left out of two models: the Richards Bay leave-station-out model that draws
the map, and one seed of final A (cnn2_mix, which never saw recorders 0 and 8). This reads recorder 0
with cnn2_mix (m3_windows.csv, view "out"), crossing at its own T_match (m4_threshold.csv), lift class
and screen S as on the map (m6_obs.csv, m14_window_flags.csv), with the same day bootstrap as Table 1
(rng 0, 1,000 draws). The line compares the lower bound with the largest upper bound of the other four
ranked stations on the map (others_lift_hi_max in m15_numbers.csv).

Outputs: out/zindi_explore10/pressure2/m18_summary.txt and rows M18_* in m15_numbers.csv (replaced on every run).
Usage: py -3 zindi_noise/pm2_m18_rec0.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
O = ROOT / "out" / "zindi_explore10" / "pressure2"

fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
om["S"] = om.widx.map(fl.S)
om["lift"] = om.i >= 6
T = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"]["cnn2_mix"]
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
w = win[(win.model == "cnn2_mix") & (win.view == "out") & (win.rec == 0)].merge(
    om.loc[om.rec == 0, ["rec", "t0", "lift", "S", "om"]], on=["rec", "t0"], how="inner", validate="one_to_one")
w = w[w.S]
w["x"] = (w.s > T) & w.lift
w["map_x"] = w.om & w.lift


def boot(g, col):
    rng = np.random.default_rng(0)
    days = g.day.unique()
    by = {d: v[col].to_numpy() for d, v in g.groupby("day")}
    bs = [np.concatenate([by[d] for d in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * g[col].mean(), lo, hi, int(g[col].sum())


nums = pd.read_csv(O / "m15_numbers.csv")
ref = float(nums.loc[nums.key == "others_lift_hi_max", "post"].iloc[0])
pm, lo, hi, n = boot(w, "x")
mpm, mlo, mhi, mn = boot(w, "map_x")
both = int((w.x & w.map_x).sum())
line = "above" if lo > ref else "not_above"
lines = [
    f"M18 recorder 0 after S: {len(w)} windows on {w.day.nunique()} days",
    f"  cnn2_mix (final A seed, never saw recorders 0 and 8), T_match {T:.4f}: lift-backed {n} = {pm:.2f} permille (90% {lo:.2f}-{hi:.2f})",
    f"  map model (Richards Bay left out): lift-backed {mn} = {mpm:.2f} permille (90% {mlo:.2f}-{mhi:.2f})",
    f"  crossed by both: {both}",
    f"  other four ranked stations, largest upper bound: {ref:.3f} permille -> line: lower bound {line}",
]
print("\n".join(lines))
(O / "m18_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
N = {"m18_rec0_windows": len(w), "m18_rec0_lift_n": n, "m18_rec0_lift_pm": pm, "m18_rec0_lift_lo": lo, "m18_rec0_lift_hi": hi,
     "m18_rec0_map_lift_n": mn, "m18_rec0_map_lift_pm": mpm, "m18_rec0_both_n": both, "m18_line": line}
SENT = {"m18_rec0_lift_pm": "Reading 3 (3b): rec 0 by final A seed ‰", "m18_rec0_lift_lo": "Reading 3 (3b): lower",
        "m18_rec0_lift_hi": "Reading 3 (3b): upper", "m18_line": "M18 line"}
nums = nums[~nums.id.astype(str).str.startswith("M18_")]
add = [dict(id=f"M18_{j:02d}", key=k, sentence=SENT.get(k, "App B: M18"), pre=np.nan,
            post=(round(float(v), 3) if isinstance(v, (float, np.floating)) else v), changed=False) for j, (k, v) in enumerate(N.items(), 1)]
pd.concat([nums, pd.DataFrame(add)]).to_csv(O / "m15_numbers.csv", index=False)
print("wrote m18_summary.txt and", len(add), "M18 rows in m15_numbers.csv")
