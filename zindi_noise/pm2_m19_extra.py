"""M19 extras for the Appendix B paragraph (no inference): low days per recorder, rec 0 season ratio without its
last 15 recording days (same definition and bootstrap as pm2_m17_when.py), and rec 0 low days outside the last run.
Writes rows M19X_* in m15_numbers.csv (replaced on every run) and m19_extra_summary.txt.
Usage: py -3 zindi_noise/pm2_m19_extra.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
O = ROOT / "out" / "zindi_explore10" / "pressure2"
TAIL = pd.Timestamp("2019-09-21")
HALF1 = {6, 7, 8, 9, 10, 11}
lt = pd.read_csv(O / "m19_lowdays.csv")
out = []
print(lt[["site", "rec", "rec_days", "low_days", "runs", "low_windows", "low_lift", "other_windows", "other_lift"]].to_string(index=False))
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"]).sort_values("widx").reset_index(drop=True)
om["S"] = fl.S.to_numpy()
om = om[om.S & (om.site == "1 Richards Bay") & (om.rec == 0)].copy()
om["lift_o"] = om.om & (om.i >= 6)
g = om[om.day < TAIL].copy()
g["h1"] = g.t0.dt.month.isin(HALF1)
n1, n0 = g.h1.sum(), (~g.h1).sum()
R = (g.lift_o[g.h1].sum() / n1) / (g.lift_o[~g.h1].sum() / n0)
rng = np.random.default_rng(0)
days = g.day.unique()
by = {d: (gd.lift_o.to_numpy(), gd.h1.to_numpy()) for d, gd in g.groupby("day")}
bs = []
for _ in range(1000):
    pick = rng.choice(days, len(days))
    x = np.concatenate([by[d][0] for d in pick])
    hh = np.concatenate([by[d][1] for d in pick])
    a1, a0, b1, b0 = hh.sum(), (~hh).sum(), x[hh].sum(), x[~hh].sum()
    bs.append(np.nan if a1 == 0 or a0 == 0 or b0 == 0 else (b1 / a1) / (b0 / a0))
bs = np.array(bs, float)
bs = bs[~np.isnan(bs)]
lo, hi = np.quantile(bs, [0.05, 0.95])
out.append(f"rec 0 without 2019-09-21 onwards: windows Jun-Nov {n1}, Dec-May {n0}, R {R:.2f} (90% {lo:.2f}-{hi:.2f})")
d = pd.read_csv(O / "m19_lowdays_daily.csv", parse_dates=["day"])
d0 = d[(d.site == "1 Richards Bay") & (d.rec == 0) & d.low & (d.day < TAIL)]
w = om[om.day.isin(d0.day)]
out.append(f"rec 0 low days before 2019-09-21: {len(d0)} days, {len(w)} windows, lift-backed {int(w.lift_o.sum())}")
# 11-29 (policy 11-29 dawn 2): numbers of the Appendix B paragraph on recorder 0, read from the tables above
r0 = lt[(lt.site == "1 Richards Bay") & (lt.rec == 0)].iloc[0]
ru = pd.read_csv(O / "m19_runs.csv")
ru = ru[(ru.site == "1 Richards Bay") & (ru.rec == 0)].sort_values("first")
early = ru[~ru.holds_last_day.astype(bool)]
tl = pd.read_csv(O / "m19_rec0_tail.csv", parse_dates=["day"])
tl = tl[tl.day >= TAIL].sort_values("day")
ends = pd.concat([tl.head(2), tl.tail(5)])
mid = tl.iloc[2:-5]
out.append(f"rec 0: low days {int(r0.low_days)}, runs {len(ru)}, days in runs {int(ru.days.sum())}; last run windows "
           f"{int(tl.windows.sum())}, lift-backed {int(tl.map_lift_crossings.sum())}, on its first two and last five days "
           f"{int(ends.map_lift_crossings.sum())} ({len(ends)} days), on the {len(mid)} days between {int(mid.map_lift_crossings.sum())} "
           f"on {int(mid.windows.sum())} windows; profile of the {len(early)} earlier runs {early.shape_in.min():.1f}-{early.shape_in.max():.2f} dB")
TXT = "\n".join(out) + "\n"
print(TXT, end="")
(O / "m19_extra_summary.txt").write_text(TXT, encoding="utf-8")
N = {"m19x_rec0_R_without_tail": R, "m19x_rec0_R_without_tail_lo": lo, "m19x_rec0_R_without_tail_hi": hi,
     "m19x_rec0_early_low_days": len(d0), "m19x_rec0_early_low_windows": len(w), "m19x_rec0_early_low_lift": int(w.lift_o.sum()),
     "m19x_rec0_low_days": int(r0.low_days), "m19x_rec0_runs": len(ru), "m19x_rec0_days_in_runs": int(ru.days.sum()),
     "m19x_rec0_last_run_windows": int(tl.windows.sum()), "m19x_rec0_last_run_lift": int(tl.map_lift_crossings.sum()),
     "m19x_rec0_last_run_ends_lift": int(ends.map_lift_crossings.sum()), "m19x_rec0_last_run_ends_days": len(ends),
     "m19x_rec0_last_run_mid_days": len(mid), "m19x_rec0_last_run_mid_lift": int(mid.map_lift_crossings.sum()),
     "m19x_rec0_last_run_mid_windows": int(mid.windows.sum()),
     "m19x_rec0_early_runs_shape_min": float(early.shape_in.min()), "m19x_rec0_early_runs_shape_max": float(early.shape_in.max())}
nums = pd.read_csv(O / "m15_numbers.csv")
nums = nums[~nums.id.astype(str).str.startswith("M19X_")]
add = [dict(id=f"M19X_{j:02d}", key=k, sentence="App B: M19 extras", pre=np.nan,
            post=(round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v)), changed=False) for j, (k, v) in enumerate(N.items(), 1)]
pd.concat([nums, pd.DataFrame(add)]).to_csv(O / "m15_numbers.csv", index=False)
