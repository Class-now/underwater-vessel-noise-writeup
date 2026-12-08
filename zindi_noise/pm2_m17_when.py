"""M17: when do the lift-backed crossings happen (policy 11-28 late night, 4). No inference.

Uses only the saved per-window tables (m6_obs.csv, m14_window_flags.csv) and the background windows
(sa_windows.npz, for the model-free passage-like type of M10). After screen S, lift-backed crossings
(`om` and lift class), on the recorders of the five ranked stations.

(a) days: recording days, days with at least one lift-backed crossing, and the share of crossings held by
    the busiest 5% of recording days (rounded up).
(b) months: windows, lift-backed crossings and permille by calendar month (years pooled); the ratio R of
    the June-November rate to the December-May rate with a 90% interval from the same day bootstrap as
    Table 1 (rng 0, 1,000 draws). A half with fewer than 1,000 windows is "not countable".
(c) model-free control: the rate of passage-like windows (M10 type) by month in the same table.

Outputs: out/zindi_explore10/pressure2/m17_days.csv, m17_topdays.csv, m17_month.csv, m17_ratio.csv,
m17_summary.txt, and rows M17_* in m15_numbers.csv (replaced on every run).
Usage: py -3 zindi_noise/pm2_m17_when.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
B0, B1 = 10, 25
RB = "1 Richards Bay"
HALF1 = {6, 7, 8, 9, 10, 11}
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om0 = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"]).sort_values("widx").reset_index(drop=True)
assert (om0.widx.to_numpy() == fl.index.to_numpy()).all()
om0["S"] = fl.S.to_numpy()
om0["k"] = np.where(om0.i >= 6, "lift", np.where(om0.i < 3, "quiet", "weak"))
om0["lift_o"] = om0.om & (om0.k == "lift")

# passage-like type, same definition as pm2_m15_recount.py (M10)
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
Xs = sa["win"][om0.widx.to_numpy()].astype(np.float64)
Lb = 10 * np.log10(np.nansum(10 ** (Xs[:, :, B0:B1] / 10), axis=2))
miss = np.isnan(Xs[:, :, B0:B1]).any(axis=2)
anymiss = miss.any(axis=1)
Lb[miss] = np.nan
ex = Lb - np.nanquantile(Lb, 0.1, axis=1, keepdims=True)
nmin = ex.shape[1]
peak = np.nanmax(ex, axis=1)
pk = np.nanargmax(np.where(np.isnan(ex), -np.inf, ex), axis=1)
half = ex > (peak / 2)[:, None]
runs_ok = np.zeros(len(om0), bool)
for j in range(len(om0)):
    h = half[j]
    n = int(h.sum())
    if 2 <= n <= 8:
        idx = np.flatnonzero(h)
        runs_ok[j] = idx[-1] - idx[0] + 1 == n
om0["passby"] = (~anymiss) & (peak >= 6) & (pk != 0) & (pk != nmin - 1) & runs_ok & (ex[:, 0] <= 3) & (ex[:, -1] <= 3)
om0["L"] = np.nanmedian(Lb, axis=1)  # band-sum level of the window (median over its minutes), dB
del Xs, Lb, ex

om = om0[om0.S].copy()
om["month"] = om.t0.dt.month
om["h1"] = om.month.isin(HALF1)
nums = pd.read_csv(O / "m15_numbers.csv")
st = pd.read_csv(O / "m15_site.csv")
ranked = sorted(st[(st.view == "S") & (st.windows >= 5000)].site)  # same rule as pm2_m15_recount.py
om = om[om.site.isin(ranked)]
say("M17 (after S, lift-backed crossings, ranked stations):", ", ".join(ranked))

rows, trows, mrows, rrows, N = [], [], [], [], {}
for (site, rec), g in om.groupby(["site", "rec"]):
    per_day = g.groupby("day").lift_o.sum().sort_values(ascending=False)
    nd = len(per_day)
    top = math.ceil(0.05 * nd)
    tot = int(per_day.sum())
    share = 100 * per_day.iloc[:top].sum() / tot if tot else np.nan
    rows.append(dict(site=site, rec=rec, windows=len(g), rec_days=nd, crossing_days=int((per_day > 0).sum()),
                     crossings=tot, top5_days=top, top5_share_pct=share))
    if site == RB:
        for d in per_day.index[:top]:
            gd = g[g.day == d]
            trows.append(dict(site=site, rec=rec, day=d.date(), crossings=int(per_day[d]), windows=len(gd),
                              band_sum_median_db=float(np.nanmedian(gd.L))))
    for m, gm in g.groupby("month"):
        mrows.append(dict(site=site, rec=rec, month=m, windows=len(gm), lift=int(gm.lift_o.sum()),
                          lift_pm=1000 * gm.lift_o.mean(), passby=int(gm.passby.sum()), passby_pm=1000 * gm.passby.mean()))
    n1, n0 = int(g.h1.sum()), int((~g.h1).sum())
    r = dict(site=site, rec=rec, win_jun_nov=n1, win_dec_may=n0, lift_jun_nov=int(g.lift_o[g.h1].sum()),
             lift_dec_may=int(g.lift_o[~g.h1].sum()), countable=bool(n1 >= 1000 and n0 >= 1000))
    for col in ["lift_o", "passby"]:
        c1, c0 = g[col][g.h1].sum(), g[col][~g.h1].sum()
        R = (c1 / n1) / (c0 / n0) if n1 and n0 and c0 else np.inf if c1 else np.nan
        lo = hi = np.nan
        if r["countable"]:
            rng = np.random.default_rng(0)
            days = g.day.unique()
            by = {d: (gd[col].to_numpy(), gd.h1.to_numpy()) for d, gd in g.groupby("day")}
            bs = []
            for _ in range(1000):
                pick = rng.choice(days, len(days))
                x = np.concatenate([by[d][0] for d in pick])
                hh = np.concatenate([by[d][1] for d in pick])
                a1, a0 = hh.sum(), (~hh).sum()
                b1, b0 = x[hh].sum(), x[~hh].sum()
                bs.append(np.inf if (a1 == 0 or a0 == 0 or b0 == 0) and b1 else
                          np.nan if a1 == 0 or a0 == 0 or (b0 == 0 and b1 == 0) else (b1 / a1) / (b0 / a0))
            bs = np.array(bs, float)
            bs = bs[~np.isnan(bs)]
            lo, hi = np.quantile(bs, [0.05, 0.95]) if len(bs) else (np.nan, np.nan)
        tag = "R" if col == "lift_o" else "R_passby"
        r[tag], r[f"{tag}_lo"], r[f"{tag}_hi"] = R, lo, hi
    rrows.append(r)

days = pd.DataFrame(rows)
topd = pd.DataFrame(trows)
month = pd.DataFrame(mrows)
ratio = pd.DataFrame(rrows)
days.to_csv(O / "m17_days.csv", index=False)
topd.to_csv(O / "m17_topdays.csv", index=False)
month.to_csv(O / "m17_month.csv", index=False)
ratio.to_csv(O / "m17_ratio.csv", index=False)
pd.set_option("display.width", 200)
say("\n(a) days")
say(days.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
say("\n(a) Richards Bay busiest 5% of days")
say(topd.to_string(index=False))
say("\n(b)/(c) June-November against December-May")
say(ratio.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

rb = days[days.site == RB].set_index("rec")
mx = rb.top5_share_pct.max()
line_a = "concentrated" if mx >= 50 else "spread" if mx <= 30 else "between"
rbr = ratio[(ratio.site == RB) & ratio.countable]
cnt = ratio[ratio.countable]
up = int(((rbr.R_lo > 2)).sum())
down = int(((rbr.R_hi < 0.5)).sum())
line_b = ("seasonal_jun_nov" if up >= 2 else "seasonal_dec_may" if down >= 2 else
          "no_season" if len(cnt) and ((cnt.R_lo >= 0.5) & (cnt.R_hi <= 2)).all() else "other")
say(f"\nline (a): max RB top-5% share {mx:.1f}% -> {line_a}")
say(f"line (b): RB countable recorders {list(rbr.rec)}, interval above 2: {up}, below 0.5: {down}; "
    f"all countable recorders inside 0.5-2: {bool(((cnt.R_lo >= 0.5) & (cnt.R_hi <= 2)).all())} -> {line_b}")

N["m17_line_a"] = line_a
N["m17_line_b"] = line_b
N["m17_rb_top5_share_max_pct"] = mx
for rec_, r in rb.iterrows():
    N[f"m17_rb_rec{rec_}_days"] = int(r.rec_days)
    N[f"m17_rb_rec{rec_}_crossing_days"] = int(r.crossing_days)
    N[f"m17_rb_rec{rec_}_top5_share_pct"] = r.top5_share_pct
N["m17_rb_days"] = int(om[om.site == RB].day.nunique())
N["m17_rb_crossing_days"] = int(om[(om.site == RB) & om.lift_o].day.nunique())
for _, r in ratio[ratio.site == RB].iterrows():
    for c in ["R", "R_lo", "R_hi", "R_passby", "R_passby_lo", "R_passby_hi"]:
        N[f"m17_rb_rec{r.rec}_{c}"] = r[c]
cntd = cnt.dropna(subset=["R_lo", "R_hi"])
N["m17_countable_R_min_lo"] = float(cntd.R_lo.min()) if len(cntd) else np.nan
N["m17_countable_R_max_hi"] = float(cntd.R_hi.max()) if len(cntd) else np.nan

SENT = {"m17_line_a": "M17 line (a) busiest days", "m17_line_b": "M17 line (b) season",
        "m17_rb_days": "Reading 3 / App B: RB recording days", "m17_rb_crossing_days": "Reading 3 / App B: RB days with a lift-backed crossing",
        "m17_rb_top5_share_max_pct": "Reading 3 / App B: RB busiest 5% of days, largest share %",
        "m17_countable_R_min_lo": "App B: season ratio, lowest lower bound", "m17_countable_R_max_hi": "App B: season ratio, highest upper bound"}
nums = nums[~nums.id.astype(str).str.startswith("M17_")]
add = [dict(id=f"M17_{j:02d}", key=k, sentence=SENT.get(k, "App B: M17"), pre=np.nan, post=(round(v, 3) if isinstance(v, float) else v),
            changed=False) for j, (k, v) in enumerate(N.items(), 1)]
pd.concat([nums, pd.DataFrame(add)]).to_csv(O / "m15_numbers.csv", index=False)
(O / "m17_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote m17_*.csv, m17_summary.txt and", len(add), "M17 rows in m15_numbers.csv")
