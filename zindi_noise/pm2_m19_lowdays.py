"""M19: low days (policy 11-29 early morning, 1). No inference.

Reads the original 1-minute rows (data/.../acoustics/*.parquet) with the good-minute rule of sa_windows.py, and keeps
the minutes that pass screen S at minute level (all three organiser indicators true, not in a rule-L low state, as in
pm2_m14_screen.py). Per-window tables are the saved ones (m6_obs.csv, m14_window_flags.csv, m3_windows.csv, sa_windows.npz).

(a) For all 11 recorders: daily median = median band sum (316 Hz-7.9 kHz) of a day's screened minutes, for days with
    60 or more such minutes ("recording days"). A low day has a daily median 10 dB or more below the recorder's median
    of daily medians (a value chosen after seeing the Richards Bay recorder 0 concentration, used for description only,
    never as a screen). Runs of 3 or more low days, consecutive in recording days; whether a run holds the first or last
    recording day; windows and lift-backed crossings (map model, after S) on low days and on other days.
    Recorder 0 day list from 2019-09-01 (m19_rec0_tail.csv).
(b) For each run: per-band drop (band medians inside the run minus the 30 recording days before it; min and max over
    the 25 bands), shape (31.6 Hz minus 7.9 kHz) inside and before, spread of the daily medians inside and before,
    entry (hourly medians from 2 days before to 2 days after the first day: the largest step between neighbouring hours,
    its time, and whether it falls on a source-file boundary), share of good minutes with each organiser indicator false,
    and whether the record continues after the run.
(c) Rates without days (same day bootstrap as Table 1: rng 0, 1,000 draws, per station): (1) Richards Bay without
    recorder 0 from 2019-09-21; (2) the five ranked stations without every low day. Lift-backed permille and 90%
    interval; recorder 0 read by the final A seed (M18) without 2019-09-21 onwards.
(d) Spread baseline: lift-backed crossing marks permuted across a recorder's windows 1,000 times (rng 0); mean and 95th
    percentile of the share held by the busiest 5% of days. Recorder 0 also without 2019-09-21 onwards.
(e) Background height: per recorder of a ranked station with 5,000 or more windows after S (low days removed), windows
    split into quartiles of their background (10th percentile of the window's band sum); windows, windows with a 6 dB
    lift, lift-backed crossings per quartile.
Lines L1-L5 and the (e) line of the policy are evaluated and printed.

Outputs: out/zindi_explore10/pressure2/m19_lowdays.csv, m19_runs.csv, m19_rec0_tail.csv, m19_rates.csv, m19_perm.csv,
m19_bg.csv, m19_summary.txt, and rows M19_* in m15_numbers.csv (replaced on every run).
Usage: py -3 zindi_noise/pm2_m19_lowdays.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "zindi-underwater-noise" / "acoustics"
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
BC = ["TOL_" + c for c in CENT]
QC = ["qc_25band_spread_ge6", "qc_duration_ge55", "qc_25band_finite"]
RB = "1 Richards Bay"
TAIL = pd.Timestamp("2019-09-21")
LOW_DB, MIN_MIN, RUN = 10.0, 60, 3
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


def rule_L(bb):
    """Same as pm2_m14_screen.py: the highest run of 3+ empty 1-dB bins whose top is 20 dB or more below the median."""
    lo, hi = np.floor(bb.min()), np.ceil(bb.max())
    edges = np.arange(lo, hi + 1.0001, 1.0)
    h, _ = np.histogram(bb, bins=edges)
    med = np.median(bb)
    best = None
    i = 0
    while i < len(h):
        if h[i] == 0:
            j = i
            while j < len(h) and h[j] == 0:
                j += 1
            if j - i >= 3:
                top = edges[j]
                if top <= med - 20:
                    best = (edges[i], top) if best is None or top > best[1] else best
            i = j
        else:
            i += 1
    if best is None:
        return None, 0
    return best, int((bb < best[0]).sum())


def boot(gg, col, seed=0):
    rng = np.random.default_rng(seed)
    days = gg.day.unique()
    by = {kk: vv[col].to_numpy() for kk, vv in gg.groupby("day")}
    bs = [np.concatenate([by[kk] for kk in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), lo, hi, int(gg[col].sum())


def top5_share(day_codes, marks, nd):
    c = np.bincount(day_codes, weights=marks, minlength=nd)
    tot = c.sum()
    if tot == 0:
        return np.nan
    top = math.ceil(0.05 * nd)
    return 100 * np.sort(c)[::-1][:top].sum() / tot


sa = np.load(W / "sa_windows.npz", allow_pickle=True)
rec_names = [str(x) for x in sa["rec_names"]]

# ---- (a)/(b) minutes ----
daily_rows, runs_rows, tail_min = [], [], {}
day_band = {}
for p in sorted(D.glob("*.parquet")):
    d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur", "src_file"] + QC + BC)
    for (site, rec), g in d.groupby(["site", "recorder"]):
        if rec not in rec_names:
            continue
        ri = rec_names.index(rec)
        g = g.sort_values("t")
        tt = pd.to_datetime(g["t"]).dt.round("min")
        x = g[BC].to_numpy(np.float64)
        good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (g["dur"].to_numpy() >= 50)
        g, tt, x = g[good], tt[good], x[good]
        qv = np.column_stack([g[q].to_numpy().astype(bool) for q in QC])
        bb = 10 * np.log10((10 ** (x[:, 10:] / 10)).sum(1))
        gap, nlow = rule_L(bb)
        lowL = (bb < gap[0]) if (gap is not None and nlow >= 30) else np.zeros(len(bb), bool)
        keep = qv.all(1) & ~lowL
        day = tt.dt.floor("D").to_numpy()
        df = pd.DataFrame(dict(day=day[keep], bb=bb[keep]))
        dm = df.groupby("day").bb.agg(["median", "size"])
        dm = dm[dm["size"] >= MIN_MIN]
        med_of = float(dm["median"].median())
        dm["low"] = dm["median"] <= med_of - LOW_DB
        dm = dm.reset_index()
        dm["rec"], dm["site"], dm["rec_median"] = ri, site, med_of
        daily_rows.append(dm)
        # runs of low days, consecutive in recording days
        lowv = dm.low.to_numpy()
        k = 0
        while k < len(lowv):
            if lowv[k]:
                j = k
                while j < len(lowv) and lowv[j]:
                    j += 1
                if j - k >= RUN:
                    d0, d1 = dm.day.iloc[k], dm.day.iloc[j - 1]
                    inrun = keep & (day >= d0) & (day <= d1)
                    prev_days = dm.day.iloc[max(0, k - 30):k]
                    inprev = keep & np.isin(day, prev_days.to_numpy())
                    bin_, bpr = np.median(x[inrun], 0), np.median(x[inprev], 0) if inprev.any() else np.full(25, np.nan)
                    drop = bin_ - bpr
                    dmed_in = dm["median"].iloc[k:j]
                    dmed_pr = dm["median"].iloc[max(0, k - 30):k]
                    # entry: hourly medians from 2 days before to 2 days after the first day
                    sel = keep & (day >= d0 - pd.Timedelta(days=2)) & (day <= d0 + pd.Timedelta(days=2))
                    hh = pd.DataFrame(dict(h=tt[sel].dt.floor("h").to_numpy(), bb=bb[sel], src=g["src_file"].to_numpy()[sel]))
                    hm = hh.groupby("h").agg(bb=("bb", "median"), first=("src", "first"), last=("src", "last"))
                    hm = hm.reset_index()
                    adj = (hm.h.diff() == pd.Timedelta(hours=1)).to_numpy()
                    stp = hm.bb.diff().to_numpy().copy()
                    stp[~adj] = np.nan
                    if np.isfinite(stp).any():
                        m = int(np.nanargmax(np.abs(stp)))
                        e_step, e_time = float(stp[m]), str(hm.h.iloc[m])
                        e_file = bool(hm["last"].iloc[m - 1] != hm["first"].iloc[m])
                    else:
                        e_step, e_time, e_file = np.nan, "", False
                    rund = (day >= d0) & (day <= d1)
                    runs_rows.append(dict(
                        rec=ri, site=site, first=d0.date(), last=d1.date(), days=j - k,
                        holds_first_day=bool(k == 0), holds_last_day=bool(j == len(lowv)), record_after=bool(j < len(lowv)),
                        daily_median_min=float(dmed_in.min()), daily_median_max=float(dmed_in.max()), rec_median=med_of,
                        below_min=float(med_of - dmed_in.max()), below_max=float(med_of - dmed_in.min()),
                        band_drop_min=float(np.nanmin(drop)), band_drop_max=float(np.nanmax(drop)),
                        shape_in=float(bin_[0] - bin_[-1]), shape_prev=float(bpr[0] - bpr[-1]),
                        daily_sd_in=float(dmed_in.std()), daily_sd_prev=float(dmed_pr.std()),
                        daily_range_in=float(dmed_in.max() - dmed_in.min()), daily_range_prev=float(dmed_pr.max() - dmed_pr.min()),
                        entry_step_db=e_step, entry_time=e_time, entry_file_boundary=e_file,
                        spread_false_pct=100 * float((~qv[rund, 0]).mean()), duration_false_pct=100 * float((~qv[rund, 1]).mean()),
                        finite_false_pct=100 * float((~qv[rund, 2]).mean()), lowL_minutes=int(lowL[rund].sum())))
                k = j
            else:
                k += 1
        if ri == 0:
            tail_min = dm[dm.day >= pd.Timestamp("2019-09-01")][["day", "size", "median", "low"]].copy()
    del d

daily = pd.concat(daily_rows, ignore_index=True)
runs = pd.DataFrame(runs_rows)

# ---- windows ----
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om0 = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"]).sort_values("widx").reset_index(drop=True)
assert (om0.widx.to_numpy() == fl.index.to_numpy()).all()
om0["S"] = fl.S.to_numpy()
om0["lift"] = om0.i >= 6
om0["lift_o"] = om0.om & om0.lift
Xs = sa["win"][om0.widx.to_numpy()].astype(np.float64)
Lb = 10 * np.log10(np.nansum(10 ** (Xs[:, :, 10:25] / 10), axis=2))
Lb[np.isnan(Xs[:, :, 10:25]).any(axis=2)] = np.nan
om0["bg"] = np.nanquantile(Lb, 0.1, axis=1)
del Xs, Lb
om = om0[om0.S].copy()
lowset = set(zip(daily.site[daily.low], daily.rec[daily.low], daily.day[daily.low]))
om["lowday"] = [(s_, r, d) in lowset for s_, r, d in zip(om.site, om.rec, om.day)]
st = pd.read_csv(O / "m15_site.csv")
ranked = sorted(st[(st.view == "S") & (st.windows >= 5000)].site)
nums = pd.read_csv(O / "m15_numbers.csv")
ref = float(nums.loc[nums.key == "others_lift_hi_max", "post"].iloc[0])

# (a) per recorder table
lrows = []
for (site, rec), g in om.groupby(["site", "rec"]):
    dd = daily[(daily.site == site) & (daily.rec == rec)]
    rr = runs[(runs.site == site) & (runs.rec == rec)] if len(runs) else runs
    gl, go = g[g.lowday], g[~g.lowday]
    lrows.append(dict(site=site, rec=rec, rec_days=len(dd), low_days=int(dd.low.sum()), runs=len(rr),
                      run_periods="; ".join(f"{a}..{b} ({n})" for a, b, n in zip(rr["first"], rr["last"], rr["days"])) if len(rr) else "",
                      run_holds_first_or_last=bool(len(rr) and (rr.holds_first_day | rr.holds_last_day).any()),
                      low_windows=len(gl), low_lift=int(gl.lift_o.sum()), low_lift_pm=1000 * gl.lift_o.mean() if len(gl) else np.nan,
                      other_windows=len(go), other_lift=int(go.lift_o.sum()), other_lift_pm=1000 * go.lift_o.mean() if len(go) else np.nan))
lowt = pd.DataFrame(lrows)

# rec 0 tail list
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
T = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"]["cnn2_mix"]
w18 = win[(win.model == "cnn2_mix") & (win.view == "out") & (win.rec == 0)][["rec", "t0", "s"]].merge(
    om0.loc[om0.rec == 0, ["rec", "t0", "day", "lift", "S", "om"]], on=["rec", "t0"],
    how="inner", validate="one_to_one")
w18 = w18[w18.S].copy()
w18["x"] = (w18.s > T) & w18.lift
r0 = om[om.rec == 0]
tail = tail_min.rename(columns={"size": "good_min", "median": "daily_median"}).set_index("day")
g0 = r0[r0.day >= pd.Timestamp("2019-09-01")].groupby("day")
tail["windows"] = g0.size()
tail["lift6_windows"] = g0.lift.sum()
tail["map_lift_crossings"] = g0.lift_o.sum()
tail["seedA_lift_crossings"] = w18[w18.day >= pd.Timestamp("2019-09-01")].groupby("day").x.sum()
tail = tail.fillna(0).reset_index()
tail["below_rec_median_db"] = float(daily[daily.rec == 0].rec_median.iloc[0]) - tail.daily_median

# (c) rates
N = {}
rates = []


def rate_rows(tag, omx):
    res = {}
    for site in ranked:
        gg = omx[omx.site == site]
        v = boot(gg, "lift_o")
        res[site] = v
        rates.append(dict(view=tag, site=site, windows=len(gg), lift_n=v[3], lift_pm=v[0], lift_lo=v[1], lift_hi=v[2]))
    return res


base = rate_rows("S", om)
o1 = om[~((om.rec == 0) & (om.day >= TAIL))]
c1 = rate_rows("S without rec0 from 2019-09-21", o1)
o2 = om[~om.lowday]
c2 = rate_rows("S without every low day", o2)
oth1 = max(v[2] for s, v in c1.items() if s != RB)
oth2 = max(v[2] for s, v in c2.items() if s != RB)
w18a = w18[w18.day < TAIL]
m18a = boot(w18a, "x")
w18b = w18[~w18.day.isin(daily[(daily.rec == 0) & daily.low].day)]
m18b = boot(w18b, "x")
rates.append(dict(view="M18 seed A, rec 0 without 2019-09-21 onwards", site=RB, windows=len(w18a), lift_n=m18a[3],
                  lift_pm=m18a[0], lift_lo=m18a[1], lift_hi=m18a[2]))
rates.append(dict(view="M18 seed A, rec 0 without its low days", site=RB, windows=len(w18b), lift_n=m18b[3],
                  lift_pm=m18b[0], lift_lo=m18b[1], lift_hi=m18b[2]))
rates = pd.DataFrame(rates)

# (d) permutation baseline
rng = np.random.default_rng(0)
prow = []
sets = [(f"{s_.split(' ', 1)[1]} rec {r}", om[(om.site == s_) & (om.rec == r)]) for s_, r in sorted(set(zip(om.site[om.site.isin(ranked)], om.rec[om.site.isin(ranked)])))]
sets.append(("rec 0 without 2019-09-21 onwards", r0[r0.day < TAIL]))
for name, g in sets:
    codes, uniq = pd.factorize(g.day)
    nd = len(uniq)
    marks = g.lift_o.to_numpy().astype(float)
    obs = top5_share(codes, marks, nd)
    sims = np.array([top5_share(codes, rng.permutation(marks), nd) for _ in range(1000)])
    prow.append(dict(set=name, site=g.site.iloc[0], rec_days=nd, crossing_days=int(len(set(codes[marks > 0]))),
                     crossings=int(marks.sum()), top5_share_pct=obs, perm_mean_pct=float(np.nanmean(sims)),
                     perm_p95_pct=float(np.nanquantile(sims, 0.95))))
perm = pd.DataFrame(prow)

# (e) background quartiles
brow = []
oe = om[om.site.isin(ranked) & ~om.lowday]
for (site, rec), g in oe.groupby(["site", "rec"]):
    if len(g) < 5000:
        continue
    q = pd.qcut(g.bg, 4, labels=[1, 2, 3, 4])
    for k, gq in g.groupby(q, observed=True):
        brow.append(dict(site=site, rec=rec, quartile=int(k), windows=len(gq), lift6=int(gq.lift.sum()),
                         lift_crossings=int(gq.lift_o.sum()), bg_lo=float(gq.bg.min()), bg_hi=float(gq.bg.max())))
bgt = pd.DataFrame(brow)

# ---- write tables ----
daily.to_csv(O / "m19_lowdays_daily.csv", index=False)
lowt.to_csv(O / "m19_lowdays.csv", index=False)
runs.to_csv(O / "m19_runs.csv", index=False)
tail.to_csv(O / "m19_rec0_tail.csv", index=False)
rates.to_csv(O / "m19_rates.csv", index=False)
perm.to_csv(O / "m19_perm.csv", index=False)
bgt.to_csv(O / "m19_bg.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
ff = lambda v: f"{v:.2f}"
say("M19 low days: daily median of screened minutes (60+ per day); low = 10 dB or more below the recorder's median of daily medians")
say("\n(a) per recorder (after S, lift-backed crossings of the map model)")
say(lowt.to_string(index=False, float_format=ff))
say("\n(b) runs of 3 or more low days")
say(runs.T.to_string(float_format=ff) if len(runs) else "none")
say("\n(a) recorder 0 from 2019-09-01")
say(tail.to_string(index=False, float_format=ff))
say("\n(c) lift-backed rates (day bootstrap, 90%)")
say(rates.to_string(index=False, float_format=ff))
say("\n(d) busiest 5% of days, observed against crossings permuted across windows (1,000)")
say(perm.to_string(index=False, float_format=ff))
say("\n(e) background quartiles (1 = quietest)")
say(bgt.to_string(index=False, float_format=ff))

# ---- lines ----
r0runs = runs[(runs.site == RB) & (runs.rec == 0)] if len(runs) else runs
r0low = int(daily[(daily.rec == 0)].low.sum())
if len(r0runs) and r0runs.holds_last_day.any():
    rr = r0runs[r0runs.holds_last_day].iloc[0]
    L1 = "last_N_days"
    L1n = int(rr.days)
elif r0low >= 3:
    rr = r0runs.iloc[0] if len(r0runs) else None
    L1, L1n = "N_low_days_between", r0low
else:
    rr, L1, L1n = None, "not_low_days", r0low
say(f"\nL1: recorder 0 low days {r0low}, runs {len(r0runs)} -> {L1} (N={L1n})")
if L1 == "last_N_days":
    even = (rr.band_drop_max - rr.band_drop_min) <= 3
    flat = rr.shape_in <= rr.shape_prev / 2
    L2 = "state_of_recording_system" if (even or flat) else "cannot_tell"
    say(f"L2: band drop {rr.band_drop_min:.1f}..{rr.band_drop_max:.1f} dB (spread {rr.band_drop_max - rr.band_drop_min:.1f}), "
        f"shape {rr.shape_in:.1f} against {rr.shape_prev:.1f} dB -> {L2}")
else:
    L2 = "cannot_tell"
    say(f"L2: L1 is not 'last N days' -> {L2}")
rb1, rb2 = c1[RB], c2[RB]
L3 = "holds" if (rb1[1] > oth1 and rb2[1] > oth2) else "fails"
say(f"L3: (1) RB {rb1[0]:.2f} ({rb1[1]:.2f}-{rb1[2]:.2f}) against others' upper max {oth1:.3f}; "
    f"(2) RB {rb2[0]:.2f} ({rb2[1]:.2f}-{rb2[2]:.2f}) against {oth2:.3f} -> {L3}")
L4 = "above" if (m18a[1] > ref and m18b[1] > oth2) else "not_above"
say(f"L4: M18 without 2019-09-21 onwards {m18a[0]:.2f} ({m18a[1]:.2f}-{m18a[2]:.2f}) against {ref:.3f}; "
    f"without low days {m18b[0]:.2f} ({m18b[1]:.2f}-{m18b[2]:.2f}) against {oth2:.3f} -> {L4}")
a_, b_ = r0[r0.day >= TAIL], r0[r0.day < TAIL]
p1, p0 = a_.lift.mean(), b_.lift.mean()
q1 = a_[a_.lift].om.mean() if a_.lift.any() else np.nan
q0 = b_[b_.lift].om.mean() if b_.lift.any() else np.nan
L5 = "model_crosses_more" if (q1 >= 3 * q0 and p1 < 1.5 * p0) else "lifts_more_frequent" if p1 >= 1.5 * p0 else "numbers_only"
say(f"L5: rec 0 from 2019-09-21 p1 {100 * p1:.2f}% (of {len(a_)} windows), before p0 {100 * p0:.2f}% (of {len(b_)}); "
    f"q1 {100 * q1:.2f}% against q0 {100 * q0:.2f}% -> {L5}")
if len(bgt):
    rbq = bgt[bgt.site == RB].groupby("quartile")[["windows", "lift6", "lift_crossings"]].sum()
    tot = rbq.lift_crossings.sum()
    qq, ql = 100 * rbq.lift_crossings.loc[1] / tot, 100 * rbq.lift_crossings.loc[4] / tot
    each = bgt[bgt.site == RB].pivot(index="rec", columns="quartile", values="lift_crossings")
    allq = bool((each[1] > each[4]).all())
    u, v = 100 * rbq.lift6.loc[1] / rbq.windows.loc[1], 100 * rbq.lift6.loc[4] / rbq.windows.loc[4]
    Le = ("quiet_holds" if (qq >= 40 and ql <= 15 and allq) else "spread_alike" if (qq <= 30 and ql >= 20) else "numbers_only")
    say(f"(e) line: RB quietest quarter {qq:.1f}% of lift-backed crossings, loudest {ql:.1f}%; every recorder quiet side larger: {allq}; "
        f"6 dB lift windows {u:.1f}% and {v:.1f}% -> {Le}")
    N.update(m19_e_rb_q1_pct=qq, m19_e_rb_q4_pct=ql, m19_e_rb_q1_lift6_pct=u, m19_e_rb_q4_lift6_pct=v, m19_line_e=Le)

# ---- numbers ----
N.update(m19_line_L1=L1, m19_L1_N=L1n, m19_line_L2=L2, m19_line_L3=L3, m19_line_L4=L4, m19_line_L5=L5,
         m19_rec0_low_days=r0low, m19_rec0_rec_median=float(daily[daily.rec == 0].rec_median.iloc[0]))
if rr is not None:
    for c in ["days", "below_min", "below_max", "band_drop_min", "band_drop_max", "shape_in", "shape_prev",
              "daily_sd_in", "daily_sd_prev", "entry_step_db", "spread_false_pct", "duration_false_pct", "finite_false_pct"]:
        N[f"m19_rec0_run_{c}"] = rr[c]
    N["m19_rec0_run_first"], N["m19_rec0_run_last"] = str(rr["first"]), str(rr["last"])
    N["m19_rec0_run_entry_time"], N["m19_rec0_run_entry_file"] = rr.entry_time, bool(rr.entry_file_boundary)
N["m19_rec0_tail_windows"] = len(a_)
N["m19_rec0_tail_map_lift"] = int(a_.lift_o.sum())
N["m19_rec0_tail_seedA_lift"] = int(w18[w18.day >= TAIL].x.sum())
td = tail[tail.day >= TAIL]
N["m19_rec0_tail_below_min"], N["m19_rec0_tail_below_max"] = float(td.below_rec_median_db.min()), float(td.below_rec_median_db.max())
for tag, c, o in [("c1", c1, oth1), ("c2", c2, oth2)]:
    for s, v in c.items():
        key = "rb" if s == RB else s.split(" ", 1)[1].lower().replace(" ", "_")
        N[f"m19_{tag}_{key}_pm"], N[f"m19_{tag}_{key}_lo"], N[f"m19_{tag}_{key}_hi"] = v[0], v[1], v[2]
    N[f"m19_{tag}_others_hi_max"] = o
N["m19_m18_tail_out_pm"], N["m19_m18_tail_out_lo"], N["m19_m18_tail_out_hi"], N["m19_m18_tail_out_n"] = m18a
N["m19_m18_low_out_pm"], N["m19_m18_low_out_lo"], N["m19_m18_low_out_hi"] = m18b[:3]
N["m19_L5_p1_pct"], N["m19_L5_p0_pct"], N["m19_L5_q1_pct"], N["m19_L5_q0_pct"] = 100 * p1, 100 * p0, 100 * q1, 100 * q0
for _, r in perm.iterrows():
    key = r.set.replace(" ", "_").replace("-", "")
    N[f"m19_perm_{key}_obs"], N[f"m19_perm_{key}_mean"], N[f"m19_perm_{key}_p95"] = r.top5_share_pct, r.perm_mean_pct, r.perm_p95_pct
for _, r in lowt.iterrows():
    sk = r.site.split(" ", 1)[1].lower().replace(" ", "_")
    N[f"m19_{sk}_rec{r.rec}_low_days"] = int(r.low_days)
    N[f"m19_{sk}_rec{r.rec}_rec_days"] = int(r.rec_days)
SENT = {"m19_line_L1": "M19 line L1", "m19_line_L2": "M19 line L2", "m19_line_L3": "M19 line L3", "m19_line_L4": "M19 line L4",
        "m19_line_L5": "M19 line L5", "m19_c1_rb_pm": "Reading 3: RB without rec 0 tail ‰", "m19_c1_rb_lo": "Reading 3: lower",
        "m19_c1_rb_hi": "Reading 3: upper", "m19_m18_tail_out_pm": "Reading 3 (3b): seed A without tail ‰"}


def cv(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 3)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return v


nums = nums[~nums.id.astype(str).str.startswith("M19_")]
add = [dict(id=f"M19_{j:02d}", key=k, sentence=SENT.get(k, "App B: M19"), pre=np.nan, post=cv(v), changed=False)
       for j, (k, v) in enumerate(N.items(), 1)]
pd.concat([nums, pd.DataFrame(add)]).to_csv(O / "m15_numbers.csv", index=False)
(O / "m19_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote m19_*.csv, m19_summary.txt and", len(add), "M19 rows in m15_numbers.csv")
