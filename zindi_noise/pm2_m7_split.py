"""M7/M8/M10: split crossings into lift-backed, weak and quiet and describe them (no inference); input m6_obs/m3_windows, output m7_*, m8_*, m10_*.
M7・M8（数え）・M10（方針 11-27 夜の 1・2・4）。推論なし。
入力: out/zindi_explore10/pressure2/m6_obs.csv（学習の外の地図、各窓 1 回、(i)(ii) つき）・m3_windows.csv（学習の内 cnn2_mix）・
      m6c_line.csv（エネルギーの線）・out/zindi_work/sa_windows.npz（生の窓、M8・M10 の分ごとの量）。
M7: 超えを (i) で 3 種類に分ける。lift＝(i)≥6 dB、quiet＝(i)<3 dB、weak＝間。3 と 6 は 11-27 に図 3 と集計を見た後に置いた値
    （本文に明記）。比べに 4／8 でも局の順を数える。局ごとに全部の ‰ と lift だけの ‰（日のブートストラップ 90%、M4 と同じ rng 0・1000 回）。
    録音機ごとの quiet の ‰。学習の内と外を同じ 57,908 窓で種類ごとに。
M8: rec 2 の日ごとの窓数・超え・quiet の超え・段差（M10 の定義）、かたまりの始まりと終わり、rec 2 の最後の日。
    quiet の超えの窓の帯ごとの形（各帯の分の中央値 − 窓の全セルの中央値、dB）の中央値を、rec 2 の 2024-05 以外の超えない窓と比べる（図は補足用）。
M10: モデルと無関係な型（帯 10〜24 の帯域和の、窓の 10% 点からの分ごとの超過）。passby＝ピーク≥6 dB・ピークが最初と最後の分でない・
    ピークの半分を超える分が 2〜8 分つづきで 1 かたまり・最初と最後の分が 3 dB 以内。step＝|最後の 3 分の中央値 − 最初の 3 分の中央値|≥6 dB
    （帯域和の dB で）。reference＝passby・step でなく、同じ録音機・同じ日に passby があり、ピーク<3 dB。欠けた分のある窓は型から除く。
出力: out/zindi_explore10/pressure2/m7_site.csv・m7_rec.csv・m7_inout.csv・m7_alt.csv・m8_rec2_day.csv・m8_shape.csv・fig_m8_shape.png・
      m10_types.csv・m10_missing.csv・m7_summary.txt
使い方: py -3 zindi_noise/pm2_m7_split.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
B0, B1 = 10, 25
LONG3 = ["13 Saldhana Bay", "5 St Croix Island", "2 Durban"]
RB = "1 Richards Bay"
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
T_match = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"].to_dict()
line = float(pd.read_csv(O / "m6c_line.csv").line_db.iloc[0])


def kind(i, lo=3.0, hi=6.0):
    return np.where(i >= hi, "lift", np.where(i < lo, "quiet", "weak"))


om["k"] = kind(om.i.to_numpy())
om["lift_o"] = om.om & (om.k == "lift")
om["quiet_o"] = om.om & (om.k == "quiet")
om["weak_o"] = om.om & (om.k == "weak")
om["lift_o1"] = om.o & (om.k == "lift")
om["e"] = om.i > line


def boot(gg, col, seed=0):
    rng = np.random.default_rng(seed)
    days = gg.day.unique()
    by = {kk: vv[col].to_numpy() for kk, vv in gg.groupby("day")}
    bs = [np.concatenate([by[kk] for kk in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), lo, hi, int(gg[col].sum())


# ---- M7 局ごと
say(f"# M7 crossing types (lift (i)>=6, quiet (i)<3, weak in between). All {len(om)} windows, over T_match {int(om.om.sum())}")
vc = om[om.om].k.value_counts()
say("crossings by type:", vc.to_dict(), "quiet share %.3f" % (vc.get("quiet", 0) / om.om.sum()))
rows = []
for site, gg in om.groupby("site"):
    a = boot(gg, "om")
    l = boot(gg, "lift_o")
    q = boot(gg, "quiet_o")
    l1 = boot(gg, "lift_o1")
    rows.append(dict(site=site, recs=",".join(map(str, sorted(gg.rec.unique()))), windows=len(gg), days=gg.day.nunique(),
                     all_pm=a[0], all_lo=a[1], all_hi=a[2], all_n=a[3],
                     lift_pm=l[0], lift_lo=l[1], lift_hi=l[2], lift_n=l[3],
                     quiet_pm=q[0], quiet_n=q[3], weak_n=int(gg.weak_o.sum()),
                     lift1_pm=l1[0], lift1_lo=l1[1], lift1_hi=l1[2], lift1_n=l1[3]))
site = pd.DataFrame(rows)
site.to_csv(O / "m7_site.csv", index=False)
pd.set_option("display.width", 250)
say(site.round(2).to_string(index=False))

rb = site.set_index("site").loc[RB]
l3 = site.set_index("site").loc[LONG3]
say(f"RB lift lower bound {rb.lift_lo:.2f} vs max lift upper bound of the 3 long stations {l3.lift_hi.max():.2f} →",
    "keep the RB sentence (quote the lift value)" if rb.lift_lo > l3.lift_hi.max() else "the RB ranking cannot be claimed")
say(f"also at T_1%: RB lift1 lower bound {rb.lift1_lo:.2f} vs max lift1 upper bound of the 3 long stations {l3.lift1_hi.max():.2f} →",
    "holds" if rb.lift1_lo > l3.lift1_hi.max() else "does not hold")
# 局の対で 90% 区間が重ならない組（lift、窓 1000 以上の局）
big = site[site.windows >= 1000].set_index("site")
pairs = []
for a_ in big.index:
    for b_ in big.index:
        if a_ < b_:
            A, B = big.loc[a_], big.loc[b_]
            if A.lift_lo > B.lift_hi or B.lift_lo > A.lift_hi:
                hiS, loS = (a_, b_) if A.lift_pm > B.lift_pm else (b_, a_)
                t1ok = big.loc[hiS].lift1_lo > big.loc[loS].lift1_hi
                pairs.append(f"{hiS} > {loS} (also at T_1%: {'yes' if t1ok else 'no'})")
say("station pairs whose lift intervals do not overlap:", pairs if pairs else "none")
fh = om[om.site == "9 Fish Hoek"]
say(f"Fish Hoek: {int(fh.om.sum())} crossing windows, (i)>=6: {int(fh.lift_o.sum())}, quiet {int(fh.quiet_o.sum())} → left out of the ranking")

# 録音機ごと
rr = []
for (s_, r_), gg in om.groupby(["site", "rec"]):
    q = boot(gg, "quiet_o")
    rr.append(dict(site=s_, rec=r_, windows=len(gg), over=int(gg.om.sum()), lift=int(gg.lift_o.sum()),
                   weak=int(gg.weak_o.sum()), quiet=int(gg.quiet_o.sum()), quiet_pm=q[0], quiet_lo=q[1], quiet_hi=q[2],
                   quiet_share=float(gg.quiet_o.sum() / max(gg.om.sum(), 1))))
rec = pd.DataFrame(rr)
rec.to_csv(O / "m7_rec.csv", index=False)
say(rec.round(2).to_string(index=False))

# 4／8 の比べ
alt = []
for lo, hi in [(3, 6), (4, 8)]:
    k2 = kind(om.i.to_numpy(), lo, hi)
    lo_ = om.om & (k2 == "lift")
    for s_, gg in om.assign(x=lo_).groupby("site"):
        alt.append(dict(lo=lo, hi=hi, site=s_, lift_pm=1000 * gg.x.mean(), lift_n=int(gg.x.sum()),
                        quiet_n=int((gg.om & (k2[gg.index] == "quiet")).sum())))
alt = pd.DataFrame(alt)
alt.to_csv(O / "m7_alt.csv", index=False)
piv = alt.pivot(index="site", columns="hi", values="lift_pm")
say("lift ‰ compared (6 and 8):\n" + piv.round(2).to_string())
say("station order (6):", list(piv[6].sort_values(ascending=False).index), "\nstation order (8):", list(piv[8].sort_values(ascending=False).index))

# 学習の内と外（同じ窓）
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
inmap = win[(win.model == "cnn2_mix") & (win.view == "in")].copy()
inmap["om_in"] = inmap.s > T_match["cnn2_mix"]
inmap = inmap.merge(om[["rec", "t0", "widx", "k", "om", "i", "site"]].rename(columns={"site": "site_o"}),
                    on=["rec", "t0"], how="left", validate="one_to_one")
assert inmap.widx.notna().all()
io = []
for k_, gg in [("all", inmap)] + list(inmap.groupby("k")):
    io.append(dict(kind=k_, windows=len(gg), out_over=int(gg.om.sum()), in_over=int(gg.om_in.sum()),
                   both=int((gg.om & gg.om_in).sum()), in_only=int((~gg.om & gg.om_in).sum())))
io = pd.DataFrame(io)
io.to_csv(O / "m7_inout.csv", index=False)
say("# seen vs unseen (the 9 recorders cnn2_mix saw in training, same windows)\n" + io.to_string(index=False))
say("windows crossing for the seen model:",inmap[inmap.om_in][["site_o", "rec", "t0", "k", "i", "om"]].to_string(index=False))

# ---- 分ごとの量（M8・M10）
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
X = sa["win"]
assert len(X) == len(om) and (om.widx.to_numpy() == np.arange(len(om))).all() if om.widx.is_monotonic_increasing else True
Xs = X[om.widx.to_numpy()].astype(np.float64)
Lb = 10 * np.log10(np.nansum(10 ** (Xs[:, :, B0:B1] / 10), axis=2))
miss = np.isnan(Xs[:, :, B0:B1]).any(axis=2)
anymiss = miss.any(axis=1)
Lb[miss] = np.nan
ex = Lb - np.nanquantile(Lb, 0.1, axis=1, keepdims=True)
nmin = ex.shape[1]
say(f"minutes per window {nmin}, windows with missing minutes {int(anymiss.sum())}")

peak = np.nanmax(ex, axis=1)
pk = np.nanargmax(np.where(np.isnan(ex), -np.inf, ex), axis=1)
half = ex > (peak / 2)[:, None]
runs_ok = np.zeros(len(om), bool)
for j in range(len(om)):
    h = half[j]
    n = int(h.sum())
    if 2 <= n <= 8:
        idx = np.flatnonzero(h)
        runs_ok[j] = idx[-1] - idx[0] + 1 == n
passby = (~anymiss) & (peak >= 6) & (pk != 0) & (pk != nmin - 1) & runs_ok & (ex[:, 0] <= 3) & (ex[:, -1] <= 3)
stepd = np.abs(np.nanmedian(Lb[:, -3:], axis=1) - np.nanmedian(Lb[:, :3], axis=1))
step = (~anymiss) & (stepd >= 6)
om["passby"], om["step"], om["anymiss"], om["peak"] = passby, step & ~passby, anymiss, peak
pb_days = set(map(tuple, om[om.passby][["rec", "day"]].astype(str).to_numpy()))
key = list(map(tuple, om[["rec", "day"]].astype(str).to_numpy()))
om["reference"] = (~anymiss) & ~om.passby & ~om.step & (peak < 3) & np.array([k in pb_days for k in key])
inm = inmap.set_index("widx")["om_in"]
om["om_in"] = om.widx.map(inm)  # 見た 9 台だけ値がある

# M10 表
t10 = []
for lab, df in [("all", om)] + [(s_, om[om.site == s_]) for s_ in [RB] + LONG3]:
    for ty in ["passby", "step", "reference"]:
        g = df[df[ty]]
        gi = g[g.om_in.notna()]
        t10.append(dict(group=lab, type=ty, windows=len(g), out_pm=1000 * g.om.mean() if len(g) else np.nan,
                        out_n=int(g.om.sum()), in_windows=len(gi),
                        in_pm=1000 * gi.om_in.astype(bool).mean() if len(gi) else np.nan,
                        in_n=int(gi.om_in.astype(bool).sum()), energy_pm=1000 * g.e.mean() if len(g) else np.nan,
                        out_and_seen=int(gi.om.sum()), out_and_in=int((gi.om & gi.om_in.astype(bool)).sum())))
t10 = pd.DataFrame(t10)
t10.to_csv(O / "m10_types.csv", index=False)
say("# M10 by type\n" + t10.round(2).to_string(index=False))
a = t10[t10.group == "all"].set_index("type")
ratio = a.loc["passby", "out_pm"] / max(a.loc["reference", "out_pm"], 1e-9) if a.loc["reference", "out_pm"] > 0 else np.inf
say(f"passby unseen ‰ / reference unseen ‰ = {ratio:.1f} →",
    "10x or more: the model responds to the independently found passby-like shape" if ratio >= 10 else "less than 10x")
fr = a.loc["passby", "out_pm"] / 1000
say(f"share of passby windows crossing for the unseen model {fr:.3f}", "(below 10%: most passby-like lifts do not cross the threshold)" if fr < 0.1 else "")
say(f"of {int(a.loc['passby', 'out_and_seen'])} passby windows crossing for the unseen model (9 seen recorders), also crossing for the seen model {int(a.loc['passby', 'out_and_in'])}")
mm = pd.DataFrame([dict(windows=len(om), with_missing=int(anymiss.sum()),
                        out_pm_missing=1000 * om.om[anymiss].mean() if anymiss.any() else np.nan,
                        out_pm_complete=1000 * om.om[~anymiss].mean())])
mm.to_csv(O / "m10_missing.csv", index=False)
say("# missing minutes\n" + mm.round(3).to_string(index=False))

# ---- M8 rec 2
r2 = om[om.rec == 2].copy()
r2d = r2.groupby("day").agg(windows=("om", "size"), over=("om", "sum"), quiet_over=("quiet_o", "sum"),
                            lift_over=("lift_o", "sum"), steps=("step", "sum")).reset_index()
r2d.to_csv(O / "m8_rec2_day.csv", index=False)
q2 = r2[r2.quiet_o]
say(f"# M8 rec 2: days {r2.day.min():%Y-%m-%d} to {r2.day.max():%Y-%m-%d} ({r2.day.nunique()} days, {len(r2)} windows), crossings {int(r2.om.sum())}, quiet {len(q2)}")
say("by month:\n" +r2.groupby(r2.t0.dt.to_period("M")).agg(windows=("om", "size"), over=("om", "sum"),
                                                          quiet=("quiet_o", "sum"), steps=("step", "sum")).to_string())
c = q2[q2.t0.dt.to_period("M") == pd.Period("2024-05")]
if len(c):
    say(f"quiet crossings in 2024-05: {len(c)} windows, first {c.t0.min()}, last {c.t0.max()}, days {c.day.nunique()}")
    say("days with the most quiet crossings:",r2d.sort_values("quiet_over", ascending=False).head(8)[["day", "windows", "over", "quiet_over", "steps"]].to_string(index=False))
    span = r2d[(r2d.day >= c.day.min() - pd.Timedelta(days=3)) & (r2d.day <= c.day.max() + pd.Timedelta(days=3))]
    say("steps within 3 days either side of the cluster:", int(span.steps.sum()), " steps over the whole period:", int(r2.step.sum()))
say(f"last rec 2 window {r2.t0.max()}")

# 帯の形
med_all = np.nanmedian(Xs.reshape(len(Xs), -1), axis=1)
shape = np.nanmedian(Xs, axis=1) - med_all[:, None]  # (n, 帯)
grp = {
    "rec2 quiet over (2024-05)": (om.rec == 2) & om.quiet_o & (om.t0.dt.to_period("M") == pd.Period("2024-05")),
    "rec2 quiet over (other months)": (om.rec == 2) & om.quiet_o & (om.t0.dt.to_period("M") != pd.Period("2024-05")),
    "rec2 not over (other months)": (om.rec == 2) & ~om.om & (om.t0.dt.to_period("M") != pd.Period("2024-05")),
    "rec2 not over (2024-05)": (om.rec == 2) & ~om.om & (om.t0.dt.to_period("M") == pd.Period("2024-05")),
    "rec0/1 lift over": om.rec.isin([0, 1]) & om.lift_o,
    "Fish Hoek over": (om.site == "9 Fish Hoek") & om.om,
    "Fish Hoek not over": (om.site == "9 Fish Hoek") & ~om.om,
}
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
srow = []
fig, ax = plt.subplots(figsize=(8, 4))
for lab, m in grp.items():
    m = m.to_numpy()
    if m.sum() == 0:
        continue
    v = np.nanmedian(shape[m], axis=0)
    srow.append(dict(group=lab, n=int(m.sum()), **{CENT[b]: v[b] for b in range(len(v))}))
    ax.plot(range(len(v)), v, label=f"{lab} (n={int(m.sum())})")
ax.set_xticks(range(0, 25, 3))
ax.set_xticklabels([CENT[b] for b in range(0, 25, 3)], fontsize=8)
ax.set_xlabel("band centre (Hz)")
ax.set_ylabel("band median − window median (dB)")
ax.legend(fontsize=7)
fig.savefig(O / "fig_m8_shape.png", dpi=150, bbox_inches="tight")
sh = pd.DataFrame(srow)
sh.to_csv(O / "m8_shape.csv", index=False)
say("# M8 band shape (per-band median over minutes − median of all window cells, median in dB)\n" +sh.round(1).to_string(index=False))
(O / "m7_summary.txt").write_text("\n".join(out), encoding="utf-8")
