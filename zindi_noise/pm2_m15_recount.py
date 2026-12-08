"""M15: recount the Section 4 numbers before and after screen S (no inference); input the per-window tables, output m15_*.
M15 数え直し（方針 11-28 夜の 2）。推論なし。
既存の窓ごとの出力（m6_obs・m3_windows・m9_windows・m11_windows・m5_windows）に M14 のふるい S（m14_window_flags.csv、
m5 の窓は m14_bad_minutes.csv）の印を付け、4 節まわりの数を S の前と後で同じ式で出す。前の値は v3.5 の本文と合うはず（検算）。
- 日のブートストラップは pm2_m7_split.py と同じ（rng 0、1000 回、局ごとに引き直す）。
- T_match: 合成の池（synE_raw.npz）に背景の窓の番号が無く、S を通る背景だけで合わせ直せない → 線はふるいの前のまま。
- 順位に入れる局は S の後で 5,000 窓以上。
出力: out/zindi_explore10/pressure2/m15_numbers.csv（id・どの文の数か・前・後）・m15_site.csv・m15_lowstate.csv・m15_rec.csv・m15_summary.txt
使い方: py -3 zindi_noise/pm2_m15_recount.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
B0, B1 = 10, 25
RB = "1 Richards Bay"
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om0 = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"]).sort_values("widx").reset_index(drop=True)
assert (om0.widx.to_numpy() == fl.index.to_numpy()).all()
om0["S"] = fl.S.to_numpy()
om0["low_min"] = fl.low_min.to_numpy()
T_match = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"].to_dict()
line = float(pd.read_csv(O / "m6c_line.csv").line_db.iloc[0])
om0["k"] = np.where(om0.i >= 6, "lift", np.where(om0.i < 3, "quiet", "weak"))
for k in ["lift", "quiet", "weak"]:
    om0[f"{k}_o"] = om0.om & (om0.k == k)
om0["lift_o1"] = om0.o & (om0.k == "lift")
om0["e"] = om0.i > line

# 型（M10）は窓ごとの量なので S の前に 1 回だけ出し、reference の「同じ日に passby」は前後それぞれで決め直す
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
passby = (~anymiss) & (peak >= 6) & (pk != 0) & (pk != nmin - 1) & runs_ok & (ex[:, 0] <= 3) & (ex[:, -1] <= 3)
stepd = np.abs(np.nanmedian(Lb[:, -3:], axis=1) - np.nanmedian(Lb[:, :3], axis=1))
om0["passby"], om0["step"], om0["peak"], om0["anymiss"] = passby, ((~anymiss) & (stepd >= 6)) & ~passby, peak, anymiss

win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
inmap0 = win[(win.model == "cnn2_mix") & (win.view == "in")].copy()
inmap0["om_in"] = inmap0.s > T_match["cnn2_mix"]
inmap0 = inmap0.merge(om0[["rec", "t0", "widx", "k", "om", "i", "S", "low_min", "passby"]], on=["rec", "t0"], how="left",
                      validate="one_to_one")
assert inmap0.widx.notna().all()
m9 = pd.read_csv(O / "m9_windows.csv").sort_values("widx").reset_index(drop=True)
assert (m9.widx.to_numpy() == om0.widx.to_numpy()).all()
om0["o_flat"], om0["o_perm"] = m9.o_flat.to_numpy(), m9.o_perm.to_numpy()
m11 = pd.read_csv(O / "m11_windows.csv", parse_dates=["t0", "day"])
m11["S"] = m11.widx.map(fl.S)
m11["low_min"] = m11.widx.map(fl.low_min)

# M5 の窓（使っていない分）の S: 悪い分の一覧から
bad = pd.read_csv(O / "m14_bad_minutes.csv")
bad["site_i"] = bad.site
badset = {}
for (r, s_), g in bad.groupby(["rec", "site"]):
    badset[(r, s_)] = (set(g.t[g.spread | g.duration | g.finite]), set(g.t[g.low]))
m5 = pd.read_csv(O / "m5_windows.csv", parse_dates=["t0", "day"])
t0m = m5.t0.to_numpy().astype("datetime64[m]").astype(np.int64)
m5_qc = np.zeros(len(m5), int)
m5_low = np.zeros(len(m5), int)
for j, (r, s_, t) in enumerate(zip(m5.rec, m5.site, t0m)):
    q, l = badset.get((r, s_), (set(), set()))
    m5_qc[j] = sum((t + k) in q for k in range(15))
    m5_low[j] = sum((t + k) in l for k in range(15))
m5["S"] = (m5_qc == 0) & (m5_low == 0)


def boot(gg, col, seed=0):
    rng = np.random.default_rng(seed)
    days = gg.day.unique()
    by = {kk: vv[col].to_numpy() for kk, vv in gg.groupby("day")}
    bs = [np.concatenate([by[kk] for kk in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), lo, hi, int(gg[col].sum())


def compute(tag, om, inmap, m11w, m5w):
    N = {}
    srows = []
    for site, gg in om.groupby("site"):
        a, l, l1 = boot(gg, "om"), boot(gg, "lift_o"), boot(gg, "lift_o1")
        ins = inmap[inmap.site == site]
        srows.append(dict(view=tag, site=site, windows=len(gg), days=gg.day.nunique(), all_pm=a[0], all_lo=a[1], all_hi=a[2],
                          all_n=a[3], lift_pm=l[0], lift_lo=l[1], lift_hi=l[2], lift_n=l[3], quiet_n=int(gg.quiet_o.sum()),
                          weak_n=int(gg.weak_o.sum()), lift1_pm=l1[0], lift1_lo=l1[1], lift1_hi=l1[2],
                          inside_pm=1000 * ins.om_in.mean() if len(ins) else np.nan, inside_n=int(ins.om_in.sum()),
                          energy_pm=1000 * gg.e.mean(), model_pm=1000 * gg.om.mean()))
    st = pd.DataFrame(srows)
    ranked = st[st.windows >= 5000].set_index("site")
    N["ranked_sites"] = ",".join(ranked.index)
    N["windows"] = len(om)
    N["over_all"] = int(om.om.sum())
    N["over_lift"], N["over_quiet"], N["over_weak"] = int(om.lift_o.sum()), int(om.quiet_o.sum()), int(om.weak_o.sum())
    N["quiet_frac_pct"] = 100 * om.quiet_o.sum() / max(om.om.sum(), 1)
    N["quiet_on_rec2"] = int((om.quiet_o & (om.rec == 2)).sum())
    N["quiet_over_low"] = int((om.quiet_o & (om.low_min > 0)).sum())
    rb = ranked.loc[RB]
    oth = ranked.drop(RB)
    N["rb_lift_lo"], N["others_lift_hi_max"] = rb.lift_lo, oth.lift_hi.max()
    N["rb_lift1_lo"], N["others_lift1_hi_max"] = rb.lift1_lo, oth.lift1_hi.max()
    N["others_lift_pm_max"] = oth.lift_pm.max()
    N["line_i_rb_above"] = bool(rb.lift_lo > oth.lift_hi.max() and rb.lift1_lo > oth.lift1_hi.max())
    # M9
    for k in ["lift", "quiet"]:
        g = om[om.om & (om.k == k)]
        N[f"m9_{k}_n"] = len(g)
        N[f"m9_{k}_flat_n"], N[f"m9_{k}_perm_n"] = int(g.o_flat.sum()), int(g.o_perm.sum())
        N[f"m9_{k}_flat_pct"] = 100 * g.o_flat.mean() if len(g) else np.nan
        N[f"m9_{k}_perm_pct"] = 100 * g.o_perm.mean() if len(g) else np.nan
    N["line_iv_quiet_lt30"] = bool(N["m9_quiet_n"] < 30)
    # M10
    pb_days = set(map(tuple, om[om.passby][["rec", "day"]].astype(str).to_numpy()))
    key = list(map(tuple, om[["rec", "day"]].astype(str).to_numpy()))
    ref = (~om.anymiss) & ~om.passby & ~om.step & (om.peak < 3) & np.array([k_ in pb_days for k_ in key])
    inm = inmap.set_index("widx")["om_in"]
    om_in = om.widx.map(inm)
    for ty, m in [("passby", om.passby), ("step", om.step), ("reference", ref)]:
        g = om[m]
        gi = om_in[m].dropna().astype(bool)
        N[f"{ty}_windows"], N[f"{ty}_out_n"] = int(m.sum()), int(g.om.sum())
        N[f"{ty}_out_pm"] = 1000 * g.om.mean() if len(g) else np.nan
        N[f"{ty}_in_pm"] = 1000 * gi.mean() if len(gi) else np.nan
        N[f"{ty}_energy_pm"] = 1000 * g.e.mean() if len(g) else np.nan
        seen = g[om_in[m].notna()]
        N[f"{ty}_out_and_seen"] = int(seen.om.sum())
        N[f"{ty}_out_and_in"] = int((seen.om & om_in[m].dropna().astype(bool)).sum())
        if ty == "reference":
            N["reference_out_quiet_rec2"] = int((g.om & (g.k == "quiet") & (g.rec == 2)).sum())
            N["reference_out_low"] = int((g.om & (g.low_min > 0)).sum())
            N["reference_out_notS"] = int((g.om & ~g.S).sum())
    N["passby_over_ref"] = N["passby_out_pm"] / N["reference_out_pm"] if N["reference_out_pm"] > 0 else np.inf
    N["line_ii_10fold"] = bool(N["passby_over_ref"] >= 10)
    N["passby_cross_pct"] = N["passby_out_pm"] / 10
    # 読み 1
    for k in ["all", "lift", "quiet"]:
        g = inmap if k == "all" else inmap[inmap.k == k]
        N[f"r1_{k}_windows"], N[f"r1_{k}_out"], N[f"r1_{k}_in"] = len(g), int(g.om.sum()), int(g.om_in.sum())
    N["r1_lift_ratio"] = N["r1_lift_out"] / max(N["r1_lift_in"], 1)
    # 読み 2（M5）
    N["m5_unused_windows"] = len(m5w)
    N["m5_seen_pm"] = 1000 * m5w.om_seen.mean()
    N["m5_unseen_pm"] = 1000 * m5w.om_unseen.mean()
    b = m5w.assign(x=m5w.om_seen, z=m5w.om_unseen, day=m5w.rec.astype(str) + "_" + m5w.day.astype(str))  # 日×録音機（M5 と同じ単位）
    N["m5_seen_n"], N["m5_unseen_n"] = int(b.x.sum()), int(b.z.sum())
    N["m5_seen_lo"], N["m5_seen_hi"] = boot(b, "x")[1:3]
    N["m5_unseen_lo"], N["m5_unseen_hi"] = boot(b, "z")[1:3]
    used = inmap[inmap.rec.isin(m5w.rec.unique())]
    N["m5_used_windows"], N["m5_used_n"], N["m5_used_pm"] = len(used), int(used.om_in.sum()), 1000 * used.om_in.mean()
    N["m5_ratio_used"] = N["m5_seen_pm"] / N["m5_used_pm"] if N["m5_used_pm"] > 0 else np.inf
    N["m5_ratio_unseen"] = N["m5_seen_pm"] / N["m5_unseen_pm"]
    rec_ = N["m5_seen_pm"] < 3 * N["m5_used_pm"]
    mem_ = N["m5_seen_pm"] >= N["m5_unseen_pm"] / 3
    N["m5_verdict"] = "recorder" if rec_ and not mem_ else "window" if mem_ and not rec_ else "undetermined"
    # Richards Bay の録音機ごとの超えの多い時刻（書き出しの時計）と、rec 0 を読む 2 つのモデル
    for r_ in [0, 1, 2]:
        g = om[(om.rec == r_) & om.om]
        N[f"rb_rec{r_}_peak_hour"] = int(g.hour.value_counts().idxmax()) if len(g) else -1
    g0 = om[om.rec == 0]
    N["rec0_all_pm_map"] = 1000 * g0.om.mean()
    o2 = win[(win.model == "cnn2_mix") & (win.view == "out") & (win.rec == 0)].merge(om[["rec", "t0"]], on=["rec", "t0"])
    N["rec0_all_pm_cnn2mix_out"] = 1000 * (o2.s > T_match["cnn2_mix"]).mean()
    # 4／8 dB での局の順（順位に入れる局）
    for lo_, hi_ in [(3, 6), (4, 8)]:
        x = om.om & (om.i >= hi_)
        r8 = x.groupby(om.site).mean().loc[list(ranked.index)].sort_values(ascending=False)
        N[f"order_{lo_}_{hi_}"] = ",".join(s_.split(" ", 1)[1] for s_ in r8.index)
    # 2 シード目、録音機ごと（全部の超え ‰ と 90%）
    for r_ in [0, 1, 2]:
        g = m11w[m11w.rec == r_]
        for sd, col in [("s0", "om"), ("s1", "o1")]:
            v = boot(g.assign(x=g[col]), "x")
            N[f"seed2_rec{r_}_all_{sd}"], N[f"seed2_rec{r_}_all_{sd}_lo"], N[f"seed2_rec{r_}_all_{sd}_hi"] = v[0], v[1], v[2]
        N[f"seed2_rec{r_}_both"] = int((g.om & g.o1).sum())
    N["seed2_quiet_s0"], N["seed2_quiet_s1"] = int((m11w.om & (m11w.k == "quiet")).sum()), int((m11w.o1 & (m11w.k == "quiet")).sum())
    N["seed2_quiet_both"] = int((m11w.om & m11w.o1 & (m11w.k == "quiet")).sum())
    N["seed2_all_s0"], N["seed2_all_s1"] = int(m11w.om.sum()), int(m11w.o1.sum())
    N["seed2_lift_both_n"] = int((m11w.om & m11w.o1 & (m11w.k == "lift")).sum())
    q2 = om[(om.rec == 2)]
    N["rec2_quiet_n"], N["rec2_over_n"] = int(q2.quiet_o.sum()), int(q2.om.sum())
    v = boot(q2, "quiet_o")
    N["rec2_quiet_pm"], N["rec2_quiet_lo"], N["rec2_quiet_hi"] = v[0], v[1], v[2]
    fh = om[om.site == "9 Fish Hoek"]
    N["fishhoek_over"], N["fishhoek_quiet"] = int(fh.om.sum()), int(fh.quiet_o.sum())
    N["fishhoek_quiet_pm"] = 1000 * fh.quiet_o.mean()
    # 読み 4（M6b・M6c）
    y = om.om.to_numpy()
    N["r4_i_med_over"], N["r4_i_med_not"] = float(np.median(om.i[y])), float(np.median(om.i[~y]))
    N["r4_auc"] = roc_auc_score(y, om.i)
    r = om[om.site == RB]
    N["r4_auc_rb"] = roc_auc_score(r.om, r.i)
    top = om.i >= np.quantile(om.i, 0.99)
    N["r4_top1_over_pct"] = 100 * om.om[top].mean()
    N["line_iii_auc"] = "ge0.8" if N["r4_auc"] >= 0.8 else ("lt0.65" if N["r4_auc"] < 0.65 else "mid")
    N["line_iii_top1_lt20"] = bool(N["r4_top1_over_pct"] < 20)
    N["r4_energy_pm"] = 1000 * om.e.mean()
    N["r4_energy_ratio"] = om.e.sum() / max(om.om.sum(), 1)
    rho, _ = spearmanr(st.energy_pm, st.model_pm)
    N["r4_spearman"] = float(rho)
    # 付録 D（v3.7 から S5）: 2 シード目（RB）
    for k in ["lift", "all"]:
        g = m11w if k == "all" else m11w[m11w.k == "lift"]
        a, b_ = g.om.sum(), g.o1.sum()
        both = int((g.om & g.o1).sum())
        N[f"seed2_{k}_s0"], N[f"seed2_{k}_s1"], N[f"seed2_{k}_both"] = int(a), int(b_), both
        N[f"seed2_{k}_shared_s0_pct"], N[f"seed2_{k}_shared_s1_pct"] = 100 * both / max(a, 1), 100 * both / max(b_, 1)
    g = m11w.assign(lo1=m11w.o1 & (m11w.k == "lift"))
    v = boot(g, "lo1")
    N["seed2_rb_lift_pm"], N["seed2_rb_lift_lo"], N["seed2_rb_lift_hi"] = v[0], v[1], v[2]
    for r_ in [0, 1, 2]:
        g = m11w[(m11w.rec == r_)]
        N[f"seed2_rec{r_}_lift_pm_s0"] = 1000 * (g.om & (g.k == "lift")).mean()
        N[f"seed2_rec{r_}_lift_pm_s1"] = 1000 * (g.o1 & (g.k == "lift")).mean()
    rec = om.groupby(["site", "rec"]).agg(windows=("om", "size"), over=("om", "sum"), lift=("lift_o", "sum"),
                                          quiet=("quiet_o", "sum")).reset_index()
    rec["view"] = tag
    return N, st, rec


Npre, st_pre, rec_pre = compute("pre", om0, inmap0, m11, m5)
omS = om0[om0.S].copy()
Npost, st_post, rec_post = compute("S", omS, inmap0[inmap0.S], m11[m11.S], m5[m5.S])
Npost["m5_removed"] = int((~m5.S).sum())
Npre["m5_removed"] = 0

SENT = {
    "windows": "4 Material: windows on the map", "over_all": "4 Quantity: all crossings", "over_lift": "4 Quantity: lift-backed",
    "over_quiet": "4 Quantity: quiet", "over_weak": "4 Quantity: between", "quiet_frac_pct": "Summary 3: quiet share of crossings %",
    "quiet_on_rec2": "4 Quantity: quiet on recorder 2", "rb_lift_lo": "Reading 3: RB lift lower bound ‰",
    "others_lift_hi_max": "Reading 3: others' lift upper bound max ‰", "rb_lift1_lo": "Reading 3: RB at T_1% lower ‰",
    "others_lift1_hi_max": "Reading 3: others at T_1% upper max ‰", "others_lift_pm_max": "Summary 3: others' lift ‰ max",
    "line_i_rb_above": "line (i) RB above the rest", "m9_lift_flat_pct": "Two kinds: lift remaining after averaging %",
    "m9_lift_perm_pct": "Two kinds: lift remaining after shuffling %", "m9_quiet_flat_pct": "Two kinds: quiet remaining after averaging %",
    "m9_quiet_perm_pct": "Two kinds: quiet remaining after shuffling %", "line_iv_quiet_lt30": "line (iv) quiet count < 30",
    "passby_windows": "Shape table: passage-like windows", "passby_out_pm": "Shape table: passage-like outside ‰",
    "passby_in_pm": "Shape table: passage-like inside ‰", "passby_energy_pm": "Shape table: passage-like energy ‰",
    "step_windows": "Shape table: step windows", "step_out_pm": "Shape table: step outside ‰", "step_in_pm": "Shape table: step inside ‰",
    "step_energy_pm": "Shape table: step energy ‰", "reference_windows": "Shape table: reference windows",
    "reference_out_pm": "Shape table: reference outside ‰", "reference_out_n": "Shape text: reference crossings",
    "reference_out_quiet_rec2": "Shape text: reference crossings that are rec 2 quiet", "passby_over_ref": "Shape text: passage/reference ratio",
    "line_ii_10fold": "line (ii) passage/reference >= 10", "passby_cross_pct": "Shape text: passage-like crossing %",
    "passby_out_and_seen": "Summary 2 / Reading 1: passage-like flagged outside on seen recorders",
    "passby_out_and_in": "Summary 2 / Reading 1: of which flagged by final A", "r1_all_windows": "Reading 1: windows of the nine recorders",
    "r1_all_out": "Reading 1: all crossings outside", "r1_all_in": "Reading 1: all crossings inside", "r1_lift_out": "Reading 1: lift outside",
    "r1_lift_in": "Reading 1: lift inside", "r1_lift_ratio": "Reading 1: lift fold", "r1_quiet_out": "Reading 1: quiet outside",
    "r1_quiet_in": "Reading 1: quiet inside", "m5_unused_windows": "Reading 2: unused windows", "m5_removed": "Reading 2: unused removed by S",
    "m5_seen_pm": "Reading 2: final A on unused ‰", "m5_seen_lo": "Reading 2: lower", "m5_seen_hi": "Reading 2: upper",
    "m5_used_pm": "Reading 2: final A on used ‰", "m5_unseen_pm": "Reading 2: unseen model on unused ‰",
    "m5_ratio_used": "Reading 2: unused/used fold", "m5_ratio_unseen": "Reading 2: unused/unseen", "r4_i_med_over": "Reading 4: median excess crossings dB",
    "r4_i_med_not": "Reading 4: median excess rest dB", "r4_auc": "Reading 4: AUC", "r4_auc_rb": "Reading 4: AUC Richards Bay",
    "r4_top1_over_pct": "Reading 4: top 1% excess crossing %", "line_iii_auc": "line (iii) AUC band", "line_iii_top1_lt20": "line (iii) top1 < 20%",
    "r4_energy_pm": "Reading 4: energy line ‰ of real windows", "r4_energy_ratio": "Reading 4 / Summary 3: energy/model fold",
    "r4_spearman": "Reading 4: Spearman stations", "seed2_lift_s0": "App B: RB lift crossings seed 1", "seed2_lift_s1": "App B: RB lift crossings seed 2",
    "seed2_lift_shared_s0_pct": "S5 / Reading 3: shared lift crossings % of seed 1",
    "seed2_lift_shared_s1_pct": "S5 / Reading 3: shared lift crossings % of seed 2", "seed2_rb_lift_pm": "Reading 3: second seed RB ‰",
    "seed2_rb_lift_lo": "Reading 3: second seed lower", "seed2_rb_lift_hi": "Reading 3: second seed upper",
    "seed2_rec0_lift_pm_s0": "Reading 3: rec 0 lift ‰ seed 1", "seed2_rec0_lift_pm_s1": "Reading 3: rec 0 lift ‰ seed 2",
}
for k in ["m5_seen_n", "m5_unseen_n", "m5_unseen_lo", "m5_unseen_hi", "m5_used_n", "m5_used_windows", "m5_verdict",
          "rb_rec0_peak_hour", "rb_rec1_peak_hour", "rb_rec2_peak_hour", "rec0_all_pm_map", "rec0_all_pm_cnn2mix_out",
          "order_3_6", "order_4_8", "seed2_rec0_all_s0", "seed2_rec0_all_s0_lo", "seed2_rec0_all_s0_hi", "seed2_rec0_all_s1",
          "seed2_rec0_all_s1_lo", "seed2_rec0_all_s1_hi", "seed2_rec0_both", "seed2_rec1_all_s0", "seed2_rec1_all_s0_lo",
          "seed2_rec1_all_s0_hi", "seed2_rec1_all_s1", "seed2_rec1_all_s1_lo", "seed2_rec1_all_s1_hi", "seed2_rec1_both",
          "seed2_rec2_all_s0", "seed2_rec2_all_s0_lo", "seed2_rec2_all_s0_hi", "seed2_rec2_all_s1", "seed2_rec2_all_s1_lo",
          "seed2_rec2_all_s1_hi", "seed2_rec2_both", "seed2_quiet_s0", "seed2_quiet_s1", "seed2_quiet_both", "seed2_all_s0",
          "seed2_all_s1", "seed2_lift_both_n", "rec2_quiet_n", "rec2_over_n", "rec2_quiet_pm", "rec2_quiet_lo", "rec2_quiet_hi",
          "fishhoek_over", "fishhoek_quiet", "fishhoek_quiet_pm", "m9_lift_n", "m9_lift_flat_n", "m9_lift_perm_n", "m9_quiet_n",
          "m9_quiet_flat_n", "m9_quiet_perm_n", "reference_out_quiet_rec2", "reference_out_low", "reference_out_notS", "quiet_over_low"]:
    SENT.setdefault(k, k)
rows = []
for j, (k, sent) in enumerate(SENT.items(), 1):
    a, b = Npre.get(k), Npost.get(k)
    rows.append(dict(id=f"N{j:02d}", key=k, sentence=sent, pre=a, post=b,
                     changed=(str(a) != str(b))))
nums = pd.DataFrame(rows)
# 表 2 の行も番号つきで
for view, st in [("pre", st_pre), ("post", st_post)]:
    pass
t2 = st_pre.merge(st_post, on="site", suffixes=("_pre", "_post"))
k = len(nums)
extra = []
for _, r in t2.iterrows():
    for c in ["windows", "days", "all_pm", "all_lo", "all_hi", "lift_pm", "lift_lo", "lift_hi", "lift_n", "quiet_n", "inside_pm", "energy_pm",
              "lift1_pm", "lift1_lo", "lift1_hi"]:
        k += 1
        extra.append(dict(id=f"N{k:02d}", key=f"t2_{r.site}_{c}", sentence=f"Table 1: {r.site} {c}", pre=r[f"{c}_pre"],
                          post=r[f"{c}_post"], changed=str(r[f"{c}_pre"]) != str(r[f"{c}_post"])))
nums = pd.concat([nums, pd.DataFrame(extra)], ignore_index=True)


def fmt(v):
    return round(v, 3) if isinstance(v, (float, np.floating)) else v


nums["pre"] = nums.pre.map(fmt)
nums["post"] = nums.post.map(fmt)
nums.to_csv(O / "m15_numbers.csv", index=False)
pd.concat([st_pre, st_post]).to_csv(O / "m15_site.csv", index=False)
pd.concat([rec_pre, rec_post]).to_csv(O / "m15_rec.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
say("# M15 recount (pre = before S, should match v3.5 / post = after S)")
say("T_match: the synthetic pool has no background window ids, so it cannot be re-matched → the threshold stays as matched before the screen")
say(nums[~nums.key.str.startswith("t2_")][["id", "sentence", "pre", "post"]].to_string(index=False))
say("# Table 1 (after S)\n" + st_post.round(2).to_string(index=False))

# 低い状態の窓（別の行）
lw = om0[om0.low_min > 0].copy()
lw["part"] = np.where(lw.low_min == 15, "full", "partial")
lrows = []
for p, g in lw.groupby("part"):
    m = m11[m11.widx.isin(g.widx)]
    ii = inmap0[inmap0.widx.isin(g.widx)]
    lrows.append(dict(part=p, windows=len(g), seed1_over=int(m.om.sum()), seed2_over=int(m.o1.sum()),
                      inside_windows=len(ii), inside_over=int(ii.om_in.sum()), inside_mean_s=float(ii.s.mean()) if len(ii) else np.nan,
                      flat_over=int(g.o_flat.sum()), perm_over=int(g.o_perm.sum()),
                      quiet=int((g.k == "quiet").sum()), lift=int((g.k == "lift").sum())))
lt = pd.DataFrame(lrows)
lt.to_csv(O / "m15_lowstate.csv", index=False)
say("# low-state windows (rec 2; seed1/2 = the model that never saw the recorder; inside = seen as background by final A, 1 seed, cnn2_mix; flat/perm = M9)\n" + lt.to_string(index=False))
say("# quiet crossings by recorder (after S)\n" + rec_post.to_string(index=False))
say("# lines re-applied (before → after)")
for k in ["line_i_rb_above", "line_ii_10fold", "line_iii_auc", "line_iii_top1_lt20", "line_iv_quiet_lt30", "ranked_sites"]:
    say(f"  {k}: {Npre[k]} → {Npost[k]}", "(side changed)" if str(Npre[k]) != str(Npost[k]) else "")
if not Npost["line_i_rb_above"]:
    say("STOP: the main statement (RB above the rest) does not hold after S → revise the plan")
(O / "m15_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
