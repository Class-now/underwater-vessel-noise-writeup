"""M14: the window screen S (organiser QC flags and rule L low states, no inference); input acoustics parquet, output m14_*.
M14 ふるい（方針 11-28 夜の 1）。推論なし。元の 1 分ごとの行（data/.../acoustics/*.parquet）。
(a) sa_windows.py の良い分の決まりに qc_* が入っていないことを確かめる（ソースを読む）。
(b) rec 2 の低い状態の分（帯域和 316 Hz〜7.9 kHz < 52 dB、M12b の 7,972 分）と qc_25band_spread_ge6 の 2×2、c＝低い分のうち幅の印が偽の割合。
(c) 決まり L（録音機によらない）: 良い分の帯域和を 1 dB 刻みで数え、空の刻みが 3 つ以上つづく切れ目のうち、上の端が
    その録音機の帯域和の中央値より 20 dB 以上低いものを探す。いちばん上の切れ目より下の分が 30 分以上あれば低い状態。
    台ごとに切れ目の位置・分の数・最初と最後の日・つづきの回数（間の普段の分が 10 分以下ならつなぐ、M12b と同じ）・普段との帯ごとの差。
(d) 台ごとに、良い分のうち主催の 3 つの印がそれぞれ偽の割合。
(e) 窓ごとの印（sa_windows.npz の 73,755 窓）→ m14_window_flags.csv。ふるい S＝15 分のうち 1 分でも主催の印のどれかが偽か低い状態の窓を外す。
    局ごとに外れる窓の数を理由別に、v3.5 の超え 641（m6_obs.csv の om）を種類別（lift (i)≥6・weak・quiet (i)<3）に S の内と外で。
(f) rec 2 の低い状態のつづきの境と src_file の境、低い分だけに出る file_kind・ファイル名の型・sample_rate_hz・dur。
止める線: S が順位に入れる 5 局（窓 5,000 以上）のどれかの窓を 3 割を超えて外すなら STOP を出す。
出力: out/zindi_explore10/pressure2/m14_window_flags.csv・m14_rec.csv・m14_site.csv・m14_episodes.csv・m14_rec2_minutes.csv・m14_summary.txt
使い方: py -3 zindi_noise/pm2_m14_screen.py
"""
import re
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
QN = {"qc_25band_spread_ge6": "spread", "qc_duration_ge55": "duration", "qc_25band_finite": "finite"}
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


# (a)
src = (Path(__file__).parent / "sa_windows.py").read_text(encoding="utf-8")
good_line = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("good =")][0]
say("(a) good-minute rule in sa_windows.py:", good_line)
say("(a) uses the qc_ columns:", "qc_" in src)

sa = np.load(W / "sa_windows.npz", allow_pickle=True)
rec_names = [str(x) for x in sa["rec_names"]]
wrec, wt0 = sa["rec"], sa["t0"].astype(np.int64)
site_names = [str(x) for x in sa["site_names"]]
wsite = sa["site"]
nwin = len(wrec)


def episodes(t, low):
    """低い分のつづき（間の普段の分が 10 分以下ならつなぐ）。t は分の int。"""
    tl = t[low]
    if len(tl) == 0:
        return []
    cut = np.flatnonzero(np.diff(tl) > 11)
    st = np.r_[0, cut + 1]
    en = np.r_[cut, len(tl) - 1]
    return [(tl[a], tl[b], b - a + 1) for a, b in zip(st, en)]


def rule_L(bb):
    lo, hi = np.floor(bb.min()), np.ceil(bb.max())
    edges = np.arange(lo, hi + 1.0001, 1.0)
    h, _ = np.histogram(bb, bins=edges)
    med = np.median(bb)
    best = None  # いちばん上の切れ目の上の端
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
        return None, med, 0
    nlow = int((bb < best[0]).sum())
    return best, med, nlow


flag_qc = {q: np.zeros(nwin, np.int16) for q in QC}
flag_anyqc = np.zeros(nwin, np.int16)
flag_low = np.zeros(nwin, np.int16)
found = np.zeros(nwin, bool)
rec_rows = []
bad_rows = []
rec2_detail = None
for p in sorted(D.glob("*.parquet")):
    d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur", "src_file", "file_kind", "sample_rate_hz"] + QC + BC)
    for (site, rec), g in d.groupby(["site", "recorder"]):
        if rec not in rec_names:
            continue
        ri = rec_names.index(rec)
        g = g.sort_values("t")
        t = pd.to_datetime(g["t"]).dt.round("min").to_numpy().astype("datetime64[m]").astype(np.int64)
        x = g[BC].to_numpy(np.float64)
        good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (g["dur"].to_numpy() >= 50)
        g, t, x = g[good], t[good], x[good]
        qv = {q: g[q].to_numpy().astype(bool) for q in QC}
        bb = 10 * np.log10((10 ** (x[:, 10:] / 10)).sum(1))
        gap, med, nlow = rule_L(bb)
        low = (bb < gap[0]) if (gap is not None and nlow >= 30) else np.zeros(len(bb), bool)
        eps = episodes(t, low)
        row = dict(rec=ri, recorder=rec, site=site, good_min=len(t), bb_median=round(med, 1),
                   gap_lo=None if gap is None else gap[0], gap_hi=None if gap is None else gap[1], below_gap=nlow,
                   low_state=bool(low.any()), low_min=int(low.sum()), episodes=len(eps),
                   first=None if not eps else str(np.datetime64(int(eps[0][0]), "m")),
                   last=None if not eps else str(np.datetime64(int(eps[-1][1]), "m")))
        for q in QC:
            row[f"{QN[q]}_false_pct"] = round(100 * (~qv[q]).mean(), 3)
        if low.any():
            dif = np.median(x[low], 0) - np.median(x[~low & (t >= t[low].min() - 30 * 1440)], 0)
            row["band_diff_min"], row["band_diff_max"] = round(dif.min(), 1), round(dif.max(), 1)
            lw, nw = np.median(x[low], 0), np.median(x[~low & (t >= t[low].min() - 30 * 1440)], 0)
            row["shape_low"], row["shape_norm"] = round(lw[0] - lw[-1], 1), round(nw[0] - nw[-1], 1)
        rec_rows.append(row)
        # 窓
        if site not in site_names:
            continue
        wi = np.flatnonzero((wrec == ri) & (wsite == site_names.index(site)))
        pos = np.searchsorted(t, wt0[wi])
        okp = (pos + 14 < len(t))
        pos_c = np.minimum(pos, len(t) - 15)
        okp &= (t[pos_c] == wt0[wi]) & (t[pos_c + 14] == wt0[wi] + 14)
        idx = pos_c[:, None] + np.arange(15)[None, :]
        anyq = np.zeros(len(t), bool)
        for q in QC:
            flag_qc[q][wi] = (~qv[q])[idx].sum(1)
            anyq |= ~qv[q]
        flag_anyqc[wi] = anyq[idx].sum(1)
        bm = anyq | low
        bad_rows.append(pd.DataFrame(dict(rec=ri, site=site, t=t[bm], spread=~qv["qc_25band_spread_ge6"][bm],
                                          duration=~qv["qc_duration_ge55"][bm], finite=~qv["qc_25band_finite"][bm], low=low[bm])))
        flag_low[wi] = low[idx].sum(1)
        found[wi] = okp
        if ri == 2:
            rec2_detail = dict(t=t, low=low, bb=bb, qv=qv, src=g["src_file"].to_numpy(), kind=g["file_kind"].to_numpy(),
                               sr=g["sample_rate_hz"].to_numpy(), dur=g["dur"].to_numpy(), eps=eps)
    del d

pd.concat(bad_rows).to_csv(O / "m14_bad_minutes.csv", index=False)
say(f"windows whose minutes were all found in the original rows: {int(found.sum())}/{nwin}")
rr = pd.DataFrame(rec_rows).sort_values("rec")
rr.to_csv(O / "m14_rec.csv", index=False)
say("(c)(d) per recorder:")
say(rr.to_string(index=False))

# (b)
r2 = rec2_detail
low2, spr = r2["low"], r2["qv"]["qc_25band_spread_ge6"]
say(f"(c) rule L low minutes on rec 2: {int(low2.sum())} (M12b: 7,972); minutes with band sum < 52 dB: {int((r2['bb'] < 52).sum())}")
tab = pd.crosstab(pd.Series(low2, name="low"), pd.Series(spr, name="spread_ge6"))
say("(b) rec 2 good minutes, low state × qc_25band_spread_ge6:\n" + tab.to_string())
c = float((~spr[low2]).mean()) if low2.any() else float("nan")
say(f"(b) c = share of low minutes with the spread indicator false {c:.4f} ({int((~spr[low2]).sum())}/{int(low2.sum())}); false share in normal minutes {(~spr[~low2]).mean():.5f}")
if c >= 0.9:
    say("(b) line: 0.9 or more → the organisers' spread indicator flags these minutes; it was not applied when the windows were chosen")
elif c <= 0.1:
    say("(b) line: 0.1 or less → the organisers' indicators do not catch this state; the band-sum gap does")
else:
    say(f"(b) line: in between → catches only {100 * c:.0f}%")

# (f)
t2, src2 = r2["t"], r2["src"]
bounds = []
for a, b, n in r2["eps"]:
    ia, ib = np.searchsorted(t2, a), np.searchsorted(t2, b)
    if ia > 0:
        bounds.append(("start", str(np.datetime64(int(a), "m")), src2[ia - 1] != src2[ia]))
    if ib + 1 < len(t2):
        bounds.append(("end", str(np.datetime64(int(b), "m")), src2[ib] != src2[ib + 1]))
bd = pd.DataFrame(bounds, columns=["side", "t", "file_boundary"])
ep = pd.DataFrame([dict(start=str(np.datetime64(int(a), "m")), end=str(np.datetime64(int(b), "m")), minutes=n) for a, b, n in r2["eps"]])
ep.to_csv(O / "m14_episodes.csv", index=False)
bd.to_csv(O / "m14_bounds.csv", index=False)
fr = bd.file_boundary.mean()
say(f"(f) rec 2 low-state episodes: {len(ep)}; of {len(bd)} boundaries (those at the last minute not counted), aligned with a source-file boundary: {int(bd.file_boundary.sum())} ({fr:.3f})")
# 1 分ごとの切り替わりも
sw = np.flatnonzero(low2[1:] != low2[:-1])
swf = (src2[sw] != src2[sw + 1]).mean() if len(sw) else float("nan")
say(f"(f) for reference: of {len(sw)} switches between consecutive 1-minute rows, share at a source-file boundary {swf:.3f}")
if fr >= 0.9:
    say("(f) line: 90% or more → state switches align with the boundaries of the original export files")
elif fr < 0.1:
    say("(f) line: under 10% → the state switches in the middle of files")
else:
    say("(f) line: in between → numbers only")
tail = t2 >= t2[low2].min()
pat = np.array([re.sub(r"\d{8}", "D", s) for s in src2])
for nm, v in [("file_kind", r2["kind"]), ("file-name pattern", pat), ("sample_rate_hz", r2["sr"])]:
    a = pd.Series(v[low2]).value_counts().to_dict()
    b = pd.Series(v[tail & ~low2]).value_counts().to_dict()
    say(f"(f) {nm}: low minutes {a} / normal minutes in the same period {b}")
say(f"(f) dur: low minutes {pd.Series(r2['dur'][low2]).describe()[['mean', 'min', 'max']].round(2).to_dict()} / normal {pd.Series(r2['dur'][tail & ~low2]).describe()[['mean', 'min', 'max']].round(2).to_dict()}")
nfiles_low = len(set(src2[low2]))
nfiles_mixed = len(set(src2[low2]) & set(src2[tail & ~low2]))
say(f"(f) source files with low minutes: {nfiles_low}, of which also containing normal minutes: {nfiles_mixed}")
sel = (t2 >= np.datetime64("2024-05-14", "m").astype(np.int64)) & (t2 < np.datetime64("2024-05-26", "m").astype(np.int64))
pd.DataFrame(dict(t=t2[sel].astype("datetime64[m]"), bb=r2["bb"][sel].round(2), low=low2[sel], src_file=src2[sel])).to_csv(O / "m14_rec2_minutes.csv", index=False)

# (e)
m6 = pd.read_csv(O / "m6_obs.csv").sort_values("widx").reset_index(drop=True)
assert (m6.widx.to_numpy() == np.arange(nwin)).all()
fl = pd.DataFrame(dict(widx=np.arange(nwin), rec=wrec, site=m6.site, spread_bad=flag_qc["qc_25band_spread_ge6"],
                       duration_bad=flag_qc["qc_duration_ge55"], finite_bad=flag_qc["qc_25band_finite"],
                       qc_bad=flag_anyqc, low_min=flag_low))
fl["S"] = (fl.qc_bad == 0) & (fl.low_min == 0) & found
fl.to_csv(O / "m14_window_flags.csv", index=False)
m6["kind"] = np.where(m6.i >= 6, "lift", np.where(m6.i < 3, "quiet", "weak"))
m6["S"] = fl.S.to_numpy()
rows = []
for site, g in fl.groupby("site"):
    gm = m6[m6.site == site]
    r = dict(site=site, windows=len(g), kept=int(g.S.sum()), removed=int((~g.S).sum()),
             removed_pct=round(100 * (~g.S).mean(), 2), spread=int((g.spread_bad > 0).sum()),
             duration=int((g.duration_bad > 0).sum()), finite=int((g.finite_bad > 0).sum()), low=int((g.low_min > 0).sum()))
    for k in ["lift", "weak", "quiet"]:
        r[f"{k}_over_in_S"] = int((gm.om & (gm.kind == k) & gm.S).sum())
        r[f"{k}_over_out_S"] = int((gm.om & (gm.kind == k) & ~gm.S).sum())
    rows.append(r)
st = pd.DataFrame(rows)
tot = st.drop(columns="site").sum()
tot = tot.astype(object)
tot["site"] = "all"
tot["removed_pct"] = round(100 * tot.removed / tot.windows, 2)
st = pd.concat([st, tot.to_frame().T], ignore_index=True)
st.to_csv(O / "m14_site.csv", index=False)
say("(e) per station (removed = windows removed by S, reasons overlap; *_over_in_S = v3.5 crossings that remain after S):")
say(st.to_string(index=False))
say(f"(e) after S: {int(fl.S.sum())} windows (removed {int((~fl.S).sum())}). Of the 641 v3.5 crossings, remaining after S: {int((m6.om & m6.S).sum())}")
for k in ["lift", "weak", "quiet"]:
    say(f"   {k}: crossings {int((m6.om & (m6.kind == k)).sum())} → after S {int((m6.om & (m6.kind == k) & m6.S).sum())}")
w2 = fl[fl.rec == 2]
say(f"(e) rec 2: low in all 15 minutes {int((w2.low_min == 15).sum())} windows, partly low {int(((w2.low_min > 0) & (w2.low_min < 15)).sum())} windows")
oth = fl[(fl.rec != 2) & (fl.low_min > 0)]
say(f"(e) windows outside rec 2 containing low-state minutes: {len(oth)}")
ranked = st[(st.site != "all") & (st.windows.astype(int) >= 5000)]
say("ranked stations (5,000 windows or more):", list(ranked.site))
bad = ranked[ranked.removed_pct.astype(float) > 30]
if len(bad):
    say("STOP: stations where S removes more than 30% of the windows:", list(bad.site))
else:
    say("stop line: at all 5 stations S removes 30% of the windows or less →", dict(zip(ranked.site, ranked.removed_pct)))
kept_rank = st[(st.site != "all")][["site", "kept"]]
say("windows after S (below 5,000: not ranked):", dict(zip(kept_rank.site, kept_rank.kept)))
(O / "m14_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
