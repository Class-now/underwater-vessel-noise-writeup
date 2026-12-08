"""M6: model-free observables (lift above the window's 10th percentile) and example windows (no inference); output m6_*.
M6 実例と観測量（方針 11-26 夕の 1）。11-26。推論なし（sa_windows.npz の生の窓・m3_windows.csv・m4_threshold.csv・synE_raw）。
- 観測量（モデルを使わない）: 316 Hz〜7.9 kHz（帯 10〜24）の帯域和を分ごとに出し、窓の 10% 点からの超過（dB）。
  (i) 超過の最大、(ii) (i) の半分を超えている分の数。欠けた分（NaN）は除く。
- M6b: 学習の外の地図（M4 の outmap、各窓 1 回）で T_match を超えた窓と超えない窓の (i)(ii) の中央値、(i)(ii) で超えを当てる AUC、
  (i) の上位 1% のうち超えた割合。読みの線（AUC 0.8／0.65、上位 1% の 2 割）は方針に書いてあるとおりで、結果を見て動かさない。
- M6c: (i) の線＝合成の船だけの窓（kind 2、y 0.12〜0.18）の (i) の中央値。局ごとの ‰、船なしの合成窓（kind 0・1）の超え、
  モデルの地図（m4_site.csv の out・match_pm）との局の順位相関（8 局）。
- M6a: Richards Bay rec 1・2 から 6 窓（選び方は方針どおり固定、見て選び直さない）→ fig_m6_cases.png、m6_cases.csv。
出力: out/zindi_explore10/pressure2/m6_obs.csv（窓ごと）・m6b.csv・m6c_site.csv・m6c_line.csv・m6_cases.csv・fig_m6_cases.png
使い方: py -3 zindi_noise/pm2_m6_obs.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
P = ROOT / "out" / "zindi_explore10" / "pressure"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
B0, B1 = 10, 25  # 316.2〜7943.3 Hz


def obs(X):
    """X: (n, 分, 帯) の dB。帯域和の分ごとの超過の最大 (i) と、その半分を超える分の数 (ii)。"""
    X = X.astype(np.float64)
    L = 10 * np.log10(np.nansum(10 ** (X[:, :, B0:B1] / 10), axis=2))  # (n, 分)
    L[np.isnan(X[:, :, B0:B1]).any(axis=2)] = np.nan
    ex = L - np.nanquantile(L, 0.1, axis=1, keepdims=True)
    mx = np.nanmax(ex, axis=1)
    cnt = (ex > (mx / 2)[:, None]).sum(axis=1)
    return mx, cnt, ex


sa = np.load(W / "sa_windows.npz", allow_pickle=True)
wdf = pd.read_csv(P / "windows.csv", parse_dates=["t0", "day"])
assert len(wdf) == len(sa["rec"])
i_obs, ii_obs, EX = obs(sa["win"])
wdf["i"], wdf["ii"], wdf["widx"] = i_obs, ii_obs, np.arange(len(wdf))

T_match = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"].to_dict()
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
win = win.merge(wdf[["rec", "t0", "i", "ii", "widx"]], on=["rec", "t0"], how="left", validate="many_to_one")
assert win.widx.notna().all()
win["widx"] = win.widx.astype(int)
win["om"] = win.s > win.model.map(T_match)
outmap = win[(win.view == "out") & ~((win.model == "cnn2_mix") & (win.rec == 0))].copy()
assert outmap.widx.is_unique and len(outmap) == len(wdf), (len(outmap), len(wdf))
outmap.to_csv(O / "m6_obs.csv", index=False)

# M6b
rows = []
for lab, df in [("all", outmap)] + [(f"site {s}", g) for s, g in outmap.groupby("site")]:
    y = df.om.to_numpy()
    r = dict(group=lab, windows=len(df), n_over=int(y.sum()),
             i_med_over=float(np.median(df.i[y])) if y.any() else np.nan, i_med_not=float(np.median(df.i[~y])),
             ii_med_over=float(np.median(df.ii[y])) if y.any() else np.nan, ii_med_not=float(np.median(df.ii[~y])))
    if 0 < y.sum() < len(y):
        r["auc_i"] = roc_auc_score(y, df.i)
        r["auc_ii"] = roc_auc_score(y, df.ii)
    top = df.i >= np.quantile(df.i, 0.99)
    r["top1_n"], r["top1_over_frac"] = int(top.sum()), float(df.om[top].mean())
    rows.append(r)
m6b = pd.DataFrame(rows)
m6b.to_csv(O / "m6b.csv", index=False)
a = m6b.iloc[0]
read = []
if a.auc_i >= 0.8:
    read.append("AUC>=0.8: crossing windows carry an observable transient lift in the bands the model reads")
elif a.auc_i < 0.65:
    read.append("AUC<0.65: crossing windows cannot be told apart by an observable lift (weaken 'transient lifts')")
else:
    read.append("0.65<=AUC<0.8: numbers only")
if a.top1_over_frac < 0.2:
    read.append("crossing share in the top 1% below 20%: a lift alone does not cross the threshold; the spectrum decides")

# M6c
syn = np.load(W / "synE_raw.npz")
skind, sy = np.asarray(syn["kind"]), syn["y"]
band = (skind == 2) & (sy >= 0.12) & (sy <= 0.18)
si, _, _ = obs(syn["X"][band])
line = float(np.nanmedian(si))
idx0 = np.flatnonzero(np.isin(skind, [0, 1]))
idx0 = np.sort(np.random.default_rng(2).choice(idx0, 20000, replace=False))
s0, _, _ = obs(syn["X"][idx0])
k0 = skind[idx0]
lrow = dict(line_db=line, n_band=int(band.sum()), none_over=float(np.nanmean(s0[k0 == 0] > line)),
            decoy_over=float(np.nanmean(s0[k0 == 1] > line)), nonvessel_over=float(np.nanmean(s0 > line)),
            real_over_pm=1000 * float((outmap.i > line).mean()))
outmap["e"] = outmap.i > line
ms = pd.read_csv(O / "m4_site.csv")
ms = ms[ms.view == "out"].set_index("site")["match_pm"]
srows = []
for site, g in outmap.groupby("site"):
    srows.append(dict(site=site, windows=len(g), energy_pm=1000 * g.e.mean(), energy_n=int(g.e.sum()),
                      model_pm=float(ms[site]), both_n=int((g.e & g.om).sum())))
sc = pd.DataFrame(srows)
rho, pv = spearmanr(sc.energy_pm, sc.model_pm)
lrow.update(spearman_sites=float(rho), spearman_p=float(pv),
            energy_and_model_n=int((outmap.e & outmap.om).sum()), model_n=int(outmap.om.sum()),
            energy_n=int(outmap.e.sum()))
sc.to_csv(O / "m6c_site.csv", index=False)
pd.DataFrame([lrow]).to_csv(O / "m6c_line.csv", index=False)

# M6a: Richards Bay rec 1・2
ins = win[(win.model == "cnn2_mix") & win.rec.isin([1, 2])][["widx", "s"]].rename(columns={"s": "s_in"})
ins["om_in"] = ins.s_in > T_match["cnn2_mix"]
rb = outmap[outmap.rec.isin([1, 2])][["widx", "rec", "t0", "day", "s", "om", "i", "ii"]].merge(ins, on="widx")
ov = rb[rb.om].sort_values("s", kind="mergesort").reset_index(drop=True)
n = len(ov)
pick = []
for q, why in [(0.1, "out 10%"), (0.5, "out 50%"), (0.9, "out 90%")]:
    pick.append((ov.iloc[min(int(round(q * (n - 1))), n - 1)], why))
both = ov[ov.om_in]
if len(both):
    pick.append((both.sort_values("s_in", kind="mergesort").iloc[-1], "over in & out"))
else:
    pick.append((ov.iloc[int(round(0.25 * (n - 1)))], "out 25%"))
rng = np.random.default_rng(0)
for r0, _ in pick[:2]:
    cand = rb[(rb.rec == r0.rec) & (rb.day == r0.day) & ~rb.om]
    pick.append((cand.iloc[rng.integers(len(cand))], f"not over, same day as #{len(pick) - 3}"))
cases = pd.DataFrame([dict(**r.to_dict(), why=w) for r, w in pick])
cases.to_csv(O / "m6_cases.csv", index=False)

fig, axes = plt.subplots(2, 6, figsize=(20, 6.2), gridspec_kw=dict(height_ratios=[3, 1.2]))
for j, (r, w) in enumerate(pick):
    X = sa["win"][int(r.widx)].astype(np.float64)
    rel = X - np.nanquantile(X, 0.1, axis=0, keepdims=True)
    ax = axes[0, j]
    im = ax.imshow(rel.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=12)
    ax.set_yticks(range(0, 25, 3))
    ax.set_yticklabels([CENT[k] for k in range(0, 25, 3)], fontsize=7)
    ax.axhline(B0 - 0.5, color="w", lw=0.6, ls=":")
    ax.set_title(f"#{j + 1} {pd.Timestamp(r.t0):%Y-%m-%d %H:%M} rec {int(r.rec)}\nout {r.s:.3f} / in {r.s_in:.3f}\n({w})", fontsize=8)
    axes[1, j].bar(range(EX.shape[1]), EX[int(r.widx)], color="tab:blue")
    axes[1, j].set_xlim(-0.5, EX.shape[1] - 0.5)
    axes[1, j].set_ylim(0, max(6, np.nanmax(EX[[int(x.widx) for x, _ in pick]]) * 1.05))
    axes[1, j].set_xlabel("minute", fontsize=8)
axes[0, 0].set_ylabel("band (Hz), dB above band 10% point", fontsize=8)
axes[1, 0].set_ylabel("316 Hz-7.9 kHz\nexcess (dB)", fontsize=8)
fig.subplots_adjust(right=0.9, wspace=0.25)
fig.colorbar(im, cax=fig.add_axes([0.915, 0.42, 0.008, 0.45]), label="dB")
fig.savefig(O / "fig_m6_cases.png", dpi=150, bbox_inches="tight")

pd.set_option("display.width", 250)
print(m6b.round(3).to_string(index=False))
print("read:", read)
print(pd.DataFrame([lrow]).round(4).to_string(index=False))
print(sc.round(2).to_string(index=False))
print(cases.drop(columns=["widx"]).round(4).to_string(index=False))
