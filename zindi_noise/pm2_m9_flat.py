"""M9: re-read windows flattened or shuffled in time with the same models (inference); input m6_obs/sa_windows, output m9_*.
M9（方針 11-27 夜の 3）: 実窓を時間でならして読み直す対照。推論だけ（gate で流す）。
- 73,755 窓（m6_obs.csv＝学習の外の地図、各窓をその録音機を見ていないモデルで 1 回）それぞれを
  flat: 帯域ごとの時間平均（線形エネルギー、欠けた分は除いて平均）を全部の分に置いた窓（欠けの印＝NaN はそのまま）
  perm: 分の並べ替え（rng 0 で窓ごとに 1 つの並べ替え、1 回。全帯域を同じ順に動かす）
  に替え、同じモデルで読み、T_match（m4_threshold.csv）で数える。元の窓も読み直して m6_obs の s と一致するかを確かめる。
- 種類は M7 と同じ（(i)≥6 dB＝lift・<3＝quiet・間＝weak）。表: 種類ごとに、元の超えのうちならした後も超える割合。
- 読みの線（方針に先に書いたもの）: quiet の残り ≥70% → 「これらの窓でモデルが読むのは動かないスペクトルの形」、
  lift の残り <30% → lift は「一時的な持ち上がり」と書いてよい、lift も ≥70% → 定義から transient を外す。どれでもなければ数字だけ。
出力: out/zindi_explore10/pressure2/m9_windows.csv・m9_kind.csv・m9_site.csv・m9_summary.txt
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m9_flat.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


def predict(m, X):
    res = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096]))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            res.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.clip(np.concatenate(res), 0, 1)


def load(name):
    m = Net(32)
    m.load_state_dict(torch.load(W / f"{name}_cnn.pt"))
    m.eval()
    return m


def flat(X):
    X = X.astype(np.float64)
    nan = np.isnan(X)
    e = np.where(nan, np.nan, 10 ** (X / 10))
    mu = 10 * np.log10(np.nanmean(e, axis=1, keepdims=True))
    Y = np.broadcast_to(mu, X.shape).copy()
    Y[nan] = np.nan
    return Y.astype(np.float32)


def perm(X, rng):
    idx = np.argsort(rng.random((len(X), X.shape[1])), axis=1)
    return np.take_along_axis(X, idx[:, :, None], axis=1)


om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
T = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"].to_dict()
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
WIN = sa["win"]
om["k"] = np.where(om.i >= 6, "lift", np.where(om.i < 3, "quiet", "weak"))
om["s_re"] = np.nan
om["s_flat"] = np.nan
om["s_perm"] = np.nan
rng = np.random.default_rng(0)
for name in sorted(om.model.unique()):
    sel = om.index[om.model == name].to_numpy()
    X = WIN[om.widx.to_numpy()[sel]].astype(np.float32)
    m = load(name)
    om.loc[sel, "s_re"] = predict(m, X)
    om.loc[sel, "s_flat"] = predict(m, flat(X))
    om.loc[sel, "s_perm"] = predict(m, perm(X, rng))
    say("done", name, len(sel), f"T_match={T[name]:.4f}")
    del m

dmax = float(np.abs(om.s_re - om.s).max())
say(f"max difference between re-reading the original windows and s in m6_obs {dmax:.2e}")
Tm = om.model.map(T)
om["o_re"] = om.s_re > Tm
om["o_flat"] = om.s_flat > Tm
om["o_perm"] = om.s_perm > Tm
say(f"crossing agreement (re-read vs om in m6_obs): {int((om.o_re == om.om).sum())}/{len(om)}")

RB2_CL = (om.rec == 2) & (om.day >= "2024-05-16") & (om.k == "quiet")
rows = []
groups = [("all", om.index == om.index)] + [(k, om.k == k) for k in ["lift", "weak", "quiet"]] + [
    ("quiet RB rec2 2024-05-16..25", RB2_CL), ("quiet other", (om.k == "quiet") & ~RB2_CL)]
for g, msk in groups:
    gg = om[msk]
    ov = gg[gg.om]
    rows.append(dict(group=g, windows=len(gg), over=len(ov),
                     flat_kept=int(ov.o_flat.sum()), flat_kept_pct=100 * ov.o_flat.mean() if len(ov) else np.nan,
                     perm_kept=int(ov.o_perm.sum()), perm_kept_pct=100 * ov.o_perm.mean() if len(ov) else np.nan,
                     flat_new=int((~gg.om & gg.o_flat).sum()), perm_new=int((~gg.om & gg.o_perm).sum()),
                     flat_permille=1000 * gg.o_flat.mean(), perm_permille=1000 * gg.o_perm.mean(),
                     orig_permille=1000 * gg.om.mean(),
                     med_s_over=float(ov.s.median()) if len(ov) else np.nan,
                     med_sflat_over=float(ov.s_flat.median()) if len(ov) else np.nan))
kind = pd.DataFrame(rows)
srows = []
for (site, k), gg in om.groupby(["site", "k"]):
    ov = gg[gg.om]
    srows.append(dict(site=site, k=k, windows=len(gg), over=len(ov), flat_kept=int(ov.o_flat.sum()),
                      perm_kept=int(ov.o_perm.sum()), flat_over=int(gg.o_flat.sum()), perm_over=int(gg.o_perm.sum())))
site = pd.DataFrame(srows)

pd.set_option("display.width", 250)
say(kind.round(2).to_string(index=False))
say(site.to_string(index=False))
q = kind.set_index("group")
qk, lk = q.loc["quiet", "flat_kept_pct"], q.loc["lift", "flat_kept_pct"]
say(f"reading thresholds: quiet kept {qk:.1f}% (>=70: static shape), lift kept {lk:.1f}% (<30: transient, >=70: drop 'transient')")
verdict = []
if qk >= 70:
    verdict.append("quiet: write that the model reads a static spectral shape (split the definition in 2)")
if lk < 30:
    verdict.append("lift: may be described as a transient lift")
if lk >= 70:
    verdict.append("lift is kept too: drop 'transient' from the definition; end Section 6 with 'in the synthetic pool' and qualify reading 5 with 'for seen recorders'")
say("verdict: " + (" / ".join(verdict) if verdict else "no threshold met → numbers only"))

om[["widx", "site", "rec", "t0", "model", "k", "s", "s_re", "s_flat", "s_perm", "om", "o_flat", "o_perm"]].to_csv(
    O / "m9_windows.csv", index=False)
kind.to_csv(O / "m9_kind.csv", index=False)
site.to_csv(O / "m9_site.csv", index=False)
(O / "m9_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
