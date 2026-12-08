"""M4: per-model threshold T_match that detects half of an added 0.15 vessel (inference); input synE_raw/m3_windows, output m4_*.
M4 感度をそろえた数え直し（方針 11-26 朝の 1）。11-26。推論だけ（gate で流す）。
- 各モデル（M3 と同じ 5 本）で、synE_raw のうちそのモデルが見ていない録音機を背景にした窓を全部読み、
  予測を out/zindi_explore10/pressure2/m4_syn_preds_<モデル>.npz に保存する。
- T_match: そのモデルが、足した船（船だけの窓 kind 2、y＝0.15）を半分検出する線。8.1 の見える限界と同じ
  当てはめ（検出を log10 y のロジスティック、C=1e4）を線について二分探索し、y50＝0.15 になる線を取る。
  y＝0.15 は方針で先に決めた値（最終 A の見える限界 0.14 の丸め）で、地図を見て動かさない。
  比べに y 0.12〜0.18 の船だけの窓の予測の中央値（T_med）も出し、2 割以上食い違えば disagree に印。
- m3_windows.csv の s を T_match で数え直す（推論なし）: 録音機・局ごとの ‰、日のブートストラップ 90% 区間。
  学習内は cnn2_mix（最終 A の 1 シード）の T_match。T_1%（M3 のしきい値）の列も残す。
- 各モデルの T_match と T_1% での、船なしの合成窓の超え（kind 0・1 別）と船ありの検出（kind 2・3 別）。
出力: out/zindi_explore10/pressure2/m4_threshold.csv・m4_rec.csv・m4_site.csv・m4_inout.csv・m4_syn_preds_*.npz
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m4_match.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
Y_TARGET = 0.15


def predict(m, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096].astype(np.float32)))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            out.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.clip(np.concatenate(out), 0, 1)


def load(name):
    m = Net(32)
    m.load_state_dict(torch.load(W / f"{name}_cnn.pt"))
    m.eval()
    return m


MODELS = {"cnnloso_richards": [0, 1, 2], "cnnloso_dbs": [3, 4, 9], "cnnloso_scs": [5, 6, 10],
          "cnnloso_stfrancis": [7], "cnn2_mix": [0, 8]}
t1 = pd.read_csv(O / "m3_threshold.csv").set_index("model")["T"].to_dict()

syn = np.load(W / "synE_raw.npz")
srec, skind, sy = syn["rec"], np.asarray(syn["kind"]), syn["y"]
SX = syn["X"]


def y50_at(T, ly, s):
    d = (s > T).astype(int)
    if d.min() == d.max():
        return np.inf if d.max() == 0 else 0.0
    lr = LogisticRegression(C=1e4).fit(ly.reshape(-1, 1), d)
    a, b = lr.intercept_[0], lr.coef_[0, 0]
    return 10 ** (-a / b) if b > 0 else np.nan


trows = []
T_match = {}
for name, unseen in MODELS.items():
    f = O / f"m4_syn_preds_{name}.npz"
    idx = np.flatnonzero(np.isin(srec, unseen))
    if f.exists():
        s = np.load(f)["s"]
        assert len(s) == len(idx)
    else:
        m = load(name)
        s = predict(m, SX[idx])
        np.savez_compressed(f, idx=idx, s=s, rec=srec[idx], kind=skind[idx], y=sy[idx])
        del m
    k, yy = skind[idx], sy[idx]
    v = (k == 2) & (yy > 0)
    ly, sv = np.log10(yy[v]), s[v]
    lo, hi = 1e-4, 0.999
    for _ in range(40):  # y50 は線について単調に増える
        mid = np.sqrt(lo * hi)
        if y50_at(mid, ly, sv) < Y_TARGET:
            lo = mid
        else:
            hi = mid
    T = float(np.sqrt(lo * hi))
    T_match[name] = T
    band = v & (yy >= 0.12) & (yy <= 0.18)
    T_med = float(np.median(s[band]))
    row = dict(model=name, unseen=str(unseen), n_syn=len(idx), n_vessel_only=int(v.sum()), T_match=T,
               y50_check=y50_at(T, ly, sv), T_med=T_med, n_band=int(band.sum()),
               disagree=abs(T_med - T) / T > 0.2, T_1pct=t1[name])
    for lab, TT in [("match", T), ("1pct", t1[name])]:
        for kk, kl in [(0, "none"), (1, "decoy"), (2, "vessel"), (3, "both")]:
            mk = k == kk
            row[f"{kl}_{lab}"] = float((s[mk] > TT).mean())
    trows.append(row)
    print({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in row.items()}, flush=True)
th = pd.DataFrame(trows)
th.to_csv(O / "m4_threshold.csv", index=False)

# 地図の窓の数え直し（m3_windows.csv、推論なし）
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
win["Tm"] = win.model.map(T_match)
win["T1"] = win.model.map(t1)
win["om"] = win.s > win.Tm
win["o1"] = win.s > win.T1
rng = np.random.default_rng(0)


def summ(gg, col):
    days = gg.day.unique()
    by = {kk: vv[col].to_numpy() for kk, vv in gg.groupby("day")}
    bs = [np.concatenate([by[kk] for kk in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), lo, hi, int(gg[col].sum())


outmap = win[(win.view == "out") & ~((win.model == "cnn2_mix") & (win.rec == 0))]
inmap = win[(win.model == "cnn2_mix") & (win.view == "in")]
rrows, srows = [], []
for (model, view, site, rec), gg in win.groupby(["model", "view", "site", "rec"]):
    pm, lo, hi, n = summ(gg, "om")
    p1, l1, h1, n1 = summ(gg, "o1")
    rrows.append(dict(model=model, view=view, site=site, rec=rec, windows=len(gg), days=gg.day.nunique(),
                      T_match=T_match[model], match_pm=pm, match_lo=lo, match_hi=hi, match_n=n,
                      T_1pct=t1[model], p1_pm=p1, p1_lo=l1, p1_hi=h1, p1_n=n1))
for view, df in [("out", outmap), ("in_cnn2", inmap)]:
    for site, gg in df.groupby("site"):
        pm, lo, hi, n = summ(gg, "om")
        p1, l1, h1, n1 = summ(gg, "o1")
        srows.append(dict(view=view, site=site, recs=",".join(map(str, sorted(gg.rec.unique()))), windows=len(gg),
                          days=gg.day.nunique(), match_pm=pm, match_lo=lo, match_hi=hi, match_n=n,
                          p1_pm=p1, p1_lo=l1, p1_hi=h1, p1_n=n1,
                          T_1pct_models=",".join(sorted(gg.model.unique()))))
# 学習の内と外: 同じ窓（cnn2_mix が学習で見た録音機の窓）
same = outmap[outmap.rec.isin(inmap.rec.unique())]
io = dict(windows_in=len(inmap), windows_out=len(same),
          in_match=int(inmap.om.sum()), out_match=int(same.om.sum()),
          in_1pct=int(inmap.o1.sum()), out_1pct=int(same.o1.sum()),
          in_mean_s=float(inmap.s.mean()), out_mean_s=float(same.s.mean()))
io["ratio_match"] = io["out_match"] / max(io["in_match"], 1)
io["ratio_1pct"] = io["out_1pct"] / max(io["in_1pct"], 1)
pd.DataFrame([io]).to_csv(O / "m4_inout.csv", index=False)
pd.DataFrame(rrows).to_csv(O / "m4_rec.csv", index=False)
pd.DataFrame(srows).to_csv(O / "m4_site.csv", index=False)
pd.set_option("display.width", 250)
print(th.round(4).to_string(index=False))
print(pd.DataFrame(rrows).round(3).to_string(index=False))
print(pd.DataFrame(srows).round(3).to_string(index=False))
print(io)
