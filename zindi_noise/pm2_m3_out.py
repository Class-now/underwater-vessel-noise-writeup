"""M3: map all 11 recorders with models that never saw them in training (inference); input sa_windows/synE_raw, output m3_*.
M3 分岐 A: 11 台すべてを「その録音機を学習で見ていないモデル」で読む地図（方針 11-25 昼の 3）。11-26。推論だけ（gate で流す）。
- 録音機 → 見ていないモデル: 0,1,2→cnnloso_richards / 3,4,9→cnnloso_dbs / 5,6,10→cnnloso_scs / 7→cnnloso_stfrancis / 8→cnn2_mix（0,8 を見ていない）。
- しきい値は各モデルで pm2_m2_loso.py と同じ作り: synE_raw のうち、そのモデルが見ていない録音機を背景にした船なし窓（kind 0,1）
  最大 20,000 の 99% 点（誤警報 1%）。地図の値を見て動かさない。
- 対照（学習内）: cnn2_mix（1 シード）で全 73,755 窓を読む。録音機 0,8 以外は学習で見た窓。シード数の差を混ぜないため、学習の外の 1 シードと並べる。
出力: out/zindi_explore10/pressure2/m3_rec.csv（録音機×{外,内}）・m3_site.csv（局×{外,内}）・m3_hour.csv・m3_windows.csv・m3_threshold.csv
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m3_out.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
P = ROOT / "out" / "zindi_explore10" / "pressure"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
FA = 0.01


def predict(m, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096]))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            out.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.clip(np.concatenate(out), 0, 1)


def load(name):
    m = Net(32)
    m.load_state_dict(torch.load(W / f"{name}_cnn.pt"))
    m.eval()
    return m


syn = np.load(W / "synE_raw.npz")
srec, skind = syn["rec"], np.asarray(syn["kind"])
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
wdf = pd.read_csv(P / "windows.csv", parse_dates=["t0", "day"])
assert len(wdf) == len(sa["rec"])
wrec = wdf.rec.to_numpy()
seen_val = sorted(map(int, np.random.default_rng(42).choice(int(srec.max()) + 1, size=2, replace=False)))
assert seen_val == [0, 8], seen_val

MODELS = {  # モデル: 学習で見ていない録音機
    "cnnloso_richards": [0, 1, 2],
    "cnnloso_dbs": [3, 4, 9],
    "cnnloso_scs": [5, 6, 10],
    "cnnloso_stfrancis": [7],
    "cnn2_mix": seen_val,
}
OUT_OF = {0: "cnnloso_richards", 1: "cnnloso_richards", 2: "cnnloso_richards", 3: "cnnloso_dbs", 4: "cnnloso_dbs",
          9: "cnnloso_dbs", 5: "cnnloso_scs", 6: "cnnloso_scs", 10: "cnnloso_scs", 7: "cnnloso_stfrancis", 8: "cnn2_mix"}

thr, parts = {}, []
for name, unseen in MODELS.items():
    m = load(name)
    idx = np.flatnonzero(np.isin(srec, unseen) & np.isin(skind, [0, 1]))
    idx = np.sort(np.random.default_rng(2).choice(idx, min(20000, len(idx)), replace=False))
    thr[name] = float(np.quantile(predict(m, syn["X"][idx].astype(np.float32)), 1 - FA))
    print(f"threshold {name} unseen={unseen} n={len(idx)} T={thr[name]:.4f}", flush=True)
    recs_out = [r for r, mm in OUT_OF.items() if mm == name]
    sel = np.flatnonzero(np.isin(wrec, recs_out)) if name != "cnn2_mix" else np.arange(len(wdf))
    s = predict(m, sa["win"][sel].astype(np.float32))
    g = wdf.iloc[sel][["site", "rec", "t0", "day", "hour", "share"]].copy()
    g["s"], g["o"], g["model"] = s, s > thr[name], name
    g["held_in_model"] = g.rec.isin(unseen)
    parts.append(g)
    print("done", name, len(sel), flush=True)
    del m

win = pd.concat(parts, ignore_index=True)
# 外: その録音機を見ていないモデルの読み（rec 0,8 は cnn2_mix）。内: cnn2_mix が学習で見た録音機の読み。
win["view"] = np.where(win.held_in_model, "out", "in")
win = win[(win.model != "cnn2_mix") | (win.rec.isin([0, 8])) | (win.view == "in")]
win = pd.concat([win[win.model != "cnn2_mix"], win[(win.model == "cnn2_mix")]], ignore_index=True)
# cnn2_mix の rec 0,8 は「外」として地図に入れ、richards の rec 0 とも並べる（同じ録音機の外どうし）
rng = np.random.default_rng(0)


def summ(gg):
    days = gg.day.unique()
    by = {k: v.o.to_numpy() for k, v in gg.groupby("day")}
    bs = [np.concatenate([by[k] for k in rng.choice(days, len(days))]).mean() for _ in range(500)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    hr = gg.groupby("hour").o.mean()
    n_o = int(gg.o.sum())
    return dict(windows=len(gg), days=len(days), first=str(gg.day.min().date()), last=str(gg.day.max().date()),
                permille=1000 * gg.o.mean(), lo=lo, hi=hi, n_over=n_o, peak_hour=int(hr.idxmax()) if n_o else -1,
                peak_permille=1000 * hr.max(), mean_s=float(gg.s.mean()))


rows, srows, hrows = [], [], []
for (model, view, site, rec), gg in win.groupby(["model", "view", "site", "rec"]):
    rows.append(dict(model=model, view=view, site=site, rec=rec, T=thr[model], **summ(gg)))
    for h, v in gg.groupby("hour").o.mean().items():
        hrows.append(dict(model=model, view=view, site=site, rec=rec, hour=h, permille=1000 * v))
# 局の地図: 外＝各録音機を見ていないモデル（rec 0 は cnnloso_richards、rec 8 は cnn2_mix）、内＝cnn2_mix の見た録音機
outmap = win[(win.view == "out") & ~((win.model == "cnn2_mix") & (win.rec == 0))]
inmap = win[(win.model == "cnn2_mix") & (win.view == "in")]
for view, df in [("out", outmap), ("in_cnn2", inmap)]:
    for site, gg in df.groupby("site"):
        srows.append(dict(view=view, site=site, recs=",".join(map(str, sorted(gg.rec.unique()))), **summ(gg)))

O.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(O / "m3_rec.csv", index=False)
pd.DataFrame(srows).to_csv(O / "m3_site.csv", index=False)
pd.DataFrame(hrows).to_csv(O / "m3_hour.csv", index=False)
win.to_csv(O / "m3_windows.csv", index=False)
pd.DataFrame([dict(model=k, unseen=str(MODELS[k]), T=v) for k, v in thr.items()]).to_csv(O / "m3_threshold.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(srows).round(3).to_string(index=False))
