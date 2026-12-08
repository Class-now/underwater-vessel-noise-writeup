"""M13b: what the low-state windows respond to, by editing their profile (inference); input sa_windows and m6_obs, output m13b_*.
M13b 低い状態の窓は何に反応しているか（方針 11-28 夜の 3、M13 のやり直し）。推論だけ（数分、gate）。
- モデルは地図と同じ cnnloso_richards（1 シード目）、線は T_match。式は M13 と同じ（(a) そろった動きを消す、(b)(c) 帯ごとの中央値を相手の形に）。
- 低い状態の窓: rec 2 の 15 分とも低い状態（M14 決まり L）の 183 窓。
- 相手: rec 2 で S を通り、(i)<3 dB、超えない窓。2024-04-16〜05-15 から 05-16 に近い順に 182（100 未満なら 2023 年で埋める）。
- (c2) rec 0・rec 1 の同じ条件の窓（各 182、t0 順の先頭）に低い状態の形。
- 読みの線（方針 11-28 夜の 3）: (b) 1 割未満 →「普段の形に戻すと超えない」。(c) 5 割以上 →「何も動かない普段の窓も、この形にするだけで超える」、
  1 割未満 →「形だけでは超えない」、間は数字だけ。(c2) も (c) と同じ線。
出力: out/zindi_explore10/pressure2/m13b_probe.csv・m13b_summary.txt
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m13b_probe.py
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
    with torch.no_grad():
        xb = torch.from_numpy(prep(X.astype(np.float32)))
        s1, _ = m(xb)
        s2, _ = m(xb.flip(2))
    return np.clip(((s1 + s2) / 2).numpy().reshape(-1), 0, 1)


m = Net(32)
m.load_state_dict(torch.load(W / "cnnloso_richards_cnn.pt"))
m.eval()
T = float(pd.read_csv(O / "m4_threshold.csv").set_index("model").loc["cnnloso_richards", "T_match"])
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
om = om[om.model == "cnnloso_richards"].copy()
om["S"] = om.widx.map(fl.S)
om["low_min"] = om.widx.map(fl.low_min)
low = om[(om.rec == 2) & (om.low_min == 15)].sort_values("t0")
cond = om.S & (om.i < 3) & ~om.om
c2 = om[(om.rec == 2) & cond]
ref = c2[(c2.t0 >= "2024-04-16") & (c2.t0 < "2024-05-16")].sort_values("t0", ascending=False).head(182)
filled = 0
if len(ref) < 100:
    add = c2[c2.t0.dt.year == 2023].sort_values("t0").head(182 - len(ref))
    filled = len(add)
    ref = pd.concat([ref, add])
say(f"low-state windows {len(low)} (low in all 15 minutes, {low.t0.min()} to {low.t0.max()}), crossings {int(low.om.sum())}")
say(f"reference: rec 2, passes S, (i)<3 dB, no crossing; from 2024-04-16 to 05-15, nearest to 05-16 first, {len(ref) - filled} windows"
    f" ({ref.t0.min()} to {ref.t0.max()}), filled from 2023: {filled}")
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
Xl = sa["win"][low.widx.to_numpy()].astype(np.float64)
Xr = sa["win"][ref.widx.to_numpy()].astype(np.float64)
s_l, s_r = predict(m, Xl), predict(m, Xr)
assert np.allclose(s_l, low.s.to_numpy(), atol=1e-4), np.abs(s_l - low.s.to_numpy()).max()
assert np.allclose(s_r, ref.s.to_numpy(), atol=1e-4)


def common_off(X):
    mm = X.mean(axis=2, keepdims=True)
    return X - (mm - X.mean(axis=(1, 2), keepdims=True))


def to_shape(X, target):
    return X + (target - np.median(X, axis=1))[:, None, :]


med_l = np.median(np.median(Xl, axis=1), axis=0)
med_r = np.median(np.median(Xr, axis=1), axis=0)
res = {
    "orig_low": s_l > T,
    "orig_ref": s_r > T,
    "a_low_common_removed": predict(m, common_off(Xl)) > T,
    "b_low_shape_to_ref": predict(m, to_shape(Xl, med_r)) > T,
    "c_ref_shape_to_low": predict(m, to_shape(Xr, med_l)) > T,
}
for r_ in [0, 1]:
    g = om[(om.rec == r_) & cond].sort_values("t0").head(182)
    Xg = sa["win"][g.widx.to_numpy()].astype(np.float64)
    res[f"orig_rec{r_}"] = predict(m, Xg) > T
    res[f"c2_rec{r_}_shape_to_low"] = predict(m, to_shape(Xg, med_l)) > T
    say(f"(c2) rec {r_}: {len(g)} windows ({g.t0.min()} to {g.t0.max()}), median shape "
        f"{np.median(np.median(Xg, axis=1)[:, 0] - np.median(Xg, axis=1)[:, -1]):.1f} dB")
tab = pd.DataFrame([dict(probe=k, windows=len(v), over=int(v.sum()), share=float(v.mean())) for k, v in res.items()])
tab.to_csv(O / "m13b_probe.csv", index=False)
say(tab.round(3).to_string(index=False))
shp_r = np.median(np.median(Xr, axis=1)[:, 0] - np.median(Xr, axis=1)[:, -1])
say("band shape (31.6 Hz − 7.9 kHz): low state %.1f dB, reference (median of per-band medians) %.1f dB, reference median per window %.1f dB" % (med_l[0] - med_l[-1], med_r[0] - med_r[-1], shp_r))
b, c = res["b_low_shape_to_ref"].mean(), res["c_ref_shape_to_low"].mean()
say("reading line (b):", "under 10% → given back the normal shape, they no longer cross" if b < 0.1 else f"in between → numbers only ({b:.3f})")


def cline(v):
    return "50% or more → ordinary windows where nothing moves also cross, just by being given this shape" if v >= 0.5 else (
        "under 10% → the shape alone does not make them cross" if v < 0.1 else f"in between → numbers only ({v:.3f})")


say("reading line (c):", cline(c))
for r_ in [0, 1]:
    say(f"reading line (c2) rec {r_}:", cline(res[f"c2_rec{r_}_shape_to_low"].mean()))
(O / "m13b_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
