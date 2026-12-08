"""M16: does the reading of windows with no lift follow the band shape (no inference); input m6_obs/sa_windows, output m16_*.
M16 何も動かない窓の読みは帯の形で変わるか（方針 11-28 夜の 6）。推論なし。
S を通り (i)<3 dB の窓で、録音機ごと（窓 500 以上の台だけ。録音機×局の組で数える）に「形（31.6 Hz − 7.9 kHz、窓の帯ごとの中央値）」と
外の share（m6_obs の s）の順位相関。線: 台の中央値が −0.3 以下で 8 割以上の台で負 →「何も動かなくても、形が平らなほど高く読む」、
中央値の絶対値が 0.1 未満 →「普段の形の範囲では関係は見えない」、間は数字だけ。順位に入れる局の形の中央値も出す（全窓・S の後）。
出力: out/zindi_explore10/pressure2/m16_rec.csv・m16_site.csv・m16_summary.txt
使い方: py -3 zindi_noise/pm2_m16_shape.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om = pd.read_csv(O / "m6_obs.csv").sort_values("widx").reset_index(drop=True)
om["S"] = om.widx.map(fl.S)
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
med = np.median(sa["win"][om.widx.to_numpy()].astype(np.float64), axis=1)
om["shape"] = med[:, 0] - med[:, -1]
q = om[om.S & (om.i < 3)]
rows = []
for (site, rec), g in q.groupby(["site", "rec"]):
    if len(g) < 500:
        continue
    rho, p = spearmanr(g["shape"], g.s)
    rows.append(dict(site=site, rec=rec, windows=len(g), shape_median=float(g["shape"].median()), rho=float(rho), p=float(p)))
rt = pd.DataFrame(rows)
rt.to_csv(O / "m16_rec.csv", index=False)
say("# M16 windows passing S with (i)<3 dB: rank correlation of shape and share by recorder (500 windows or more)\n" + rt.round(3).to_string(index=False))
mr, neg = rt.rho.median(), (rt.rho < 0).mean()
say(f"median over recorders {mr:.3f}, share of recorders negative {neg:.2f} ({int((rt.rho < 0).sum())}/{len(rt)})")
if mr <= -0.3 and neg >= 0.8:
    say("line → even with nothing moving, the flatter the shape, the higher the reading")
elif abs(mr) < 0.1:
    say("line → no relation visible within the range of normal shapes")
else:
    say("line → in between, numbers only")
st = om[om.S].groupby("site")["shape"].median().rename("shape_median_S").to_frame()
st["shape_median_quiet_S"] = q.groupby("site")["shape"].median()
st.to_csv(O / "m16_site.csv")
say("# median shape by station (after S, all windows and (i)<3 dB)\n" + st.round(1).to_string())
(O / "m16_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
