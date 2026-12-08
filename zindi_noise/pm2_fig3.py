"""Draw the 12-panel example-window figure (no inference); input m6_cases/m6_obs/m3_windows, output fig3_cases12.png and .csv.
図 3 の 12 パネル版（方針 11-27 夜の 5「図 3」）。推論なし。
- 上 6 枚: m6_cases.csv の元の 6 窓（選び直さない）。
- 下 6 枚（後から足した）: 同じ選び方の前半（外で T_match を超えた窓の外の share の 10・50・90% 点）を rec 0 と rec 1 に各 3 枚。
- 各パネルの題: 日時・録音機・外の share・内の share（rec 0 は最終 A が見ていないので "not seen"）・エネルギーの線を超えたか・種類（lift ≥6 dB / weak / quiet <3 dB）。
出力: out/zindi_explore10/pressure2/fig3_cases12.png・fig3_cases12.csv
使い方: py -3 zindi_noise/pm2_fig3.py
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
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
B0, B1 = 10, 25
E_LINE = float(pd.read_csv(O / "m6c_line.csv").line_db.iloc[0])
T_IN = float(pd.read_csv(O / "m4_threshold.csv").set_index("model").loc["cnn2_mix", "T_match"])


def kind(i):
    return "lift" if i >= 6 else ("quiet" if i < 3 else "weak")


sa = np.load(W / "sa_windows.npz", allow_pickle=True)
X_all = sa["win"]
obs = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
win = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
ins = win[(win.model == "cnn2_mix") & (win.view == "in")][["rec", "t0", "s"]].rename(columns={"s": "s_in"})
obs = obs.merge(ins, on=["rec", "t0"], how="left", validate="one_to_one")

old = pd.read_csv(O / "m6_cases.csv")
rows = []
for k, r in old.iterrows():
    o = obs[obs.widx == r.widx].iloc[0]
    rows.append(dict(panel=k + 1, widx=int(r.widx), rec=int(r.rec), t0=o.t0, s=o.s, s_in=o.s_in, i=o.i,
                     why=r.why, added=False))
for rec in [0, 1]:
    ov = obs[(obs.rec == rec) & obs.om].sort_values("s", kind="mergesort").reset_index(drop=True)
    n = len(ov)
    for q in [0.1, 0.5, 0.9]:
        o = ov.iloc[min(int(round(q * (n - 1))), n - 1)]
        rows.append(dict(panel=len(rows) + 1, widx=int(o.widx), rec=rec, t0=o.t0, s=o.s, s_in=o.s_in, i=o.i,
                         why=f"out {int(q * 100)}%", added=True))
cs = pd.DataFrame(rows)
cs["kind"] = cs.i.map(kind)
cs["energy_over"] = cs.i > E_LINE
cs["in_over"] = cs.s_in > T_IN
cs.to_csv(O / "fig3_cases12.csv", index=False)

# 刷る大きさで作る（PDF の図の幅 141 mm＝5.55 in、字は 7pt 以上。11-28 深夜の 5）
FS = 7
plt.rcParams.update({"font.size": FS})
fig = plt.figure(figsize=(5.55, 5.4))  # rows 15% lower than v3.6 (policy 11-29 early morning 3 (0))
outer = fig.add_gridspec(4, 3, hspace=0.6, wspace=0.12, left=0.08, right=0.9, top=0.93, bottom=0.06)
exmax = 0
EXS = []
for r in cs.itertuples():
    X = X_all[r.widx].astype(np.float64)
    L = 10 * np.log10(np.nansum(10 ** (X[:, B0:B1] / 10), axis=1))
    EXS.append(L - np.nanquantile(L, 0.1))
    exmax = max(exmax, np.nanmax(EXS[-1]))
for j, r in enumerate(cs.itertuples()):
    row, col = divmod(j, 3)
    X = X_all[r.widx].astype(np.float64)
    rel = X - np.nanquantile(X, 0.1, axis=0, keepdims=True)
    sub = outer[row, col].subgridspec(2, 1, height_ratios=[3, 0.8], hspace=0.08)
    ax = fig.add_subplot(sub[0])
    q3 = (not r.added) and r.panel in (2, 3) and r.kind == "quiet"  # 11-28 方針 11-28 朝の 2: 静かな窓は 0〜3 dB
    im = ax.imshow(rel.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=3 if q3 else 12)
    if not q3:
        im12 = im
    ax.set_yticks([0, 10, 15, 20, 24])
    ax.set_yticklabels(["32", "316", "1k", "3.2k", "7.9k"] if col == 0 else [], fontsize=FS)
    ax.set_xticks([])
    ax.axhline(B0 - 0.5, color="w", lw=0.8, ls=":")
    sin = "not seen" if np.isnan(r.s_in) else f"{r.s_in:.3f}"
    # 11-28 方針 11-28 昼の 6: 題は 2 行（番号・録音機・日時／out・in と種類）。エネルギーの線は題から外す（下の棒と赤い破線）
    # パネル 2・3 は録音機の低い状態の窓（ふるい S で外れる）。題は "low state"（11-28 深夜の 5）
    kd = "low state, 0–3 dB" if q3 else r.kind
    ax.set_title(f"({r.panel}) rec {r.rec}, {pd.Timestamp(r.t0):%Y-%m-%d %H:%M}\n"
                 f"out {r.s:.3f} / in {sin}\n{kd}", fontsize=FS, linespacing=1.05, pad=2)
    bx = fig.add_subplot(sub[1])
    bx.bar(range(len(EXS[j])), EXS[j], color="tab:blue")
    bx.axhline(E_LINE, color="tab:red", lw=1, ls="--")
    bx.set_xlim(-0.5, len(EXS[j]) - 0.5)
    bx.set_ylim(0, exmax * 1.05)
    bx.tick_params(labelsize=FS)
    if col != 0:
        bx.set_yticklabels([])
    if col == 0:
        ax.set_ylabel("Hz", fontsize=FS, labelpad=1)
        bx.set_ylabel("dB", fontsize=FS, labelpad=1)
    if row == 3:
        bx.set_xlabel("minute", fontsize=FS, labelpad=1)
    else:
        bx.set_xticklabels([])
cb = fig.colorbar(im12, cax=fig.add_axes([0.92, 0.55, 0.015, 0.3]))
cb.set_label("dB above band 10th percentile", fontsize=FS)
cb.ax.tick_params(labelsize=FS)
fig.savefig(O / "fig3_cases12.png", dpi=300)
pd.set_option("display.width", 250)
print(f"E_LINE {E_LINE:.2f} dB, T_match(final A) {T_IN:.3f}")
print(cs.drop(columns=["widx"]).round(4).to_string(index=False))
