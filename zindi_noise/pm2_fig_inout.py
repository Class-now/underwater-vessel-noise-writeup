"""Draw the station map and the inside/outside-training bars (no inference); input m15_site/m3_windows/m6_obs, output fig_inout.png.
8 節の図（方針 11-26 朝の 3 の ④）。11-26。推論なし。
11-28（方針 11-28 昼の 6）: 綴りを Saldanha Bay に（元データ・stations.csv の key は Saldhana のまま、表示だけ直す）。
左: 地図、色は学習の外の持ち上がりつきの率（M7 の lift_pm、‰）。順位に入れない 3 局（5,000 窓未満）は灰色の縁・灰色の字で ‰ を書かず
「(not ranked)」だけ。ラベルは引き出し線で重ならない位置（西の 3 局は左に縦、St Francis は下、St Croix・Bird Island は上）。
右: 持ち上がりつきの学習の内（最終 A の 1 シード、cnn2_mix）と外。上から順位に入れる 5 局を外の大きい順、区切り線、下に順位に入れない 3 局を灰色。
内の持ち上がりつきは m3_windows.csv（cnn2_mix・in）の s > T_match(cnn2_mix) かつ m6_obs.csv の (i) ≥ 6 dB を局別に数える（推論なし）。
0 は 0.05 に描く。外が 0 の局（Bird Island）は点だけ。
出力: out/zindi_explore10/pressure2/fig_inout.png
使い方: python -u zindi_noise/pm2_fig_inout.py
11-28 夜（方針 11-28 夜の 5）: M14 のふるい S の後の数で描く（m15_site.csv の view S、内の窓も S を通るものだけ）。
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent
P = R / "out" / "zindi_explore10" / "pressure"
O = R / "out" / "zindi_explore10" / "pressure2"
st = pd.read_csv(P / "site_summary.csv")[["site", "latitude_candidate", "longitude_candidate", "key"]].set_index("site")
m7 = pd.read_csv(O / "m15_site.csv")
m7 = m7[m7.view == "S"].set_index("site")
SOK = pd.read_csv(O / "m14_window_flags.csv").set_index("widx").S
m = m7.join(st, how="left")
assert m.key.notna().all()
NAME = lambda k: k.replace("Saldhana", "Saldanha").replace("_", " ")  # noqa: E731
UNRANKED = {"St_Francis", "Fish_Hoek", "Sea_Point"}

# 内の持ち上がりつき（局別）
Tm = pd.read_csv(O / "m4_threshold.csv").set_index("model")["T_match"].to_dict()
w = pd.read_csv(O / "m3_windows.csv", usecols=["site", "rec", "t0", "s", "model", "view"])
inn = w[(w.model == "cnn2_mix") & (w.view == "in")].copy()
ob = pd.read_csv(O / "m6_obs.csv", usecols=["rec", "t0", "i", "widx"])
inn = inn.merge(ob, on=["rec", "t0"], how="left", validate="one_to_one")
assert inn.i.notna().all()
inn = inn[inn.widx.map(SOK)]
inn["lift_in"] = (inn.s > Tm["cnn2_mix"]) & (inn.i >= 6)
ins = inn.groupby("site").agg(n=("lift_in", "size"), k=("lift_in", "sum"))
ins["pm"] = 1000 * ins.k / ins.n
assert int(ins.k.sum()) == 9, int(ins.k.sum())  # m7_inout.csv の lift の in_over
print(m[["key", "windows", "lift_pm", "lift_lo", "lift_hi", "lift_n"]].join(ins), flush=True)

# 刷る大きさで作る（PDF の図の幅 141 mm＝5.55 in、字は 7pt 以上。方針 11-28 深夜の 5）
plt.rcParams.update({"font.size": 7})
FS = 7
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.55, 3.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1]})
# ラベルの置き場所（ラベルの位置＝経度・緯度の作業座標、寄せ方）。近い 3 局ずつの 2 群は引き出し線で上下に広げる
OFF = {"Saldhana_Bay": (15.5, -31.3, "right"), "Sea_Point": (15.0, -32.9, "right"), "Fish_Hoek": (15.0, -34.7, "right"),
       "St_Croix_Island": (22.5, -31.5, "center"), "Bird_Island": (28.0, -33.0, "left"), "St_Francis": (25.0, -35.2, "center"),
       "Richards_Bay": (30.8, -28.5, "right"), "Durban": (29.8, -30.0, "right")}
SHORT = {"St_Croix_Island": "St Croix Is.", "Bird_Island": "Bird Is."}
TWO = {"Saldhana_Bay", "St_Croix_Island", "Bird_Island"}  # 11-29: two-line labels so that they fit inside the axes
vmax = max(1.0, float(m.lift_pm.max()))
norm = matplotlib.colors.LogNorm(vmin=0.1, vmax=vmax)
cmap = plt.get_cmap("magma_r")
for site, r in m.iterrows():
    v = max(r.lift_pm, 0.1)
    un = r.key in UNRANKED
    a1.scatter(r.longitude_candidate, r.latitude_candidate, s=30, facecolors="white" if un else cmap(norm(v)),
               edgecolors="0.45" if un else "k", linewidths=1.0 if un else 0.5, zorder=3)
    nm = SHORT.get(r.key, NAME(r.key))
    sep = "\n" if r.key in TWO else " "
    lab = f"{nm}\n(not ranked)" if un else (f"{nm}{sep}{r.lift_pm:.1f}‰" if r.lift_n else f"{nm}{sep}0‰")
    a1.annotate(lab, (r.longitude_candidate, r.latitude_candidate), fontsize=FS, color="0.45" if un else "k",
                xytext=OFF[r.key][:2], textcoords="data", ha=OFF[r.key][2], va="center", linespacing=0.95,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.55", shrinkA=1, shrinkB=2))
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=a1, orientation="horizontal", pad=0.02, fraction=0.06, aspect=30)
cb.set_label("outside training: ‰ lift-backed (log)", fontsize=FS)
cb.ax.tick_params(labelsize=FS)
a1.set_xlabel("longitude (working coordinate)", fontsize=FS)
a1.set_ylabel("latitude (working coordinate)", fontsize=FS)
a1.set_title("Lift-backed crossings, read by a model\nthat never saw the recorder", fontsize=7.5)
a1.tick_params(labelsize=FS)
a1.set_xlim(4.0, 36.0)  # 11-29: 方針 11-29 明け方の 4（左のラベルを軸の枠の内に）
a1.set_ylim(-35.8, -27.8)

ranked = m[~m.key.isin(UNRANKED)].sort_values("lift_pm", ascending=False)
unr = m[m.key.isin(UNRANKED)].sort_values("lift_pm", ascending=False)
rows = list(ranked.index) + list(unr.index)
ypos = {s_: -i for i, s_ in enumerate(ranked.index)}
ypos.update({s_: -(len(ranked) + 0.6 + i) for i, s_ in enumerate(unr.index)})
for site in rows:
    o = m.loc[site]
    y = ypos[site]
    un = o.key in UNRANKED
    co, ci = ("0.6", "0.6") if un else ("tab:red", "tab:blue")
    ov = max(o.lift_pm, 0.05)
    if site in ins.index:
        iv = max(ins.loc[site].pm, 0.05)
        a2.plot([iv, ov], [y, y], color="0.75", lw=1, zorder=1)
        a2.scatter([iv], [y], color=ci, s=14, zorder=2, label="inside training (final A, 1 seed)" if site == rows[0] else None)
    if o.lift_n > 0:
        a2.errorbar(ov, y, xerr=[[ov - max(o.lift_lo, 0.05)], [max(o.lift_hi - o.lift_pm, 0)]], fmt="o", color=co, ms=3.5,
                    capsize=2, zorder=3, label="outside training" if site == rows[0] else None)
    else:
        a2.scatter([ov], [y], color=co, s=12, zorder=3)
a2.axhline(-(len(ranked) - 0.2), color="0.5", lw=0.6, ls="--")
a2.text(0.045, -(len(ranked) - 0.12), "not ranked (< 5,000 windows)", fontsize=FS, color="0.45", va="top")
a2.set_yticks([ypos[s_] for s_ in rows], [f"{NAME(m.loc[s_].key)} ({int(m.loc[s_].windows):,})" for s_ in rows], fontsize=FS)
for tl, s_ in zip(a2.get_yticklabels(), rows):
    if m.loc[s_].key in UNRANKED:
        tl.set_color("0.45")
a2.set_xscale("log")
a2.set_xlim(0.04, 120)
a2.set_xlabel("‰ lift-backed above T_match\n(0 drawn at 0.05)", fontsize=FS)
a2.tick_params(labelsize=FS)
a2.set_title("Inside and outside training\n(windows in brackets)", fontsize=7.5)
a2.legend(fontsize=FS, loc="upper center", bbox_to_anchor=(0.35, -0.3), ncol=1, handletextpad=0.2, borderpad=0.2,
          frameon=False, labelspacing=0.3)
# 11-29（方針 11-29 明け方の 4）: 描画後の座標で、地図のラベルが軸の枠の内にあり、ラベルどうし・目盛りの字と重ならないことを確かめる
fig.canvas.draw()
rr = fig.canvas.get_renderer()
box = a1.get_window_extent(rr)
labs = [t for t in a1.texts]
bbs = [matplotlib.text.Text.get_window_extent(t, rr) for t in labs]  # the text only, not the leader line
ticks = [t.get_window_extent(rr) for t in a1.get_yticklabels() + a1.get_xticklabels() if t.get_text()]
bad = []
for t, b in zip(labs, bbs):
    if b.x0 < box.x0 or b.x1 > box.x1 or b.y0 < box.y0 or b.y1 > box.y1:
        bad.append(f"outside the axes: {t.get_text()!r}")
    if any(b.overlaps(k) for k in ticks):
        bad.append(f"on a tick label: {t.get_text()!r}")
for i in range(len(bbs)):
    for j in range(i + 1, len(bbs)):
        if bbs[i].overlaps(bbs[j]):
            bad.append(f"labels overlap: {labs[i].get_text()!r} / {labs[j].get_text()!r}")
inv = a1.transData.inverted()
for t, b in zip(labs, bbs):
    (x0, y0), (x1, y1) = inv.transform([(b.x0, b.y0), (b.x1, b.y1)])
    print(f"  {t.get_text()!r:32} x {x0:5.1f}..{x1:5.1f}  y {y0:6.2f}..{y1:6.2f}", flush=True)
print("map label check:", "OK" if not bad else bad, flush=True)
assert not bad, bad
fig.savefig(O / "fig_inout.png", dpi=300)
print("done", O / "fig_inout.png", flush=True)
