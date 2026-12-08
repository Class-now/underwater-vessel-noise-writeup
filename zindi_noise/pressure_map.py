"""First pressure map: per-window level, model-free lift and five-model share (inference); input sa_windows.npz, output windows.csv and site tables.
ライトアップ (a) 圧力マップの第 1 版（11-20、方針 11-20 朝の 5(a)）。推論だけ。
材料: out/zindi_work/sa_windows.npz（南アの付加なし実データの 15 分窓、録音機ごとに上限つきで無作為抽出、73,755 窓）。
量（窓ごと）:
 - L_total: 15 分の帯域合計の線形エネルギーの平均を dB に（校正なし＝局内の相対 dB として読む）
 - base: 学習なしの持ち上がりの割合（baseline_minbg と同じ式、下位 10 パーセンタイルを背景）
 - share: 旧 5 本（cnn2〜cnn6）の share の平均、sd: 5 本のシード間 SD
集計（局×月、局×時刻、局×曜日）: L_total＝10log10(線形の平均)、share の平均、L_vessel＝L_total＋10log10(share の平均)。
不確かさ: 日の塊で引き直すブートストラップ（200 回、局ごと）の 90% 区間と、シード間 SD の平均。
時刻は書き出しの時計のまま（stations.csv「export clock retained」）。局の現地時刻（SAST）と見なして読むが未検証。
cnn9 型（南アの自然の持ち上がりを share 0 と教えたモデル）は使わない（方針 11-19 未明 8）。
出力: out/zindi_explore10/pressure/（windows.csv・site_summary.csv・site_hour.csv・site_month.csv・site_dow.csv・図 3 枚）
使い方: python tools/gate.py -- python zindi_noise/pressure_map.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure"
O.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
OLD5 = ["cnn2_mix", "cnn3_mix_s1", "cnn4_mix_s2", "cnn5_mix_s3", "cnn6_mix_s4"]


def predict(m, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096]))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            out.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.concatenate(out)


d = np.load(W / "sa_windows.npz", allow_pickle=True)
d = {k: d[k] for k in d.files}
if len(sys.argv) > 1:  # 動作確認用: 先頭から N 窓おきに間引く
    step = len(d["win"]) // int(sys.argv[1])
    d = {k: (v[::step] if k in ("win", "site", "rec", "t0") else v) for k, v in d.items()}
    O = O.parent / "pressure_smoke"
    O.mkdir(exist_ok=True)
X = d["win"]
lin = 10 ** (X.astype(np.float64) / 10)
L_total = 10 * np.log10(lin.sum(2).mean(1))
bg = np.percentile(lin, 10, axis=1)
mean = lin.mean(1)
base = np.clip(mean - bg, 0, None).sum(1) / mean.sum(1)
S = []
for n in OLD5:
    m = Net(32)
    m.load_state_dict(torch.load(W / f"{n}_cnn.pt"))
    m.eval()
    S.append(np.clip(predict(m, X), 0, 1))
    print("predicted", n, flush=True)
S = np.array(S)
t0 = pd.to_datetime(d["t0"].astype("int64"), unit="m")
df = pd.DataFrame(dict(site=np.asarray(d["site_names"])[d["site"]], rec=d["rec"], t0=t0, L_total=L_total, base=base,
                       share=S.mean(0), sd=S.std(0)))
df["hour"] = df.t0.dt.hour
df["month"] = df.t0.dt.month
df["dow"] = df.t0.dt.dayofweek
df["day"] = df.t0.dt.floor("D")
df.to_csv(O / "windows.csv", index=False)


def agg(g):
    lt = 10 * np.log10((10 ** (g.L_total / 10)).mean())
    sh = g.share.mean()
    return pd.Series(dict(n=len(g), days=g.day.nunique(), L_total=lt, base=g.base.mean(), share=sh,
                          L_vessel=lt + 10 * np.log10(max(sh, 1e-6)), seed_sd=g.sd.mean(),
                          share_ge_0_2=(g.share >= 0.2).mean()))


rng = np.random.default_rng(0)
rows = []
for site, g in df.groupby("site"):
    r = agg(g)
    days = g.day.unique()
    by = {k: v for k, v in g.groupby("day")}
    bs_sh, bs_lv = [], []
    for _ in range(200):
        gg = pd.concat([by[k] for k in rng.choice(days, size=len(days), replace=True)])
        a = agg(gg)
        bs_sh.append(a.share)
        bs_lv.append(a.L_vessel)
    r["share_lo"], r["share_hi"] = np.quantile(bs_sh, [0.05, 0.95])
    r["L_vessel_lo"], r["L_vessel_hi"] = np.quantile(bs_lv, [0.05, 0.95])
    r["first"], r["last"] = g.t0.min(), g.t0.max()
    rows.append(r.rename(site))
summ = pd.DataFrame(rows)
st = pd.read_csv(ROOT / "data" / "zindi-underwater-noise" / "stations.csv")
st["key"] = st.site.str.replace(r"^\d+\s+", "", regex=True).str.replace(" ", "_")
summ["key"] = [s.split(" ", 1)[-1].replace(" ", "_") if s[0].isdigit() else s.replace(" ", "_") for s in summ.index]
summ = summ.reset_index().rename(columns={"index": "site"}).merge(
    st[["key", "latitude_candidate", "longitude_candidate", "coordinate_status"]], on="key", how="left")
summ.to_csv(O / "site_summary.csv", index=False)
pd.set_option("display.width", 250)
print(summ.drop(columns=["key", "coordinate_status"]).round(3).to_string(), flush=True)
# 窓の総計の順位相関（局ごと、時刻の平均で）
for col in ["hour", "month", "dow"]:
    t = df.groupby(["site", col]).apply(agg, include_groups=False).reset_index()
    t.to_csv(O / f"site_{col}.csv", index=False)
h = pd.read_csv(O / "site_hour.csv")
print("corr over site-hour cells: share~base %.3f share~L_total %.3f" % (h.share.corr(h.base), h.share.corr(h.L_total)))
print("window-level corr share~base %.3f share~L_total(within site, z) %.3f" % (
    df.share.corr(df.base), df.groupby("site").apply(lambda g: g.share.corr(g.L_total), include_groups=False).mean()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for col, lab in [("hour", "hour of day (export clock)"), ("month", "month")]:
    t = pd.read_csv(O / f"site_{col}.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    for ax, q, ttl in zip(axes, ["L_total", "share", "L_vessel"],
                          ["total level (dB, relative within site)", "model vessel-like share (5-seed CNN)",
                           "L_vessel = L_total + 10 log10(share)"]):
        p = t.pivot(index="site", columns=col, values=q)
        if q != "share":
            p = p.sub(p.mean(1), axis=0)  # 局内の相対 dB（局ごとの平均を引く）
        im = ax.imshow(p.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(p)), p.index)
        ax.set_xticks(range(len(p.columns)), p.columns, fontsize=7)
        ax.set_xlabel(lab)
        ax.set_title(ttl + (" (site mean removed)" if q != "share" else ""), fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.savefig(O / f"heat_{col}.png", dpi=150)
fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
s2 = summ.dropna(subset=["latitude_candidate"])
sc = ax.scatter(s2.longitude_candidate, s2.latitude_candidate, c=s2.L_vessel, s=40 + 400 * s2.share, cmap="magma")
for _, r in s2.iterrows():
    ax.annotate(f"{r.key}\n{r.share:.2f} [{r.share_lo:.2f},{r.share_hi:.2f}]", (r.longitude_candidate, r.latitude_candidate),
                fontsize=7, xytext=(4, 4), textcoords="offset points")
fig.colorbar(sc, ax=ax, label="L_vessel (dB, uncalibrated)")
ax.set_xlabel("longitude (working coordinate)")
ax.set_ylabel("latitude (working coordinate)")
ax.set_title("Station points, no interpolation. Size = mean vessel-like share, label = share [90% day-bootstrap]", fontsize=8)
fig.savefig(O / "map_points.png", dpi=150)
print("done", O, flush=True)
