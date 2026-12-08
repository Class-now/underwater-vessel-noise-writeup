"""M12: daily band levels and shape of recorder 2 near the end of its record (no inference); input acoustics parquet, output m12_*.
M12 静かなかたまりの録音の側（方針 11-28 昼の 3）。推論なし。
入力: data/zindi-underwater-noise/acoustics/*.parquet の 1 分ごとの元の行（sa_windows.py と同じ「良い分」の決まり:
      全帯が有限・0 より大・200 未満、dur ≥ 50）。rec 2 は sa_windows.npz の rec_names[2]（7005_Richards_Bay）。
- rec 2 の 2024-04-01〜録音の終わり: 日ごとに各帯の中央値（元の dB）、帯の形（31.6 Hz − 7.9 kHz、分ごとの差の中央値）、
  316 Hz〜7.9 kHz の帯域和の中央値、分ごとの「全帯域の平均の前の分との差」の SD（そろった動き）と、
  帯ごとの前の分との差からそれを引いた残りの SD（帯ごとの動き）。差は 1 分刻みでつづく分どうしだけ。
- 形が平らな分（31.6 Hz − 7.9 kHz < 10 dB）の 1 時間ごとの割合。初めて 5 割を超える時刻 h*、その前後 24 時間の帯ごとの中央値の差。
- 読みの線（方針の文のまま）: 平らな分の割合が 6 時間以内に 1 割未満から 9 割超に上がり（h* の前で最後に 1 割未満だった時間から、
  h* 以後で最初に 9 割超になる時間まで）、そのとき 1 kHz 以上の帯の中央値が 6 dB 以上動く（h* の前後 24 時間、
  1 kHz 以上の 10 帯の差の中央値の絶対値）→ 「形とレベルが時刻を境に変わる」。それ以外 → 今の文のまま数字を 1 つ足す。
- +45 dB の段差（5/25 18:44 ごろ）の後の形とレベル。
- 全 11 台に同じ決まり（形が平らな分が 5 割超の日、1 日 60 分以上ある日だけ）を当てて日数を数える。
出力: out/zindi_explore10/pressure2/m12_rec2_day.csv・m12_rec2_hour.csv・m12_band_shift.csv・m12_flat_days.csv・m12_summary.txt
使い方: py -3 zindi_noise/pm2_m12_rec2tail.py
"""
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
HI = list(range(15, 25))  # 1 kHz 以上
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


sa = np.load(W / "sa_windows.npz", allow_pickle=True)
names = [str(x) for x in sa["rec_names"]]
REC2 = names[2]
frames = []
for p in sorted(D.glob("*.parquet")):
    d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur"] + BC)
    x = d[BC].to_numpy(np.float64)
    good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (d["dur"].to_numpy() >= 50)
    d = d[good].copy()
    d["t"] = pd.to_datetime(d["t"]).dt.round("min")
    frames.append(d)
A = pd.concat(frames, ignore_index=True)
A = A[A.recorder.isin(names)].sort_values(["recorder", "t"]).reset_index(drop=True)
A["shape"] = A["TOL_31.6"] - A["TOL_7943.3"]
A["flat"] = A["shape"] < 10
say(f"good minutes {len(A)}, recorders {A.recorder.nunique()} (rec 2 = {REC2})")

# ---- 全 11 台: 形が平らな分が 5 割超の日
A["day"] = A.t.dt.floor("D")
fd = A.groupby(["recorder", "day"]).agg(minutes=("flat", "size"), flat=("flat", "mean")).reset_index()
fd = fd[fd.minutes >= 60]
fdays = fd.assign(flat_day=fd.flat > 0.5).groupby("recorder").agg(days=("day", "size"), flat_days=("flat_day", "sum"),
                                                                    first_flat=("day", lambda s: ""))
for r in fdays.index:
    g = fd[(fd.recorder == r) & (fd.flat > 0.5)]
    fdays.loc[r, "first_flat"] = str(g.day.min().date()) if len(g) else ""
    fdays.loc[r, "last_flat"] = str(g.day.max().date()) if len(g) else ""
fdays["rec_idx"] = [names.index(r) for r in fdays.index]
fdays = fdays.reset_index().sort_values("rec_idx")
fdays.to_csv(O / "m12_flat_days.csv", index=False)
pd.set_option("display.width", 250)
say("# all 11 recorders: days with more than 50% flat-shape minutes (31.6 Hz − 7.9 kHz < 10 dB) (days with at least 60 minutes)\n" +fdays.to_string(index=False))

# ---- rec 2 の終わり
R = A[(A.recorder == REC2) & (A.t >= "2024-04-01")].copy().reset_index(drop=True)
x = R[BC].to_numpy(np.float64)
R["bb"] = 10 * np.log10((10 ** (x[:, 10:] / 10)).sum(1))
mean_all = x.mean(1)
cont = np.r_[False, (R.t.diff().dt.total_seconds().to_numpy()[1:] == 60)]
dmean = np.r_[np.nan, np.diff(mean_all)]
dband = np.vstack([np.full((1, x.shape[1]), np.nan), np.diff(x, axis=0)])
resid = dband - dmean[:, None]
dmean[~cont] = np.nan
resid[~cont] = np.nan
R["dmean"] = dmean
R["resid_sd"] = np.nanstd(resid, axis=1)
rows = []
for day, g in R.groupby("day"):
    gx = g[BC].to_numpy()
    rr = dict(day=str(day.date()), minutes=len(g), flat_share=g.flat.mean(), shape_med=g["shape"].median(),
              bb_316_7943_med=g.bb.median(), common_sd=np.nanstd(g.dmean), resid_sd=np.nanmean(g.resid_sd))
    for c_, v in zip(CENT, np.median(gx, 0)):
        rr[f"L_{c_}"] = v
    rows.append(rr)
rd = pd.DataFrame(rows)
rd.to_csv(O / "m12_rec2_day.csv", index=False)
say("# rec 2 by day (from 2024-04-01)\n" +rd[["day", "minutes", "flat_share", "shape_med", "bb_316_7943_med", "common_sd", "resid_sd",
                                            "L_31.6", "L_1000", "L_7943.3"]].round(2).to_string(index=False))

R["hour"] = R.t.dt.floor("h")
hr = R.groupby("hour").agg(minutes=("flat", "size"), flat_share=("flat", "mean"), shape_med=("shape", "median"),
                           bb_med=("bb", "median"), L1k_med=("TOL_1000", "median")).reset_index()
hr.to_csv(O / "m12_rec2_hour.csv", index=False)
cross = hr[hr.flat_share > 0.5]
if len(cross):
    hs = cross.hour.iloc[0]
    before = hr[(hr.hour < hs) & (hr.flat_share < 0.1)]
    after = hr[(hr.hour >= hs) & (hr.flat_share > 0.9)]
    h_lo = before.hour.iloc[-1] if len(before) else pd.NaT
    h_hi = after.hour.iloc[0] if len(after) else pd.NaT
    rise_h = (h_hi - h_lo).total_seconds() / 3600 if pd.notna(h_lo) and pd.notna(h_hi) else np.inf
    b24 = R[(R.t >= hs - pd.Timedelta("24h")) & (R.t < hs)]
    a24 = R[(R.t >= hs) & (R.t < hs + pd.Timedelta("24h"))]
    shift = pd.DataFrame(dict(band=CENT, before=np.median(b24[BC].to_numpy(), 0), after=np.median(a24[BC].to_numpy(), 0)))
    shift["diff"] = shift.after - shift.before
    shift.to_csv(O / "m12_band_shift.csv", index=False)
    hi_d = shift["diff"].iloc[HI]
    say(f"first hour with more than 50% flat minutes h* = {hs} (share in that hour {cross.flat_share.iloc[0]:.2f}). "
        f"last hour below 10% before it {h_lo}, first hour above 90% after it {h_hi} → rise takes {rise_h:.0f} hours")
    say("per-band median difference over 24 hours either side of h* (after − before, dB):\n" + shift.round(1).to_string(index=False))
    say(f"difference over the 10 bands at or above 1 kHz: median {hi_d.median():+.1f}, min {hi_d.min():+.1f}, max {hi_d.max():+.1f} dB; "
        f"band shape before {b24['shape'].median():.1f} → after {a24['shape'].median():.1f} dB; broadband sum from 316 Hz before {b24.bb.median():.1f} → after {a24.bb.median():.1f} dB")
    say(f"SD of common movement (minute-to-minute change of the all-band mean) before {np.nanstd(b24.dmean):.2f} → after {np.nanstd(a24.dmean):.2f} dB; "
        f"SD of per-band residual before {np.nanmean(b24.resid_sd):.2f} → after {np.nanmean(a24.resid_sd):.2f} dB")
    fast = rise_h <= 6 and abs(hi_d.median()) >= 6
    say("reading threshold →", "met: write 'over its last 10 days this recorder's band shape and level change at a point in time'" if fast
        else f"not met (rise {rise_h:.0f} hours, at or above 1 kHz {hi_d.median():+.1f} dB): keep the current sentence and add 1 number")
else:
    say("no hour with more than 50% flat minutes")

# +45 dB の段差の後
last = R.t.max()
mean_bb = R.set_index("t").bb
jump = mean_bb.diff()
jt = jump.idxmax()
aft = R[R.t >= jt]
bef = R[(R.t < jt) & (R.t >= jt - pd.Timedelta("4.5h"))]
say(f"last rec 2 minute {last}. largest jump in the broadband sum {jump.max():+.1f} dB at {jt}. "
    f"after the jump {len(aft)} minutes ({(last - jt).total_seconds() / 3600:.1f} hours): shape {aft['shape'].median():.1f} dB, broadband sum {aft.bb.median():.1f} dB, "
    f"flat minutes {aft.flat.mean():.2f}; previous 4.5 hours: shape {bef['shape'].median():.1f}, broadband sum {bef.bb.median():.1f}, flat {bef.flat.mean():.2f}")
(O / "m12_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
