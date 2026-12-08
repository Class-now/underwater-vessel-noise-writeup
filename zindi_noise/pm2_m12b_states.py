"""M12b: episodes of the recorder 2 low state and the windows they touch (no inference); input parquet and m11_windows, output m12b_*.
M12b rec 2 の低い状態のつづき（M12 の補い、推論なし）。
- 低い状態の分: 316 Hz〜7.9 kHz の帯域和 < 52 dB（rec 2 の分布で 50〜54 dB の分が 0。2023 年の静かな時間 54〜62 dB は普段に入る）。
- 低い状態のつづき（1 分刻みで連続、途中の普段の分が 10 分以下ならつなぐ）の数・長さ・最初と最後。
- かたまり 182 窓（m11_windows.csv の clu）と、rec 2 の他の窓が低い状態の分をいくつ含むか。
- 切り替わりの時間（h* の前後 1 時間）の 1 kHz 以上の帯の中央値の差。
出力: out/zindi_explore10/pressure2/m12b_episodes.csv・m12b_summary.txt
使い方: py -3 zindi_noise/pm2_m12b_states.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "zindi-underwater-noise" / "acoustics"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
BC = ["TOL_" + c for c in CENT]
REC2 = "7005_Richards_Bay_7005.1.24000"
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


d = pd.read_parquet(D / "01_Richards_Bay.parquet", columns=["recorder", "t", "dur"] + BC)
d = d[d.recorder == REC2]
x = d[BC].to_numpy(np.float64)
good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (d["dur"].to_numpy() >= 50)
d = d[good].copy()
d["t"] = pd.to_datetime(d["t"]).dt.round("min")
d = d.sort_values("t").reset_index(drop=True)
x = d[BC].to_numpy(np.float64)
d["bb"] = 10 * np.log10((10 ** (x[:, 10:] / 10)).sum(1))
d["low"] = d.bb < 52
say(f"rec 2 good minutes {len(d)} ({d.t.min()} to {d.t.max()}), low state {int(d.low.sum())} minutes, first {d.t[d.low].min()}")
say("gap in the broadband-sum distribution: minutes in 50 to 54 dB %d" % int(((d.bb >= 50) & (d.bb < 54)).sum()))
lo_bef = d[(d.t < d.t[d.low].min())]
say(f"no low minutes before the first low minute: {int(lo_bef.low.sum()) == 0}")

# つづき
L = d[d.low]
gap = L.t.diff().dt.total_seconds().div(60).fillna(1e9)
ep = (gap > 11).cumsum()
eps = L.groupby(ep).agg(start=("t", "min"), end=("t", "max"), minutes=("t", "size"),
                        bb=("bb", "median")).reset_index(drop=True)
eps["hours"] = (eps.end - eps.start).dt.total_seconds() / 3600 + 1 / 60
eps.to_csv(O / "m12b_episodes.csv", index=False)
say(f"low-state episodes {len(eps)}, length median {eps.hours.median():.1f} hours (shortest {eps.hours.min():.2f}, longest {eps.hours.max():.1f})")
say(eps.round(2).to_string(index=False))
tail = d[d.t >= d.t[d.low].min()]
say(f"from the first low minute to the end: {len(tail)} minutes, low-state share {tail.low.mean():.2f}")
lw = d[d.low][BC].median().to_numpy()
nw = d[~d.low & (d.t >= "2024-04-01")][BC].median().to_numpy()
diff = lw - nw
say("per-band median difference, low state − normal (normal minutes from 2024-04-01), dB: " +
    ", ".join(f"{c} {v:+.0f}" for c, v in zip(CENT, diff)))
say(f"median difference over the 10 bands at or above 1 kHz {np.median(diff[15:]):+.1f} dB; shape (31.6 Hz − 7.9 kHz) low {lw[0] - lw[-1]:.1f}, normal {nw[0] - nw[-1]:.1f} dB")
hs = pd.Timestamp("2024-05-16 19:00")
b1 = d[(d.t >= hs - pd.Timedelta("1h")) & (d.t < hs)]
a1 = d[(d.t >= hs) & (d.t < hs + pd.Timedelta("1h"))]
dd = a1[BC].median().to_numpy() - b1[BC].median().to_numpy()
say(f"1 hour either side of h* {hs}: median difference over the 10 bands at or above 1 kHz {np.median(dd[15:]):+.1f} dB (min {dd[15:].min():+.1f}, max {dd[15:].max():+.1f})")

# かたまりの窓
w = pd.read_csv(O / "m11_windows.csv", parse_dates=["t0", "day"])
w2 = w[w.rec == 2].copy()
lowset = set(d.t[d.low].astype("datetime64[ns]").astype("int64"))
w2["low_min"] = [sum(int((t0 + pd.Timedelta(minutes=k)).as_unit("ns").value) in lowset for k in range(15)) for t0 in w2.t0.dt.round("min")]
c = w2[w2.clu]
say(f"cluster {len(c)} windows: low state in all 15 minutes {int((c.low_min == 15).sum())}, partly {int(((c.low_min > 0) & (c.low_min < 15)).sum())}, none {int((c.low_min == 0).sum())}")
o = w2[~w2.clu]
lw_ = o[o.low_min == 15]
say(f"other rec 2 windows: low state in all 15 minutes {len(lw_)} windows (of which over for the 1st seed {int(lw_.om.sum())}, quiet crossings {int((lw_.om & (lw_.i < 3)).sum())})")
allw = w2[w2.low_min == 15]
say(f"all rec 2 low-state windows {len(allw)}: over for the 1st seed {int(allw.om.sum())} ({allw.om.mean():.3f}), 2nd seed {int(allw.o1.sum())} ({allw.o1.mean():.3f})")
nl = w2[w2.low_min == 0]
say(f"rec 2 windows with no low minute {len(nl)}: quiet crossings {int((nl.om & (nl.i < 3)).sum())}")
(O / "m12b_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
