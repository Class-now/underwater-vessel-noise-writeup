"""Cut 15-minute background windows from the South African recordings (random, capped per recorder); input data folder, output .npz.
南アの付加なし実データから連続 15 分の背景窓を切り出す（録音機ごとに上限つきで無作為抽出）。

使い方: python zindi_noise/sa_windows.py <データフォルダ> <出力.npz> [録音機あたりの上限]
出力: win (n,15,25) dB float32、site・recorder の番号と名前、開始時刻。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

data_dir, out = Path(sys.argv[1]), sys.argv[2]
cap = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
rng = np.random.default_rng(0)
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
BC = ["TOL_" + c for c in CENT]

wins, sites, recs, t0s = [], [], [], []
rec_names, site_names = [], []
for p in sorted((data_dir / "acoustics").glob("*.parquet")):
    d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur"] + BC)
    for (site, rec), g in d.groupby(["site", "recorder"]):
        g = g.sort_values("t")
        t = pd.to_datetime(g["t"]).dt.round("min").to_numpy().astype("datetime64[m]").astype(np.int64)
        x = g[BC].to_numpy(np.float32)
        good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (g["dur"].to_numpy() >= 50)
        # 15 分連続（1 分刻み）かつ全分が良い開始位置
        ok = np.r_[np.diff(t) == 1, False] & good & np.r_[good[1:], False]
        c = np.cumsum(np.r_[0, ok.astype(int)])
        n = len(t)
        if n < 15:
            continue
        starts = np.flatnonzero(c[14:n] - c[: n - 14] == 14)
        if len(starts) == 0:
            continue
        k = min(cap, max(1, len(starts) // 8))  # 重なりを減らす
        starts = np.sort(rng.choice(starts, size=k, replace=False))
        w = np.stack([x[s:s + 15] for s in starts])
        if rec not in rec_names:
            rec_names.append(rec)
        if site not in site_names:
            site_names.append(site)
        wins.append(w)
        sites.append(np.full(len(w), site_names.index(site)))
        recs.append(np.full(len(w), rec_names.index(rec)))
        t0s.append(t[starts])
        print(site, rec, len(starts), "->", len(w), flush=True)

np.savez_compressed(out, win=np.concatenate(wins), site=np.concatenate(sites), rec=np.concatenate(recs),
                    t0=np.concatenate(t0s), site_names=np.array(site_names), rec_names=np.array(rec_names))
print("total", sum(len(w) for w in wins))
