"""Redo the AIS check on windows that pass screen S (share only, no inference); input site_ais.csv and m6_obs, output m15_ais.txt.
S5 の AIS 対照（ais_density.py、11-21）を M14 のふるい S の後の窓で引き直す（share だけ、推論なし・通信なし）。11-28 夜。
AIS の値は保存済みの site_ais.csv を使い、局の share の平均だけを S を通る窓で出し直して同じ Spearman を取る。
出力: out/zindi_explore10/pressure2/m15_ais.txt と標準出力。
使い方: py -3 zindi_noise/pm2_m15_ais.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

X = Path(__file__).resolve().parent.parent / "out" / "zindi_explore10"
P, O = X / "pressure", X / "pressure2"
ais = pd.read_csv(P / "site_ais.csv")
w = pd.read_csv(P / "windows.csv", parse_dates=["t0"])
ob = pd.read_csv(O / "m6_obs.csv", usecols=["site", "rec", "t0", "widx"], parse_dates=["t0"])
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
w = w.merge(ob, on=["site", "rec", "t0"], how="left", validate="one_to_one")
assert w.widx.notna().all()
w["S"] = w.widx.map(fl.S)
lines = []
for view, g in [("pre", w), ("post", w[w.S])]:
    sh = g.groupby("site").share.mean()
    m = ais.copy()
    m["share_v"] = m.site.map(sh)
    if view == "pre":
        assert (m.share_v - m.share).abs().max() < 1e-9, (m.share_v - m.share).abs().max()
    lines.append(f"[{view}] share by station: " + ", ".join(f"{k}={v:.5f}" for k, v in m.set_index("key").share_v.sort_values().items()))
    for subset, name in ((m, "all 8"), (m[~m.key.isin(["Sea_Point", "Fish_Hoek"])], "6 stations with >=30 days")):
        for a in ("ais_mean_2km", "ais_mean_5km", "ais_mean_10km", "ais_max_10km"):
            rho, p = spearmanr(subset[a], subset.share_v)
            lines.append(f"[{view}] {name}\t{a}\tshare\trho={rho:+.2f}\tp={p:.2f}\tn={len(subset)}")
txt = "\n".join(lines)
print(txt)
(O / "m15_ais.txt").write_text(txt + "\n", encoding="utf-8")
