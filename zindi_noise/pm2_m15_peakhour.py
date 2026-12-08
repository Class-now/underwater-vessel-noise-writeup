"""Peak crossing hour per Richards Bay recorder before and after screen S (no inference); input m6_obs/m14 flags, output m15_peakhour.csv.
Richards Bay の録音機ごとの超えの多い時刻を、線（T_1%・T_match）と S の前後で同じ式で出す。
v3.6 の読み 3 は「T_1% で 07:00・22:00・06:00、rec 2 は S の前 18:00」と書いていたが、M15 の rb_rec*_peak_hour は
T_match の全部の超えで数えた値（7・9・6、S の前も後も同じ）で、本文の線と違っていた。その食い違いを確かめるための集計。
出力: out/zindi_explore10/pressure2/m15_peakhour.csv と標準出力。推論なし。
使い方: py -3 zindi_noise/pm2_m15_peakhour.py
"""
from pathlib import Path

import pandas as pd

O = Path(__file__).resolve().parent.parent / "out" / "zindi_explore10" / "pressure2"
fl = pd.read_csv(O / "m14_window_flags.csv").set_index("widx")
om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0"])
om["S"] = om.widx.map(fl.S)
om["hour"] = om.t0.dt.hour if "hour" not in om else om.hour
rb = om[om.site == "1 Richards Bay"]
rows = []
for view, g0 in [("pre", rb), ("post", rb[rb.S])]:
    for line, col in [("T_1%", "o"), ("T_match", "om")]:
        for r, g in g0.groupby("rec"):
            c = g[g[col]].hour.value_counts()
            top = c.sort_index().sort_values(ascending=False, kind="stable")
            rows.append(dict(view=view, line=line, rec=int(r), n=int(len(g)), crossings=int(c.sum()),
                             peak_hour=int(top.index[0]) if len(top) else -1,
                             peak_n=int(top.iloc[0]) if len(top) else 0,
                             second=f"{int(top.index[1])}:{int(top.iloc[1])}" if len(top) > 1 else ""))
d = pd.DataFrame(rows)
d.to_csv(O / "m15_peakhour.csv", index=False)
print(d.to_string(index=False))
