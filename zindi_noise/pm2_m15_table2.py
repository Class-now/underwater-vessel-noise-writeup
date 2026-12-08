"""Build Table 1 (pre or post screen S) from m15_site.csv, optionally checking it against the writeup; output Markdown on stdout.
本文の表 2（S の後）と同じ形の表を m15_site.csv から作る。view=pre は SUPPLEMENT S5 に置く「ふるいの前の表 2」。11-28 夜。
view=post の行は本文の表 2 と 1 字ずつ突き合わせる（--check <writeup-draft.md>）。
使い方: py -3 zindi_noise/pm2_m15_table2.py pre|post [--check <writeup-draft.md>]
"""
import sys
from pathlib import Path

import pandas as pd

O = Path(__file__).resolve().parent.parent / "out" / "zindi_explore10" / "pressure2"
view = sys.argv[1]
d = pd.read_csv(O / "m15_site.csv")
d = d[d.view == {"post": "S"}.get(view, view)].set_index("site")
META = {  # 表示名・年・録音機（本文の表 2 のまま）
    "1 Richards Bay": ("Richards Bay", "2017–24", "0, 1, 2"), "13 Saldhana Bay": ("Saldanha Bay", "2022–23", "8, 10"),
    "5 St Croix Island": ("St Croix Island", "2022–25", "4, 5, 6"), "2 Durban": ("Durban", "2025", "3"),
    "4 Bird Island": ("Bird Island", "2022–24", "4, 5"), "7 St_Francis": ("St Francis", "2015–18", "7"),
    "9 Fish Hoek": ("Fish Hoek", "2021", "8"), "10 Sea Point": ("Sea Point", "2018", "9")}
RANKED = ["1 Richards Bay", "13 Saldhana Bay", "5 St Croix Island", "2 Durban", "4 Bird Island"]
UNRANKED = ["7 St_Francis", "9 Fish Hoek", "10 Sea Point"]


def v(x):
    return "0" if x == 0 else (f"{x:.2f}" if x < 1 else f"{x:.1f}")


def iv(lo, hi, big=False):
    f = (lambda x: "0" if x == 0 else f"{x:.0f}") if big else (lambda x: "0" if x == 0 else f"{x:.1f}")
    return f"{f(lo)}–{f(hi)}"


def row(site):
    r = d.loc[site]
    name, yrs, recs = META[site]
    big = r.windows < 1000
    allc = "0" if r.all_pm == 0 else f"{v(r.all_pm)} ({iv(r.all_lo, r.all_hi, big)})"
    if view == "post":  # the write-up's form (v3.7): names do not break, the counts are in reading 3, not in the table
        name = name.replace(" ", "&nbsp;")
    if r.lift_n == 0 and r.windows >= 5000 and view != "post":
        lift = f"0 (0 of {int(r.windows):,})"
    elif r.lift_pm == 0:
        lift = "0"
    else:
        lift = f"{v(r.lift_pm)} ({iv(r.lift_lo, r.lift_hi, big)})"
        if site in UNRANKED and view != "post":
            lift += f", {int(r.lift_n)} windows"
    if site == "1 Richards Bay":
        lift = f"**{lift}**"
    ins = ("not&nbsp;seen" if view == "post" else "not seen") if pd.isna(r.inside_pm) else v(r.inside_pm)
    return (f"| {name} | {yrs} | {recs} | {int(r.windows):,} | {int(r.days)} | {allc} | {lift} | {int(r.quiet_n)} | {ins} | "
            f"{r.energy_pm:.0f} |")


lines = ["| Station | Years | Recorders | Windows | Days | Outside, all crossings, ‰ (90%) | Outside, lift-backed, ‰ (90%) | Quiet | Inside, ‰ | Energy-only line, ‰ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
lines += [row(s) for s in RANKED]
lines += ["| *Not&nbsp;ranked* | | | | | | | | | |" if view == "post" else "| *Not ranked (fewer than 5,000 windows)* | | | | | | | | | |"]
lines += [row(s) for s in UNRANKED]
print("\n".join(lines))
if "--check" in sys.argv:
    src = Path(sys.argv[sys.argv.index("--check") + 1]).read_text(encoding="utf-8").splitlines()
    i = src.index(lines[0])
    bad = [(a, b) for a, b in zip(lines, src[i:i + len(lines)]) if a != b]
    print(f"rows not matching Table 1 of the write-up: {len(bad)}")
    for a, b in bad:
        print("  built:", a, "\n  text :", b)
