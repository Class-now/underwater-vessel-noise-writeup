"""Rebuild the numbers, tables and figures of Section 4 (the South-African map) of the write-up.

Run from the repository root (the folder that contains zindi_noise/ and tools/):

    python zindi_noise/release/run_analysis.py --list                       # steps, inputs, outputs
    python zindi_noise/release/run_analysis.py                              # analysis only, from saved predictions
    python zindi_noise/release/run_analysis.py --recompute                  # also redo the inference steps (CPU, through tools/gate.py)
    python zindi_noise/release/run_analysis.py --snapshot <dir>             # copy the current outputs to <dir> first
    python zindi_noise/release/run_analysis.py --compare <dir>              # compare the outputs with a snapshot
    python zindi_noise/release/run_analysis.py --writeup <writeup.md>       # check the write-up's numbers against m15_numbers.csv

Default mode does no inference: it reads the saved per-window predictions (
these are not in the code archive; use --recompute there) plus the background windows and the synthetic pool
that `run_all.py` steps 1-4 build from public data (no training):

    out/zindi_work/sa_windows.npz   real South-African windows, 73,755, no additions   (sa_windows.py)
    out/zindi_work/synE_raw.npz     synthetic pool synE, 240,000 windows                (gen_raw3.py)
    data/zindi-underwater-noise/acoustics/*.parquet   the organisers' 1-minute rows     (screen S, Section 4)

Every number of Section 4 after the screen is written to out/zindi_explore10/pressure2/m15_numbers.csv
(key, value before the screen, value after). Test inputs are not read by any step here.
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
Z = R / "zindi_noise"
E = R / "out" / "zindi_explore10"
P1 = E / "pressure"
P2 = E / "pressure2"
W = R / "out" / "zindi_work"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
GATE = [sys.executable, str(R / "tools" / "gate.py"), "--"]

# saved predictions: produced by the inference steps below, shipped as tables
SAVED = [P1 / "windows.csv", P1 / "site_summary.csv", P1 / "site_ais.csv",
         P2 / "m3_windows.csv", P2 / "m4_threshold.csv", P2 / "m4_site.csv",
         P2 / "m5_windows.csv", P2 / "m9_windows.csv", P2 / "m11_windows.csv",
         P2 / "m11_summary.txt", P2 / "m13b_summary.txt", P2 / "m13b_probe.csv"]
RAW = [W / "sa_windows.npz", W / "synE_raw.npz"]

# (script, args, infer, what it gives, main outputs). Order is the dependency order.
STEPS = [
    ("pressure_map.py", [], True, "final A share for every real window", ["pressure/windows.csv", "pressure/site_summary.csv"]),
    ("pm2_m3_out.py", [], True, "each recorder read by a model that never saw it; inside-training control", ["pressure2/m3_windows.csv", "pressure2/m3_rec.csv"]),
    ("pm2_m4_match.py", [], True, "T_match per model (added vessels detected half the time at y = 0.15)", ["pressure2/m4_threshold.csv", "pressure2/m4_site.csv"]),
    ("pm2_m6_obs.py", [], False, "observable lift per window, M6a cases, M6b AUC, M6c energy line", ["pressure2/m6_obs.csv", "pressure2/m6b.csv", "pressure2/m6c_line.csv", "pressure2/m6c_site.csv"]),
    ("pm2_m5_unused.py", [], True, "seen recorders, minutes never used as background", ["pressure2/m5_windows.csv", "pressure2/m5_rec.csv"]),
    ("pm2_m7_split.py", [], False, "lift / weak / quiet crossings, vessel-like types (M7, M8, M10)", ["pressure2/m7_site.csv", "pressure2/m7_inout.csv", "pressure2/m10_types.csv", "pressure2/m7_summary.txt"]),
    ("pm2_m9_flat.py", [], True, "time-flattened and minute-permuted windows (M9)", ["pressure2/m9_windows.csv", "pressure2/m9_summary.txt"]),
    ("pm2_m11_read.py", [], True, "second seed of the model that never saw Richards Bay (M11)", ["pressure2/m11_windows.csv", "pressure2/m11_rec.csv"]),
    ("pm2_m12_rec2tail.py", [], False, "recorder 2 (7005) by day and hour, band shape (M12)", ["pressure2/m12_rec2_day.csv", "pressure2/m12_rec2_hour.csv", "pressure2/m12_summary.txt"]),
    ("pm2_m12b_states.py", [], False, "recorder 2 low-state episodes (M12b)", ["pressure2/m12b_episodes.csv", "pressure2/m12b_summary.txt"]),
    ("pm2_m14_screen.py", [], False, "screen S: organiser QC indicators and recorder low state (rule L)", ["pressure2/m14_window_flags.csv", "pressure2/m14_bad_minutes.csv", "pressure2/m14_rec.csv", "pressure2/m14_site.csv", "pressure2/m14_summary.txt"]),
    ("pm2_m13b_probe.py", [], True, "what the low-state windows respond to (M13b)", ["pressure2/m13b_probe.csv", "pressure2/m13b_summary.txt"]),
    ("pm2_m15_recount.py", [], False, "every Section 4 number before and after S (Table 1, M5-M11 after S)", ["pressure2/m15_numbers.csv", "pressure2/m15_site.csv", "pressure2/m15_rec.csv", "pressure2/m15_lowstate.csv", "pressure2/m15_summary.txt"]),
    ("pm2_m15_peakhour.py", [], False, "Richards Bay peak hours by recorder, before and after S", ["pressure2/m15_peakhour.csv"]),
    ("pm2_m15_ais.py", [], False, "AIS control (Supplement S5) after S", ["pressure2/m15_ais.txt"]),
    ("pm2_m17_when.py", [], False, "when lift-backed crossings happen: busiest days, months, June-November against December-May (M17)", ["pressure2/m17_days.csv", "pressure2/m17_topdays.csv", "pressure2/m17_month.csv", "pressure2/m17_ratio.csv", "pressure2/m17_summary.txt"]),
    ("pm2_m18_rec0.py", [], False, "recorder 0 read by the final A seed that never saw it (M18)", ["pressure2/m18_summary.txt"]),
    ("pm2_m19_lowdays.py", [], False, "low days: runs of days 10 dB below a recorder's median, rates without them, spread baseline, background quartiles (M19)", ["pressure2/m19_lowdays.csv", "pressure2/m19_lowdays_daily.csv", "pressure2/m19_runs.csv", "pressure2/m19_rec0_tail.csv", "pressure2/m19_rates.csv", "pressure2/m19_perm.csv", "pressure2/m19_bg.csv", "pressure2/m19_summary.txt"]),
    ("pm2_m19_extra.py", [], False, "M19 extras for Appendix B: recorder 0 season ratio without its last 15 days, its earlier low days", ["pressure2/m19_extra_summary.txt"]),
    ("pm2_m16_shape.py", [], False, "band shape against the outside share in quiet windows (M16)", ["pressure2/m16_rec.csv", "pressure2/m16_site.csv", "pressure2/m16_summary.txt"]),
    ("pm2_fig_inout.py", [], False, "Figure 1", ["pressure2/fig_inout.png"]),
    ("pm2_fig3.py", [], False, "Figure 2 (twelve Richards Bay windows)", ["pressure2/fig3_cases12.png", "pressure2/fig3_cases12.csv"]),
    ("pm2_fig_lowstate.py", [], False, "Figure 3 (recorder 2 low state)", ["pressure2/fig_lowstate.png"]),
    ("pm2_m15_table2.py", ["post"], False, "Table 1 as printed in the write-up", []),
    ("pm2_m15_table2.py", ["pre"], False, "Table 1 before the screen (Supplement S5)", []),
]


def outputs():
    seen = []
    for _, _, _, _, outs in STEPS:
        for o in outs:
            if o not in seen:
                seen.append(o)
    return seen


def do_list():
    print("Saved predictions (rebuilt with --recompute; not in the code archive):")
    for p in SAVED:
        print("  ", p.relative_to(R))
    print("Built by run_all.py steps 1-4 from public data:")
    for p in RAW:
        print("  ", p.relative_to(R))
    print("\nSteps (I = inference, only with --recompute):")
    for i, (s, a, inf, what, outs) in enumerate(STEPS, 1):
        print(f"{i:2d}. {'I' if inf else ' '} {s} {' '.join(a)}  - {what}")
        for o in outs:
            print(f"        out/zindi_explore10/{o}")


def snapshot(dest):
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for o in outputs():
        src = E / o
        if src.exists():
            (dest / o).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / o)
            n += 1
    print(f"snapshot: {n} files -> {dest}")


def _same_table(a, b):
    import numpy as np
    import pandas as pd
    x = pd.read_csv(a, keep_default_na=False, na_values=[""])
    y = pd.read_csv(b, keep_default_na=False, na_values=[""])
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False, f"shape {x.shape} vs {y.shape}"
    worst = 0.0
    for c in x.columns:
        u, v = x[c].to_numpy(), y[c].to_numpy()
        if np.issubdtype(u.dtype, np.number) and np.issubdtype(v.dtype, np.number):
            u, v = u.astype(float), v.astype(float)
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                return False, f"NaN pattern differs in {c}"
            m = ~np.isnan(u)
            if m.any():
                d = float(np.max(np.abs(u[m] - v[m]) / np.maximum(1.0, np.abs(v[m]))))
                worst = max(worst, d)
        elif not (pd.Series(u, dtype=object).fillna("<NA>").astype(str)
                  == pd.Series(v, dtype=object).fillna("<NA>").astype(str)).all():
            return False, f"text differs in {c}"
    return worst <= 1e-9, f"max rel diff {worst:.1e}"


def _same_image(a, b):
    """Pixel comparison: the largest absolute difference over all channels (0-255)."""
    import numpy as np
    from PIL import Image
    x, y = np.asarray(Image.open(a).convert("RGBA"), dtype=np.int16), np.asarray(Image.open(b).convert("RGBA"), dtype=np.int16)
    if x.shape != y.shape:
        return False, f"figure, size {x.shape[1]}x{x.shape[0]} vs {y.shape[1]}x{y.shape[0]}"
    d = int(np.abs(x - y).max())
    n = int((np.abs(x - y).max(axis=2) > 0).sum())
    return d == 0, f"figure, max pixel difference {d}" + ("" if d == 0 else f" on {n} pixels")


def compare(ref):
    bad = 0
    for o in outputs():
        a, b = E / o, ref / o
        if not b.exists():
            print(f"  ----  {o} (not in snapshot)")
            continue
        if not a.exists():
            print(f"  MISS  {o}")
            bad += 1
            continue
        if o.endswith(".csv"):
            ok, note = _same_table(a, b)
        elif o.endswith(".png"):
            ok, note = _same_image(a, b)
        else:
            ok = filecmp.cmp(a, b, shallow=False)
            note = "identical" if ok else "text differs"
        print(f"  {'OK  ' if ok else 'DIFF'}  {o}  {note}")
        bad += 0 if ok else 1
    print(f"compare: {'all match' if bad == 0 else f'{bad} differ'}")
    return bad == 0


def run_steps(recompute):
    missing = [p for p in RAW if not p.exists()]
    if not recompute:
        missing += [p for p in SAVED if not p.exists()]
    if missing:
        print("missing inputs:\n  " + "\n  ".join(str(p.relative_to(R)) for p in missing))
        print("run run_all.py steps 1-4 first, and use --recompute when the saved predictions are not there")
        sys.exit(2)
    for s, a, inf, what, _ in STEPS:
        if inf and not recompute:
            print(f"[skip, saved] {s}")
            continue
        cmd = [sys.executable, "-u", str(Z / s)] + a
        print(f"[run] {s} {' '.join(a)} - {what}", flush=True)
        rc = subprocess.run((GATE if inf else []) + cmd, cwd=R, env=ENV).returncode
        if rc:
            print(f"step failed: {s} (exit {rc})")
            sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--writeup", type=Path)
    ap.add_argument("--no-run", action="store_true", help="only snapshot / compare / writeup check")
    a = ap.parse_args()
    if a.list:
        do_list()
        return
    if a.snapshot:
        snapshot(a.snapshot)
    if not a.no_run:
        run_steps(a.recompute)
    ok = True
    if a.compare:
        ok &= compare(a.compare)
    if a.writeup:
        for cmd in ([str(Z / "pm2_m15_check.py"), str(a.writeup)],
                    [str(Z / "pm2_m15_table2.py"), "post", "--check", str(a.writeup)]):
            ok &= subprocess.run([sys.executable, "-u"] + cmd, cwd=R, env=ENV).returncode == 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
