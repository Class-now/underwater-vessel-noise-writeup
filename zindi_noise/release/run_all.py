"""Reproduce final A (Yce2vTbp = cnn23456_seedavg, the solution) and final B (THtr3GD5 = blend_old5_cnn11, diagnostic, not selected) from public data.

Run from the repository root (the folder that contains zindi_noise/ and tools/):
    python zindi_noise/release/run_all.py [--threads 4] [--skip-fetch]

Steps (each is skipped if its output already exists, so the script can be restarted):
  1. fetch VTUAD v1.3.2 strict vessel + background clips (Zenodo 23037895, CC BY 4.0) and the HearMyShip catalogue
  2. band powers of the clips (starter-notebook method, 10 s resolution)
  3. 15-minute background windows from the public South-African training data (no additions)
  4. synthetic pools synE / synC (240,000 windows each) and the four cnn11 pools (240,000 each)
  5. five CNN seeds on synE+synC (cnn2..cnn6) and cnn11 (lite2 trainer, width 48, seed 8)
  6. predict.py: seed average and the 1/2 + 1/2 blend from the checkpoints, with the file checks
Heavy steps go through tools/gate.py (one job at a time, waits for free memory).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
W = R / "out" / "zindi_work"
DATA = R / "data" / "zindi-underwater-noise"
VT = R / "data" / "vtuad"
PY = [sys.executable, "-u"]
GATE = [sys.executable, str(R / "tools" / "gate.py"), "--"]

CFG_C = {"p_decoy": 0.57, "p_vessel": 0.28, "p_both": 0.07, "snr_hi": 8, "snr_lo": -15}
CFG_E = dict(CFG_C, tilt=6.0, bump=3.0, stretch_lo=0.5, stretch_hi=2.0, p_env=0.4, lvl_jitter=4.0)
SEEDS = [("cnn2_mix", 0), ("cnn3_mix_s1", 1), ("cnn4_mix_s2", 2), ("cnn5_mix_s3", 3), ("cnn6_mix_s4", 4)]
POOLS11 = [("synKE0", dict(CFG_E, p_hms=0.0)), ("synKE1", dict(CFG_E, p_hms=0.0)),
           ("synKC0", dict(CFG_C, p_hms=0.0)), ("synKC1", dict(CFG_C, p_hms=0.0))]


def run(cmd, env=None, heavy=True):
    print("[run_all]", " ".join(str(c) for c in cmd[-6:]), flush=True)
    rc = subprocess.run((GATE if heavy else []) + [str(c) for c in cmd], cwd=R, env=env).returncode
    if rc:
        sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="4")
    ap.add_argument("--skip-fetch", action="store_true")
    a = ap.parse_args()
    th = a.threads
    W.mkdir(parents=True, exist_ok=True)
    (R / "out" / "zindi").mkdir(parents=True, exist_ok=True)

    # 1-2. external data -> band powers
    if not a.skip_fetch:
        if not (VT / "vtuad_strict_wav_vessel.zip").exists():
            run(PY + ["zindi_noise/fetch_vtuad.py", "8"], heavy=False)
        run(PY + [HERE / "fetch_extra.py"], heavy=False)
    if not (W / "vtuad_bands.npz").exists():
        run(PY + ["zindi_noise/vtuad_bands.py", VT / "vtuad_strict_wav_vessel.zip", W / "vtuad_bands.npz", th])
    if not (W / "vtuad_bg_bands.npz").exists():
        # the 16 background clips are long: one process (four ran out of memory with 10 GB free)
        run(PY + ["zindi_noise/vtuad_bands.py", VT / "vtuad_strict_wav_background.zip", W / "vtuad_bg_bands.npz", "1"])

    # 3. background windows (acoustics/*.parquet unpacked from South_African_Real_Acoustics.zip)
    if not (W / "sa_windows.npz").exists():
        run(PY + ["zindi_noise/sa_windows.py", DATA, W / "sa_windows.npz", "8000"])  # 8,000 per recorder: the 73,755 windows of Section 4

    # 4-5a. old five: synE (seed origin 50000) + synC (70000), train_cnn.py 16 epochs
    if not (W / "synE_raw.npz").exists():
        run(PY + ["zindi_noise/gen_raw3.py", "synE", "240000", th, json.dumps(CFG_E), "50000"])
    if not (W / "synC_raw.npz").exists():
        run(PY + ["zindi_noise/gen_raw3.py", "synC", "240000", th, json.dumps(CFG_C), "70000"])
    for name, seed in SEEDS:
        if not (W / f"{name}_cnn.pt").exists():
            run(PY + ["zindi_noise/train_cnn.py", "synE+synC", name, "16", th], env=dict(os.environ, CNN_SEED=str(seed)))

    # 4-5b. cnn11: four fresh pools with all clips, lite2 trainer
    if not (W / "cnn11_mix_noHMS_cnn.pt").exists():
        for k, (name, cfg) in enumerate(POOLS11):
            if not (W / f"{name}_raw.npz").exists():
                run(PY + ["zindi_noise/gen_raw5.py", name, "240000", th, json.dumps(cfg), str(300000 + 1000 * k), "all"])
        env = dict(os.environ, CNN_SEED="8", CNN_WIDTH="48", CNN_EPOCH_N="240000", CNN_VAL_N="40000")
        run(PY + ["zindi_noise/train_cnn_lite2.py", "+".join(n for n, _ in POOLS11), "cnn11_mix_noHMS", "16", th], env=env)

    # 6. inference-only rebuild of final A and final B (light)
    run(PY + [HERE / "predict.py", "--threads", th], heavy=False)


if __name__ == "__main__":
    main()
