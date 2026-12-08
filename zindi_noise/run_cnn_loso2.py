"""Train two more leave-stations-out CNNs (cnnloso_dbs, cnnloso_scs) through the gate; output out/zindi_work/<name>_log.json and _cnn.pt.
11-25（方針 11-25 昼の M3 分岐 A）: 地図を学習の外で引くための局外し CNN を 2 本足す。
作りは run_cnn_loso.py と同じ（synE+synC、train_cnn_lite.py、幅 32・16 周、seed 0）。提出はしない（ライトアップ用）。
録音機は機器単位で、Bird Island と St Croix Island は機器 4・5 を共有する（sa_windows.npz の rec_names）。
 ① cnnloso_dbs: 録音機 3（Durban）・4（Bird Island＋St Croix の一部）・9（Sea Point）
 ② cnnloso_scs: 録音機 5（St Croix＋Bird Island 133 窓）・6（St Croix）・10（Saldanha Bay の 2 台目）
 Fish Hoek は録音機 8（Saldanha の 1 台目と共有）で、最終 A・cnn2_mix が学習で見ていない。
既存の cnnloso_richards（0,1,2）・cnnloso_stfrancis（7）・cnn2_mix（0,8 を見ていない）と合わせて 11 台すべてに「見ていないモデル」がそろう。
使い方: py -3 zindi_noise/run_cnn_loso2.py（切り離して起動。1 本ずつ gate 経由）
"""
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
W = R / "out" / "zindi_work"
RUNS = [("cnnloso_dbs", "3,4,9"), ("cnnloso_scs", "5,6,10")]
for name, recs in RUNS:
    if (W / f"{name}_log.json").exists():
        continue
    env = dict(os.environ, CNN_SEED="0", CNN_WIDTH="32", CNN_VAL_RECS=recs, CNN_VAL_N="40000")
    cmd = [sys.executable, str(R / "tools" / "gate.py"), "--", sys.executable, "-u",
           "zindi_noise/train_cnn_lite.py", "synE+synC", name, "16", "4"]
    print("[run_cnn_loso2]", name, recs, time.strftime("%m-%d %H:%M"), flush=True)
    rc = subprocess.run(cmd, cwd=R, env=env).returncode
    if rc:
        sys.exit(rc)
print("[run_cnn_loso2] done", time.strftime("%m-%d %H:%M"), flush=True)
