"""Train leave-one-station-out CNNs (St Francis, Richards Bay) through the gate; output out/zindi_work/<name>_log.json and _cnn.pt.
11-20（方針 11-20 朝の 5(c)）: CNN で局を本当に外した学習。旧 5 本の作り（synE+synC、train_cnn_lite.py）・幅 32・16 周。
St_Francis（録音機 7）→ Richards Bay（録音機 0,1,2）の順に 1 本ずつ gate 経由で流す。
外した局の窓で share の RMSE・AUC・種類別 RMSE が _log.json に出る（gbm_loso.csv と並べる）。
使い方: python zindi_noise/run_cnn_loso.py（切り離して起動）
"""
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
W = R / "out" / "zindi_work"
RUNS = [("cnnloso_stfrancis", "7"), ("cnnloso_richards", "0,1,2")]
for name, recs in RUNS:
    if (W / f"{name}_log.json").exists():
        continue
    env = dict(os.environ, CNN_SEED="0", CNN_WIDTH="32", CNN_VAL_RECS=recs, CNN_VAL_N="40000")
    cmd = [sys.executable, str(R / "tools" / "gate.py"), "--", sys.executable, "-u",
           "zindi_noise/train_cnn_lite.py", "synE+synC", name, "16", "4"]
    print("[run_cnn_loso]", name, recs, time.strftime("%m-%d %H:%M"), flush=True)
    rc = subprocess.run(cmd, cwd=R, env=env).returncode
    if rc:
        sys.exit(rc)
print("[run_cnn_loso] done", time.strftime("%m-%d %H:%M"), flush=True)
