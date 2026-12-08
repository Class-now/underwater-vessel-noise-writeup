"""Train the second seed of the never-saw-Richards-Bay CNN through the gate; output out/zindi_work/<name>_log.json and _cnn.pt.
11-28（方針 11-28 朝の 5 M11）: Richards Bay を見ていないモデルの 2 シード目。
作りは run_cnn_loso.py の cnnloso_richards と同じ（synE+synC、train_cnn_lite.py、幅 32・16 周、録音機 0,1,2 を外す）で seed だけ 1。
提出はしない（地図の読みの不確かさの計算。ライトアップの 4 節・付録 D 用）。12/2 10:00 までに終わらなければ止める（方針 5 の落とすとき）。
使い方: py -3 zindi_noise/run_cnn_m11.py（切り離して起動。gate 経由）
"""
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
W = R / "out" / "zindi_work"
name, recs = "cnnloso_richards_s1", "0,1,2"
if (W / f"{name}_log.json").exists():
    print("[run_cnn_m11] already done", flush=True)
    sys.exit(0)
env = dict(os.environ, CNN_SEED="1", CNN_WIDTH="32", CNN_VAL_RECS=recs, CNN_VAL_N="40000")
cmd = [sys.executable, str(R / "tools" / "gate.py"), "--", sys.executable, "-u",
       "zindi_noise/train_cnn_lite.py", "synE+synC", name, "16", "4"]
print("[run_cnn_m11]", name, recs, time.strftime("%m-%d %H:%M"), flush=True)
rc = subprocess.run(cmd, cwd=R, env=env).returncode
print("[run_cnn_m11] exit", rc, time.strftime("%m-%d %H:%M"), flush=True)
sys.exit(rc)
