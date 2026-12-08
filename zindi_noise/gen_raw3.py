"""Write synth3 synthetic windows as raw 15x25 dB arrays; input sa_windows.npz and VTUAD bands, output out/zindi_work/<name>_raw.npz.
synth3 の合成窓を、特徴量にせず生の 15x25（dB、欠けた分は NaN）のまま保存する（CNN 用、train_cnn.py）。
使い方: python zindi_noise/gen_raw3.py <名前> <件数> [n_jobs] [設定 JSON] [seed 起点]
出力: out/zindi_work/<名前>_raw.npz（X float16, y, z, kind, clip, rec）
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
W = Path(__file__).resolve().parent.parent / "out" / "zindi_work"


def chunk(args):
    seed, n, cfg = args
    from synth3 import Synth3
    s = Synth3(W / "sa_windows.npz", W / "vtuad_bands.npz", W / "vtuad_bg_bands.npz", cfg=cfg)
    X, y, z, kind, clip, rec = s.sample(n, seed)
    return X.astype(np.float16), y, z, kind, clip, rec


def main():
    name, N = sys.argv[1], int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 50000
    t0 = time.time()
    per = 4000
    jobs = [(seed0 + i, min(per, N - i * per), cfg) for i in range((N + per - 1) // per)]
    parts = []
    with ProcessPoolExecutor(nj) as ex:
        for i, r in enumerate(ex.map(chunk, jobs)):
            parts.append(r)
            if i % 10 == 0:
                print(f"chunk {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([p[j] for p in parts]) for j, k in enumerate(["X", "y", "z", "kind", "clip", "rec"])}
    np.savez(W / f"{name}_raw.npz", cfg=json.dumps(cfg), **out)
    print("saved", name, out["X"].shape, "y mean %.3f E2 %.4f" % (out["y"].mean(), (out["y"] ** 2).mean()),
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
