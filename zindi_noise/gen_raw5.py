"""Write synth5 (synG) synthetic windows as raw 15x25 dB arrays; input sa_windows.npz, VTUAD and HearMyShip, output out/zindi_work/<name>_raw.npz.
synth5（synG）の合成窓を生の 15x25 のまま保存する（train_cnn_lite2.py 用）。
使い方: python zindi_noise/gen_raw5.py <名前> <件数> <n_jobs> <設定 JSON> <seed 起点> <train|heldout> [val_only]
 train: split の学習側クリップだけを使う。heldout: 外したクリップだけを使う。
 val_only=1 なら背景を検証の録音機 2 台（train_cnn の rng 42）に絞る。
クリップの分け方は clip_split() で固定（船は番号の連続 20 本ずつの塊の 2 割、おとりは 16 本中 4 本、HearMyShip は 2 割）。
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


def clip_split():
    vn = np.load(W / "vtuad_bands.npz")["names"]
    vid = np.array([int(Path(str(s)).stem) for s in vn])
    blk = vid // 20  # 隣り合う番号は同じ元録音の継ぎ合わせのことがあるので塊で分ける
    ub = np.unique(blk)
    hold_b = np.random.default_rng(2026).choice(ub, size=max(1, round(0.2 * len(ub))), replace=False)
    v_hold = np.flatnonzero(np.isin(blk, hold_b))
    g_hold = np.random.default_rng(2027).choice(16, size=4, replace=False)
    from synth5 import load_hms
    nh = len(load_hms()[0])
    h_hold = np.random.default_rng(2028).choice(nh, size=round(0.2 * nh), replace=False)
    v_all, g_all, h_all = np.arange(len(vn)), np.arange(16), np.arange(nh)
    return dict(train=(np.setdiff1d(v_all, v_hold), np.setdiff1d(g_all, g_hold), np.setdiff1d(h_all, h_hold)),
                heldout=(v_hold, g_hold, h_hold),
                all=(v_all, g_all, h_all))  # 11-19: cnn10_synG_full 用（クリップを外さない）


def chunk(args):
    seed, n, cfg, side, val_only = args
    from synth5 import Synth5
    av, ag, ah = clip_split()[side]
    s = Synth5(W / "sa_windows.npz", W / "vtuad_bands.npz", W / "vtuad_bg_bands.npz", cfg=cfg,
               allow_v=av, allow_g=ag, allow_h=ah)
    if val_only:
        vr = np.random.default_rng(42).choice(int(s.rec.max()) + 1, size=2, replace=False)
        p = s.bg_p * np.isin(s.rec, vr)
        s.bg_p = p / p.sum()
    X, y, z, kind, clip, rec = s.sample(n, seed)
    return X.astype(np.float16), y, z, kind, clip, rec


def main():
    name, N, nj = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cfg, seed0, side = json.loads(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    val_only = len(sys.argv) > 7 and sys.argv[7] == "1"
    t0 = time.time()
    per = 4000
    jobs = [(seed0 + i, min(per, N - i * per), cfg, side, val_only) for i in range((N + per - 1) // per)]
    parts = []
    with ProcessPoolExecutor(nj) as ex:
        for i, r in enumerate(ex.map(chunk, jobs)):
            parts.append(r)
            if i % 10 == 0:
                print(f"chunk {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([p[j] for p in parts]) for j, k in enumerate(["X", "y", "z", "kind", "clip", "rec"])}
    np.savez(W / f"{name}_raw.npz", cfg=json.dumps(cfg), side=side, **out)
    print("saved", name, out["X"].shape, "y mean %.3f E2 %.4f" % (out["y"].mean(), (out["y"] ** 2).mean()),
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
