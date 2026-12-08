"""Inference only: rebuild final A (the solution) and final B (diagnostic, not selected) from the saved checkpoints.

  final_A_cnn23456_seedavg.csv  = mean of 5 CNN seeds (width 32) for both columns   (public 0.9240)
  final_B_blend_old5_cnn11.csv  = share: 1/2 seed-average + 1/2 cnn11 (width 48);
                                  score: cnn11 alone                                 (public 0.9261)

Each test window is used on its own (fixed per-window transform + forward pass, averaged with its
time-reversed copy). Nothing is fitted, calibrated or pseudo-labelled on the test inputs.

Usage: python zindi_noise/release/predict.py [--ckpt out/zindi_work] [--threads 4]
Needs: data/zindi-underwater-noise/Test.csv and the six *_cnn.pt files.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]  # repository root (contains zindi_noise/, data/, out/)
SEEDS = ["cnn2_mix", "cnn3_mix_s1", "cnn4_mix_s2", "cnn5_mix_s3", "cnn6_mix_s4"]  # width 32, train_cnn.py
CNN11 = "cnn11_mix_noHMS"  # width 48, train_cnn_lite2.py


def prep(X):
    """Same as train_cnn.py: dB window (n,15,25), NaN = missing minute -> (n,3,15,25)."""
    X = X.astype(np.float32)
    m = np.isnan(X)
    med_b = np.nanmedian(X, axis=1, keepdims=True)
    Xf = np.where(m, med_b, X)
    rel = (Xf - Xf.min(axis=1, keepdims=True)) / 10
    lvl = (Xf - np.median(Xf.reshape(len(X), -1), axis=1)[:, None, None]) / 10
    return np.stack([rel, lvl, m.astype(np.float32)], 1)


class Net(nn.Module):  # identical to train_cnn.py / train_cnn_lite2.py
    def __init__(self, c=32):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())
        self.f = nn.Sequential(blk(3, c), blk(c, c), nn.MaxPool2d((1, 2)), blk(c, 2 * c), blk(2 * c, 2 * c),
                               nn.MaxPool2d(2), blk(2 * c, 2 * c))
        self.band = nn.Sequential(nn.Conv1d(3 * 15, c, 1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(4 * c + c, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2))

    def forward(self, x):
        h = self.f(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        b = self.band(x.permute(0, 1, 2, 3).reshape(len(x), -1, 25)).mean(2)
        o = self.head(torch.cat([h, b], 1))
        return torch.sigmoid(o[:, 0]), o[:, 1]


def run(path, width, P):
    net = Net(width)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    with torch.no_grad():
        s1, z1 = net(P)
        s2, z2 = net(P.flip(2))
    return np.clip(((s1 + s2) / 2).numpy(), 0, 1), torch.sigmoid((z1 + z2) / 2).numpy()


def check(df):
    cols = ["share_added_vessel", "score_added_vessel"]
    assert len(df) == 1500 and df["ID"].is_unique and not df.isna().any().any()
    assert ((df[cols] >= 0) & (df[cols] <= 1)).all().all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "out" / "zindi_work"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = Path(a.ckpt)
    test = pd.read_csv(ROOT / "data" / "zindi-underwater-noise" / "Test.csv", dtype={"ID": str})
    Xt = test[[c for c in test.columns if c != "ID"]].to_numpy(np.float64).reshape(-1, 15, 25)
    t0 = time.perf_counter()
    P = torch.from_numpy(prep(Xt))
    S, Z = zip(*[run(ck / f"{n}_cnn.pt", 32, P) for n in SEEDS])
    s11, z11 = run(ck / f"{CNN11}_cnn.pt", 48, P)
    sec = time.perf_counter() - t0
    out = ROOT / "out" / "final"
    out.mkdir(parents=True, exist_ok=True)
    A = pd.DataFrame({"ID": test["ID"], "share_added_vessel": np.clip(np.mean(S, 0), 0, 1),
                      "score_added_vessel": np.mean(Z, 0)})
    B = pd.DataFrame({"ID": test["ID"], "share_added_vessel": np.clip(A["share_added_vessel"] / 2 + s11 / 2, 0, 1),
                      "score_added_vessel": np.clip(z11, 0, 1)})
    for name, df in (("final_A_cnn23456_seedavg", A), ("final_B_blend_old5_cnn11", B)):
        check(df)
        df.to_csv(out / f"{name}.csv", index=False)
        print("wrote", out / f"{name}.csv", "share E[p^2] %.4f" % (df["share_added_vessel"] ** 2).mean())
    print("inference: 6 models x 2 (time flip) on 1,500 windows, %d threads: %.2f s" % (a.threads, sec))


if __name__ == "__main__":
    main()
