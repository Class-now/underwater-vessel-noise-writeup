"""train_cnn_lite.py drawing fresh synthetic windows from a large pool every epoch; same inputs and outputs.
train_cnn_lite.py に「周ごとに新しい合成」を足した版（11-18 午後 B、synF 用）: 大きな合成の池（複数の _raw を + で
つなぐ）から、周ごとに CNN_EPOCH_N 件（既定 240000）を新しく引いて学習する（同じ窓を何周も見ない）。検証は CNN_VAL_N 件（既定 40000）に間引く。
以下は元の説明。
train_cnn.py の省メモリ版（11-18）: X を float16 のまま持ち、prep をバッチごとにかける（全量の 3ch float32 を作らない）。
環境変数 CNN_WIDTH（既定 32）・CNN_SUB（学習データの間引き、試験用）。
元の説明: 生の 15x25 を見る小さい CNN（share の回帰＋船有無 z の分類の 2 頭）。gen_raw3.py のデータで学習する。
検証は train4.py と同じ、背景の録音機 2 台を外した hold-out（rng 42）。
使い方: python zindi_noise/train_cnn.py <データ名（_raw を除く、+ で複数）> <出力名> [エポック] [スレッド]
出力: out/zindi/<出力名>.csv、out/zindi_work/<出力名>_log.json・_cnn.pt
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
datas, name = sys.argv[1].split("+"), sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
torch.manual_seed(int(os.environ.get("CNN_SEED", "0")))
np.random.seed(int(os.environ.get("CNN_SEED", "0")))
t0 = time.time()


def prep(X):
    """dB の窓 (n,15,25)、NaN は欠けた分 → 3 チャネル (n,3,15,25)。
    0: 帯域ごとの時間最小からの持ち上がり /10、1: 窓全体の中央値からの水準 /10、2: 欠けの印。"""
    X = X.astype(np.float32)
    m = np.isnan(X)
    med_b = np.nanmedian(X, axis=1, keepdims=True)
    Xf = np.where(m, med_b, X)
    rel = (Xf - Xf.min(axis=1, keepdims=True)) / 10
    lvl = (Xf - np.median(Xf.reshape(len(X), -1), axis=1)[:, None, None]) / 10
    return np.stack([rel, lvl, m.astype(np.float32)], 1)


parts = [np.load(W / f"{d}_raw.npz") for d in datas]
X = np.concatenate([p["X"].astype(np.float16) for p in parts])
y = np.concatenate([p["y"] for p in parts]).astype(np.float32)
z = np.concatenate([p["z"] for p in parts]).astype(np.float32)
kind = np.concatenate([p["kind"] for p in parts])
rec = np.concatenate([p["rec"] for p in parts])
rng = np.random.default_rng(42)
val_recs = rng.choice(int(rec.max()) + 1, size=2, replace=False)
va = np.isin(rec, val_recs)
tr = ~va
sub_n = int(os.environ.get("CNN_SUB", "0"))
if sub_n:
    keep = np.zeros(len(X), bool)
    keep[np.random.default_rng(1).choice(len(X), sub_n, replace=False)] = True
    tr &= keep
    va &= keep
val_n = int(os.environ.get("CNN_VAL_N", "40000"))
if va.sum() > val_n:
    vi = np.flatnonzero(va)
    va = np.zeros(len(X), bool)
    va[np.random.default_rng(2).choice(vi, val_n, replace=False)] = True
epoch_n = int(os.environ.get("CNN_EPOCH_N", "240000"))
print(f"data {X.shape} train {tr.sum()} val {va.sum()} prep {time.time() - t0:.0f}s", flush=True)


class Net(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())
        self.f = nn.Sequential(blk(3, c), blk(c, c), nn.MaxPool2d((1, 2)), blk(c, 2 * c), blk(2 * c, 2 * c),
                               nn.MaxPool2d(2), blk(2 * c, 2 * c))
        self.band = nn.Sequential(nn.Conv1d(3 * 15, c, 1), nn.GELU())  # 帯域ごとの時間軌跡をそのまま見る枝
        self.head = nn.Sequential(nn.Linear(4 * c + c, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2))

    def forward(self, x):
        h = self.f(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        b = self.band(x.permute(0, 1, 2, 3).reshape(len(x), -1, 25)).mean(2)
        o = self.head(torch.cat([h, b], 1))
        return torch.sigmoid(o[:, 0]), o[:, 1]


net = Net(int(os.environ.get("CNN_WIDTH", "32")))
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
tr_idx = np.flatnonzero(tr)
ytr, ztr = torch.from_numpy(y[tr]), torch.from_numpy(z[tr])
Xva = X[va]
bs = 512
epoch_n = min(epoch_n, len(tr_idx))
steps = epochs * ((epoch_n + bs - 1) // bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
bce = nn.BCEWithLogitsLoss()


def predict(Xs):
    net.eval()
    out_s, out_z = [], []
    with torch.no_grad():
        for i in range(0, len(Xs), 4096):
            xb = torch.from_numpy(prep(Xs[i:i + 4096]))
            s1, z1 = net(xb)
            s2, z2 = net(xb.flip(2))  # 時間反転の平均（合成は反転を等確率で入れている）
            out_s.append(((s1 + s2) / 2).numpy())
            out_z.append(torch.sigmoid((z1 + z2) / 2).numpy())
    net.train()
    return np.concatenate(out_s), np.concatenate(out_z)


from sklearn.metrics import roc_auc_score  # noqa: E402

best, best_state, hist = 9.0, None, []
for ep in range(epochs):
    perm = torch.randperm(len(tr_idx))[:epoch_n]
    tl = 0.0
    for i in range(0, len(perm), bs):
        idx = perm[i:i + bs]
        xb = torch.from_numpy(prep(X[tr_idx[idx.numpy()]]))
        if np.random.rand() < 0.5:
            xb = xb.flip(2)
        s, zl = net(xb)
        loss = ((s - ytr[idx]) ** 2).mean() + 0.05 * bce(zl, ztr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tl += float(loss.detach()) * len(idx)
    pv, pz = predict(Xva)
    rmse = float(np.sqrt(((pv - y[va]) ** 2).mean()))
    auc = float(roc_auc_score(z[va], pz))
    hist.append([ep, tl / epoch_n, rmse, auc])
    print(f"ep {ep} train {tl / epoch_n:.4f} val RMSE {rmse:.4f} AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if rmse < best:
        best = rmse
        best_state = {k: v.clone() for k, v in net.state_dict().items()}

net.load_state_dict(best_state)
pv, pz = predict(Xva)
by_kind = {int(k): float(np.sqrt(((pv - y[va]) ** 2)[kind[va] == k].mean())) for k in range(4)}
test = pd.read_csv(ROOT / "data" / "zindi-underwater-noise" / "Test.csv", dtype={"ID": str})
Xt = test[[c for c in test.columns if c != "ID"]].to_numpy(np.float64).reshape(-1, 15, 25)
pt, zt = predict(Xt)
pt = np.clip(pt, 0, 1)
sub = pd.DataFrame({"ID": test["ID"], "share_added_vessel": pt, "score_added_vessel": zt})
assert sub["ID"].is_unique and np.isfinite(sub.iloc[:, 1:].to_numpy()).all() and len(sub) == 1500
sub.to_csv(ROOT / "out" / "zindi" / f"{name}.csv", index=False)
torch.save(best_state, W / f"{name}_cnn.pt")
log = dict(name=name, data=datas, holdout_rmse=best, zero_rmse=float(np.sqrt((y[va] ** 2).mean())),
           rmse_by_kind=by_kind, auc=float(roc_auc_score(z[va], pz)), hist=hist, seconds=round(time.time() - t0),
           test_pred=dict(mean=float(pt.mean()), e2=float((pt ** 2).mean()), z_mean=float(zt.mean())))
(W / f"{name}_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log), flush=True)
