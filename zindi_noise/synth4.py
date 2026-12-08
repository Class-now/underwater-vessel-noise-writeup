"""Synthetic windows v4 (synF): synth3 plus the two shapes named by diagnosis C3 (more lift intervals, less separable spectra).
合成 v4（synF、11-18）: synth3 に診断 C3 で名前の付いた 2 つの形だけを足す。

診断（explore9.py、out/zindi_explore9/summary.csv）:
- C2 分離性はテストのほうが低い（第 1 成分の割合の中央値 テスト 0.90・合成 0.91〜0.95、
  隣の分との dB 差の帯域間 SD テスト 1.65 dB・合成 1.2〜1.26）→「1 本のスペクトル x 包絡」ではない。
- C3 窓あたりの持ち上がりの区間が多い（テスト 2.24・2 区間以上 73%、合成 1.65〜1.9・44〜69%）。
  シード間 SD の上位 150 窓はさらに多い（2.45・79%）、帯域間 SD も大きい（2.51 dB）。
足す形（数値はテストに合わせず事前に置いた。スターター「Do not train or calibrate on test inputs」）:
1. 複数の付加: kind に関係なく、おとりを追加で 0〜2 個（確率 0.5/0.3/0.2）。船の窓は 0.25 の確率で同じクリップの
   別の通過（別の位置・伸縮）をもう 1 回足す（share に数える）。
2. 帯域ごとの揺らぎ（周波数選択性のフェージング）: 付加ごとに、帯域ごと・時間に滑らかな利得（SD fade_db dB、
   相関時間 1〜4 分）を掛ける。
"""
import numpy as np

from synth3 import Synth3


class Synth4(Synth3):
    def __init__(self, *a, cfg=None, **k):
        base = dict(p_extra_decoy=(0.5, 0.3, 0.2), p_second_pass=0.25, fade_db=2.0)
        base.update(cfg or {})
        super().__init__(*a, cfg=base, **k)

    def fade(self, rng, V):
        tau = rng.uniform(1, 4)
        t = np.arange(15)
        K = np.exp(-0.5 * ((t[:, None] - t[None, :]) / tau) ** 2)
        L = np.linalg.cholesky(K + 1e-6 * np.eye(15))
        g = L @ rng.normal(0, 1, (15, 25))
        g = g / max(g.std(), 1e-9) * self.cfg["fade_db"]
        return V * 10 ** (g / 10)

    def vessel(self, rng):
        V, i = super().vessel(rng)
        if rng.random() < self.cfg["p_second_pass"]:
            V2 = self.traj(rng, self.vclips[i])
            if V.sum() > 0 and V2.sum() > 0:
                V = V + V2 * (V.sum() / V2.sum()) * 10 ** (rng.uniform(-6, 6) / 10)
        return self.fade(rng, V), i

    def decoy(self, rng):
        V, i = super().decoy(rng)
        return self.fade(rng, V), i

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        pk = np.array([cfg["p_none"], cfg["p_decoy"], cfg["p_vessel"], cfg["p_both"]])
        pk = pk / pk.sum()
        pe = np.array(cfg["p_extra_decoy"])
        X = np.empty((n, 15, 25), np.float32)
        y = np.zeros(n, np.float32)
        z = np.zeros(n, np.int8)
        kind = rng.choice(4, size=n, p=pk).astype(np.int8)
        clip = np.full(n, -1, np.int32)
        bgi = rng.choice(len(self.bg), size=n, p=self.bg_p)
        for i in range(n):
            B = 10 ** ((self.bg[bgi[i]].astype(np.float64) + rng.normal(0, cfg["lvl_jitter"])) / 10)
            mask = np.ones(15, bool)
            u = rng.random()
            if u < 0.416:
                mask[0] = False
            elif u < 0.483:
                mask[14] = False
            elif u < 0.493:
                mask[rng.integers(1, 14)] = False
            bsum = B[mask].sum()
            A = np.zeros_like(B)
            D = np.zeros_like(B)
            if kind[i] in (2, 3):
                V, ci = self.vessel(rng)
                vs = V[mask].sum()
                if vs > 0:
                    A = 10 ** (rng.uniform(cfg["snr_lo"], cfg["snr_hi"]) / 10) * bsum / vs * V
                    clip[i] = ci
            nd = int(kind[i] in (1, 3)) + int(rng.choice(len(pe), p=pe / pe.sum()))
            for _ in range(nd):
                V, _ = self.decoy(rng)
                vs = V[mask].sum()
                if vs > 0:
                    D = D + 10 ** (rng.uniform(cfg["snr_lo"], cfg["snr_hi"]) / 10) * bsum / vs * V
            M = B + A + D
            a = A[mask].sum()
            y[i] = a / M[mask].sum()
            z[i] = a > 0
            xd = np.round(10 * np.log10(M), 1)
            xd[~mask] = np.nan
            X[i] = xd
        return X, y, z, kind, clip, self.rec[bgi]
