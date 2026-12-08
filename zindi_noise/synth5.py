"""Synthetic windows v5 (synG): synth4 plus HearMyShip vessels with physically modelled passages; input data/hearmyship/vessels.json.
合成 v5（synG の土台、11-18 夕の方針 4）: synth4 から次を変える。
1. 船の出どころに HearMyShip（クロアチア・シベニク水道の小型船 1,100 隻、1/3 オクターブの音源レベル）を足す。
   要項 Data Description「You may use public acoustic data from ... Croatia's HearMyShip」「The test includes
   references from smaller craft and larger ships」。データは hearmyship.fer.hr の /api/vessels?page=all
   （data/hearmyship/vessels.json）。1 隻 1 本の静的なスペクトルなので、通過の時間変化は物理で作る:
   距離 r(t)=sqrt(d0^2+(v(t-tc))^2)、受信 = SL - 20log10 r - Thorp の吸収 x r、10 秒刻み、刻みごとに 0.7 dB の揺らぎ。
   d0 は 30〜1500 m（対数一様）、v は記録の速さ（無ければ 2〜8 m/s）。数値は物理と公開データから置き、テストに合わせない。
2. 帯域の揺らぎは帯域方向に滑らか（相関 4.5 帯域・SD 1.25 dB）。帯域ごと独立は旧モデルを壊す（診断 D の 3: AUC 0.67）。
3. 追加のおとりは 0/1 個（0.6/0.4）。診断 D の 2（複数の付加だけ）で AUC 0.92 と方針の基準 0.93 を割ったため。
4. クリップを外した検証（診断 E）のため、使ってよい船・おとりのクリップ番号を外から絞れる（allow_v / allow_g / allow_h）。
"""
import json
from pathlib import Path

import numpy as np

from synth4 import Synth4

BANDS = ["31.5", "40", "50", "63", "80", "100", "125", "160", "200", "250", "315", "400", "500", "630", "800",
         "1000", "1250", "1600", "2000", "2500", "3150", "4000", "5000", "6300", "8000"]
FREQ = 10 ** (1.5 + 0.1 * np.arange(25))
HMS = Path(__file__).resolve().parent.parent / "data" / "hearmyship" / "vessels.json"


def thorp_db_per_km(f_hz):
    f = f_hz / 1000.0
    f2 = f * f
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


def load_hms(path=HMS):
    v = json.loads(Path(path).read_text(encoding="utf-8"))["vessels"]
    S, spd = [], []
    for x in v:
        t = x.get("thirdOctaveData") or {}
        if all(t.get(b) is not None for b in BANDS):
            S.append([t[b] for b in BANDS])
            spd.append(x.get("speed") or np.nan)
    return np.array(S, np.float64), np.array(spd, np.float64)


class Synth5(Synth4):
    def __init__(self, *a, cfg=None, allow_v=None, allow_g=None, allow_h=None, **k):
        base = dict(p_extra_decoy=(0.6, 0.4), p_second_pass=0.25, fade_db=1.25, band_corr=4.5, p_hms=0.5)
        base.update(cfg or {})
        super().__init__(*a, cfg=base, **k)
        if allow_v is not None:
            self.vkeep = np.intersect1d(self.vkeep, allow_v)
            self.vlen = np.array([len(self.vclips[i]) for i in self.vkeep])
        if allow_g is not None:
            self.gkeep = np.intersect1d(self.gkeep, allow_g)
        self.hS, self.hv = load_hms()
        self.hkeep = np.arange(len(self.hS)) if allow_h is None else np.asarray(allow_h)
        self.absorb = thorp_db_per_km(FREQ)

    def fade(self, rng, V):
        tau = rng.uniform(1, 4)
        t = np.arange(15)
        Kt = np.exp(-0.5 * ((t[:, None] - t[None, :]) / tau) ** 2)
        b = np.arange(25)
        Kb = np.exp(-0.5 * ((b[:, None] - b[None, :]) / self.cfg["band_corr"]) ** 2)
        Lt = np.linalg.cholesky(Kt + 1e-6 * np.eye(15))
        Lb = np.linalg.cholesky(Kb + 1e-6 * np.eye(25))
        g = Lt @ rng.normal(0, 1, (15, 25)) @ Lb.T
        g = g / max(g.std(), 1e-9) * self.cfg["fade_db"]
        return V * 10 ** (g / 10)

    def hms_clip(self, rng, j):
        """HearMyShip の 1 隻を、10 秒刻みの通過のクリップ (T,25)（線形）にする。"""
        v = self.hv[j] if np.isfinite(self.hv[j]) and self.hv[j] > 0.5 else rng.uniform(2, 8)
        d0 = np.exp(rng.uniform(np.log(30), np.log(1500)))
        half = rng.uniform(1.5, 8) * 60  # 片側の秒数
        tt = np.arange(-half, half, 10.0) + rng.uniform(-60, 60)
        r = np.sqrt(d0 ** 2 + (v * tt) ** 2)
        db = self.hS[j][None, :] - 20 * np.log10(r)[:, None] - self.absorb[None, :] * r[:, None] / 1000
        db = db + rng.normal(0, 0.7, db.shape)
        return 10 ** (db / 10)

    def vessel(self, rng):
        if rng.random() < self.cfg["p_hms"]:
            j = int(rng.choice(self.hkeep))
            V = self.traj(rng, self.hms_clip(rng, j))
            if rng.random() < self.cfg["p_second_pass"]:
                V2 = self.traj(rng, self.hms_clip(rng, j))
                if V.sum() > 0 and V2.sum() > 0:
                    V = V + V2 * (V.sum() / V2.sum()) * 10 ** (rng.uniform(-6, 6) / 10)
            return self.fade(rng, V), 100000 + j
        return super().vessel(rng)
