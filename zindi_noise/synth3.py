"""Synthetic windows v3: South African background plus VTUAD vessel clips (counted) and background clips as decoys (not counted).
合成 v3: 船クリップ（share に数える）に加えて、VTUAD の background クラスのクリップを
「おとり」（足すが share には数えない）として入れる。

根拠（NOTES 11-10）: テスト窓のほぼ全部に VTUAD 由来の形の持ち上がりが見えるのに正解の二乗平均は 0.06。
公開 LB の 2 本の値は「見えている付加の 1/3 ほどだけが正解に数えられる」と置くと合う。
データページ「Some windows have no added passage reference, and other acoustic activity can also be present」。

窓の種類: none（付加なし）/ decoy（おとりだけ）/ vessel（船だけ）/ both。
y = 船クリップ由来のエネルギー総和 / 混合エネルギー総和（観測セル）。z = 船クリップの有無。
"""
import numpy as np

LOGF = 1.5 + 0.1 * np.arange(25)


def load_clips(path):
    vt = np.load(path)
    lens = vt["lens"]
    off = np.r_[0, np.cumsum(lens)]
    pw = vt["power"].astype(np.float64)
    clips = [pw[off[i]:off[i + 1]] for i in range(len(lens))]
    keep = [i for i, c in enumerate(clips) if len(c) >= 6 and np.isfinite(c).all() and (c > 0).all()]
    return clips, np.array(keep)


class Synth3:
    def __init__(self, sa_path, vt_path, bg_path, cfg=None):
        sa = np.load(sa_path)
        self.bg = sa["win"].astype(np.float32)
        self.rec = sa["rec"]
        cnt = np.bincount(self.rec, minlength=self.rec.max() + 1)
        w = 1.0 / np.sqrt(cnt[self.rec])
        self.bg_p = w / w.sum()
        self.vclips, self.vkeep = load_clips(vt_path)
        self.gclips, self.gkeep = load_clips(bg_path)
        self.vlen = np.array([len(self.vclips[i]) for i in self.vkeep])
        self.cfg = dict(p_none=0.08, p_decoy=0.50, p_vessel=0.34, p_both=0.08,
                        snr_lo=-18.0, snr_hi=12.0, tilt=4.0, bump=2.0,
                        stretch_lo=0.7, stretch_hi=1.4, p_env=0.3, lvl_jitter=3.0)
        if cfg:
            self.cfg.update(cfg)

    def traj(self, rng, c):
        """10 秒刻みのクリップ c (T,25) を窓の 15 分 x 25 帯域（線形）に置く。"""
        cfg = self.cfg
        if rng.random() < 0.5:
            c = c[::-1]
        s = np.exp(rng.uniform(np.log(cfg["stretch_lo"]), np.log(cfg["stretch_hi"])))
        T = len(c)
        dur = T * s / 6.0
        start = rng.uniform(-0.6 * dur, 15 - 0.4 * min(dur, 15))
        if dur > 15 and rng.random() < 0.5:
            start = rng.uniform(15 - dur, 0)
        if rng.random() < 0.5:  # 分の境界にそろえる（主催が完全な分だけを使った場合）
            start = np.round(start)
        tc = start + (np.arange(T) + 0.5) * s / 6.0
        tq = (np.arange(90) + 0.5) / 6.0
        lp = np.log(c)
        v = np.empty((90, 25))
        for b in range(25):
            v[:, b] = np.interp(tq, tc, lp[:, b], left=-np.inf, right=-np.inf)
        v = np.exp(v)
        if rng.random() < cfg["p_env"]:
            mu = rng.uniform(start, start + dur)
            sig = rng.uniform(0.15, 0.6) * dur
            env_db = -rng.uniform(5, 25) * ((tq - mu) / sig) ** 2 / 2
            v *= 10 ** (np.maximum(env_db, -40) / 10)[:, None]
        v = v.reshape(15, 6, 25).mean(axis=1)
        tilt = rng.uniform(-cfg["tilt"], cfg["tilt"]) * (LOGF - 2.7)
        bump = np.zeros(25)
        for k in range(1, 4):
            bump += rng.normal(0, cfg["bump"] / k) * np.cos(np.pi * k * (LOGF - 1.5) / 2.4 + rng.uniform(0, 2 * np.pi))
        return v * 10 ** ((tilt + bump) / 10)[None, :]

    def vessel(self, rng):
        i = int(rng.choice(self.vkeep))
        return self.traj(rng, self.vclips[i]), i

    def decoy(self, rng):
        i = int(rng.choice(self.gkeep))
        c = self.gclips[i]
        L = min(int(rng.choice(self.vlen)), len(c))  # 長さは船クリップの分布に合わせる
        a = int(rng.integers(0, len(c) - L + 1))
        return self.traj(rng, c[a:a + L]), i

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        pk = np.array([cfg["p_none"], cfg["p_decoy"], cfg["p_vessel"], cfg["p_both"]])
        pk = pk / pk.sum()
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
            if kind[i] in (1, 3):
                V, _ = self.decoy(rng)
                vs = V[mask].sum()
                if vs > 0:
                    D = 10 ** (rng.uniform(cfg["snr_lo"], cfg["snr_hi"]) / 10) * bsum / vs * V
            M = B + A + D
            a = A[mask].sum()
            y[i] = a / M[mask].sum()
            z[i] = a > 0
            xd = np.round(10 * np.log10(M), 1)
            xd[~mask] = np.nan
            X[i] = xd
        return X, y, z, kind, clip, self.rec[bgi]
