"""Turn VTUAD strict-interval WAVs (read from the zip) into 25 band powers every 10 s, as in the starter notebook; output .npz.
VTUAD の strict-interval WAV（zip のまま読む）を starter notebook と同じ方法で帯域パワーにする。
2 秒の非重複区間・Hann 窓の片側 PSD を帯域ごとに積分。時間伸縮に使うため 10 秒ごと（5 区間平均）で保存する
（1 分値はこの 6 個の平均で starter の minute_band_power と一致する）。

使い方: python zindi_noise/vtuad_bands.py <vtuad_strict_wav_vessel.zip> <出力.npz> [n_jobs]
出力: clip ごとの (n10s, 25) の線形パワー（float32）、clip 名、ラベル。
"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def band_power_10s(x, fs):
    from scipy.signal import periodogram
    seg = int(2 * fs)
    n = x.size // (5 * seg)
    if n == 0:
        return np.zeros((0, 25), np.float32)
    s = x[: n * 5 * seg].reshape(-1, seg)
    f, psd = periodogram(s, fs=fs, window="hann", detrend="constant", return_onesided=True,
                         scaling="density", axis=1)
    df = f[1] - f[0]
    out = np.full((len(s), 25), np.nan)
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10**0.05, c * 10**0.05
        m = (f >= lo) & (f < hi)
        if hi <= fs / 2 and m.any():
            out[:, b] = psd[:, m].sum(axis=1) * df
    return out.reshape(n, 5, 25).mean(axis=1).astype(np.float32)


def work(args):
    zpath, name = args
    from scipy.io import wavfile
    with zipfile.ZipFile(zpath) as z:
        data = z.read(name)
    fs, x = wavfile.read(io.BytesIO(data))
    if x.ndim > 1:
        x = x[:, 0]
    x = x.astype(np.float64)
    if np.issubdtype(x.dtype, np.integer):
        pass
    return name, int(fs), band_power_10s(x, fs)


def main():
    zpath, out = sys.argv[1], sys.argv[2]
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".wav")]
    print(len(names), "wav", flush=True)
    res = {}
    with ProcessPoolExecutor(nj) as ex:
        for i, (name, fs, p) in enumerate(ex.map(work, [(zpath, n) for n in names], chunksize=4)):
            res[name] = (fs, p)
            if i % 50 == 0:
                print(i, name, fs, p.shape, flush=True)
    keys = sorted(res)
    np.savez_compressed(out, names=np.array(keys), fs=np.array([res[k][0] for k in keys]),
                        lens=np.array([len(res[k][1]) for k in keys]),
                        power=np.concatenate([res[k][1] for k in keys]))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
