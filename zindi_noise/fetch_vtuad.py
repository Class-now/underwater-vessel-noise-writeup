"""Download the VTUAD v1.3.2 strict-interval vessel zip (Zenodo 23037895) in parallel ranges; output data/vtuad/vtuad_strict_wav_vessel.zip.
VTUAD v1.3.2（Zenodo 23037895, CC BY 4.0）の strict-interval 船舶クリップ zip を並列 Range で落とし、
3 分割を連結して data/vtuad/vtuad_strict_wav_vessel.zip にする。途中から再開できる。

使い方: python zindi_noise/fetch_vtuad.py [並列数]
"""
import concurrent.futures as cf
import hashlib
import sys
import urllib.request
from pathlib import Path

REC = "https://zenodo.org/api/records/23037895/files/{}/content"
PARTS = [("vtuad_strict_wav_vessel.zip.part01", 1237445900),
         ("vtuad_strict_wav_vessel.zip.part02", 1237445900),
         ("vtuad_strict_wav_vessel.zip.part03", 1237445899)]
OUT = Path(__file__).resolve().parent.parent / "data" / "vtuad"
CHUNK = 32 * 2**20
SHA = "96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6"


def fetch(url, path, lo, hi):
    done = path.with_suffix(path.suffix + f".{lo}.ok")
    if done.exists():
        return 0
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != hi - lo + 1:
                raise IOError(f"short {len(data)}")
            with open(path, "r+b") as f:
                f.seek(lo)
                f.write(data)
            done.touch()
            return len(data)
        except Exception as e:  # noqa: BLE001
            print("retry", path.name, lo, attempt, e, flush=True)
    raise RuntimeError(f"failed {path.name} {lo}")


def main():
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, size in PARTS:
        p = OUT / name
        if not p.exists() or p.stat().st_size != size:
            with open(p, "ab") as f:
                f.truncate(size)
        for lo in range(0, size, CHUNK):
            jobs.append((REC.format(name), p, lo, min(size, lo + CHUNK) - 1))
    got = 0
    with cf.ThreadPoolExecutor(nj) as ex:
        for i, n in enumerate(ex.map(lambda a: fetch(*a), jobs)):
            got += n
            if i % 10 == 0:
                print(f"{i + 1}/{len(jobs)} chunks, {got / 2**30:.2f} GB this run", flush=True)
    full = OUT / "vtuad_strict_wav_vessel.zip"
    h = hashlib.sha256()
    with open(full, "wb") as w:
        for name, _ in PARTS:
            with open(OUT / name, "rb") as r:
                while b := r.read(2**24):
                    h.update(b)
                    w.write(b)
    ok = h.hexdigest() == SHA
    print("sha256", "OK" if ok else "MISMATCH " + h.hexdigest(), flush=True)
    if ok:
        for name, _ in PARTS:
            (OUT / name).unlink()
        for f in OUT.glob("*.ok"):
            f.unlink()


if __name__ == "__main__":
    main()
