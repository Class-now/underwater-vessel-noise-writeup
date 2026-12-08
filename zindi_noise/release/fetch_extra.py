"""Fetch the two external sources that fetch_vtuad.py does not cover.

1. VTUAD v1.3.2 background class (Zenodo record 23037895, CC BY 4.0), 926 MB
   -> data/vtuad/vtuad_strict_wav_background.zip
2. HearMyShip vessel catalogue (hearmyship.fer.hr, 1/3-octave source levels of 1,149 passes)
   -> data/hearmyship/vessels.json
   Only needed to retrain the width-48 model from scratch: gen_raw5.py opens it to fix the clip split
   (p_hms = 0, nothing is drawn from it). A failed fetch is reported and skipped.

Usage: python zindi_noise/release/fetch_extra.py
"""
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = [
    ("https://zenodo.org/api/records/23037895/files/vtuad_strict_wav_background.zip/content",
     ROOT / "data" / "vtuad" / "vtuad_strict_wav_background.zip"),
    ("https://hearmyship.fer.hr/api/vessels?page=all", ROOT / "data" / "hearmyship" / "vessels.json"),
]

for url, out in JOBS:
    if out.exists() and out.stat().st_size > 0:
        print("have", out)
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "zindi-noise-repro"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except Exception as e:
        if "hearmyship" not in url:
            raise
        tmp.unlink(missing_ok=True)
        print(f"skipped {url} ({e}); only needed to retrain the width-48 model from scratch")
        continue
    tmp.replace(out)
    print("saved", out, out.stat().st_size)
