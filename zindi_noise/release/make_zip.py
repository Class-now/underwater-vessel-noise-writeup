"""Build the code zip for the write-up submission form (limit 10 MB per file), list its files and print its size.

    python zindi_noise/release/make_zip.py [out.zip] [--list-only]   # default out/zindi_release/zindi_noise_code.zip

Contents (paths inside the zip are relative to the repository root, so it unpacks into the same layout):
  - the scripts the README actually runs: release/run_all.py, predict.py, run_analysis.py,
    fetch_extra.py, this file, and every script those start or import (followed through `import x`,
    `from x import`, and `<name>.py` strings), plus the leave-station-out trainers named in the README
    table, and tools/gate.py
  - README.md, SUPPLEMENT.md, requirements.txt
  - checkpoints: the six final models and the five leave-station-out models of Section 4
  - the two submitted files and the small Section 4 outputs (thresholds, m15_numbers.csv, per-site tables)
Not in the zip: working notes, scripts no step calls, the large per-window tables (rebuilt by
`run_analysis.py --recompute`) and the data (public, fetched by run_all.py).
"""
import ast
import re
import sys
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[2]
Z = R / "zindi_noise"
REL = Z / "release"
W = R / "out" / "zindi_work"
E = R / "out" / "zindi_explore10"
LIMIT = 10 * 1024 * 1024

ENTRY = ["run_all.py", "predict.py", "run_analysis.py", "fetch_extra.py", "make_zip.py"]
# trainers of the leave-station-out checkpoints (README, "Seeds and settings"); not started by run_all.py
README_NAMED = ["train_cnn_lite.py", "run_cnn_loso.py", "run_cnn_loso2.py", "run_cnn_m11.py"]
DOCS = ["README.md", "SUPPLEMENT.md", "requirements.txt"]
CKPT = ["cnn2_mix", "cnn3_mix_s1", "cnn4_mix_s2", "cnn5_mix_s3", "cnn6_mix_s4", "cnn11_mix_noHMS",
        "cnnloso_richards", "cnnloso_richards_s1", "cnnloso_dbs", "cnnloso_scs", "cnnloso_stfrancis"]
SMALL = ["pressure/site_summary.csv", "pressure/site_ais.csv",
         "pressure2/m4_threshold.csv", "pressure2/m4_site.csv", "pressure2/m6c_line.csv", "pressure2/m6b.csv",
         "pressure2/m15_numbers.csv", "pressure2/m15_site.csv", "pressure2/m15_rec.csv", "pressure2/m15_lowstate.csv",
         "pressure2/m14_rec.csv", "pressure2/m14_site.csv", "pressure2/m12b_episodes.csv", "pressure2/m13b_probe.csv",
         "pressure2/m16_rec.csv", "pressure2/m16_site.csv", "pressure2/m15_peakhour.csv",
         "pressure2/m7_site.csv", "pressure2/m7_inout.csv", "pressure2/m10_types.csv",
         "pressure2/m17_days.csv", "pressure2/m17_month.csv", "pressure2/m17_ratio.csv"]
# summaries are added only when they are in English (the screen text of the analysis scripts)
SUMMARIES_EN = True
# the summaries the Section 4 steps write (m13_summary.txt is from a superseded step and is not shipped)
SUMMARIES = ["m7", "m9", "m11", "m12", "m12b", "m13b", "m14", "m15", "m16", "m17", "m18"]

PYS = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.py\b")


def _refs(src):
    """Local modules a script imports, and `<name>.py` strings in its code (docstrings and comments are not followed)."""
    tree = ast.parse(src)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                docs.add(id(body[0].value))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out |= set(PYS.findall(node.value))
    return out


def _local(name):
    for d in (REL, Z):
        p = d / f"{name}.py"
        if p.exists():
            return p
    return None


def scripts():
    todo = [REL / n for n in ENTRY] + [Z / n for n in README_NAMED]
    seen = []
    while todo:
        p = todo.pop(0)
        if p in seen or not p.exists():
            continue
        seen.append(p)
        for name in _refs(p.read_text(encoding="utf-8")):
            q = _local(name)
            if q is not None and q not in seen:
                todo.append(q)
    return sorted(seen)


def files():
    out = scripts()
    out += [REL / d for d in DOCS]
    out.append(R / "tools" / "gate.py")
    out += [W / f"{n}_cnn.pt" for n in CKPT]
    out += sorted((R / "out" / "final").glob("*.csv"))
    out += [E / s for s in SMALL]
    if SUMMARIES_EN:
        out += [E / "pressure2" / f"{n}_summary.txt" for n in SUMMARIES]
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dest = Path(args[0]) if args else R / "out" / "zindi_release" / "zindi_noise_code.zip"
    fs = files()
    missing = [f for f in fs if not f.exists()]
    if missing:
        print("missing:\n  " + "\n  ".join(str(m) for m in missing))
        sys.exit(2)
    for f in fs:
        print(f"{f.stat().st_size:>9}  {f.relative_to(R).as_posix()}")
    if "--list-only" in sys.argv:
        print(f"{len(fs)} files, {sum(f.stat().st_size for f in fs)/1e6:.2f} MB raw")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in fs:
            zf.write(f, f.relative_to(R).as_posix())
    size = dest.stat().st_size
    raw = sum(f.stat().st_size for f in fs)
    print(f"{dest}: {len(fs)} files, {raw/1e6:.2f} MB raw -> {size/1e6:.2f} MB zipped "
          f"({size/LIMIT*100:.0f}% of the 10 MB limit) {'OK' if size < LIMIT else 'OVER'}")
    sys.exit(0 if size < LIMIT else 1)


if __name__ == "__main__":
    main()
