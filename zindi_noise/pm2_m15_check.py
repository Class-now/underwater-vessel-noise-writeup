"""Check every number in the writeup against m15_numbers.csv; input writeup-draft.md and the summaries, output m15_check.txt.
方針 11-28 夜の 8: v3.6 の数を m15_numbers.csv と機械で突き合わせる。

使い方: py -3 zindi_noise/pm2_m15_check.py <writeup-draft.md>
対象: Research question・要約・4 節・6 節・8 節の Limits と Recommendations・付録 B（v3.7 までは付録 D）。
- 本文の数（小数・千の区切りつき整数・百分率・‰）を全部拾い、m15_numbers.csv の post（S の後）を
  本文と同じ桁で丸めた値と一致するか見る。post に無く pre（S の前）にだけ一致する数は「前の数」として出す
  （本文は線が入れ替わった所でだけ前の数を並べてよい、方針 11-28 夜の 2）。どちらにも無い数は「表に無い」。
- 年・日付・時刻・帯域（Hz）・節や図表の番号・dB の線の値などの決まった数は除く（EXEMPT と文脈の型）。
出力: out/zindi_explore10/pressure2/m15_check.txt（数ごとの判定）と標準出力の集計。
"""
import csv
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
O = R / "out" / "zindi_explore10" / "pressure2"

src = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()


def section_of(lines):
    """行ごとに属する節の名前を返す。"""
    cur, out = "title", []
    for ln in lines:
        if ln.startswith("## "):
            cur = ln[3:].strip()
        elif ln.startswith("**Research question.**"):
            cur = "Research question"
        out.append(cur)
    return out


secs = section_of(src)
# 6 節（Controls）は N2・N3 の合成の池の表で、地図の窓を使わないので外す
TARGET = ("Research question", "Summary", "4. ", "8. ", "Appendix B")


def in_target(sec, line):
    if sec.startswith("8. "):
        return line.startswith("**Limits.**") or line.startswith("**Recommendations") or re.match(r"^\d+\. ", line)
    return sec.startswith(TARGET) or sec in TARGET


rows = list(csv.DictReader(open(O / "m15_numbers.csv", encoding="utf-8")))
# M14・M13b・M16・M15 の要約に出る数（一覧に行の無い Screening の段・M13b・M16 の数の出どころ）
AUX = {}
for name in ("m14_summary.txt", "m13b_summary.txt", "m16_summary.txt", "m15_summary.txt", "m12b_summary.txt",
             "m11_summary.txt", "m4_summary.txt"):
    p = O / name
    if p.exists():
        for tok in re.findall(r"[-−]?\d+(?:\.\d+)?", p.read_text(encoding="utf-8")):
            AUX.setdefault(tok.replace("−", "-"), name)


def as_float(v):
    try:
        return float(v)
    except ValueError:
        return None


NUM = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])[-−]?\d+(?:\.\d+)?(?![\w])")
# 決まった数（線・条件・単位の値・番号）: 文脈で除く
SKIP_CTX = re.compile(
    r"(20\d\d-\d\d-\d\d|\d\d:\d\d|Hz|kHz|Section|Figure|Table|Appendix|thread|S[1-5]\b|seed \d|rec(order)?s? \d|recorder \d|"
    r"final [AB]|\bv\d|×|CC BY|\b(19|20)\d\d–\d\d\b|\| (19|20)\d\d \|)")
EXEMPT = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "15", "25", "30", "50", "100",
          "5,000", "2024", "2023", "2025", "2013", "2026", "1,000"}


def candidates(tok):
    """本文の表記と同じ桁で丸めた比較用の文字列。"""
    t = tok.replace("−", "-").replace(",", "")
    dec = len(t.split(".")[1]) if "." in t else 0
    return t, dec


def fmt(v, dec):
    return f"{v:.{dec}f}"


report, counts = [], {"post": 0, "pre_only": 0, "missing": 0, "skipped": 0}
for i, (ln, sec) in enumerate(zip(src, secs), 1):
    if not in_target(sec, ln):
        continue
    for m in NUM.finditer(ln):
        tok = m.group(0)
        ctx = ln[max(0, m.start() - 14): m.end() + 6]
        if tok in EXEMPT or SKIP_CTX.search(ln[max(0, m.start() - 10): m.end() + 5]):
            counts["skipped"] += 1
            continue
        t, dec = candidates(tok)
        val = float(t)
        post_hit, pre_hit = [], []
        for r in rows:
            for side, lst in (("post", post_hit), ("pre", pre_hit)):
                v = as_float(r[side])
                if v is None:
                    continue
                # 割合: 表は 0〜1 の値を % で書くことがある
                for vv in (v, v * 100):
                    if fmt(vv, dec) == fmt(val, dec) or (dec == 0 and round(vv) == val and abs(vv - val) < 0.5):
                        lst.append(r["id"])
                        break
        # 文（. で区切る）に before が入っていれば、前の数として名乗っている
        s0 = ln.rfind(". ", 0, m.start()) + 1
        s1 = ln.find(". ", m.end())
        sentence = ln[s0: s1 if s1 > 0 else len(ln)].lower()
        aux_hit = None
        for vv in (val, val / 100):
            for k, nm in AUX.items():
                try:
                    if fmt(float(k), dec) == fmt(vv, dec):
                        aux_hit = nm
                        break
                except ValueError:
                    pass
            if aux_hit:
                break
        if post_hit:
            kind = "post"
        elif pre_hit and ("before" in sentence or "pre-screen" in sentence or "v3.5" in sentence):
            kind = "pre_named"
        elif aux_hit:
            kind = "aux"
            post_hit = [aux_hit]
        elif pre_hit:
            kind = "pre_only"
        else:
            kind = "missing"
        counts.setdefault(kind, 0)
        counts[kind] += 1
        report.append(f"{kind:8s} L{i:<4d} {sec[:22]:22s} {tok:>9s}  post={','.join(post_hit[:4])} pre={','.join(pre_hit[:4])}  …{ctx}…")

out = O / "m15_check.txt"
out.write_text("\n".join(report) + "\n", encoding="utf-8")
print(counts, "->", out)
for line in report:
    if not line.startswith("post"):
        print(line)
