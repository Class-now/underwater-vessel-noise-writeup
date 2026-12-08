"""M11: read Richards Bay with the second-seed never-saw-RB model and its own T_match (inference); input sa_windows/synE_raw, output m11_*.
M11 読み（方針 11-28 朝の 5・11-28 昼の 1・2）。推論だけ（gate で流す）。
- cnnloso_richards_s1（Richards Bay の録音機 0,1,2 を見ていない、seed 1）で Richards Bay の 3 台の 24,000 窓を読む。
- T_match はそのモデル自身の値を pm2_m4_match.py と同じ作りで出し直す（synE_raw のうち録音機 0,1,2 を背景にした窓、
  船だけの窓 kind 2 の y50＝0.15 になる線）。予測は m4_syn_preds_cnnloso_richards_s1.npz に残す。
- 持ち上がりの有無（観測量 (i)、lift ≥6 dB・quiet <3 dB）は m6_obs.csv のまま（モデルと無関係）。
- 1 シード目（cnnloso_richards）の読みは m6_obs.csv の s・om。日のブートストラップは M7 と同じ（rng 0、1000 回、90%）。
- 重なり: 1 シード目の超えのうち 2 シード目も超える割合（/s0）と逆（/s1）を、持ち上がりつき・静かで別に。
- かたまり 182 窓: rec 2・2024-05・1 シード目の quiet の超え（M8 と同じ定義）。
出力: out/zindi_explore10/pressure2/m11_rec.csv・m11_threshold.csv・m11_windows.csv・m11_summary.txt
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m11_read.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
Y_TARGET = 0.15
NAME, UNSEEN = "cnnloso_richards_s1", [0, 1, 2]
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


def predict(m, X):
    res = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096].astype(np.float32)))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            res.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.clip(np.concatenate(res), 0, 1)


def y50_at(T, ly, s):
    d = (s > T).astype(int)
    if d.min() == d.max():
        return np.inf if d.max() == 0 else 0.0
    lr = LogisticRegression(C=1e4).fit(ly.reshape(-1, 1), d)
    a, b = lr.intercept_[0], lr.coef_[0, 0]
    return 10 ** (-a / b) if b > 0 else np.nan


m = Net(32)
m.load_state_dict(torch.load(W / f"{NAME}_cnn.pt"))
m.eval()

# ---- T_match（M4 と同じ作り）
syn = np.load(W / "synE_raw.npz")
srec, skind, sy = syn["rec"], np.asarray(syn["kind"]), syn["y"]
idx = np.flatnonzero(np.isin(srec, UNSEEN))
f = O / f"m4_syn_preds_{NAME}.npz"
if f.exists():
    s = np.load(f)["s"]
    assert len(s) == len(idx)
else:
    s = predict(m, syn["X"][idx])
    np.savez_compressed(f, idx=idx, s=s, rec=srec[idx], kind=skind[idx], y=sy[idx])
k, yy = skind[idx], sy[idx]
v = (k == 2) & (yy > 0)
ly, sv = np.log10(yy[v]), s[v]
lo, hi = 1e-4, 0.999
for _ in range(40):
    mid = np.sqrt(lo * hi)
    if y50_at(mid, ly, sv) < Y_TARGET:
        lo = mid
    else:
        hi = mid
T1 = float(np.sqrt(lo * hi))
th0 = pd.read_csv(O / "m4_threshold.csv").set_index("model").loc["cnnloso_richards"]
trow = dict(model=NAME, n_syn=len(idx), T_match=T1, y50_check=y50_at(T1, ly, sv))
for kk, kl in [(0, "none"), (1, "decoy"), (2, "vessel"), (3, "both")]:
    trow[f"{kl}_match"] = float((s[k == kk] > T1).mean())
trow["vesselfree_match"] = float((s[np.isin(k, [0, 1])] > T1).mean())
s0syn = np.load(O / "m4_syn_preds_cnnloso_richards.npz")
k0 = s0syn["kind"]
vf0 = float((s0syn["s"][np.isin(k0, [0, 1])] > th0.T_match).mean())
th = pd.DataFrame([dict(model="cnnloso_richards", n_syn=int(th0.n_syn), T_match=float(th0.T_match),
                        y50_check=float(th0.y50_check), none_match=float(th0.none_match),
                        decoy_match=float(th0.decoy_match), vessel_match=float(th0.vessel_match),
                        both_match=float(th0.both_match), vesselfree_match=vf0), trow])
th.to_csv(O / "m11_threshold.csv", index=False)
say("# M11 T_match and crossings of vessel-free synthetic windows (kind 0, 1)\n" +th.round(4).to_string(index=False))

# ---- Richards Bay の 3 台を読む
sa = np.load(W / "sa_windows.npz", allow_pickle=True)
om = pd.read_csv(O / "m6_obs.csv", parse_dates=["t0", "day"])
rb = om[om.model == "cnnloso_richards"].copy()
assert sorted(rb.rec.unique()) == UNSEEN and rb.widx.is_unique, rb.rec.unique()
rb["s1"] = predict(m, sa["win"][rb.widx.to_numpy()])
rb["o1"] = rb.s1 > T1
rb["k"] = np.where(rb.i >= 6, "lift", np.where(rb.i < 3, "quiet", "weak"))
for sd, col in [(0, "om"), (1, "o1")]:
    rb[f"lift{sd}"] = rb[col] & (rb.k == "lift")
    rb[f"quiet{sd}"] = rb[col] & (rb.k == "quiet")
    rb[f"all{sd}"] = rb[col]
rb["clu"] = (rb.rec == 2) & rb.quiet0 & (rb.t0.dt.to_period("M") == pd.Period("2024-05"))
rb[["site", "rec", "t0", "day", "widx", "i", "k", "s", "om", "s1", "o1", "clu"]].to_csv(O / "m11_windows.csv", index=False)


def boot(gg, col, seed=0):
    rng = np.random.default_rng(seed)
    days = gg.day.unique()
    by = {kk: vv[col].to_numpy() for kk, vv in gg.groupby("day")}
    bs = [np.concatenate([by[kk] for kk in rng.choice(days, len(days))]).mean() for _ in range(1000)]
    a, b = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), a, b, int(gg[col].sum())


def ov(gg, a, b):
    both = int((gg[a] & gg[b]).sum())
    return both, both / max(int(gg[a].sum()), 1), both / max(int(gg[b].sum()), 1)


rows = []
for lab, gg in [("rec 0", rb[rb.rec == 0]), ("rec 1", rb[rb.rec == 1]), ("rec 2", rb[rb.rec == 2]), ("Richards Bay", rb)]:
    r = dict(part=lab, windows=len(gg), days=gg.day.nunique())
    for sd in (0, 1):
        for q in ("all", "lift"):
            pm, a, b, n = boot(gg, f"{q}{sd}")
            r.update({f"{q}_pm_s{sd}": pm, f"{q}_lo_s{sd}": a, f"{q}_hi_s{sd}": b, f"{q}_n_s{sd}": n})
        r[f"quiet_n_s{sd}"] = int(gg[f"quiet{sd}"].sum())
        r[f"weak_n_s{sd}"] = int((gg[f"all{sd}"] & (gg.k == "weak")).sum())
    for q in ("all", "lift", "quiet"):
        both, f0, f1 = ov(gg, f"{q}0", f"{q}1")
        r.update({f"{q}_both": both, f"{q}_ov_of_s0": f0, f"{q}_ov_of_s1": f1})
    rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(O / "m11_rec.csv", index=False)
pd.set_option("display.width", 250)
say("# M11 table (‰ with 90% day-bootstrap interval, s0 = 1st seed cnnloso_richards, s1 = 2nd seed)\n" + tab.round(3).T.to_string())

c = rb[rb.clu]
say(f"cluster (rec 2, 2024-05, quiet crossings of s0) {len(c)} windows, of which s1 also crosses {int(c.o1.sum())} ({c.o1.mean():.3f})")
say(f"correlation (rank, s0 vs s1 over the 24,000 Richards Bay windows): {rb.s.rank().corr(rb.s1.rank()):.3f}")

# ---- 線（11-28 朝の 5・11-28 昼の 1・2、先に書いた線をそのまま当てる）
t = tab.set_index("part")
r0 = t.loc["rec 0"]
x0, x1 = r0.all_pm_s0, r0.all_pm_s1
fac = max(x0, x1) / max(min(x0, x1), 1e-9)
say(f"pre-stated line A1 (all crossings on rec 0: s0 {x0:.1f}‰ vs s1 {x1:.1f}‰, ratio {fac:.2f}) →",
    "within 1.5x: add 1 clause 'a difference of build and training set, not of the seed'" if fac <= 1.5 else "over 1.5x: replace with 'the seed alone moves it this much'")
R = t.loc["Richards Bay"]
fr = max(R.lift_pm_s0, R.lift_pm_s1) / max(min(R.lift_pm_s0, R.lift_pm_s1), 1e-9)
say(f"pre-stated line A2 (RB lift-backed s0 {R.lift_pm_s0:.2f}‰ vs s1 {R.lift_pm_s1:.2f}‰, ratio {fr:.2f}) →",
    "over 1.5x: run 2nd seeds of cnnloso_dbs and cnnloso_scs" if fr > 1.5 else "within 1.5x: no 2nd seeds for the other station-held-out models")
say(f"pre-stated line B1 (lower bound of RB lift-backed for s1 {R.lift_lo_s1:.2f}‰ vs 2.0) →",
    f"lower bound > 2.0: add 'a second seed gives {R.lift_pm_s1:.1f}‰' to reading 3, and state in the limits 'Richards Bay has 2 seeds, the others 1 seed'"
    if R.lift_lo_s1 > 2.0 else "lower bound ≤ 2.0: weaken the station-order sentence to 'with 1 seed', same for summary point 3 (revisit the plan)")
cf = c.o1.mean() if len(c) else np.nan
say("pre-stated line B2 (share of the cluster that s1 also crosses %.3f) →" % cf,
    "50% or more: 'not seed-dependent; something on the recording side'" if cf >= 0.5 else
    ("below 10%: 'a quirk of 1 model; right to keep it out of the map quantity'" if cf < 0.1 else "in between: numbers only"))
lo_ov = min(R.lift_ov_of_s0, R.lift_ov_of_s1)
say(f"pre-stated line B3 (lift-backed overlap /s0 {R.lift_ov_of_s0:.3f}, /s1 {R.lift_ov_of_s1:.3f}, smaller {lo_ov:.3f}) →",
    "below 50%: add to the limits 'which windows cross changes by more than half between seeds; only the rate can be stated'" if lo_ov < 0.5 else "50% or more: add nothing")
(O / "m11_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
