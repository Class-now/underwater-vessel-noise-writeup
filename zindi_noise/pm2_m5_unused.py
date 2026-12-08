"""M5: read minutes never used as synthetic background to tell window memory from recorder learning (inference); output m5_*.
M5 窓の暗記か、録音機の学習か（方針 11-26 朝の 2）。11-26。推論だけ（gate で流す）。
前提の確認: 合成の背景（Synth3、gen_raw3 系）は sa_windows.npz の win から引く＝地図の実窓（m3/m4）と同じ集合。
sa_windows.py は録音機ごとに「15 分連続で良い分の開始位置」の 1/8（上限 8,000）を無作為に取っただけなので、
長い録音機には一度も背景に使っていない時刻が残る。
- 見た録音機のうち長い 5 台（rec 1・2・10・5・6、cnn2_mix＝最終 A の 1 シードが学習で見た録音機）で、
  sa_windows のどの窓とも 1 分も重ならない 15 分窓を、互いにも重ならないように無作為に各 4,000 まで切る
  （良い分の判定は sa_windows.py と同じ）。
- cnn2_mix と、その録音機を見ていない局外しモデル（rec 1・2 → cnnloso_richards、5・6・10 → cnnloso_scs）で読む。
  線は M4 の T_match（T_1% の列も残す）。
- 比べる 3 つ: 学習に使った窓（m4_rec.csv の cnn2_mix in）・同じ録音機の使っていない窓（cnn2_mix）・
  見ていないモデルでの同じ録音機（使った窓＝m4_rec.csv の out と、使っていない窓の両方）。
- 読みの線（方針で先に決めた）: 使っていない窓の率が使った窓の率の 3 倍未満 → 録音機の学習。
  見ていないモデルの率の 1/3 以上 → 窓の暗記。間（どちらでもない／両方）→ 分かれない。
出力: out/zindi_explore10/pressure2/m5_rec.csv・m5_pool.csv・m5_windows.csv・m5_run.log（標準出力）
使い方: py -3 tools/gate.py -- py -3 -u zindi_noise/pm2_m5_unused.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out" / "zindi_work"
O = ROOT / "out" / "zindi_explore10" / "pressure2"
DATA = ROOT / "data" / "zindi-underwater-noise"
torch.set_num_threads(4)
src = (Path(__file__).parent / "train_cnn_lite2.py").read_text(encoding="utf-8")
ns = {}
exec("import numpy as np\nimport torch\nimport torch.nn as nn\n" + src[src.index("def prep"):src.index("parts = [")], ns)
exec(src[src.index("class Net"):src.index("net = Net(")], {**ns, "nn": torch.nn, "torch": torch}, ns)
prep, Net = ns["prep"], ns["Net"]
CENT = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2", "316.2", "398.1",
        "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
        "6309.6", "7943.3"]
BC = ["TOL_" + c for c in CENT]
RECS = [1, 2, 10, 5, 6]
UNSEEN_MODEL = {1: "cnnloso_richards", 2: "cnnloso_richards", 10: "cnnloso_scs", 5: "cnnloso_scs", 6: "cnnloso_scs"}
CAP = 4000


def predict(m, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(prep(X[i:i + 4096].astype(np.float32)))
            s1, _ = m(xb)
            s2, _ = m(xb.flip(2))
            out.append(((s1 + s2) / 2).numpy().reshape(-1))
    return np.clip(np.concatenate(out), 0, 1)


def load(name):
    m = Net(32)
    m.load_state_dict(torch.load(W / f"{name}_cnn.pt"))
    m.eval()
    return m


sa = np.load(W / "sa_windows.npz", allow_pickle=True)
rec_names, site_names = list(sa["rec_names"]), list(sa["site_names"])
sa_rec, sa_site, sa_t0 = sa["rec"], sa["site"], sa["t0"].astype(np.int64)
want = {rec_names[r]: r for r in RECS}
rng = np.random.default_rng(5)

wins, meta = [], []
for p in sorted((DATA / "acoustics").glob("*.parquet")):
    d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur"] + BC)
    d = d[d.recorder.isin(list(want))]
    for (site, rec), g in d.groupby(["site", "recorder"]):
        ri, si = want[rec], site_names.index(site)
        g = g.sort_values("t")
        t = pd.to_datetime(g["t"]).dt.round("min").to_numpy().astype("datetime64[m]").astype(np.int64)
        x = g[BC].to_numpy(np.float32)
        good = np.isfinite(x).all(1) & (x > 0).all(1) & (x < 200).all(1) & (g["dur"].to_numpy() >= 50)
        ok = np.r_[np.diff(t) == 1, False] & good & np.r_[good[1:], False]
        c = np.cumsum(np.r_[0, ok.astype(int)])
        n = len(t)
        if n < 15:
            continue
        starts = np.flatnonzero(c[14:n] - c[: n - 14] == 14)
        used_t0 = sa_t0[(sa_rec == ri) & (sa_site == si)]
        lo, hi = t.min(), t.max() + 15
        taken = np.zeros(hi - lo + 1, bool)
        for u in used_t0:
            taken[u - lo:u - lo + 15] = True
        n_used_min = int(taken.sum())
        cand = rng.permutation(starts)
        sel = []
        for s in cand:
            a = t[s] - lo
            if not taken[a:a + 15].any():
                taken[a:a + 15] = True
                sel.append(s)
                if len(sel) >= CAP:
                    break
        print(f"{site} {rec} (rec {ri}): starts {len(starts)} used_windows {len(used_t0)} used_min {n_used_min} "
              f"unused_selected {len(sel)}", flush=True)
        if not sel:
            continue
        sel = np.sort(np.array(sel))
        wins.append(np.stack([x[s:s + 15] for s in sel]))
        meta.append(pd.DataFrame(dict(site=site, rec=ri, t0=t[sel], file=p.name)))

X = np.concatenate(wins)
df = pd.concat(meta, ignore_index=True)
# 1 録音機が複数のファイルにまたがるときは上限を録音機単位でかけ直す（無作為に間引く）
keep = np.concatenate([rng.permutation(np.flatnonzero(df.rec == r))[:CAP] for r in df.rec.unique()])
keep = np.sort(keep)
X, df = X[keep], df.iloc[keep].reset_index(drop=True)
df["t0"] = pd.to_datetime(df.t0, unit="m")
df["day"] = df.t0.dt.floor("D")

th = pd.read_csv(O / "m4_threshold.csv").set_index("model")
df["s_seen"] = predict(load("cnn2_mix"), X)
df["unseen_model"] = df.rec.map(UNSEEN_MODEL)
df["s_unseen"] = np.nan
for mname in df.unseen_model.unique():
    mk = (df.unseen_model == mname).to_numpy()
    df.loc[mk, "s_unseen"] = predict(load(mname), X[mk])
df["Tm_seen"], df["T1_seen"] = th.loc["cnn2_mix", "T_match"], th.loc["cnn2_mix", "T_1pct"]
df["Tm_unseen"] = df.unseen_model.map(th["T_match"])
df["T1_unseen"] = df.unseen_model.map(th["T_1pct"])
df["om_seen"] = df.s_seen > df.Tm_seen
df["o1_seen"] = df.s_seen > df.T1_seen
df["om_unseen"] = df.s_unseen > df.Tm_unseen
df["o1_unseen"] = df.s_unseen > df.T1_unseen
df.to_csv(O / "m5_windows.csv", index=False)

# 使った窓の日（m3_windows.csv）と同じ日に入る割合（期間の重なりの記述）
m3 = pd.read_csv(O / "m3_windows.csv", parse_dates=["t0", "day"])
boot_rng = np.random.default_rng(0)


def summ(gg, col):
    days = gg.day.unique()
    by = {k: v[col].to_numpy() for k, v in gg.groupby("day")}
    bs = [np.concatenate([by[k] for k in boot_rng.choice(days, len(days))]).mean() for _ in range(1000)]
    lo, hi = 1000 * np.quantile(bs, [0.05, 0.95])
    return 1000 * gg[col].mean(), lo, hi, int(gg[col].sum())


m4 = pd.read_csv(O / "m4_rec.csv")
rows = []
for (site, rec), gg in df.groupby(["site", "rec"]):
    used_in = m4[(m4.model == "cnn2_mix") & (m4.view == "in") & (m4.rec == rec) & (m4.site == site)]
    used_out = m4[(m4.model == UNSEEN_MODEL[rec]) & (m4.view == "out") & (m4.rec == rec)
                  & (m4.site == site)]
    used_days = set(m3[(m3.rec == rec)].day.dt.floor("D"))
    r = dict(site=site, rec=rec, unused_windows=len(gg), unused_days=gg.day.nunique(),
             same_day_frac=float(gg.day.isin(used_days).mean()),
             used_windows=int(used_in.windows.sum()))
    for col, lab in [("om_seen", "unused_seen_match"), ("o1_seen", "unused_seen_1pct"),
                     ("om_unseen", "unused_unseen_match"), ("o1_unseen", "unused_unseen_1pct")]:
        pm, lo, hi, n = summ(gg, col)
        r.update({f"{lab}_pm": pm, f"{lab}_lo": lo, f"{lab}_hi": hi, f"{lab}_n": n})
    r["used_seen_match_pm"] = float((used_in.match_n.sum()) / max(used_in.windows.sum(), 1) * 1000)
    r["used_seen_match_n"] = int(used_in.match_n.sum())
    r["used_unseen_match_pm"] = float(used_out.match_n.sum() / max(used_out.windows.sum(), 1) * 1000)
    r["used_unseen_match_n"] = int(used_out.match_n.sum())
    r["used_seen_1pct_n"] = int(used_in.p1_n.sum())
    r["used_unseen_1pct_n"] = int(used_out.p1_n.sum())
    r["mean_s_unused_seen"] = float(gg.s_seen.mean())
    r["mean_s_unused_unseen"] = float(gg.s_unseen.mean())
    rows.append(r)
rr = pd.DataFrame(rows)
rr.to_csv(O / "m5_rec.csv", index=False)

# 5 台まとめ（録音機ごとの窓数の重みのまま）
pool = dict(unused_windows=int(rr.unused_windows.sum()), used_windows=int(rr.used_windows.sum()))
for lab in ["unused_seen_match", "unused_unseen_match", "unused_seen_1pct", "unused_unseen_1pct"]:
    pool[f"{lab}_n"] = int(rr[f"{lab}_n"].sum())
    pool[f"{lab}_pm"] = 1000 * pool[f"{lab}_n"] / pool["unused_windows"]
pm, lo, hi, _ = summ(df.assign(day=df.rec.astype(str) + "_" + df.day.astype(str)), "om_seen")
pool["unused_seen_match_lo"], pool["unused_seen_match_hi"] = lo, hi
pm, lo, hi, _ = summ(df.assign(day=df.rec.astype(str) + "_" + df.day.astype(str)), "om_unseen")
pool["unused_unseen_match_lo"], pool["unused_unseen_match_hi"] = lo, hi
uw_out = sum(m4[(m4.model == UNSEEN_MODEL[r]) & (m4.view == "out") & (m4.rec == r)].windows.sum() for r in RECS)
pool["used_seen_match_n"] = int(rr.used_seen_match_n.sum())
pool["used_seen_match_pm"] = 1000 * pool["used_seen_match_n"] / pool["used_windows"]
pool["used_unseen_match_n"] = int(rr.used_unseen_match_n.sum())
pool["used_unseen_match_pm"] = 1000 * pool["used_unseen_match_n"] / max(uw_out, 1)
U, S_, N_ = pool["unused_seen_match_pm"], pool["used_seen_match_pm"], pool["unused_unseen_match_pm"]
recorder = U < 3 * S_
memorize = U >= N_ / 3
pool["ratio_unused_over_used"] = U / max(S_, 1e-9)
pool["ratio_unused_over_unseen"] = U / max(N_, 1e-9)
pool["verdict"] = ("recorder" if recorder and not memorize else "window" if memorize and not recorder
                   else "undetermined")
pd.DataFrame([pool]).to_csv(O / "m5_pool.csv", index=False)
pd.set_option("display.width", 250)
print(rr.round(3).T.to_string())
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in pool.items()})
