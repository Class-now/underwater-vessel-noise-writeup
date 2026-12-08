# Supplement to the writeup (v3.7)

Tables and figures moved out of the writeup to keep it within the page limit. Numbers are unchanged from writeup v2.11; section numbers inside the quoted text refer to v2.11. Figures are in `out/zindi_explore10/` (see `build_pdf.py` for the file names).

## S1. Every model on three yardsticks, and the leaderboard against common pools

| Model (readable name) | Unseen-recorders pool (common): 1 − RMSE / AUC | Seen-clips pool (common): 1 − RMSE / AUC | Clip hold-out RMSE (own pool) | Hidden test: public 1 − RMSE | Hidden test: detection AUC (Score column) |
|---|---|---|---|---|---|
| Gradient boosting, decoy-aware synthesis | n/a (separate feature pipeline) | n/a | — | 0.8630 | 0.696 |
| Single CNN | 0.928 / 0.973 | 0.861 / 0.862 | — | 0.8875 | 0.769 |
| 3-seed CNN | 0.948 / 0.986 | 0.871 / 0.874 | — | 0.9172 | 0.812 |
| 5-seed baseline (final A) | 0.949 / 0.987 | 0.872 / 0.875 | — | 0.9240 | 0.817 |
| Signature-scrambled (independent band jitter), blended ½ | 0.906 / 0.889 | 0.876 / 0.855 | — | 0.9107 | 0.742 |
| Clip-split (20% of clips never seen), blended ½ | 0.915 / 0.918 | 0.921 / 0.976 | 0.299 | 0.9046 | 0.772 |
| Clip-split + South-African decoys (score column only; share = final A) | 0.949 / 0.917 | 0.872 / 0.973 | 0.321 | 0.9240 | 0.779 |
| All-clips + HearMyShip passes, blended ½ | 0.946 / 0.975 | 0.920 / 0.973 | (all seen) | 0.9172 | 0.832 |
| Final (all clips, no HearMyShip), blended ½ (final B) | 0.949 / 0.983 | 0.878 / 0.924 | (all seen) | **0.9261** | **0.882** |

The two common-pool columns rebuild every submission exactly as submitted (Appendix A10); each model's value on its own training pool is in Appendix A9.

Cost of the climb: gradient boosting minutes on 4 cores → 0.863; one CNN (45 min) → 0.8875; five seeds (about 2.1 h each unloaded) → 0.924; final (7.3 h) → 0.9261. We stopped at five seeds because the seed-to-seed variance of the test predictions (no labels used) put the gain of averaging infinitely many seeds at about +0.003 on the public score. Measured afterwards on the common pools, three → five seeds gains +0.001–0.002 in 1 − RMSE (SD 0.002, Section 7); on the public split it gained +0.007, a gap we cannot explain beyond saying that seeds disagree more on the test than on synthetic windows.

**Where the brief's items are answered.** Validation leaving out stations → 3; periods → 8, reading 2 (unused minutes of seen recorders; whole periods not tested) · acoustic evidence, what the model looks at → 5.3 · controls, ablations, simple baselines → 4, 5 · observed vs predicted and failure cases → 6 · uncertainty → 7 · pressure map, total sound vs vessel contribution → 8 · interpretability and limits → 5.3, 9 · reproducibility → 10 · efficiency → 2.4, Figure 1, A6.

### Pairs that disagree (v2.11 Section 4.3)

The synthetic hold-out and the hidden test put pairs of models in opposite orders:
1. Our tighter gradient-boosting variant had the better hold-out RMSE (0.092 vs 0.140) and the worse public score (0.8579 vs 0.8630).
2. The final model is slightly worse on the hold-out than the baseline (RMSE 0.059 vs 0.054) and better on the test (AUC 0.882 vs 0.82, public 0.9261 vs 0.9240).

The hold-out values above were measured on each model's own synthetic pool. On common pools, with every CNN submission rebuilt exactly as submitted (½ share blends, swapped score columns; Appendix A10), we count only pairs that a pool separates clearly: the pool difference is at least twice the SD of the same-window difference on 450 windows (Section 7). Among those, a pair is *reversed* when the hidden test orders it the other way by at least the same 2 SD, and *undecided* when the public difference is smaller than that. For 1 − RMSE the two submissions with an identical share file count once (7 submissions, 21 pairs); for AUC all 8 (28 pairs).

| Common pool | 1 − RMSE: separated / agree / reversed / undecided | AUC: separated / agree / reversed / undecided |
|---|---|---|
| Unseen recorders (synE settings, 20,000 windows) | 13 / 7 / 1 / 5 | 19 / 14 / 2 / 3 |
| Seen clips (synth v5 settings, half HearMyShip vessels, 40,000 windows) | 11 / 3 / 2 / 6 | 19 / 7 / 7 / 5 |
| Seen clips, HearMyShip-vessel windows removed (32,991) | 14 / 7 / 2 / 5 | 18 / 10 / 3 / 5 |
| Clip-split's unseen clips, HearMyShip-vessel windows removed (33,030) | 16 / 8 / **0** / 8 | 23 / 12 / **0** / 11 |

The unseen-recorders pool reverses only the clearly separated pairs that involve the all-clips model's AUC (it ranks that model below the 3- and 5-seed baselines; the test ranks it above) and one 1 − RMSE pair. The seen-clips pool reverses most: it puts the two models that read HearMyShip vessels (clip-split, all-clips) first, while on the test both score below the 5-seed baseline in 1 − RMSE (0.9046 and 0.9172 against 0.9240); removing the HearMyShip windows removes most of those reversals. Our earlier count, which included pairs inside the noise, is in Appendix A10 (6–12 of 28).

**A third pool, chosen after seeing the leaderboard.** The last row is the clip-split pool restricted to library sources: the windows whose vessel clips and decoys the clip-split models never saw, with HearMyShip vessels removed (the other models have seen every clip). It reverses no clearly separated pair, and its detection order is the test's order: clip-split 0.626 < 5-seed baseline 0.954 < all-clips 0.966 < final B 0.975 (test: 0.772 < 0.817 < 0.832 < 0.882; Spearman 0.79 for AUC over 8 submissions, 0.86 for 1 − RMSE over 7). The sizes do not match: clip-split → all-clips is +0.34 ± 0.03 (test +0.060), all-clips → final B is +0.009 ± 0.007 (test +0.050, not reproduced), baseline → final B is +0.021 ± 0.008 (test +0.064). So a yardstick made of library sources, several additions, smooth jitter and clips unknown to some models gets the order right and the sizes wrong. We picked this subset after the leaderboard was known, to fit 8 points; it was not used to predict or select anything, and we will not submit again.

Separately, *within* the hidden test, detection and share rank models differently: the all-clips model detects better than the baseline (AUC 0.832 vs 0.82) but its share blend scored lower (0.9172 vs 0.9240); its share magnitudes on confident windows were worse matched to the test.

We had fixed in advance that training stops if the final blend did not reach 0.9270. It did not, and we stopped; the remaining compute went into the analyses below.

### Common pools and the noise of a 450-window split (v2.11 Appendix A10)

Each submission rebuilt as submitted (share blends and score columns as in A4), inference only (`zindi_noise/n1_n6.py`, outputs in `out/zindi_explore10/n1n6/`). Gradient boosting is left out (a separate feature pipeline). Noise: 2,000 draws of 450 windows, SD.

| Submission | Public 1 − RMSE | Public AUC | Unseen recorders: 1 − RMSE / AUC | Seen clips: 1 − RMSE / AUC |
|---|---|---|---|---|
| Single CNN | 0.8875 | 0.769 | 0.928 / 0.973 | 0.861 / 0.862 |
| 3-seed CNN | 0.9172 | 0.812 | 0.948 / 0.986 | 0.871 / 0.874 |
| 5-seed baseline (final A) | 0.9240 | 0.817 | 0.949 / 0.987 | 0.872 / 0.875 |
| Signature-scrambled, blended | 0.9107 | 0.742 | 0.906 / 0.889 | 0.876 / 0.855 |
| Clip-split, blended | 0.9046 | 0.772 | 0.915 / 0.918 | 0.921 / 0.976 |
| Clip-split + SA decoys (score only) | 0.9240 | 0.779 | 0.949 / 0.917 | 0.872 / 0.973 |
| All-clips + HearMyShip, blended | 0.9172 | 0.832 | 0.946 / 0.975 | 0.920 / 0.973 |
| Final B | **0.9261** | **0.882** | 0.949 / 0.983 | 0.878 / 0.924 |

| Same-window difference (450 windows) | Unseen recorders: mean ± SD, 1 − RMSE / AUC | Seen clips: mean ± SD, 1 − RMSE / AUC | Hidden test (public) |
|---|---|---|---|
| All-clips − clip-split | +0.030 ± 0.007 / +0.057 ± 0.012 | −0.001 ± 0.002 / −0.003 ± 0.004 | +0.013 / +0.059 |
| Final B − all-clips | +0.004 ± 0.003 / +0.008 ± 0.004 | −0.042 ± 0.007 / −0.049 ± 0.012 | +0.009 / +0.050 |
| Final B − final A | −0.000 ± 0.003 / −0.004 ± 0.003 | +0.006 ± 0.004 / +0.049 ± 0.013 | +0.002 / +0.064 |
| 5 seeds − 3 seeds | +0.002 ± 0.002 / +0.001 ± 0.001 | +0.001 ± 0.002 / +0.002 ± 0.003 | +0.007 / +0.005 |

The first pair (all-clips − clip-split) is reproduced by the unseen-recorders pool, drawn from the whole library, in direction and size (+0.057 against +0.059 in AUC); the seen-clips pool, where the clip-split model knows every clip, shows nothing. The second pair (final B − all-clips) is reproduced by neither pool.

Earlier count, every pair regardless of noise (superseded by the 2-SD count in Section 4.3): Spearman with public 1 − RMSE 0.81 (unseen recorders) and 0.16 (seen clips), inverted 6 and 12 of 28; with public detection AUC 0.71 and 0.38, inverted 7 and 10 of 28. Many of these were pairs within the noise (final A vs final B differ by 0.00007 on the pool) or the two submissions sharing one share file.

The 2-SD recount and the library-sources pools of Section 4.3 are `zindi_noise/n1b_n9.py` (same predictions, now cached in `out/zindi_explore10/n1n6/preds_<pool>.npz`; outputs `n1b_pairs.csv`, `n1b_count.csv`, `n9_table.csv`, `n9_rank.csv`, `n9_diff.csv`).

| Library sources only (HearMyShip vessels removed) | Seen clips: 1 − RMSE / AUC | Clip-split's unseen clips: 1 − RMSE / AUC |
|---|---|---|
| Single CNN | 0.913 / 0.926 | 0.923 / 0.936 |
| 3-seed CNN | 0.933 / 0.946 | 0.939 / 0.954 |
| 5-seed baseline (final A) | 0.934 / 0.947 | 0.940 / 0.954 |
| Signature-scrambled, blended | 0.920 / 0.857 | 0.921 / 0.875 |
| Clip-split, blended | 0.946 / 0.966 | 0.828 / 0.626 |
| Clip-split + SA decoys (score only) | 0.934 / 0.964 | 0.940 / 0.618 |
| All-clips + HearMyShip, blended | 0.944 / 0.960 | 0.947 / 0.966 |
| Final B | 0.945 / 0.971 | 0.948 / 0.975 |
| Spearman with public (1 − RMSE over 7 / AUC over 8) | 0.43 / 0.62 | 0.86 / 0.79 |

| Same-window difference (450 windows), library sources only | Seen clips: 1 − RMSE / AUC | Clip-split's unseen clips: 1 − RMSE / AUC | Hidden test |
|---|---|---|---|
| All-clips − clip-split | −0.003 ± 0.003 / −0.006 ± 0.007 | +0.119 ± 0.007 / +0.340 ± 0.030 | +0.013 / +0.059 |
| Final B − all-clips | +0.002 ± 0.003 / +0.011 ± 0.008 | +0.001 ± 0.003 / +0.009 ± 0.007 | +0.009 / +0.050 |
| Final B − final A | +0.012 ± 0.004 / +0.024 ± 0.009 | +0.009 ± 0.003 / +0.021 ± 0.008 | +0.002 / +0.064 |

### The two single-change pairs (v2.11 Section 4.2)

The hidden test gives one detection AUC per model (the Score column of Figure 1): 5-seed baseline 0.817–0.822, signature-scrambled 0.742, clip-split 0.772, clip-split + South-African decoys 0.779, all-clips 0.832, final 0.882. Appendix A9 lists what differs between these models. Two pairs are close enough to compare, and they behave differently on the synthetic pools (Appendix A10, second table):

1. **Clip-split → all-clips** (one difference: every clip is shown). Hidden test +0.059. On the unseen-recorders pool, which is drawn from the whole VTUAD library and so contains, for the clip-split model, 20% unseen vessel clips and a quarter unseen decoys, the same difference is **+0.057 ± 0.012**, and it breaks down the same way (decoy-only windows: RMSE 0.084 vs 0.030). On the pool where the clip-split model has seen every clip it is −0.003 ± 0.004. The hidden test therefore moves in the same direction and by the same amount as a pool that mixes in clips the clip-split model has never seen. The AUC levels differ (pool 0.92 / 0.975, hidden test 0.77 / 0.83), so the agreement in size may be partly chance.
2. **All-clips (with HearMyShip) → final** (two differences: HearMyShip vessels removed from training, and the synC pool settings added back). Hidden test +0.050. No pool reproduces it: +0.008 ± 0.004 on the VTUAD-only pool, −0.049 ± 0.012 on the half-HearMyShip pool. Whether the synthetic HearMyShip passes harmed training, whether the pool settings did the work, or whether the test has a property none of our pools has, we have not separated. On the synthetic pool, the final model still cannot read HearMyShip vessels (RMSE 0.275, like the baseline's 0.270) while the all-clips model can (0.072) (Appendix A9, second table); the hidden test does not penalise the final model for this.

A third comparison is only indicative: scrambling the signature with independent band jitter gives 0.742, but that model also differs in width, epochs and jitter type. The baseline → final gain (0.82 → 0.882) mixes four changes at once (width 32 → 48, re-drawing pools every epoch, five seeds → one, the added sources and smooth jitter) and we have not separated them. On the half-HearMyShip pool, which has the added sources and the smooth jitter, final B is above the baseline by +0.049 ± 0.013, on decoy-only windows (RMSE 0.060 → 0.045) and VTUAD vessels (0.092 → 0.085) but not on HearMyShip vessels (0.270 → 0.267); on the VTUAD-only pool without those shapes the difference is −0.004. Read with the rise-statistics row of Table 1: the gain appears where the shapes are present. How large the two single-change gains are against the sampling noise of a difference between two models on the same 450 windows is given in Section 7. The pattern is **consistent with** the test's added sources sharing spectral signatures with the public library; Section 4.4 states this as a hypothesis, with competing explanations.

### Moved from writeup v3.3 Section 5 (v3.4, 2026-11-28)

Same-window differences in detection AUC (pools: 2,000 draws of 450 windows, mean ± SD):

| Change | Hidden test | Pool drawn from the whole library | Pool where every clip is seen |
|---|---|---|---|
| Clip-split → all-clips (every clip shown) | +0.059 | **+0.057 ± 0.012** | −0.003 ± 0.004 |
| All-clips → final B (HearMyShip removed, synC settings added back) | +0.050 | +0.008 ± 0.004 | −0.049 ± 0.012 |
| Final A → final B (four changes at once) | +0.064 | −0.004 ± 0.003 | +0.049 ± 0.013 |

The first change is reproduced in direction and size by a pool that mixes in clips the weaker model has not seen; the second is reproduced by no pool; the third appears only on the pool that contains the extra sources and smooth jitter. Of the pairs of submissions a common pool separates by at least 2 SD (11–23 per pool and metric), the hidden test reverses 0–7. A pool restricted to library sources unseen by the clip-split model gets the test's order right (Spearman 0.79 for AUC) and the sizes wrong; we chose that pool after the leaderboard was known, and it predicts or selects nothing. Within the hidden test, detection and share also disagree: the all-clips model detects better than final A (0.832 vs 0.817) and its share blend scores lower (0.9172 vs 0.9240).

Competing explanations of the hypothesis in writeup Section 5: the clip-split model simply has less material (weakened, not ruled out, by its equal performance on seen clips); the second change is not explained by the hypothesis.

Noise of a 450-window split: drawing 450 windows 2,000 times, one submission's AUC has an SD of 0.005–0.019 and the same-window difference between two submissions 0.003–0.013; these figures assume the pools' positive rate and difficulty.

![Figure S1. The eight CNN submissions on the unseen-recorders synthetic pool (x) against the hidden synthetic test (y). Left: share, 1 − RMSE. Right: detection AUC. The two yardsticks order the models differently.](../../out/zindi_explore10/fig/fig1_scatter.png)

### Moved from writeup v3.4 Section 7 (v3.5, 2026-11-28)

- The pool RMSE interval of final A is ±0.002 wide; the gap to the hidden test (RMSE 0.076) is far larger.
- On a 450-window split the same-window difference between two submissions has an SD of 0.003–0.013, so the test gains of Section 5 are four to five such SDs (see "Common pools and the noise of a 450-window split" above).
- Cost in full: a 240,000-window pool takes about a minute, one baseline seed 2.1 h, the width-48 model 7.3 h, inference for six models on the whole test 26 s from 3.6 MB of checkpoints.

### Moved from writeup v3.6 Section 7 (v3.7, 2026-11-29)

Final A, inference only; per window, mean over five seeds and seed SD.

| Pool | Windows | RMSE (90% interval) | Spearman(SD, \|error\|) | k for 90% coverage (all / vessel windows) |
|---|---|---|---|---|
| Unseen recorders | 20,000 | 0.0506 (0.0489–0.0523) | 0.92 | 2.6 / 4.4 |
| Unfamiliar sources (half HearMyShip vessels) | 40,000 | 0.1232 (0.1213–0.1252) | 0.90 | 4.2 / 15.8 |

1. Seed disagreement ranks windows by error well, also on unfamiliar sources.
2. As a scale it is too small: ±2.6 SD is a calibrated 90% band on familiar sources, ±4.2 SD only a lower bound on unfamiliar ones, where the error is a bias shared by all seeds (vessels are under-read by a third).

## S2. Station breakdowns

### Leave-one-station-out, gradient boosting (v2.11 Appendix A2)

Feature-based GBM (1,500 iterations, synE windows), retrained six times without one station group; reference with two recorders held out: RMSE 0.160, AUC 0.869.

| Held-out group | Windows | RMSE | Constant 0 | AUC | RMSE: empty | decoy | vessel | both |
|---|---|---|---|---|---|---|---|---|
| Richards Bay | 76,271 | 0.160 | 0.265 | 0.866 | 0.069 | 0.129 | 0.216 | 0.194 |
| Durban | 21,395 | 0.154 | 0.269 | 0.901 | 0.027 | 0.120 | 0.216 | 0.188 |
| Bird Island + St Croix Island | 80,535 | 0.156 | 0.263 | 0.886 | 0.035 | 0.120 | 0.221 | 0.192 |
| St Francis | 5,836 | **0.205** | 0.259 | **0.788** | **0.169** | 0.205 | 0.217 | 0.192 |
| Saldanha Bay + Fish Hoek | 50,073 | 0.159 | 0.263 | 0.878 | 0.048 | 0.126 | 0.218 | 0.197 |
| Sea Point | 5,890 | 0.148 | 0.257 | 0.900 | 0.022 | 0.117 | 0.202 | 0.194 |

### Cost and per-station breakdown (v2.11 Appendix A6)

| Item | Value |
|---|---|
| Synthetic pool of 240,000 windows | about 1 minute (4 processes), 184 MB (float16) |
| Training, one baseline seed | 7,662 s unloaded |
| Training, final model | 26,194 s |
| Inference, 6 models × 2 time flips × 1,500 windows | 26 s |
| Checkpoints | 3.6 MB in total |
| Peak memory | about 6 GB (baseline trainer), 720 MB of windows (final trainer) |

Per-station breakdown of the 5-seed baseline (every station's background seen in training, so a breakdown, not a leave-out):

| Station | RMSE, recorders seen | RMSE, held recorders |
|---|---|---|
| Richards Bay | 0.117 | 0.128 |
| Durban | 0.120 | 0.113 |
| Bird Island | 0.143 | 0.122 |
| St Croix Island | 0.129 | 0.123 |
| St Francis | 0.144 | 0.126 |
| Fish Hoek | 0.119 | 0.128 |
| Sea Point | 0.130 | 0.120 |
| Saldanha Bay | 0.133 | 0.122 |

### Moved from writeup v3.6 Section 3 (v3.7, 2026-11-29)

Baseline recipe (width 32, 16 epochs, one seed), held station removed from training.

| Held out | Windows | RMSE | AUC | RMSE on vessel windows |
|---|---|---|---|---|
| Reference (two recorders held) | 20,000 | 0.054 | 0.985 | 0.074 |
| Richards Bay (3 recorders) | 151,572 | 0.062 | 0.982 | 0.077 |
| St Francis | 11,443 | **0.101** | **0.941** | **0.131** |

## S3. Unseen clips in full (v2.11 Section 4.1)

We trained the all-clips + HearMyShip recipe (a sibling of the final recipe, Appendix A9) with 20% of vessel clips (VTUAD and HearMyShip) and 4 of 16 decoy clips held out, and evaluated on two held-out recorders (40,000 windows per pool):

| Model | Pool | RMSE | AUC | RMSE: decoy only | vessel (VTUAD) |
|---|---|---|---|---|---|
| Clip-split | seen clips | 0.059 | 0.976 | 0.035 | 0.100 |
| All-clips (same recipe, every clip seen) | seen clips (the same pool) | 0.062 | 0.973 | 0.039 | 0.106 |
| Clip-split | **held-out clips** | **0.299** | **0.743** | **0.353** | 0.248 |
| Clip-split + 27k South-African decoy windows | held-out clips | 0.321 | 0.725 | 0.381 | 0.253 |
| All-clips | held-out clips (all of them trained on by this model) | 0.060 | 0.977 | 0.034 | 0.105 |
| Constant 0 | — | 0.247 | 0.5 | 0 | — |

On the same pool of seen clips, the clip-split model is at least as good as the all-clips model (RMSE 0.059 vs 0.062, AUC 0.976 vs 0.973). On held-out clips it reads unseen decoys as vessels: 79% of its squared error sits on decoy-only windows, and all four held-out decoys fail to a similar degree (mean prediction 0.18–0.28 where the truth is 0), so this is not one odd recording. Unseen vessels are under-read rather than missed (RMSE 0.248; the baseline under-reads unfamiliar vessels by a third, Section 6). Adding natural South-African transients as extra decoys does not teach the concept "non-vessel" (decoy error 0.353 → 0.381).

Whether this model is "worse than a constant 0" depends on how many decoy-only windows the pool contains, a proportion we chose. Holding the other window types in their proportions, the clip-split RMSE equals the constant-0 RMSE at 44% decoy-only windows; our pool has 57% (0.299 vs 0.247), a pool with none would give 0.207 vs 0.377 (Figure 2, computed from the per-type errors above, no new inference). The share of decoy-only windows in the real test is unknown. The held-out decoys are 4 of 16, drawn once.

![Figure 2. RMSE of the clip-split model on held-out clips and of a constant 0, as the share of decoy-only windows in the pool varies.](figs/n8.png)

## S4. Controls, observed vs predicted, weak additions

### Stress tests (v2.11 Section 5.1)

| Perturbation | RMSE | AUC |
|---|---|---|
| none (training distribution) | 0.052 | 0.986 |
| two overlapping sources | 0.081 | 0.920 |
| independent per-band gain jitter | 0.256 | 0.693 |
| smooth band-correlated jitter | 0.055 | 0.985 |
| vessels from HearMyShip only | 0.162 | 0.814 |

Independent per-band jitter breaks the model while smooth jitter does not: vessels are told from decoys by their spectral signature, the fine band-to-band shape of the spectrum. The order of events: the test-side diagnostic of Table 1 named two shapes (several sources in one window, bands moving differently); these stress tests then showed that independent band jitter destroys the signature, so we discarded it and kept smooth band-correlated jitter and the extra sources for every later model (Appendix A9).

### Simple baselines (v2.11 Section 5.2)

A simple acoustic baseline, scaled to the share: two features of the window, the fraction of band-summed energy above the window's 10th-percentile background and the same fraction for the loudest minute, fitted to the share by a monotone regression (isotonic on each feature, and monotone-constrained boosting on both) on the synthetic training recorders. Evaluated on the unseen-recorders pool (20,000 windows) and with one station left out (`zindi_noise/n2_simple.py`):

| Model | Unseen recorders: 1 − RMSE / AUC | St Francis left out | Richards Bay left out | Public 1 − RMSE |
|---|---|---|---|---|
| Constant 0 | 0.736 / 0.50 | 0.734 / 0.50 | 0.737 / 0.50 | 0.7539 (benchmark) |
| Energy above background, scaled to the share (best of the three fits) | 0.777 / 0.550 | 0.765 / 0.535 | 0.779 / 0.551 | not submitted |
| Gradient boosting, hand-made features (per-band temporal statistics, distances to vessel and decoy spectra) | own pool only (A9) | — | — | 0.8630 |
| CNN, 5-seed baseline | 0.949 / 0.987 | 0.899 / 0.941 (single seed, Section 3; synE + synC windows of that station) | 0.938 / 0.982 (same) | 0.9240 |

Once scaled, energy above background is a little better than the constant 0 in share (+0.04) and close to chance in detection (AUC 0.53–0.55) at every split: the size of an energy rise does not separate a vessel from a decoy or from background fluctuation. Everything above that line comes from the shape of the spectrum and its time course (5.1, 5.3). Used unscaled as the share, the same rule is far worse than the constant 0 (1 − RMSE 0.26–0.42 on these pools; RMSE 0.59–0.79 on the real stations).

### Occlusion (v2.11 Section 5.3 and Appendix A8)

For 1,000 synthetic vessel windows (mean true share 0.37) we flattened one band in time (replaced by its own median) and recorded the change in predicted share (per-band values in Appendix A8): bands below 160 Hz change it by 0.00 to −0.07, single bands between 316 Hz and 7.9 kHz by −0.17 to −0.32 (largest at 1.26 kHz), all 25 together by −0.38.

The model reads a vessel from the time course of the 300 Hz–8 kHz bands; the bands below 160 Hz hardly matter. No single band decides (the public gradient-boosting solution puts 62% of its gain on the 3.16 kHz temporal SD); flattening any one of several bands removes most of the prediction, so the model wants the bands to rise and fall together. Every minute matters about equally (−0.015 to −0.023), slightly more at minutes 2 and 14, the flanks of a centred passage. On real South-African windows the same occlusions move the share by at most 0.024: the low output on unlabelled recordings (Section 8) is a stable floor, not a fragile reading of one band.

Weak additions (true share below 0.05) are harder to detect but carry only 1–5% of the squared error (Appendix A7); three structure checks on the test inputs came back empty (Appendix A5).

| Band (Hz) | 31.6–158 | 316 | 794 | 1000 | 1259 | 1995 | 3162 | 7943 | all 25 |
|---|---|---|---|---|---|---|---|---|---|
| Mean change in predicted share | 0.00 to −0.07 | −0.18 | −0.23 | −0.17 | −0.32 | −0.24 | −0.21 | −0.25 | −0.38 |

### Permutation controls by window type (v2.11 Section 5.4)

The same 5-seed baseline on the same unseen-recorders pool as 5.2 (20,000 windows, 34.8% containing a vessel), with the input scrambled in three ways before inference (no retraining; permutations drawn three times, range in brackets; `zindi_noise/n3_perm.py`):

| Input | 1 − RMSE | AUC | Vessel windows: RMSE / mean prediction | Decoy windows: RMSE / mean prediction |
|---|---|---|---|---|
| Unchanged | 0.949 | 0.987 | 0.069 / 0.352 | 0.031 / 0.008 |
| Minutes shuffled within each window (spectral shape of every minute kept, order lost) | 0.895 [0.894–0.895] | 0.894 [0.893–0.895] | 0.152 / 0.271 | 0.074 / 0.040 |
| Bands shuffled (one permutation for all windows and minutes; time course kept, spectral shape lost) | 0.755 [0.743–0.765] | 0.592 [0.588–0.597] | 0.25–0.34 / 0.11–0.21 | 0.17–0.28 / 0.10–0.19 |
| Each window replaced by its time-averaged spectrum (shape kept, no time course) | 0.738 | 0.565 | 0.459 / 0.003 | 0.009 / 0.002 |
| Constant 0, for reference | 0.736 | 0.50 | | |

Breaking the spectral shape takes the model down to the simple energy baseline of 5.2 (0.777 / 0.550): the band-to-band shape is what it reads. Breaking the order of minutes costs much less (−0.054 in 1 − RMSE, −0.09 in AUC) and mostly in one way: decoys are read as vessels five times as often (mean prediction 0.008 → 0.040) and vessel shares are underestimated, so the passage's rise and fall helps to reject decoys and to size the share, but most of the detection survives without it. A window with no variation at all gets a share of about zero, so the model does not score a static spectrum; it scores the spectral shape of what changes inside the window. That last input is unlike anything in training (even background windows fluctuate), so it says the model needs variation, not that a steady vessel spectrum carries no information. Together with 5.1 and 5.3: the signal is the fine spectral signature of the part of the window that moves, which is also what a memorised source library supplies (Section 4).

### Observed vs predicted on synthetic windows (v2.11 Section 6)

Error of the baseline by window type, on two pools. *Familiar clips*: the unseen-recorder pool, built from VTUAD clips the baseline was trained on. *Unfamiliar sources*: the pool of Section 4.1's clip-split evaluation, whose vessels are half HearMyShip spectra; the baseline has seen every VTUAD clip, so for it only the HearMyShip vessels are new. This is not the same as Section 4.1's "held-out clips" (VTUAD clips removed from training, 20% of vessels and 4 decoys), which only the clip-split model faces.

| Window type | True share (mean) | Predicted, familiar clips | RMSE | Predicted, unfamiliar sources | RMSE |
|---|---|---|---|---|---|
| nothing added | 0 | 0.006 | 0.021 | 0.006 | 0.024 |
| decoy only | 0 | 0.008 | 0.031 | 0.016 | 0.049 |
| vessel only | 0.37 / 0.34 | 0.352 | 0.069 | 0.231 | 0.204 |
| vessel + decoy | 0.28 / 0.27 | 0.269 | 0.094 | 0.200 | 0.174 |

On familiar clips the model is close to unbiased for every type; the overlap of a vessel and a decoy is hardest. On unfamiliar sources the error triples and becomes a bias: vessels are under-read by a third.

![Figure 3. Eight synthetic windows (5-seed baseline, mean ± seed SD): two hits, two weak additions missed, two vessel + decoy windows, two unseen decoys read as vessels.](figs/obs_pred_synth.png)

![Figure 4. Real South-African windows: the two highest-scoring and the two quietest.](figs/obs_pred_real.png)

Failure cases (figure panels show each window in dB above its own 10th-percentile background, with the per-minute excess under it):
- *Weak additions missed*: true 0.036 and 0.041, predicted 0.000 by all five seeds, although both windows show a long broadband rise. Cheap for RMSE, costly for a pressure map.
- *Vessel + decoy*: energy split roughly right (0.28 vs 0.20) with the highest seed disagreement (SD 0.09).
- *Unseen decoys read as vessels*: a 6-minute broadband rise and a 2-minute transient, both scored about 0.8. They have exactly the time course of a passage; without the decoy's known spectral signature, the time course alone does not reject them.
- *Real recordings*: the highest-scoring South-African window (Richards Bay, 0.66 ± 0.05) shows the symmetric rise and fall of a close passage over 8 minutes. It may be a real ship in unlabelled data; without AIS for that minute we cannot tell.

### Seed-SD reliability by decile (v2.11 Appendix A3)

| SD decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Unseen recorders: mean SD | 0.0000 | 0.0001 | 0.0003 | 0.0008 | 0.002 | 0.006 | 0.013 | 0.021 | 0.033 | 0.071 |
| Unseen recorders: mean \|error\| | 0.0001 | 0.0003 | 0.0007 | 0.002 | 0.005 | 0.013 | 0.026 | 0.032 | 0.044 | 0.092 |
| Unfamiliar sources: mean SD | 0.0000 | 0.0002 | 0.0005 | 0.0015 | 0.004 | 0.009 | 0.018 | 0.031 | 0.053 | 0.126 |
| Unfamiliar sources: mean \|error\| | 0.001 | 0.003 | 0.006 | 0.011 | 0.020 | 0.034 | 0.050 | 0.071 | 0.114 | 0.222 |

### Structure checks on test inputs (v2.11 Appendix A5)

Run on 2026-11-18, diagnostics only; see the writeup's Appendix A for how they are treated after the organiser's answer of 2026-11-24. No claim in the writeup rests on them.

### Weak additions (v2.11 Appendix A7)

Split by true share, the baseline's detection AUC on synE backgrounds is 0.914 (< 0.01), 0.945 (0.01–0.05), 0.983 (0.05–0.2), 0.998 (> 0.2). Weak additions alone cannot bring the test AUC down to 0.82; harder backgrounds are needed as well (with HearMyShip passes and jitter the weak bands fall to 0.73–0.81). Positives below 0.05 carry only 1–5% of the squared error, so better weak-signal detection barely moves the RMSE score. We did not re-weight the synthesis toward the test.

### Internal names (v2.11 Appendix A1)

| Name in this writeup | Internal name | Files |
|---|---|---|
| 5-seed baseline (final A) | cnn23456_seedavg (cnn2_mix, cnn3_mix_s1 … cnn6_mix_s4) | `final_A_cnn23456_seedavg.csv` |
| Final model / final B | cnn11_mix_noHMS / blend_old5_cnn11 | `final_B_blend_old5_cnn11.csv` |
| Signature-scrambled | cnn7_synF | `blend_old5_cnn7.csv` |
| Clip-split | cnn8_synG | `blend_old5_cnn8.csv` |
| Clip-split + South-African decoys | cnn9_synH | `old5_score_cnn9.csv` |
| All-clips + HearMyShip | cnn10_synG_full | `blend_old5_cnn10.csv` |
| Gradient boosting | gbm4_decoy, gbm4_decoy_tight, gbm4_wider | — |
| Unseen-recorder pool / unfamiliar-sources pool (= held-out-clips pool when read by the clip-split model) | synE hold-out / synGval_held | — |

## S5. Map details (v2.11 Appendix A11)

**Table 1 before screening (write-up v3.5 values, recomputed).** The same table as Table 1 of the write-up, on all 73,755 windows before the screen of Section 4 (`pm2_m15_recount.py`, view `pre`; table printed by `pm2_m15_table2.py pre`). The 182 low-state windows of Richards Bay recorder 2 are in the Richards Bay row: they are 182 of its 186 quiet crossings and most of the gap between all crossings (23.0‰, 551 windows) and lift-backed crossings (14.5‰, 349). Two cells differ from the v3.5 text by rounding only (Saldanha Bay lower bound 0.849, printed 0.9 in v3.5; Durban upper bound 1.947, printed 2.0).

| Station | Years | Recorders | Windows | Days | Outside, all crossings, ‰ (90%) | Outside, lift-backed, ‰ (90%) | Quiet | Inside, ‰ | Energy-only line, ‰ |
|---|---|---|---|---|---|---|---|---|---|
| Richards Bay | 2017–24 | 0, 1, 2 | 24,000 | 745 | 23.0 (18.1–28.0) | **14.5 (12.5–16.6)** | 186 | 0.56 | 183 |
| Saldanha Bay | 2022–23 | 8, 10 | 15,299 | 103 | 1.5 (0.8–2.2) | 1.3 (0.7–2.0) | 2 | 0 | 115 |
| St Croix Island | 2022–25 | 4, 5, 6 | 21,581 | 291 | 1.2 (0.7–1.7) | 0.9 (0.5–1.4) | 2 | 0 | 28 |
| Durban | 2025 | 3 | 5,576 | 31 | 1.1 (0.4–1.9) | 1.1 (0.4–1.9) | 0 | 0.18 | 73 |
| Bird Island | 2022–24 | 4, 5 | 5,876 | 66 | 0.17 (0–0.5) | 0 (0 of 5,876) | 1 | 0 | 24 |
| *Not ranked (fewer than 5,000 windows)* | | | | | | | | | |
| St Francis | 2015–18 | 7 | 421 | 134 | 49.9 (32–70) | 49.9 (32–70), 21 windows | 0 | 0 | 582 |
| Fish Hoek | 2021 | 8 | 548 | 4 | 25.5 (0–48) | 0 | 10 | not seen | 68 |
| Sea Point | 2018 | 9 | 454 | 3 | 0 | 0 | 0 | 0 | 53 |

**Mean share by station (final A, all windows, mixed inside and outside training).** `L_vessel = L_total + 10·log10(share)` is the level attributed to vessel-like additions. Interval: day bootstrap, 200 resamples, 90%.

| Station | Windows | Days | Mean share (‰) | 90% interval (‰) | L_vessel − L_total (dB) |
|---|---|---|---|---|---|
| Fish Hoek | 548 | 4 | 17.3 | 4.0–21.9 | −17.6 |
| Richards Bay | 24,000 | 745 | 4.8 | 4.4–5.3 | −23.2 |
| St Francis | 421 | 134 | 2.9 | 2.5–3.3 | −25.4 |
| Saldanha Bay | 15,299 | 103 | 2.2 | 2.0–2.4 | −26.5 |
| St Croix Island | 21,581 | 291 | 1.7 | 1.6–1.8 | −27.8 |
| Durban | 5,576 | 31 | 1.6 | 1.4–1.9 | −27.9 |
| Sea Point | 454 | 3 | 1.5 | 1.4–1.5 | −28.4 |
| Bird Island | 5,876 | 66 | 1.0 | 0.8–1.2 | −30.0 |

Vessel-like share is not loudness: `share` and `L_total` are weakly negatively correlated (−0.24 across station-hours); the loud hours at Bird Island (07:00–10:00, +20 dB) carry no vessel-like share. This table mixes recorders inside and outside training and is not a station ranking.

![Figure A11.1. Mean vessel-like share by station (per mille), final A.](figs/map_points.png)

![Figure A11.2. Vessel-like share by station and hour, final A.](figs/heat_hour.png)

**Final A with one line for all stations (inside and outside training mixed).** Line 0.133: the share that puts 99% of synthetic windows without an added vessel over recorders 0 and 8 below it. It was set on those recorders' own unlabelled windows, so it is not a false-alarm rate.

| Station | Windows | Days | ‰ above 0.133 | 90% day-bootstrap (‰) | Peak hour (share of resamples within ±1 h) |
|---|---|---|---|---|---|
| Fish Hoek | 548 | 4 | 5.5 | 0.0–10.9 | — (4 days) |
| Richards Bay | 24,000 | 745 | 3.0 | 1.9–4.2 | 07:00, 8.8‰ (75%) |
| Saldanha Bay | 15,299 | 103 | 0.5 | 0.1–0.9 | 16:00, 3.2‰ (61%) |
| Durban | 5,576 | 31 | 0.2 | 0.0–0.5 | 18:00, 4.5‰ (68%) |
| St Croix Island, Bird Island, St Francis, Sea Point | 28,332 | 494 | 0 | 0–0 | — |

**Per recorder, final A (line 0.133).** 94% of the Richards Bay windows above the line come from recorder 0, held out of training, including all nine at 07:00. Final B gives the same split (6.6‰ held out against 0.05‰ seen).

| Recorder | Station | Held out of training | Windows | Days | ‰ above 0.133 | 90% day-bootstrap (‰) |
|---|---|---|---|---|---|---|
| 0 | Richards Bay (2017–19) | yes | 8,000 | 372 | 8.4 | 5.7–11.6 |
| 1 | Richards Bay (2020–21) | no | 8,000 | 123 | 0.4 | 0.1–0.7 |
| 2 | Richards Bay (2022–24) | no | 8,000 | 250 | 0.1 | 0.0–0.4 |
| 8 | Saldanha Bay (2022) | yes | 7,299 | 49 | 1.1 | 0.4–1.9 |
| 8 | Fish Hoek (2021) | yes | 548 | 4 | 5.5 | 0.0–11.1 |
| 10 | Saldanha Bay (2023) | no | 8,000 | 54 | 0 | 0–0 |
| 3–7, 9 | Durban, Bird Island, St Croix, St Francis, Sea Point | no | 33,908 | 525 | 0.03 (1 window) | — |
| all held out | | yes | 15,847 | 425 | 4.9 | 3.5–6.7 |
| all seen | | no | 57,908 | 852 | 0.09 | 0.02–0.15 |

**Richards Bay, a model that never saw it (each model's `T_1%`).** Of the 71 Richards Bay windows above the line for final A, 43 are also above for the never-saw model, which adds 295 more.

| Richards Bay recorder | One seed of final A: seen? | ‰ (`T_1%` 0.141) | Never-saw-Richards-Bay model | ‰ (`T_1%` 0.245) | Ratio |
|---|---|---|---|---|---|
| 0 (2017–19) | no | 9.6 (7.1–13.1) | no | 10.3 (7.1–13.9) | 1.1 |
| 1 (2020–21) | yes | 0.75 (0.25–1.4) | no | 6.9 (5.0–8.9) | 9 |
| 2 (2022–24) | yes | 0.25 (0.0–0.5) | no | 25.1 (13.3–39.2) | 100 |

At `T_match` the two readings of recorder 0 split (10.1‰ and 23.9‰), so the agreement in the first row holds only for `T_1%`.

**The lines.** `T_match` (y50 = 0.15 on added vessels) and `T_1%` per model, and how often vessel-free synthetic windows over the model's unseen recorders cross `T_match` (kind 0 = nothing added, kind 1 = decoy added). The median prediction on vessel-only windows with y 0.12–0.18 differs from `T_match` by less than 20% for every model (St Francis 16%).

| Model | Unseen recorders | `T_match` | `T_1%` | Kind 0 above `T_match` | Kind 1 above `T_match` |
|---|---|---|---|---|---|
| never saw Richards Bay | 0, 1, 2 | 0.153 | 0.245 | 2.3% | 1.8% |
| leave-out 3, 4, 9 | 3, 4, 9 | 0.144 | 0.118 | 0.04% | 0.9% |
| leave-out 5, 6, 10 | 5, 6, 10 | 0.143 | 0.102 | 0.2% | 0.7% |
| leave-out St Francis | 7 | 0.160 | 0.353 | 3.8% | 6.4% |
| final A, one seed | 0, 8 | 0.135 | 0.141 | 0.5% | 1.1% |

**Visibility.** For each of the 11 recorders, 1,500 synthetic windows with an added vessel and 500 without (fixed draw, re-predicted with final A); detection fitted against log y. A vessel is detected half the time at y ≈ 0.14 (about −8 dB vessel-to-background) and 90% of the time at y ≈ 0.21–0.28. Every recorder lies between y = 0.138 and 0.158; St Francis is the hardest (0.158), as in the leave-one-station-out tables (Section 3).

![Figure A11.3. Detection rate against the added vessel's share of window energy, per recorder (dashed: the two recorders not seen by final A).](figs/visibility.png)

**Unused minutes (M5).** Five seen recorders (1, 2, 5, 6, 10), 15-minute windows not overlapping any background window by a minute: 4,000 / 2,358 / 1,977 / 241 / 324 windows, 8,900 in all, every one on a day that was also used. At `T_match`: used windows 0.22‰ (9 of 40,133), unused 1.12‰ (10; 90% interval over day × recorder 0.57–1.78), the same unused windows with the never-saw model 18.4‰ (164; 12.8–24.8). With 10 events the lower side of the 5× ratio reaches about 2.5×.

**Minute-shuffle control.** Up to 4,000 windows per station (21,423) re-predicted with final A after shuffling their 15 minutes. The station ranking survives (Spearman 0.92) and the station × hour pattern partly survives (r = 0.70). Shuffling raises the count (Richards Bay 4.0 → 9.5‰, Saldanha Bay 0.5 → 8.8‰); 81% of the Richards Bay windows above the line stay above. Abrupt minute-to-minute jumps look vessel-like to the model, so recordings with step changes (Saldanha Bay) are where spurious counts would come from. The three Fish Hoek windows are all lost under shuffling, but rest on 4 days.

**Final B.** Same count with the final B blend (line 0.119 set the same way): station ranking Spearman 0.93 with final A, the same four stations at zero, Durban 0, Richards Bay 3.8‰ (2.5–5.3) with its peak at 07:00; 89% of final A's Richards Bay windows above the line are also above with final B.

**AIS.** Against the World Bank / IMF Global Shipping Traffic Density grid (2015–2021) around each station, rank correlations with mean share are −0.33 to −0.69 for discs of 2–10 km (8 stations, all p ≥ 0.06). Steady port traffic is what the share ignores, AIS counts include berthed ships, two station coordinates fall in empty AIS cells, and the periods only partly overlap.

**Clock.** The export clock is read as local time (SAST), unconfirmed. At Richards Bay (745 days) and St Croix Island (291 days) we looked month by month for dawn and dusk peaks in `L_total` and the 316 Hz–2 kHz band that move with sunrise and sunset. None follows the sun: the Richards Bay band peak stays at 19:00 in 9 of 12 months while sunset moves from 17:01 to 18:54 SAST, and correlations between peak hour and sunrise or sunset are −0.56 to 0.45 with no consistent sign.

![Figure A11.4. Final A, ‰ above line 0.133 per station and hour.](figs/exceed_hour.png)

### Moved from writeup Appendix B (v3.7, 2026-11-29)

**Passage-like windows** (Section 4). Only 2.6% of passage-like windows cross: most passage-like lifts do not reach the line, and the map is a spectrally selected subset of them. Steps are read about as often as passages, so "the model ignores steps that energy picks up" does not hold.

**Energy-only line on synthetic windows.** With known truth, the energy-only line picks up 61% of vessel-free windows (68% of decoy windows), the model's line 0.7–6.4% of decoy-added windows (table above). On real windows we can only say that the two mark different windows.

**Quiet crossings by recorder** (after screening; outside, `T_match`, no lift of 3 dB): Fish Hoek 10 of 13 crossings (18.7‰); every other recorder 2 or fewer (Richards Bay recorder 2: 2 of 62). Before screening, recorder 2 had 184 of 245, 182 of them in the low state.

### Moved from writeup Appendix B (v3.7, 2026-11-29), second step

**Screening by station.** Windows removed by the screen of Section 4 (a window can fail more than one check) and the crossings they carried (before screening; lift-backed / between / quiet), with the median profile (31.6 Hz − 7.9 kHz, dB) of the windows kept:

| Station | Windows | Removed (%) | Spread | Duration | Finite | Low state | Crossings removed | Profile |
|---|---|---|---|---|---|---|---|---|
| Richards Bay | 24,000 | 260 (1.08) | 183 | 60 | 0 | 197 | 3 / 1 / 182 | 28.6 |
| Saldanha Bay | 15,299 | 2 (0.01) | 2 | 0 | 0 | 0 | 0 | 27.7 |
| St Croix Island | 21,581 | 7 (0.03) | 7 | 0 | 0 | 0 | 2 / 0 / 0 | 26.6 |
| Durban | 5,576 | 0 | 0 | 0 | 0 | 0 | 0 | 29.3 |
| Bird Island | 5,876 | 0 | 0 | 0 | 0 | 0 | 0 | 13.4 |
| Fish Hoek | 548 | 13 (2.37) | 13 | 0 | 0 | 0 | 0 / 1 / 0 | 10.3 |
| St Francis, Sea Point | 875 | 0 | 0 | 0 | 0 | 0 | 0 | 8.7, 36.0 |

**Second seed, Richards Bay** (after screening). The model that never saw Richards Bay retrained with another seed (same recipe; hold-out RMSE 0.063, AUC 0.981) and read with its own `T_match`. Rank correlation of the two seeds' shares over the 24,000 windows before screening: 0.78.

| | Seed 1 | Seed 2 | Both seeds |
|---|---|---|---|
| `T_match`; vessel-free synthetic windows crossing | 0.153; 2.3% / 1.8% | 0.154; 2.5% / 2.0% | |
| Recorder 0, all crossings, ‰ (90%) | 23.5 (18.7–28.6) | 24.1 (19.2–29.7) | 108 windows |
| Recorder 1 | 14.5 (11.0–18.1) | 18.1 (14.0–22.0) | 72 |
| Recorder 2 | 7.9 (6.0–10.1) | 7.0 (5.5–8.8) | 29 |
| Richards Bay, lift-backed, ‰ (90%) | 14.6 (12.5–16.9) | 15.5 (13.2–17.8) | 201 (58% of seed 1's, 54% of seed 2's) |
| Quiet crossings | 4 | 12 | 3 |

**Unused minutes** (after screening). Five seen recorders (1, 2, 5, 6, 10), 15-minute windows that overlap no background window: 8,763 in all (137 removed by the screen), every one on a day that was also used. At `T_match`: used windows 0.23‰ (9 of 39,875), unused 1.14‰ (10; 90% interval over day × recorder 0.58–1.75), the same unused windows with the never-saw model 9.2‰ (81; 7.4–11.1; 18.4‰, 164, before screening). With 10 events the lower side of the 5× ratio reaches about 2.5×.

**Background height and crossings** (after screening, low days removed; recorders of the ranked stations with 5,000 or more windows). Each recorder's windows are split into quarters by background height (the 10th percentile of the window's band sum, the same baseline as the observable lift; Q1 = quietest), and each quarter counts the lift-backed crossings of the map model and the windows with a 6 dB lift (no model). Over the three Richards Bay recorders, the quietest quarters hold 70 of the 293 lift-backed crossings (23.9%) and the loudest 47 (16.0%); windows with a 6 dB lift are 50.6% and 45.1%. Each Richards Bay recorder has more crossings on its quiet side, but neither pre-stated line is met (40% or more in the quietest with 15% or less in the loudest; 30% or less with 20% or more), so the numbers are given here only.

| Station, recorder | Windows | Lift-backed crossings, Q1 / Q2 / Q3 / Q4 | 6 dB lift windows, Q1 / Q4 (%) |
|---|---|---|---|
| Richards Bay 0 | 6,631 | 33 / 31 / 37 / 24 | 56.8 / 56.4 |
| Richards Bay 1 | 7,271 | 18 / 35 / 41 / 16 | 48.1 / 37.7 |
| Richards Bay 2 | 7,441 | 19 / 17 / 15 / 7 | 47.5 / 42.3 |
| Saldanha Bay 8 | 7,297 | 1 / 0 / 0 / 1 | 18.0 / 57.8 |
| Saldanha Bay 10 | 8,000 | 4 / 1 / 5 / 8 | 25.2 / 52.8 |
| Durban 3 | 5,399 | 2 / 2 / 2 / 0 | 30.7 / 17.5 |
| Bird Island 4 | 5,596 | 0 / 0 / 0 / 0 | 11.9 / 15.5 |
| St Croix Island 4 | 5,579 | 0 / 1 / 2 / 1 | 13.5 / 16.9 |
| St Croix Island 5 | 7,995 | 3 / 1 / 8 / 1 | 14.9 / 13.3 |
| St Croix Island 6 | 7,839 | 0 / 1 / 0 / 0 | 22.0 / 20.8 |

### Moved from writeup v3.7a Section 4 and Appendix B (v3.7, 2026-11-29)

**Quiet crossings read again, before screening** (Section 4, "Two kinds of crossing"). Before screening, 46 of 201 quiet crossings remained after time-averaging and 94% after shuffling, almost all of them low-state windows.

**Second seed, Richards Bay** (after screening). The model that never saw Richards Bay retrained with another seed (same recipe; hold-out RMSE 0.063, AUC 0.981) reads Richards Bay at 15.5‰ (13.2–17.8) lift-backed against 14.6‰ (12.5–16.9) for the first seed, and recorder 0 at 24.1‰ against 23.5‰ on all crossings; only 58% of the first seed's lift-backed crossings are shared (table above). Before screening, recorder 2 read 30.6‰ (seed 1) and 29.8‰ (seed 2) and the quiet crossings were 186 and 194, 182 of them in the low state for both seeds. Within Richards Bay the three recorders peak at different hours at `T_1%` (07:00, 22:00, 06:00 export clock, unconfirmed; recorder 2's peak rests on 4 of 19 crossings, and before screening 06:00 and 18:00 tied).

## S6. Every submission

| # | Submission | Public 1 − RMSE | AUC | # | Submission | Public 1 − RMSE | AUC |
|---|---|---|---|---|---|---|---|
| 1 | heuristic p75 | 0.683746 | 0.4972 | 12 | 3-seed CNN + single CNN + boosting | 0.916194 | 0.7956 |
| 2 | constant 0 | 0.753868 | 0.5 | 13 | 3-seed CNN × 0.94 | 0.915150 | 0.8122 |
| 3 | LightGBM wide prior | 0.669704 | 0.4993 | 14 | 3-seed CNN × 0.97 | 0.916423 | 0.8122 |
| 4 | LightGBM × 0.376 | 0.812156 | 0.4993 | 15 | 4-seed CNN (selected entry) | 0.921698 | 0.8216 |
| 5 | gradient boosting, decoy-aware | 0.863020 | 0.6956 | 16 | **5-seed CNN (final A, solution)** | **0.924009** | 0.8172 |
| 6 | gradient boosting, tight | 0.857901 | 0.6716 | 17 | signature-scrambled, blended | 0.910669 | 0.7425 |
| 7 | single CNN | 0.887523 | 0.7689 | 18 | clip-split, blended | 0.904648 | 0.7724 |
| 8 | single CNN + gradient boosting | 0.892080 | 0.7520 | 19 | all-clips + HearMyShip, blended | 0.917245 | 0.8318 |
| 9 | blend, weights from public scores | 0.893175 | 0.7539 | 20 | final A share, clip-split + SA decoys score | 0.924009 | 0.7794 |
| 10 | blend, weights from public scores | 0.892826 | 0.7578 | 21 | final B (diagnostic, not selected) | 0.926105 | 0.8815 |
| 11 | 3-seed CNN | 0.917158 | 0.8122 |  | | | |

## S7. What differs between the models

"Extra sources" = an extra decoy in a window and a second pass of the same vessel in 25% of vessel windows. v4 and v5 add the extra sources and jitter to the synE settings.

| Model | Width | Epochs | Re-drawn | Seeds | Pool settings | HearMyShip | Extra sources | Jitter | Clips held out |
|---|---|---|---|---|---|---|---|---|---|
| Gradient boosting | — | — | no | 1 | synC | no | no | none | none |
| Single CNN | 32 | 10 | no | 1 | synE | no | no | none | none |
| 3- / 5-seed CNN (final A) | 32 | 16 | no | 3 / 5 | synE + synC | no | no | none | none |
| Signature-scrambled | 48 | 24 | yes | 1 | v4 | no | 0/1/2 decoys, second pass | independent per band, SD 2 dB | none |
| Clip-split | 48 | 16 | yes | 1 | v5 | 50% | 0/1 decoy, second pass | smooth across bands, SD 1.25 dB | 20% vessels, 4/16 decoys |
| Clip-split + SA decoys | 48 | 16 | yes | 1 | v5 + SA decoys | 50% | as clip-split | as clip-split | as clip-split |
| All-clips + HearMyShip | 48 | 16 | yes | 1 | v5 | 50% | as clip-split | as clip-split | none |
| Width-48 model of final B | 48 | 16 | yes | 1 | v5 (synE) + synC | no | as clip-split | as clip-split | none |
