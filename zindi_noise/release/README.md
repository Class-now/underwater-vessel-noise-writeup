# Reproduction — Underwater Vessel Noise Challenge (Zindi)

CPU-only pipeline behind final A (the solution), the second selected entry and final B (a diagnostic submission, not selected):

| Submission | File | Public score | What it is |
|---|---|---|---|
| Yce2vTbp | `final_A_cnn23456_seedavg.csv` | 0.9240 | mean of 5 seeds of a width-32 CNN trained on synthetic windows synE+synC |
| L3ggCJa9 | `cnn2345_seedavg.csv` (submitted file, not rebuilt by `predict.py`) | 0.9217 | selected entry: mean of 4 of final A's 5 seeds (seeds 0–3) |
| THtr3GD5 | `final_B_blend_old5_cnn11.csv` | 0.9261 | share: 1/2 seed average + 1/2 cnn11 (width 48); score: cnn11 alone |

Test inputs are used for inference only: one fixed per-window transform (`prep`) and a forward pass, averaged with the time-reversed window. Nothing is fitted, calibrated or pseudo-labelled on test data, and test windows are never compared with each other or with an external library at inference time.

## Data (all public)

| Source | Licence | Use |
|---|---|---|
| Competition data: `Test.csv`, `South_African_Real_Acoustics.zip` (unpack to `acoustics/*.parquet`) | competition rules | background windows (no additions) and the test file |
| VTUAD v1.3.2 strict-interval WAV: all 509 clips of the vessel archive as vessel sources (22 of them are labelled `background` in the archive's `metadata.csv`: class code 0, with an MMSI) and the 16 clips of the background archive as decoys, Zenodo record 23037895 | CC BY 4.0 | vessel and decoy additions for the synthetic windows |
| HearMyShip catalogue (hearmyship.fer.hr, 1,149 passes, public API, read 2026-11-18) | none stated ("All rights reserved"); not redistributed | not read when the shipped checkpoints are present; opened by `gen_raw5.py` only when the width-48 model is retrained from scratch (`p_hms = 0`, nothing is drawn from it); the diagnostic models of Sections 5 and 7 (not shipped) used it as vessel source spectra |

The external data was declared on the competition forum (thread 36201).

Checksums of the two VTUAD files as used (checked against the Zenodo record 23037895 on 2026-11-29: the background zip matches its published MD5 and SHA-256; the vessel zip is the three published parts joined in order, each part matching its published MD5):

| File | Size (bytes) | MD5 | SHA-256 |
|---|---|---|---|
| `vtuad_strict_wav_background.zip` | 926,037,631 | d28ad0fb6ccc98341ba4f7e953d9c68f | a64aefd23ed3757dc8b4e909caf7a4040c1916e68ce4a714a835639b08e41761 |
| `vtuad_strict_wav_vessel.zip` (part01 + part02 + part03) | 3,712,337,699 | parts: 6e3fe8245218faa4f94868531e272344, af6408581f6981f45ffdbce811e9f558, dfa59398483a651765a6265df76febad | 96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6 |

## Run

```
pip install -r zindi_noise/release/requirements.txt
python zindi_noise/release/run_all.py --threads 4        # full rebuild
python zindi_noise/release/predict.py --threads 4        # inference only, from the saved checkpoints
```

Run from the repository root. Outputs: `out/zindi_work/*_cnn.pt` (checkpoints), `out/zindi_work/*_log.json` (hold-out curves), `out/final/*.csv` (the two submissions).

Order in `run_all.py`: fetch → band powers (`vtuad_bands.py`, starter-notebook method, 10 s resolution) → background windows (`sa_windows.py`, 73,755 windows from 11 recorders) → synthetic pools (`gen_raw3.py` with `synth3.py`; `gen_raw5.py` with `synth5.py`/`synth4.py`) → training (`train_cnn.py`, `train_cnn_lite2.py`) → `predict.py`.

## Seeds and settings

| Model | Trainer | Data | Width | Epochs | Seed | Pool seeds |
|---|---|---|---|---|---|---|
| cnn2_mix … cnn6_mix_s4 | `train_cnn.py` | synE + synC (240k each) | 32 | 16 | 0, 1, 2, 3, 4 | synE 50000+, synC 70000+ |
| cnn11_mix_noHMS | `train_cnn_lite2.py` (fresh 240k draw per epoch) | synKE0/1 (synE settings) + synKC0/1 (synC settings), all clips | 48 | 16 | 8 | 300000, 301000, 302000, 303000 |
| cnnloso_richards, cnnloso_richards_s1 | `train_cnn_lite.py` (`run_cnn_loso.py`, `run_cnn_m11.py`) | synE + synC, recorders 0, 1, 2 left out | 32 | 16 | 0, 1 | as cnn2 |
| cnnloso_stfrancis | `train_cnn_lite.py` (`run_cnn_loso.py`) | synE + synC, recorder 7 left out | 32 | 16 | 0 | as cnn2 |
| cnnloso_dbs, cnnloso_scs | `train_cnn_lite.py` (`run_cnn_loso2.py`) | synE + synC, recorders 3, 4, 9 / 5, 6, 10 left out | 32 | 16 | 0 | as cnn2 |

Validation is a hold-out of two background recorders (rng 42), the same for every model. The clip split used by `gen_raw5.py` is fixed by rng 2026/2027/2028; the final pools use side `all`.

## Cost (Windows 11, consumer CPU, 4 threads)

| Item | Value |
|---|---|
| Training time, cnn2…cnn6 | 7,662 – 101,064 s per seed (the longest runs were slowed by paging while other jobs shared the machine; the fastest run, 7,662 s, is the unloaded figure) |
| Training time, cnn11 | 26,194 s |
| Hold-out RMSE / AUC | seeds 0.0536 – 0.0542 / 0.985 – 0.986; cnn11 0.0594 / 0.973 |
| Synthetic pool | 240,000 windows in about 1 minute (4 processes); 184 MB per pool on disk (float16) |
| Model size | 516 KB (width 32), 1.07 MB (width 48); 6 checkpoints 3.6 MB in total |
| Inference | 6 models × 2 (time flip) on 1,500 test windows: 26 s with 4 threads |
| Memory | `train_cnn.py` keeps the full 3-channel float32 tensor (about 6 GB private for 480k windows); `train_cnn_lite2.py` keeps float16 windows and prepares per batch (720 MB of windows for 960k) |

`predict.py` was checked against the submitted files: the largest absolute difference is 1.2e-7 for both columns of both files.

## Versions

Python 3.13.15, numpy 2.5.3, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, torch 2.15.0 (CPU), pyarrow 26.0.1.

## Section 4 (the South-African map) in one command

```
python zindi_noise/release/run_all.py --threads 4 --skip-fetch      # after placing the data: band powers, windows, pools; training is skipped (checkpoints are in the archive)
python zindi_noise/release/run_analysis.py --recompute              # every number, table and figure of Section 4 from the checkpoints and the public recordings
python zindi_noise/release/run_analysis.py --list                   # the steps, their inputs and outputs
```

`--recompute` runs the inference steps (through `tools/gate.py`) from the eleven checkpoints in the archive (six final models, five leave-station-out models) and then every analysis step; the per-window predictions are not shipped. Every window is identified by station, recorder and start time (`site`, `rec`, `t0`). Each model's left-out recorders and seed are in the table above.

The numbers of Section 4 after screening come from `pm2_m15_recount.py` (`out/zindi_explore10/pressure2/m15_numbers.csv`: every number with its value before and after the screen). `run_analysis.py --writeup <writeup.md>` checks a write-up's numbers against that list (`pm2_m15_check.py`).

Clean-folder check (2026-11-29, run 4, `zindi_noise/cleanroom.py`, not shipped): the archive was unpacked into an empty folder, the public data placed as above, and the two commands run there with 4 threads. `run_all.py --skip-fetch` took 4.5 min (peak memory of the process tree 4.1 GB; 5.7 GB in an earlier run of the same step) and rebuilt both files that `predict.py` writes exactly (largest difference 0 against the same files made in our working folder, which differ from the submitted files by at most 1.2e-7); `run_analysis.py --recompute` took 21.4 min (peak 1.3 GB), and all 61 outputs of Section 4 matched those used in the write-up (every table to a relative difference of 0, every summary byte-identical, the three figures pixel for pixel). Repeated after the docstring and Supplement edits (run 5, same day): 6.1 min and 24.5 min, both files and all 61 outputs again identical. Repeated for v3.7 after the Figure 1 labels and the Table 1 / Appendix B renames (run 6, 2026-11-29): `run_all.py --skip-fetch` 6.2 min (peak 3.4 GB), `run_analysis.py --recompute` 21.4 min (peak 1.2 GB), both files and all 61 outputs identical, figures pixel for pixel. Plan for about 6 GB of free RAM.

## Code archive

`python zindi_noise/release/make_zip.py` builds this archive: the scripts the commands above start or import, the eleven checkpoints, the two submitted files and the small Section 4 tables. It prints the file list and the size against the 10 MB limit.
