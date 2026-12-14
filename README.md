# Full run: famXT submission (A) and famXT x0.8 (B)

Author: Benedictus Ryu Gunawan

This folder rebuilds the last two Kaggle submissions end to end from the raw competition data. Every member is retrained or re-inferred, and no old prediction file is read. The notebook is self-contained: running it needs only the Python packages and the data files, and it calls no other script.

| Submission | Kaggle ref | Public LB |
|---|---|---|
| A, famXT | 59640396 | 0.21805 |
| B, famXT x0.8 | 59640398 | 0.21542 |

## Inputs

`DATA_DIR` must contain:

- `train.csv`, required.
- `test.csv`, which holds the calendar and the load, wind and solar forecasts for the 336 h horizon. It has no prices. Without it, EDA, CV, post-analysis and xAI still run on the 4 validation folds, but no submission is written.

`sample_submission.csv` is not needed. `reference_submitted/` holds the two CSVs that were actually sent to Kaggle and is used only for the final check in notebook section 6.

## Files

| File | What it is |
|---|---|
| `full_run.py` | Notebook source in percent format. It follows the `contoh/contoh.ipynb` layout (header, Import, Load Data, EDA, Approach 1 with sections 1 to 6, conclusion) and the prose is in Indonesian. |
| `full_run.ipynb` | The executed notebook with all outputs and figures. |
| `make_ipynb.py` | Build helper that converts `full_run.py` into `full_run.ipynb`. Not needed to run the notebook. |
| `outputs/` | Retrained member predictions with shape (5 folds, 9 series, 336, 3), the blends, `sub_famXT.csv`, `sub_famXT_sharp080.csv` and `figs/`. |
| `logs/` | Log of the notebook run on molab. |

## Pipeline

1. CPU members, retrained on every rolling origin (4 CV folds plus TEST): `lgb_cal_fund` (per-series LightGBM quantile model), `qr_cal_fund_spline` (linear quantile regression with a spline on residual load), `combo_2` (global LightGBM with z-scored fundamentals and 12 h rolling features) and five AutoTheta variants.
2. GPU members, run inside the notebook (section 4.4): TabICLv2 `ticl_combo`, Chronos-2 `c2_peer` and `c2_lfonly`, TimesFM-2.5 `tfm25_lfonly`, TS-ICL v2 `tsicl_lfonly`. These are pretrained models run zero-shot, without fine-tuning. Their weights download from Hugging Face on first use.
3. LOFO interval calibration of each of the 7 fam7 members.
4. Blend:
   - fam7 is the mean of the 7 calibrated members.
   - famX = 0.5 * fam7 + 0.5 * TS-ICL v2.
   - famXT sets q50 = 0.925 * q50_famX + 0.075 * mean(Theta q50) and keeps the famX interval widths.
   - B is famXT with the interval narrowed by a factor of 0.8.

## Run 

```bash
pip install lightgbm scikit-learn statsforecast==2.1.1 chronos-forecasting tabicl "timesfm[torch] @ git+https://github.com/google-research/timesfm" \
            matplotlib nbconvert ipykernel    # plus tsicl 0.3.0 (TS-ICL v2); set TSICL_PKGS if it lives in a separate folder
cd submission
DATA_DIR=../data/raw FULLRUN_HOME=. jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 full_run.ipynb
```

A full run takes about 2 minutes on the molab GPU. Chronos-2, TimesFM-2.5 and TS-ICL v2 reproduce the original predictions bit for bit; TabICL differs by about 5e-4 relative because its GPU kernels are not deterministic. Section 6 of the notebook prints the difference against the submitted CSVs (6e-5 relative).
# AVALON-x-IRIS-Kaggle-Clash
