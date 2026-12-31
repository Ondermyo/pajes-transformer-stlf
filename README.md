# Transformer-level short-term load forecasting: comparison of deep learning models

Code and configuration files for the article

**Multivariate multi-step short-term load forecasting at the power transformer level: A comparative evaluation of deep learning models**, *Pamukkale University Journal of Engineering Sciences* (under review).

The repository reproduces the experiments, tables and figures in the article: data-quality flags, hyperparameter optimization, final training, reference forecasts, evaluation, Diebold–Mariano tests, high-load analysis and computational cost. It also contains the additional checks made during the second review round.

## Contents

| Path | Content |
|---|---|
| `pipeline/forecast_pipeline.py` | Single resumable script for all experiments. It covers data-quality flags and the chronological split, Optuna/TPE hyperparameter optimization (20 trials per model), and final training (3 encoder lengths × 3 seeds). It also produces the reference forecasts, the evaluation, the Diebold–Mariano tests, the high-load analysis and the computational cost. |
| `analysis/review_checks.py` | Additional analyses from the second review round. They are listed in the section below. |
| `figures/` | Scripts for Figs. 1–12. `style.py` holds the common style and color palette. |
| `results/config_used.json`, `split.json`, `hpo_best_params.json` | Configuration, split indices and selected hyperparameters of the reported run. |
| `results/Revision_Results.xlsx` | All numerical results of the reported run, one sheet per analysis. |
| `results/curves/` | Per-epoch training and validation MAE of the final runs with the 48-h encoder (`metrics.csv` from the Lightning CSV logger). |
| `results/round2/` | Outputs of `analysis/review_checks.py`. |
| `requirements.txt` | Software versions; see also Table 6 of the article. |

## Data

The hourly load data are publicly available in the Kaggle dataset “Power transformer loading” (UtilityAnalytics), cited as reference [40] in the article. The study uses transformers 5, 7, 13 and 20. The period runs from 1 January 2014, 01:00 to 31 December 2018, 00:00. The raw data are not redistributed here.

The pipeline expects one table (`.xlsx` or `.csv`). It needs a column `Time` and one column per transformer, named by the transformer ID (`5`, `7`, `13`, `20`), holding the hourly apparent power in MVA.

## Running the experiments

```bash
pip install -r requirements.txt

# quick functional test (a few minutes)
python pipeline/forecast_pipeline.py --data Transformer.xlsx --smoke

# full run (all stages; a restart resumes where it stopped)
python pipeline/forecast_pipeline.py --data Transformer.xlsx --stage all
```

Stages can also be run separately with `--stage data | hpo | final | baseline | eval`. A run can be limited to some models, for example `--models TFT,LSTM`. All settings are in the `CFG` block at the top of the script and match `results/config_used.json`. These settings are the split dates, encoder lengths, seeds, number of trials and training rules. Outputs are written to `revision_results/`.

## Additional analyses from the second review round

```bash
RESULTS_DIR=revision_results OUT_DIR=results/round2 python analysis/review_checks.py
```

The script writes the following files:

* **Diebold–Mariano sample.** `dm_359days.csv` and `dm_330days.csv` hold the tests on day-ahead windows starting at 00:00.
  * The main test uses the 359 days on which at least one transformer has a clean window. There are 330 days with four transformers and 29 days with three.
  * On five days, every transformer is flagged at the same time, so there is no clean window.
  * The robustness test uses only the 330 days with clean windows for all four transformers.
* **Sensitivity to data cleaning.** `clean_vs_all.csv` gives the 24-h RMSE on clean windows and on all points (Table 11).
  * It also gives the RMSE without the forward-filled missing timestamps, and the RMSE on the flagged values alone.
* **Seasonal behavior.** `season_rmse.csv` and `month_rmse.csv` give the RMSE of each model by season and by month.
* **High-load threshold.** `threshold_values.csv` and `threshold_robustness.csv` give the high-load metrics under six thresholds:
  * the 85th, 90th and 95th percentiles of the training load;
  * the 90th percentile of the training and validation load;
  * the 90th percentile of 2017;
  * the 90th percentile of the test year, as an oracle check only.
* **Training behavior.** `learning_curves.csv` and `training_summary.csv` give the per-epoch MAE and the convergence and overfitting indicators (Fig. 10).

## Reproducing the figures

```bash
cd figures
RESULTS_DIR=../revision_results FIG_DIR=../figures_out python fig12.py                 # Figs. 1 and 2
RESULTS_DIR=../revision_results FIG_DIR=../figures_out python figs_all.py              # Figs. 3-6, 8, 9, 11, 12
RESULTS_DIR=../revision_results FIG_DIR=../figures_out python fig7.py                  # Fig. 7
FIG_DIR=../figures_out python fig10_learning_curves.py                                 # Fig. 10 (from results/round2)
```

## Experimental protocol

* **Chronological split.**
  * Training: 2014 to June 2017.
  * Validation: July to December 2017.
  * Test: 2018, used once for the final evaluation.
* **Flagged targets.** Zero load, frozen SCADA readings (at least three identical non-zero values) and missing timestamps are flagged. These targets are excluded from training, validation and the main evaluation. A sensitivity analysis without this exclusion is also reported.
* **Inputs.** The models receive the load history, six sine–cosine calendar features (also given as known future inputs) and a transformer-identity embedding. N-BEATS is univariate and uses only the load history.
* **Training (all models).**
  * MAE loss, Adam optimizer, batch size 64 and gradient clipping at 0.1.
  * Early stopping on validation MAE with a patience of 5 and at most 30 epochs.
  * Per-transformer z-score scaling, fitted on the training period.
* **Statistical testing.** Diebold–Mariano test with Newey–West variance and the Harvey–Leybourne–Newbold correction, followed by a Holm adjustment over the 21 pairwise comparisons.

## Hardware

The reported runs used an Intel Core i7-14700HX with an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), on Windows 11.

## License

The code is released under the MIT License (see `LICENSE`). The data are subject to the terms of the original Kaggle dataset.
