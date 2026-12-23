# Reproducing the ONQIVA analysis

[Project overview](../README.md) · [Rebuild script](rebuild_nhanes_model.py) · [Aggregate results](../public/data/nhanes_model.json) · [Figure code](plot_survival.py)

This guide covers the two analyses of the NHANES cancer-history cohort. Neither analysis uses the website's fictional testing scenarios. All commands start in the repository root, one directory above this guide.

## Set up the environment

Use Python 3.12 and the [pinned direct dependencies](requirements.txt). The research workflow runs independently of Node.js.

### macOS and Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/fetch_nhanes.py
python research/rebuild_nhanes_model.py
python research/plot_survival.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r research\requirements.txt
.\.venv\Scripts\python.exe research\fetch_nhanes.py
.\.venv\Scripts\python.exe research\rebuild_nhanes_model.py
.\.venv\Scripts\python.exe research\plot_survival.py
```

The download step needs internet access. Once the four inputs are present, it verifies the local copies and leaves them in place. The rebuild writes `public/data/nhanes_model.json`, which the web app imports. Plotting reads the original cohort and writes `research/survival.svg`. Save any local revisions to those outputs before regenerating them.

## Source files

The [download helper](fetch_nhanes.py) reads the CDC URLs and SHA-256 checksums in the [saved results](../public/data/nhanes_model.json). To download manually, save the four files below with their original names in `work/nhanes_raw/`, then rerun the helper to verify them.

| CDC/NCHS public file | Fields used | Purpose |
| --- | --- | --- |
| [DEMO_J.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt) | `RIDAGEYR`, `RIAGENDR`, `RIDRETH3`, `RIDEXMON`, `INDFMPIR` | Age, sex, race and ethnicity, examination season and income-to-poverty ratio |
| [VID_J.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/VID_J.xpt) | `LBXVIDMS` | Measured total serum 25(OH)D in nmol/L |
| [MCQ_J.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/MCQ_J.xpt) | `MCQ220` | Self-reported history of a cancer diagnosis |
| [NHANES_2017_2018_MORT_2019_PUBLIC.dat](https://ftp.cdc.gov/pub/health_statistics/NCHS/datalinkage/linked_mortality/NHANES_2017_2018_MORT_2019_PUBLIC.dat) | `ELIGSTAT`, `MORTSTAT`, `PERMTH_EXM` | Linkage eligibility, vital status and months since examination |

### From survey records to the cohort

1. Read the three SAS transport files and the fixed-width mortality file. Join all four by respondent identifier `SEQN` using inner joins.
2. Keep adults aged 20 years or older who reported a previous cancer diagnosis (`MCQ220 = 1`) and qualified for mortality linkage (`ELIGSTAT = 1`).
3. Require a measured vitamin D value, examination-based follow-up and a known vital status (`MORTSTAT` of 0 or 1).
4. Divide `LBXVIDMS` by 2.5 to obtain ng/mL. Divide again by 10 for the continuous Cox predictor. For the descriptive curves and classification task, assign values strictly below 20 ng/mL to the lower group.
5. Treat `MORTSTAT = 1` as an observed all-cause death. Censor other included participants at their recorded follow-up time.

The code retains survey design fields but fits unweighted models. This selection and the absence of survey-adjusted variance estimates limit generalization beyond the analytic sample. The public mortality file also includes confidentiality protections that may affect follow-up information.

## Reconstruct the interactive curve

The [Python analysis](rebuild_nhanes_model.py) fits a Cox proportional hazards model with `lifelines`. It stores the fitted coefficients, means and baseline survival values at three-month intervals. The [web component](../app/components/SurvivalLab.tsx) centers each feature at its training mean before combining the coefficients.

$$
S(t \mid x) = S_0(t)^{\exp\left(\beta^\top(x - \bar{x})\right)}
$$

To reproduce the initial illustrative profile, run this example from the project root. It uses only the Python standard library.

```python
import json
from math import exp
from pathlib import Path

cox = json.loads(Path("public/data/nhanes_model.json").read_text(encoding="utf-8"))["cox"]
profile = {"age": 60, "female": 1, "vitamin_d_per_10": 20 / 10}
eta = sum(
    cox["coefficients"][key] * (profile[key] - cox["means"][key])
    for key in cox["features"]
)
for month, s0 in zip(cox["baseline_months"], cox["baseline_survival"]):
    print(month, round(s0 ** exp(eta), 5))
```

As a check, set `profile = cox["means"]` before calculating `eta`. All centered features then equal zero and the scenario follows the baseline curve, up to rounding. Care context and discussion prompts are separate from this calculation.

The [README figure](survival.svg) uses the original event times and unadjusted Kaplan–Meier estimates. Its shaded regions are pointwise 95% confidence intervals. The number at risk counts participants whose recorded follow-up is at least the month shown, immediately before events or censoring at that month. The web chart uses the three-month summaries from the JSON file.

## Check the classification benchmark

The binary outcome is measured 25(OH)D below 20 ng/mL. Both models use the same five shuffled, stratified folds, with random seed `20260803`.

- **Numeric inputs** include age and the family income-to-poverty ratio. The pipeline fills missing values with training medians and standardizes each feature.
- **Categorical inputs** include sex, race and ethnicity, and examination season. The pipeline fills missing values with the training mode and uses one-hot encoding, ignoring unseen categories.
- **Estimators** include logistic regression with a 2,000-iteration limit and histogram gradient boosting with 150 iterations, a learning rate of 0.05, up to 12 leaves and L2 regularization of 1.0.

Each observation contributes one held-out probability per model. The script computes the metrics across all pooled out-of-fold predictions. The survival concordance index, in contrast, is calculated on the same cohort used to fit the Cox model.

| Check | Expected result |
| --- | --- |
| Participants / deaths / longest follow-up | 515 / 35 / 37 months |
| Below 20 ng/mL / at least 20 ng/mL | 65 / 450 |
| Hazard ratio and 95% interval | 0.693 (0.5087–0.9442) |
| Logistic regression, ROC AUC / average precision / Brier score | 0.6520 / 0.2263 / 0.1067 |
| Gradient boosting, ROC AUC / average precision / Brier score | 0.6657 / 0.2291 / 0.1118 |

## Troubleshooting

- **Missing input file** — Run `python research/fetch_nhanes.py` and verify that the project root contains both `work/nhanes_raw/` and `research/`.
- **Checksum mismatch** — Compare the source release to the recorded URL and digest. A network error page can resemble a download. Inspect the file before moving it aside and retrying. The helper leaves existing files untouched.
- **Small numerical differences** — Check the cohort counts and recorded hashes first. Compare rounded metrics before comparing files byte for byte. The last floating-point digits of the fitted coefficients can vary by platform.
- **Different results** — Record the commit, Python version, dependency versions and aggregate checks that differ. Share only aggregate results when requesting help.
