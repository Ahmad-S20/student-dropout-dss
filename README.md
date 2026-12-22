# Student Dropout Early-Warning — ML Decision Support System

Data Mining & Machine Learning semester project, An-Najah National University.
Students: Ahmad Seif, Yahya Jaara · Instructor: Dr. Bashar Tahayna

## The problem
| | |
|---|---|
| **Decision** | At the end of a student's 1st semester, should an academic advisor contact them for early support? |
| **User** | Academic advisor / student affairs office |
| **Positive class (1)** | Student will drop out |
| **Cost of errors** | Missed dropout (FN) = 5 · unnecessary meeting (FP) = 1 → we prefer high recall |
| **Dataset** | UCI #697 *Predict Students' Dropout and Academic Success*, 4,424 students, 36 features |

## Final result (726 unseen test students)
Logistic Regression, threshold 0.19: **ROC-AUC 0.950** (95% CI 0.933–0.966), **recall 0.937** (95% CI 0.905–0.964), 266 of 284 dropouts caught, cost 205 vs 1,420 for the baseline.

## Setup
```
python -m venv .venv
.venv\Scripts\activate          (Git Bash: source .venv/Scripts/activate)
pip install -r requirements.txt
```

## Run
```
python run_all.py       # reproduces every result in results/ (about 2–5 minutes)
streamlit run app.py    # the decision-support app
pytest                  # 18 automated tests (also run on GitHub on every push)
python what_if.py --help   # quick what-if experiments
```

| Script | What it does |
|---|---|
| `01_eda.py` | Classes, missing values, outliers, leakage check |
| `02_models.py` | Baseline + 6 models, 5-fold CV (± std across folds) |
| `03_knn_scratch.py [K]` | NumPy KNN verified against scikit-learn |
| `04_exp1_scaling.py` | Experiment 1: raw vs scaled features |
| `05_exp2_features.py` | Experiment 2: feature selection vs PCA |
| `06_exp3_tuning.py` | Experiment 3: grid search + under/overfitting curves |
| `07_exp4_threshold.py` | Experiment 4: metrics + cost-based threshold |
| `08_final_test_robustness.py` | Final test (used once), bootstrap CIs, Experiment 5: robustness |
| `app.py` | Streamlit app with input checks and "Why this score?" |
| `what_if.py` | Change one setting (costs, threshold, K, depth, a feature) and see the effect |

## Project structure
```
src/config.py       all settings (seed, costs, columns)
src/data.py         loading, binary target, leakage removal, fixed split
src/models.py       preprocessing pipeline, models, tuning grids
src/knn_scratch.py  KNN from scratch (NumPy)
src/utils.py        experiment log, cost function, tables, plot style
tests/              automated tests (data rules, scratch KNN, pipeline, cost)
data/data.csv       the dataset
results/            all tables (.csv/.md) and plots (.png)
report/             technical report
```

## AI assistance disclosure
An AI assistant (Claude) was used to help structure the code, explain concepts and draft parts of the report. Both students reviewed, ran and verified every script and result, and take full responsibility for the submitted work.
