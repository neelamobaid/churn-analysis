# Telecom Customer Churn Analysis and Baseline Prediction

**Course:** Introduction to Data Science (CSC-487), BSCS Semester 6, Fall 2026
**Assignment:** No. 2 - Complex Computing Problem
**Author:** Neelam Obaid (02-134241-064)
**Instructor:** Soomal Fatima

## Project summary

A telecom provider is losing customers and cannot reliably tell who is likely to leave.
This project audits a public telecom churn dataset, investigates data quality problems,
explores churn drivers, and builds two baseline classifiers (Logistic Regression and
K-Nearest Neighbors). The focus is on transparent, leakage-free evidence rather than a
single accuracy number.

## Dataset

- **Name:** Telco Customer Churn (IBM sample dataset)
- **Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
(IBM sample dataset as hosted on Kaggle, accessed 27 Nov 2026)
- **License / usage terms:** Kaggle lists "Data files © Original Authors". The data is not redistributed in this repository; it is used here only for coursework, and users should download it from the source link above.
- **Unit of observation:** one customer
- **Target:** `Churn` (Yes/No)

### How to get the data

The raw data is not committed to this repository. To reproduce:

1. Download the CSV from the source link above.
2. Save it as `data/raw/telco_churn.csv`.
3. Do not edit the raw file; all cleaning happens in code.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/            # original CSV (not tracked)
│   └── processed/      # cleaned outputs (not tracked)
├── notebooks/
│   └── churn_analysis.ipynb
├── src/                # optional helper modules
├── figures/            # saved plots used in the report
└── reports/            # PDF report
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/churn_analysis.ipynb
```

Run all cells top to bottom. A fixed random seed (`RANDOM_STATE = 42`) is used for the
train/test split and models so results are reproducible.
Run all cells top to bottom. Plots are saved to `figures/`.

## Workflow

1. Problem definition and data dictionary
2. Data audit (duplicates, missing values, types, inconsistent categories)
3. Train/test split (before any fitted transformation)
4. Preprocessing (imputation, encoding, scaling) fitted on train only
5. EDA and visualizations
6. Modeling: Logistic Regression and KNN
7. Evaluation: confusion matrix, precision, recall, F1, ROC-AUC
8. Interpretation and recommendation

## Results

**Data:** 7,043 customers, 21 columns, 26.5% churn. Split 80/20 (stratified, seed 42);
all learned transformations were fitted on the training set only.

**Data quality:** No duplicate rows or customer IDs. `TotalCharges` was stored as text
because 11 rows held a blank space (all had tenure 0, i.e. not yet billed). Three
treatments were compared (drop rows / fill with 0 / fill with train median); scores were
nearly identical (ROC-AUC 0.845 to 0.846 in 5-fold CV), so fill-with-0 was chosen because
a customer with no billing history has paid nothing. No outliers were found in tenure,
MonthlyCharges or TotalCharges (IQR rule).

**Baseline:** always predicting "No churn" gives 73.5% accuracy and catches no churners,
so accuracy alone is not used to judge models.

**Test-set results (held-out 1,409 customers, 374 churners):**

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (class_weight balanced) | 0.504 | 0.783 | 0.614 | 0.841 |
| KNN (K=61) | 0.592 | 0.570 | 0.580 | 0.827 |

K was chosen by 5-fold cross-validation on the training set (K=3 to 61; scores plateaued
from K=21, best F1 at K=61).

**Recommendation:** Logistic Regression (balanced). It ranks customers slightly better
(higher ROC-AUC), catches 78% of churners (293 of 374; 81 missed), and its coefficients
are interpretable. The cost is more false alarms, so it suits a
business where a retention offer is cheap compared with losing a customer. If offers are
expensive, KNN's higher precision may be preferred.

**Key EDA findings (association, not causation):**
- Month-to-month contracts churn at 42.7% vs 11.1% (one year) and 2.9% (two year).
- Churn falls with tenure: 47.3% in months 0-12 down to 9.9% in months 49-72.
- Fiber optic customers churn at 42.1% vs 18.7% for DSL (unexplained by this dataset).

**Surprising finding:** MonthlyCharges is higher for churners ($74.9 vs $61.3) and
positively related to churn on its own (coefficient +0.48), but its coefficient is
negative (-0.66) in the full model. It is entangled with contract, service type and tenure,
so individual coefficients should not be read as the effect of price.

**Failure case:** the model misses 81 of 374 churners. Missed churners look like loyal
customers: median tenure 28 months (vs 6 for caught), 46% on one/two-year contracts
(vs 3%), and 31% have no internet service. Their reasons for leaving are not captured by
this dataset.

Figures are in `figures/`.

## Limitations

- **Association only:** the analysis shows which customers are likely to churn, not why;
  contract type, for example, may reflect intent to leave as much as cause it.
- **Class imbalance:** only 26.5% of customers churn, so accuracy is misleading and results
  depend on the decision threshold; balanced weighting trades precision for recall.
- **Small test set:** 374 churners in the test set, so differences of about 0.01-0.03
  between models are within noise.
- **Multicollinearity:** tenure and TotalCharges correlate at 0.83, so individual
  coefficients are unstable.
- **Data scope:** a single static snapshot of one provider's sample dataset; no dates, so
  no check for change over time, and results may not generalise to other markets.
- **Leakage safeguards:** the split was made before fitting any learned transformation;
  the test set was used once, for final evaluation only.
- **Usage terms:** the data is "© Original Authors" on Kaggle and is not redistributed here.

## Links

- PDF report: `reports/`
- Demo video (3-4 min): https://youtu.be/NKRb2g0ReaM

