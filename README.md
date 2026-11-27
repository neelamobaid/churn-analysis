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

<fill in after running: metrics table, best model, key findings>

## Limitations

<fill in: class imbalance, correlation vs causation, dataset age/representativeness, leakage risks>

## Links

- PDF report: `reports/`
- Demo video (3-5 min): <paste link>
