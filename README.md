# 🏦 Home Loan Default Risk Prediction

An end-to-end Credit Risk Assessment and Machine Learning pipeline built to predict the probability of home loan default (`TARGET = 1` vs `0`), identify key financial risk drivers, and segment loan applicants into calibrated eligibility tiers.

---

## 📌 Project Overview
* **Project:** Home Loan Default Risk Prediction
* **Domain:** Banking & Retail Credit Risk Assessment
* **Problem Type:** Binary Classification with Severe Class Imbalance ($8.07\%$ Defaults vs. $91.93\%$ Repayments)
* **Primary Objectives:**
  * **Task 1:** Perform a comprehensive Exploratory Data Analysis (EDA) and structural data integrity audit.
  * **Task 2:** Build, tune, and benchmark predictive models to identify high-risk applicants, uncover the top financial risk factors, and segment customers into actionable loan eligibility tiers.

---

## 📊 Dataset Overview
The project uses the **Home Credit Default Risk** dataset (`application_train.csv` + aggregated `bureau.csv`):
* **Primary Table (`application_train.csv`):** $307,511$ loan applications across $122$ raw attributes ($0$ duplicate rows, $0$ missing `TARGET` values, $0$ infinite values).
* **Target Distribution:** $24,825$ defaults (**$8.07\%$**) vs. $282,686$ non-defaults (**$91.93\%$**), representing an **$11.39 : 1$** class imbalance ratio.
* **Credit Bureau Integration (`bureau.csv`):** Extracted applicant-level historical credit summaries (`BUREAU_LOAN_COUNT`, `BUREAU_TOTAL_CREDIT`, `BUREAU_TOTAL_DEBT`, `BUREAU_TOTAL_OVERDUE`), expanding the dataset to **$134$ engineered predictors**.
* **Data Quirks Handled:**
  * $67/120$ predictors contain missing values ($41$ with $\ge 50\%$ missingness).
  * $55,374$ applicants ($18.01\%$) carry the sentinel value `DAYS_EMPLOYED = 365243` (retired/unemployed), converted to `NaN` with an explicit `DAYS_EMPLOYED_ANOM` indicator.

---

## 🛠️ Project Architecture & Pipeline

```
Raw Data (307,511 Applications + Credit Bureau Summaries)
       │
       ▼
[1. Memory Downcasting & Integrity Checks] ➔ 529.5 MB ➔ 363.8 MB (Saved 31.3% RAM)
       │
       ▼
[2. Exploratory Data Analysis (Task 1)] ➔ Class imbalance, financial ratios, EXT_SOURCE separation, skewness audit
       │
       ▼
[3. Cleaning & Financial Feature Engineering] ➔ DAYS_EMPLOYED_ANOM flag, EXT_SOURCES composites, CREDIT_TERM, DTI, PTI, Bureau aggregates
       │
       ▼
[4. Leakage-Free 3-Way Stratified Split] ➔ 120,000 Train / 30,000 Validation / 40,000 Holdout Test (max default drift 0.0005%)
       │
       ▼
[5. Preprocessing Pipelines (Fit Strictly on X_train)]
       ├── Median Imputation + StandardScaler (Linear/Tree pipelines)
       ├── OrdinalEncoder (NAME_EDUCATION_TYPE) + OneHotEncoder (Nominal features)
       └── Cost-Sensitive Weighting (scale_pos_weight = 11.39 / class_weight='balanced')
       │
       ▼
[6. Multi-Model Benchmarking (Task 2)] ➔ Dummy, Logistic Regression, Decision Tree, Random Forest, LightGBM (Tuned), XGBoost
       │
       ▼
[7. Explainability, Calibration & Eligibility Segmentation] ➔ Permutation Importance, Platt Scaling, 3-Tier Segmentation & Slice Audit
       │
       ▼
[8. Model Comparison & Challenges Reports]
```

---

## 🏆 Model Benchmarking & Performance Comparison

Evaluated on the untouched **40,000-sample holdout test partition** ($8.07\%$ default rate):

| Rank | Model | Category | ROC-AUC (↑) | PR-AUC (↑) | Recall (Defaulters) | Precision | F1-Score | Training Time (s) | Inference Latency (ms/sample) | ROC-AUC Lift |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **XGBoost** | Gradient Boosting | **0.7623** | **0.2575** | 63.27% | **0.1806** | **0.2810** | 106.67 s | 0.0166 ms | **+0.2623** |
| 🥈 | **Logistic Regression** | Scaled Linear Pipeline | 0.7488 | 0.2338 | **67.30%** | 0.1608 | 0.2595 | 12.78 s | 0.0054 ms | +0.2488 |
| 🥉 | **Random Forest** | Bagging Ensemble | 0.7452 | 0.2280 | 59.86% | 0.1773 | 0.2736 | 33.86 s | 0.0357 ms | +0.2452 |
| 4 | **LightGBM (Tuned)** | Gradient Boosting | 0.7338 | 0.2036 | 0.00%* | 0.0000* | 0.0000* | **10.79 s** | **0.0033 ms** | +0.2338 |
| 5 | **Decision Tree** | Single Tree | 0.7105 | 0.1931 | 64.60% | 0.1443 | 0.2359 | 10.45 s | 0.0056 ms | +0.2105 |
| 6 | **Naive Baseline (Dummy)** | Baseline | 0.5000 | 0.0807 | 0.00% | 0.0000 | 0.0000 | 0.01 s | 0.0000 ms | 0.0000 |

*\*Note: LightGBM's `0.0000` recall at raw threshold `0.50` occurred because unweighted `binary_logloss` early stopping terminated training early under `scale_pos_weight = 11.39`.*

### 🚀 Production Model Recommendation: **XGBoost Classifier (with Platt Calibration)**
* **Highest Discrimination & Lift:** Achieved **ROC-AUC = `0.7623`** and **PR-AUC = `0.2575`** (`+0.2623` ROC-AUC lift over baseline).
* **Native Missing Value Routing:** Handles all `67` incomplete predictors natively without fragile inference-time imputation dependencies.
* **Sub-Millisecond Latency:** Scores applicants at **`0.0166 ms/sample`** (~60,000 applications/sec on CPU), ideal for real-time underwriting APIs.

---

## 🎯 Key Risk Factors & Customer Eligibility Segmentation (Task 2)

### 1. Top Predictive Factors (Permutation Importance on `roc_auc`)
| Rank | Feature | Mean Importance | Domain Meaning |
| :---: | :--- | :---: | :--- |
| **1** | `EXT_SOURCES_MEAN` | **0.07133** | Engineered composite average across external credit bureau scores |
| **2** | `CREDIT_TERM` | **0.01632** | Engineered loan repayment horizon (`AMT_CREDIT / AMT_ANNUITY`) |
| **3** | `NAME_EDUCATION_TYPE` | **0.00452** | Applicant educational attainment level |
| **4** | `EXT_SOURCE_3` | **0.00423** | External credit agency risk score #3 |
| **5** | `GOODS_CREDIT_RATIO` | **0.00420** | Ratio of financed asset value to total loan principal |

### 2. Calibrated 3-Tier Customer Eligibility Segments
Using validation **Platt Scaling Calibration** (Brier Score = **`0.0676`**, calibrated mean probability = **`8.00%`** vs. actual **`8.07%`**), the `40,000` holdout applicants were segmented into actionable lending tiers:

| Customer Segment | Applicant Count | Share (%) | Actual Default Rate | Median `EXT_SOURCES_MEAN` | Median Age | Underwriting Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier 1: Prime Eligible** | 23,395 | **58.49%** | **3.18%** | 0.598 | 46.2 yrs | Instant Automated Approval |
| **Tier 2: Conditional Eligible** | 10,060 | **25.15%** | **9.66%** | 0.448 | 40.8 yrs | Manual Underwriting / Income Verification |
| **Tier 3: Ineligible (High Risk)** | 6,545 | **16.36%** | **23.12%** | 0.312 | 36.5 yrs | Decline or Require Collateral |

---

## 💡 Challenges Faced & Mitigation Techniques

1. **Severe Class Imbalance (`11.39 : 1`):**
   * *Mitigation:* Evaluated with **ROC-AUC** and **PR-AUC** instead of raw accuracy, applied cost-sensitive loss weighting (`scale_pos_weight = 11.39` / `class_weight='balanced'`), and calibrated probabilities via Platt Scaling.
2. **Multi-Table Scale & Memory Constraints (7 CSVs > 2.6 GB):**
   * *Mitigation:* Implemented safe numeric downcasting (`reduce_memory`, cutting RAM by $31.3\%$), extracted grouped summaries from `bureau.csv`, and used statistically verified 3-way stratified subsamples (max default rate drift `0.0005%`).
3. **Pervasive Missing Values (`67/120` predictors):**
   * *Mitigation:* Wrapped linear/classical tree models in leakage-free `Pipeline`s using `SimpleImputer(strategy='median')` fit strictly on `X_train`, while leveraging native `NaN` branch routing in GBDTs.
4. **Sentinel Anomalies & Categorical Leakage:**
   * *Mitigation:* Replaced `DAYS_EMPLOYED = 365243` ($18.01\%$ of rows) with `NaN` + `DAYS_EMPLOYED_ANOM` flag, and fit `OrdinalEncoder`/`OneHotEncoder` inside a `ColumnTransformer` strictly on `X_train`.

---

## 📁 Repository Structure

```
├── HomeLoanDefaultPrediction.ipynb   # Complete executed notebook (EDA, modeling, calibration, & reports)
├── PRCP-1006-HomeLoanDef.docx        # Official problem statement & data description
├── README.md                         # Comprehensive project documentation
└── .gitignore                        # Excludes large CSV datasets (>100 MB), checkpoints, & backups
```

---

## 💻 How to Run

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `HomeLoanDefaultPrediction.ipynb`.
3. Choose **Runtime → Run all**. If `Data/application_train.csv` is not present locally, the notebook automatically downloads and extracts the dataset from the project archive URL.

### Option 2: Local Jupyter Notebook
```bash
# Clone the repository
git clone https://github.com/Am4al/HomeLoanDefaultPrediction.git
cd HomeLoanDefaultPrediction

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost

# Launch Jupyter
jupyter notebook HomeLoanDefaultPrediction.ipynb
```

---
