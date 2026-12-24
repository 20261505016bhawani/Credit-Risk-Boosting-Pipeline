# Consumer Credit Risk & Loan Default Prediction — Gradient Boosting

**Student:** Bhawani Shankar  
**Dataset:** Credit Risk Dataset (`credit_risk_dataset.csv`, Kaggle: `laotse/credit-risk-dataset`)  
**Models:** `LogisticRegression` (Baseline) vs `AdaBoost` vs `HistGradientBoosting` vs `XGBoost`

## Repository Contents
- `BhawaniShankar_CreditRisk_Boosting.ipynb` — Complete executed Jupyter Notebook covering data cleaning, risk EDA, boosting benchmark, ROC/PR diagnostics, permutation importance, and dollar-weighted portfolio decile analysis.
- `BhawaniShankar_CreditRisk_Boosting.pdf` — Submission-ready PDF report.
- `BhawaniShankar_CreditRisk_Boosting.py` — Clean standalone Python boosting pipeline.
- `credit_risk_dataset.csv` — Raw Kaggle dataset (`32,581 × 12`).
- `credit_risk_cleaned.csv` — Cleaned dataset (`32,409 × 15`).
- `requirements.txt` & `.gitignore`

## Run Locally
```bash
pip install -r requirements.txt
python BhawaniShankar_CreditRisk_Boosting.py
```
