"""
Credit Risk & Loan Default Prediction — End-to-End Gradient Boosting Pipeline
Student Name : Bhawani Shankar
Dataset      : Credit Risk Dataset (credit_risk_dataset.csv)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    df = df[(df["person_age"] <= 90) & ((df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60))].reset_index(drop=True)
    grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
    df["grade_num"] = df["loan_grade"].map(grade_map)
    df["income_to_loan_ratio"] = (df["person_income"] / df["loan_amnt"]).round(3)
    df["emp_to_age_ratio"] = (df["person_emp_length"] / df["person_age"]).round(4)
    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    df = load_and_clean(base_dir / "credit_risk_dataset.csv")

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])

    models = {
        "HistGradientBoosting": Pipeline([
            ("prep", prep),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                min_samples_leaf=20, class_weight="balanced", random_state=42
            )),
        ]),
        "XGBoost (Calibrated)": Pipeline([
            ("prep", prep),
            ("clf", XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=6,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                min_child_weight=3, eval_metric="auc", random_state=42, n_jobs=-1
            )),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        print(f"\n=== {name} ===")
        print(f"  5-Fold CV ROC-AUC : {cv_auc:.4f}")
        print(f"  Test ROC-AUC      : {roc_auc_score(y_test, prob):.4f}")
        print(f"  Test PR-AUC       : {average_precision_score(y_test, prob):.4f}")
        print(f"  Accuracy          : {accuracy_score(y_test, pred):.4f}")
        print(f"  Precision         : {precision_score(y_test, pred):.4f}")
        print(f"  Recall            : {recall_score(y_test, pred):.4f}")
        print(f"  F1-Score          : {f1_score(y_test, pred):.4f}")
        print(f"  MCC               : {matthews_corrcoef(y_test, pred):.4f}")
        print(f"  Brier Score       : {brier_score_loss(y_test, prob):.4f}")


if __name__ == "__main__":
    main()
