import json
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
THRESHOLD = 0.35
BINARY = {
    "gender": {"Female": 0, "Male": 1},
    **{
        c: {"No": 0, "Yes": 1}
        for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    },
}

model = XGBClassifier()
model.load_model(ARTIFACTS / "model.json")
feature_columns = json.loads((ARTIFACTS / "feature_columns.json").read_text())


def encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in BINARY.items():
        df[col] = df[col].map(mapping)
    # reindex gives exactly the training columns, in the same order
    return (
        pd.get_dummies(df).reindex(columns=feature_columns, fill_value=0).astype(float)
    )


def predict(customer: dict) -> str:
    proba = model.predict_proba(encode(pd.DataFrame([customer])))[0, 1]
    return "Likely to churn" if proba >= THRESHOLD else "Not likely to churn"
