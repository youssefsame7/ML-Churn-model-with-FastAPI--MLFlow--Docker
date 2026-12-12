import os
import pandas as pd
import sys

sys.path.append(os.path.abspath("src"))

from models.train import train_model
from models.evaluate import evaluate_model
from models.tune import tune_model
from utils.validate_data import validate_telco_data

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import optuna

print("=== Phase 2: Modeling with XGBoost ===")

df = pd.read_csv(
    "D:\\ML Churn model with FastAPI, MLFlow, Docker, & AWS\\data\\processed\\telco_churn_processed.csv"
)

# target must be numeric 0/1
if df["Churn"].dtype == "object":
    df["Churn"] = df["Churn"].str.strip().map({"No": 0, "Yes": 1})

assert df["Churn"].isna().sum() == 0, "Churn has NaNs"
assert set(df["Churn"].unique()) <= {0, 1}, "Churn not 0/1"


# is_valid, errors = validate_telco_data(df)
# if not is_valid:
#    error_msg = "\n - ".join(errors)
#    raise ValueError(f"Data validation failed before modeling:\n - {error_msg}")

print("Data is valid, training model...")
# Training the model
train_model(df, target_col="Churn")

# Tune model
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Tuning model hyperparameters...")

best_params = tune_model(X_train, y_train)

tuned_model = XGBClassifier(**best_params)
tuned_model.fit(X_train, y_train)

print("Evaluating tuned model on test data...")
evaluate_model(tuned_model, X_test, y_test)
