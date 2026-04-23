"""
Heart Disease Predictor
Uses the four UCI Heart Disease datasets (Cleveland, Hungarian, Switzerland,
VA Long Beach) to train a Random Forest classifier that predicts whether a
patient is likely to have heart disease.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, accuracy_score
)
import joblib
import os

# Feature metadata used for display and input prompts
FEATURES = [
    {
        "name": "age",
        "description": "Age (years)",
        "type": "float",
    },
    {
        "name": "sex",
        "description": "Sex (1 = male, 0 = female)",
        "type": "int",
        "choices": [0, 1],
    },
    {
        "name": "cp",
        "description": "Chest pain type (0=typical angina, 1=atypical angina, 2=non-anginal, 3=asymptomatic)",
        "type": "int",
        "choices": [0, 1, 2, 3],
    },
    {
        "name": "trestbps",
        "description": "Resting blood pressure (mm Hg)",
        "type": "float",
    },
    {
        "name": "chol",
        "description": "Serum cholesterol (mg/dl)",
        "type": "float",
    },
    {
        "name": "fbs",
        "description": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
        "type": "int",
        "choices": [0, 1],
    },
    {
        "name": "restecg",
        "description": "Resting ECG results (0=normal, 1=ST-T wave abnormality, 2=left ventricular hypertrophy)",
        "type": "int",
        "choices": [0, 1, 2],
    },
    {
        "name": "thalach",
        "description": "Maximum heart rate achieved",
        "type": "float",
    },
    {
        "name": "exang",
        "description": "Exercise-induced angina (1 = yes, 0 = no)",
        "type": "int",
        "choices": [0, 1],
    },
    {
        "name": "oldpeak",
        "description": "ST depression induced by exercise relative to rest",
        "type": "float",
    },
    {
        "name": "slope",
        "description": "Slope of peak exercise ST segment (0=upsloping, 1=flat, 2=downsloping)",
        "type": "int",
        "choices": [0, 1, 2],
    },
    {
        "name": "ca",
        "description": "Number of major vessels colored by fluoroscopy (0–3)",
        "type": "int",
        "choices": [0, 1, 2, 3],
    },
    {
        "name": "thal",
        "description": "Thalassemia (1=normal, 2=fixed defect, 3=reversible defect)",
        "type": "int",
        "choices": [1, 2, 3],
    },
]

FEATURE_NAMES = [f["name"] for f in FEATURES]
MODEL_PATH = "heart_disease_model.joblib"
SCALER_PATH = "heart_disease_scaler.joblib"
IMPUTER_PATH = "heart_disease_imputer.joblib"

_UCI_BASE = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
)
DATASETS = {
    "cleveland":  _UCI_BASE + "processed.cleveland.data",
    "hungarian":  _UCI_BASE + "processed.hungarian.data",
    "switzerland": _UCI_BASE + "processed.switzerland.data",
    "va":         _UCI_BASE + "processed.va.data",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(datasets=None):
    """
    Downloads one or more UCI Heart Disease datasets and combines them.
    datasets: list of keys from DATASETS, or None to load all four.
    Returns a DataFrame with binary target: 1 = disease, 0 = no disease.
    Missing values are median-imputed per feature across the combined data.
    """
    if datasets is None:
        datasets = list(DATASETS.keys())

    column_names = FEATURE_NAMES + ["target"]
    frames = []

    for name in datasets:
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")
        print(f"Downloading {name} dataset...")
        df = pd.read_csv(DATASETS[name], header=None, names=column_names, na_values="?")
        df["source"] = name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Binary target: 0 = no disease, 1 = disease
    combined["target"] = (combined["target"] > 0).astype(int)

    # Median-impute missing feature values (Hungarian/Switzerland/VA have many)
    imputer = SimpleImputer(strategy="median")
    combined[FEATURE_NAMES] = imputer.fit_transform(combined[FEATURE_NAMES])

    total = len(combined)
    positive = combined["target"].sum()
    print(f"\nCombined dataset: {total} samples from {len(datasets)} source(s)")
    for name in datasets:
        sub = combined[combined["source"] == name]
        print(f"  {name:>12}: {len(sub):>3} samples, {sub['target'].sum():>3} positive")
    print(f"  {'TOTAL':>12}: {total:>3} samples, {positive:>3} positive ({positive/total*100:.0f}%)")

    combined.drop(columns=["source"], inplace=True)
    return combined


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _tune(estimator, param_dist, X, y, label):
    search = RandomizedSearchCV(
        estimator, param_dist,
        n_iter=40, cv=5, scoring="roc_auc",
        random_state=42, n_jobs=-1, verbose=0,
    )
    search.fit(X, y)
    print(f"  {label}: best CV ROC-AUC = {search.best_score_:.4f}  params = {search.best_params_}")
    return search.best_estimator_, search.best_score_


def train(df):
    X = df[FEATURE_NAMES].values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit iterative imputer on training data so it can estimate unknown values
    # at prediction time using the patient's other known features
    imputer = IterativeImputer(random_state=42, max_iter=10)
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Logistic Regression baseline ---
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test_scaled))

    # --- Hyperparameter search ---
    print("\nTuning models (this may take a minute)...")

    rf_best, rf_cv = _tune(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [None, 5, 10, 15, 20],
            "min_samples_split": [2, 4, 6, 10],
            "max_features": ["sqrt", "log2", 0.5],
        },
        X_train_scaled, y_train, "Random Forest",
    )

    hgb_best, hgb_cv = _tune(
        HistGradientBoostingClassifier(random_state=42),
        {
            "max_iter": [100, 200, 300],
            "max_depth": [3, 5, 7, None],
            "learning_rate": [0.05, 0.1, 0.2],
            "min_samples_leaf": [10, 20, 30],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
        X_train_scaled, y_train, "HistGradientBoosting",
    )

    # Pick the winner
    if hgb_cv >= rf_cv:
        model = hgb_best
        model_name = "HistGradientBoosting"
    else:
        model = rf_best
        model_name = "Random Forest"

    # Final evaluation on held-out test set
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    print("\n" + "=" * 55)
    print(f"MODEL EVALUATION (winner: {model_name})")
    print("=" * 55)
    print(f"Logistic Regression baseline accuracy : {lr_acc:.3f}")
    print(f"Winner test accuracy                  : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Winner ROC-AUC                        : {roc_auc_score(y_test, y_prob):.3f}")
    print(f"  RF  CV ROC-AUC: {rf_cv:.4f}  |  HGB CV ROC-AUC: {hgb_cv:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    print("Confusion Matrix (rows=actual, cols=predicted):")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  {'No Disease':>12} {'Disease':>10}")
    print(f"  No Disease   {cm[0,0]:>5}      {cm[0,1]:>5}")
    print(f"  Disease      {cm[1,0]:>5}      {cm[1,1]:>5}")

    # Feature importances (both model types expose feature_importances_)
    importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    print("\nTop feature importances:")
    for fname, imp in importances.sort_values(ascending=False).items():
        bar = "#" * int(imp * 40)
        print(f"  {fname:>10}: {imp:.3f}  {bar}")

    # Persist winner, imputer, and scaler
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(imputer, IMPUTER_PATH)
    print(f"\nModel saved to '{MODEL_PATH}' ({model_name})")

    return model, scaler, imputer


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def load_model():
    missing = [p for p in (MODEL_PATH, SCALER_PATH, IMPUTER_PATH) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Trained model not found. Run 'py heart_disease_predictor.py train' first."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    return model, scaler, imputer


def predict_single(model, scaler, imputer, values: dict):
    """
    values: dict mapping feature name -> value (use np.nan for unknown features).
    Unknown values are estimated from the known ones via the fitted IterativeImputer.
    Returns (prediction: int, probability: float, imputed_fields: list[str])
    """
    x = np.array([[values.get(f, np.nan) for f in FEATURE_NAMES]], dtype=float)
    imputed_fields = [FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES)) if np.isnan(x[0, i])]
    x = imputer.transform(x)
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    prob = model.predict_proba(x_scaled)[0][1]
    return int(pred), float(prob), imputed_fields


def interactive_predict(model, scaler, imputer):
    print("\n" + "=" * 55)
    print("HEART DISEASE RISK PREDICTION")
    print("Enter patient information below.")
    print("Press Enter to skip any unknown value — it will be")
    print("estimated from the other values you provide.")
    print("=" * 55)

    values = {}
    for feat in FEATURES:
        prompt = f"  {feat['description']}: "
        while True:
            raw = input(prompt).strip()
            if raw == "":
                values[feat["name"]] = np.nan
                print("    (will be estimated)")
                break
            try:
                val = float(raw) if feat["type"] == "float" else int(raw)
                if "choices" in feat and val not in feat["choices"]:
                    print(f"    Please enter one of {feat['choices']}")
                    continue
                values[feat["name"]] = val
                break
            except ValueError:
                print("    Invalid input. Please enter a number or press Enter to skip.")

    pred, prob, imputed = predict_single(model, scaler, imputer, values)

    print("\n" + "=" * 55)
    print("RESULT")
    print("=" * 55)
    if imputed:
        print(f"  Estimated   : {', '.join(imputed)}")
    print(f"  Prediction  : {'HEART DISEASE LIKELY' if pred == 1 else 'NO HEART DISEASE'}")
    print(f"  Probability : {prob * 100:.1f}% chance of heart disease")

    if prob >= 0.7:
        print("  Risk level  : HIGH — recommend prompt cardiology referral")
    elif prob >= 0.4:
        print("  Risk level  : MODERATE — recommend further evaluation")
    else:
        print("  Risk level  : LOW — continue routine monitoring")

    print()
    print("NOTE: This is a screening tool only and does not replace")
    print("      professional medical diagnosis.")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "help"

    if mode == "train":
        # Optional: pass dataset names as extra args, e.g. "train cleveland hungarian"
        chosen = sys.argv[2:] if len(sys.argv) > 2 else None
        df = load_data(chosen)
        train(df)

    elif mode == "predict":
        model, scaler, imputer = load_model()
        interactive_predict(model, scaler, imputer)

    elif mode == "demo":
        df = load_data()
        model, scaler, imputer = train(df)
        print("\n--- Demo prediction (58-year-old male, cholesterol unknown) ---")
        sample = {
            "age": 58, "sex": 1, "cp": 0, "trestbps": 140, "chol": np.nan,
            "fbs": 0, "restecg": 0, "thalach": 140, "exang": 1,
            "oldpeak": 1.5, "slope": 1, "ca": 1, "thal": 2,
        }
        pred, prob, imputed = predict_single(model, scaler, imputer, sample)
        print(f"  Estimated : {', '.join(imputed)}")
        print(f"  Prediction: {'Disease' if pred else 'No Disease'}  |  Probability: {prob*100:.1f}%")

    else:
        print("Heart Disease Predictor")
        print()
        print("Usage:")
        print("  python heart_disease_predictor.py train [datasets...]")
        print("    Download data and train. Optionally restrict to specific datasets:")
        print(f"    Available: {', '.join(DATASETS)}")
        print("    Default: all four datasets combined (~900 samples)")
        print()
        print("  python heart_disease_predictor.py predict  # Predict for a new patient")
        print("  python heart_disease_predictor.py demo     # Train on all datasets and run a quick demo")


if __name__ == "__main__":
    main()
