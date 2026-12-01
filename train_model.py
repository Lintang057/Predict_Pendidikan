from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Placement.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

# Fitur yang benar-benar tersedia pada dataset Kaggle Placement (215 baris).
NUMERIC = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
CATEGORICAL = ["workex", "specialisation", "degree_t", "hsc_s"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "status"

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA}")
    df = pd.read_csv(DATA)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom dataset tidak sesuai. Kolom hilang: " + ", ".join(missing))

    # Buang ID dan salary. Salary hanya tersedia untuk sebagian data placed
    # dan berpotensi menyebabkan target leakage.
    df = df[required].copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    df[TARGET] = df[TARGET].map({"placed": 1, "not placed": 0, "notplaced": 0})
    df = df.dropna(subset=[TARGET])
    if df[TARGET].nunique() < 2:
        raise ValueError("Kolom status harus berisi Placed dan Not Placed.")

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2,
            class_weight="balanced", random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "records": int(len(df)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, prob)), 4)
    }
    joblib.dump({"pipeline": model, "features": FEATURES}, MODEL_DIR / "placement_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Training berhasil.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
