import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "flight_records.csv")
MODEL_PATH = os.path.join("models", "best_flight_delay_model.joblib")
METRICS_PATH = os.path.join("models", "flight_model_metrics.json")

FEATURES = [
    "airline",
    "origin_airport",
    "departure_hour",
    "weather_condition",
    "previous_delay_mins",
    "flight_distance_miles",
]
TARGET = "is_delayed"


def generate_flight_dataset(filepath: str, n_rows: int = 1800) -> pd.DataFrame:
    """Generates historical UK flight records with weather and congestion features."""
    rng = np.random.default_rng(42)
    airlines = ["British Airways", "EasyJet", "Ryanair", "Virgin Atlantic", "Jet2", "Loganair"]
    airports = ["LHR (Heathrow)", "LGW (Gatwick)", "MAN (Manchester)", "STN (Stansted)", "EDI (Edinburgh)", "BHX (Birmingham)"]
    weather_types = ["Clear", "Cloudy", "Rain", "Fog", "Storm"]

    airline_col = rng.choice(airlines, size=n_rows, p=[0.26, 0.24, 0.20, 0.12, 0.11, 0.07])
    airport_col = rng.choice(airports, size=n_rows, p=[0.30, 0.20, 0.18, 0.12, 0.10, 0.10])
    dep_hour = rng.integers(5, 24, size=n_rows)
    weather_col = rng.choice(weather_types, size=n_rows, p=[0.42, 0.26, 0.18, 0.08, 0.06])
    prev_delay = np.clip(np.round(rng.exponential(12, size=n_rows), 0), 0, 180)
    distance = np.clip(np.round(rng.normal(950, 650, size=n_rows), 0), 180, 4500)

    weather_risk = {"Clear": -1.4, "Cloudy": -0.8, "Rain": 0.6, "Fog": 1.4, "Storm": 2.3}
    airport_risk = {"LHR (Heathrow)": 0.45, "LGW (Gatwick)": 0.35, "MAN (Manchester)": 0.20, "STN (Stansted)": 0.15, "EDI (Edinburgh)": 0.0, "BHX (Birmingham)": 0.05}

    delayed = []
    for air, ap, hr, w, pd_min, dist in zip(airline_col, airport_col, dep_hour, weather_col, prev_delay, distance):
        logit = (
            -1.2
            + weather_risk[w]
            + airport_risk[ap]
            + (0.045 * pd_min)
            + (0.45 if hr >= 17 else 0.0)
            + (0.00012 * dist)
            + rng.normal(0, 0.55)
        )
        prob = 1 / (1 + np.exp(-logit))
        delayed.append(int(prob >= 0.5))

    df = pd.DataFrame({
        "airline": airline_col,
        "origin_airport": airport_col,
        "departure_hour": dep_hour.astype(float),
        "weather_condition": weather_col,
        "previous_delay_mins": prev_delay.astype(float),
        "flight_distance_miles": distance.astype(float),
        "is_delayed": delayed,
    })

    for col in ["weather_condition", "previous_delay_mins", "flight_distance_miles"]:
        idx = rng.choice(df.index, size=35, replace=False)
        df.loc[idx, col] = np.nan

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    return df


def build_preprocessor() -> ColumnTransformer:
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", cat_pipe, ["airline", "origin_airport", "weather_condition"]),
        ("num", num_pipe, ["departure_hour", "previous_delay_mins", "flight_distance_miles"]),
    ])


def main():
    df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else generate_flight_dataset(DATA_PATH)
    df = df.dropna(subset=[TARGET]).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )

    models = {
        "Random Forest Classifier": RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    results, pipelines = {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        pipelines[name] = pipe
        print(f"[RESULT] {name} -> Accuracy: {results[name]['accuracy']} | F1: {results[name]['f1']}")

    best_name = max(results, key=lambda m: results[m]["f1"])
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipelines[best_name], MODEL_PATH)

    airline_delay_rates = (df.groupby("airline")[TARGET].mean() * 100).round(1).to_dict()
    airport_delay_rates = (df.groupby("origin_airport")[TARGET].mean() * 100).round(1).to_dict()

    metadata = {
        "best_model": best_name,
        "best_metrics": results[best_name],
        "all_models": results,
        "airline_delay_rates": airline_delay_rates,
        "airport_delay_rates": airport_delay_rates,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[SUCCESS] Best Flight Delay Model: {best_name} saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
