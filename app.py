import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from train_flight_model import METRICS_PATH, MODEL_PATH, main as train_main

app = Flask(__name__)


def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        train_main()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


@app.route("/")
def index():
    _, metadata = load_artifacts()
    return render_template("index.html", metadata=metadata)


@app.route("/api/predict-delay", methods=["POST"])
def predict_delay():
    model, metadata = load_artifacts()
    data = request.get_json(silent=True) or {}

    errors = {}
    required_str = ["airline", "origin_airport", "weather_condition"]
    for field in required_str:
        if not str(data.get(field, "")).strip():
            errors[field] = f"{field.replace('_', ' ').title()} is required."

    num_rules = {
        "departure_hour": (0, 23, "Departure hour"),
        "previous_delay_mins": (0, 600, "Previous delay (mins)"),
        "flight_distance_miles": (50, 10000, "Flight distance (miles)"),
    }
    parsed = {}
    for field, (low, high, label) in num_rules.items():
        raw = data.get(field)
        if raw is None or str(raw).strip() == "":
            errors[field] = f"{label} is required."
        else:
            try:
                val = float(raw)
                if val < low or val > high:
                    errors[field] = f"{label} must be between {low} and {high}."
                else:
                    parsed[field] = val
            except ValueError:
                errors[field] = f"{label} must be a valid number."

    if errors:
        return jsonify({"success": False, "message": "Please correct validation errors.", "errors": errors}), 400

    record = pd.DataFrame([{
        "airline": data["airline"].strip(),
        "origin_airport": data["origin_airport"].strip(),
        "departure_hour": parsed["departure_hour"],
        "weather_condition": data["weather_condition"].strip(),
        "previous_delay_mins": parsed["previous_delay_mins"],
        "flight_distance_miles": parsed["flight_distance_miles"],
    }])

    delay_prob = float(model.predict_proba(record)[0][1])
    is_delayed = delay_prob >= 0.5

    return jsonify({
        "success": True,
        "is_delayed": is_delayed,
        "delay_probability": round(delay_prob * 100, 1),
        "status_label": "High Delay Risk" if is_delayed else "Likely On-Time",
        "model_used": metadata["best_model"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=True)
