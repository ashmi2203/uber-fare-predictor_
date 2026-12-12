import datetime
import logging
import os

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODEL_BUNDLE_PATH = "uber_models_bundle.pkl"
if not os.path.exists(MODEL_BUNDLE_PATH):
    logger.info("Model bundle not found. Training models...")
    import model

    model.train_and_save_models()

models_bundle = joblib.load(MODEL_BUNDLE_PATH)


def calculate_distance(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    d_lat = np.radians(lat2 - lat1)
    d_lon = np.radians(lon2 - lon1)
    a = np.sin(d_lat / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(d_lon / 2.0) ** 2
    return float(r * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) if request.is_json else request.form
        if not data:
            return jsonify({"error": "No input data provided."}), 400

        p_lat = float(data["pickup_latitude"])
        p_lon = float(data["pickup_longitude"])
        d_lat = float(data["dropoff_latitude"])
        d_lon = float(data["dropoff_longitude"])
        passengers = int(data["passenger_count"])
        tier = data.get("ride_tier", "uber_go").lower()
        algo = data.get("ml_model", "random_forest")

        now = datetime.datetime.now()
        distance_km = calculate_distance(p_lat, p_lon, d_lat, d_lon)

        features = np.array(
            [[p_lon, p_lat, d_lon, d_lat, passengers, now.hour, now.weekday(), distance_km]]
        )

        selected_model = models_bundle.get(algo, models_bundle["random_forest"])
        base_fare = float(selected_model.predict(features)[0])

        multipliers = {
            "uber_moto": 0.55,
            "uber_auto": 0.75,
            "uber_go": 1.00,
            "uber_premier": 1.35,
            "uber_xl": 1.80,
        }
        final_fare = round(base_fare * multipliers.get(tier, 1.0), 2)

        tier_names = {
            "uber_moto": "Uber Moto (Bike)",
            "uber_auto": "Uber Auto (3-Wheeler)",
            "uber_go": "Uber Go (Hatchback)",
            "uber_premier": "Uber Premier (Sedan)",
            "uber_xl": "Uber XL (SUV)",
        }

        algo_names = {
            "random_forest": "Random Forest Regressor (Ensemble)",
            "gradient_boosting": "Gradient Boosting Regressor (Sequential)",
            "linear_regression": "Linear Regression (Parametric OLS)",
        }

        result = {
            "estimated_fare": f"₹{final_fare:,.2f}",
            "distance_km": f"{distance_km:.2f} km",
            "tier": tier_names.get(tier, tier.title()),
            "model_used": algo_names.get(algo, algo.replace("_", " ").title()),
            "passengers": passengers,
        }
        if request.is_json:
            return jsonify(result)
        return render_template("index.html", result=result)

    except (KeyError, TypeError, ValueError):
        logger.warning("Invalid prediction input received", exc_info=True)
        return jsonify({"error": "Invalid or missing input parameters."}), 400
    except Exception:
        logger.exception("Unexpected error during fare prediction")
        return jsonify({"error": "An internal error occurred while predicting the fare."}), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
