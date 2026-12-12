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

TIERS_CONFIG = [
    {
        "id": "uber_go",
        "name": "Uber Go",
        "tagline": "Affordable, compact rides",
        "capacity": 4,
        "multiplier": 1.00,
        "eta_offset": 2,
        "badge": "Recommended",
    },
    {
        "id": "uber_auto",
        "name": "Uber Auto",
        "tagline": "No bargaining, doorstep pickup",
        "capacity": 3,
        "multiplier": 0.75,
        "eta_offset": 1,
        "badge": "Faster",
    },
    {
        "id": "uber_moto",
        "name": "Moto",
        "tagline": "Affordable motorcycle rides",
        "capacity": 1,
        "multiplier": 0.55,
        "eta_offset": 1,
        "badge": None,
    },
    {
        "id": "uber_premier",
        "name": "Premier",
        "tagline": "Comfortable sedans, top-quality drivers",
        "capacity": 4,
        "multiplier": 1.35,
        "eta_offset": 4,
        "badge": None,
    },
    {
        "id": "uber_xl",
        "name": "Uber XL",
        "tagline": "Spacious SUVs for groups & luggage",
        "capacity": 6,
        "multiplier": 1.80,
        "eta_offset": 6,
        "badge": None,
    },
]

ALGO_NAMES = {
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
    "linear_regression": "Linear Regression (OLS)",
}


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


@app.route("/predict_all", methods=["POST"])
def predict_all():
    """Returns live fare estimates for all Uber tiers in a single JSON call."""
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "No input data provided."}), 400

        p_lat = float(data["pickup_latitude"])
        p_lon = float(data["pickup_longitude"])
        d_lat = float(data["dropoff_latitude"])
        d_lon = float(data["dropoff_longitude"])
        passengers = int(data.get("passenger_count", 1))
        algo = data.get("ml_model", "random_forest")

        now = datetime.datetime.now()
        distance_km = max(calculate_distance(p_lat, p_lon, d_lat, d_lon), 0.5)
        is_surge = (9 <= now.hour <= 11) or (18 <= now.hour <= 21)

        features = np.array(
            [[p_lon, p_lat, d_lon, d_lat, passengers, now.hour, now.weekday(), distance_km]]
        )

        selected_model = models_bundle.get(algo, models_bundle["random_forest"])
        base_fare = float(selected_model.predict(features)[0])

        # Approximate urban Pune travel time (~22 km/h avg speed + 4 min base)
        trip_mins = max(int(round((distance_km / 22.0) * 60)) + 4, 5)

        rides = []
        for tier in TIERS_CONFIG:
            fare_val = round(max(base_fare * tier["multiplier"], 35.0), 2)
            dropoff_time = now + datetime.timedelta(minutes=trip_mins + tier["eta_offset"])
            rides.append(
                {
                    "id": tier["id"],
                    "name": tier["name"],
                    "tagline": tier["tagline"],
                    "capacity": tier["capacity"],
                    "fits_passengers": passengers <= tier["capacity"],
                    "fare": fare_val,
                    "fare_formatted": f"₹{fare_val:,.0f}",
                    "fare_exact": f"₹{fare_val:,.2f}",
                    "eta_mins": tier["eta_offset"],
                    "dropoff_time": dropoff_time.strftime("%I:%M %p").lstrip("0"),
                    "badge": tier["badge"],
                }
            )

        return jsonify(
            {
                "distance_km": round(distance_km, 2),
                "trip_mins": trip_mins,
                "is_surge": is_surge,
                "surge_multiplier": 1.35 if is_surge else 1.0,
                "model_used": ALGO_NAMES.get(algo, algo),
                "passengers": passengers,
                "rides": rides,
            }
        )

    except (KeyError, TypeError, ValueError):
        logger.warning("Invalid /predict_all input", exc_info=True)
        return jsonify({"error": "Invalid or missing coordinates."}), 400
    except Exception:
        logger.exception("Unexpected error in /predict_all")
        return jsonify({"error": "Failed to calculate fares."}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """Original single-tier prediction endpoint (preserved for API compatibility)."""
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

        multipliers = {t["id"]: t["multiplier"] for t in TIERS_CONFIG}
        final_fare = round(base_fare * multipliers.get(tier, 1.0), 2)

        tier_names = {t["id"]: t["name"] for t in TIERS_CONFIG}

        result = {
            "estimated_fare": f"₹{final_fare:,.2f}",
            "distance_km": f"{distance_km:.2f} km",
            "tier": tier_names.get(tier, tier.title()),
            "model_used": ALGO_NAMES.get(algo, algo.replace("_", " ").title()),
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