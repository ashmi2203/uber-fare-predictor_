import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

def haversine_distance(lat1, lon1, lat2, lon2):
    r = 6371.0  # Earth radius in kilometers
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = np.sin(delta_phi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return r * c

def train_and_save_models():
    print("Generating Pune ride dataset...")
    np.random.seed(42)
    n = 15000

    base_lat, base_lon = 18.5204, 73.8567
    p_lat = base_lat + np.random.normal(0, 0.05, n)
    p_lon = base_lon + np.random.normal(0, 0.05, n)
    d_lat = base_lat + np.random.normal(0, 0.05, n)
    d_lon = base_lon + np.random.normal(0, 0.05, n)

    passengers = np.random.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.60, 0.18, 0.10, 0.06, 0.04, 0.02])
    hour = np.random.randint(0, 24, size=n)
    day = np.random.randint(0, 7, size=n)

    dist = haversine_distance(p_lat, p_lon, d_lat, d_lon)
    dist = np.maximum(dist, 0.5)

    surge = np.where(((hour >= 9) & (hour <= 11)) | ((hour >= 18) & (hour <= 21)), 1.35, 1.0)
    fare = (45.0 + (dist * 14.0 * surge) + (passengers * 5.0)) + np.random.normal(0, 5.0, n)
    fare = np.maximum(fare, 50.0)

    df = pd.DataFrame({
        'pickup_longitude': p_lon, 'pickup_latitude': p_lat,
        'dropoff_longitude': d_lon, 'dropoff_latitude': d_lat,
        'passenger_count': passengers, 'hour': hour, 'day': day,
        'distance_km': dist, 'fare_amount': fare
    })

    X = df[['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude', 'passenger_count', 'hour', 'day', 'distance_km']]
    y = df['fare_amount']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Linear Regression
    print("Training Model 1: Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    # 2. Random Forest Regressor
    print("Training Model 2: Random Forest Regressor...")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # 3. Gradient Boosting Regressor
    print("Training Model 3: Gradient Boosting Regressor...")
    gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)

    print("\n--- MODEL EVALUATION SUMMARY ---")
    print(f"Linear Regression:   R2 = {r2_score(y_test, lr_pred):.4f} | RMSE = Rs. {np.sqrt(mean_squared_error(y_test, lr_pred)):.2f}")
    print(f"Random Forest:       R2 = {r2_score(y_test, rf_pred):.4f} | RMSE = Rs. {np.sqrt(mean_squared_error(y_test, rf_pred)):.2f}")
    print(f"Gradient Boosting:   R2 = {r2_score(y_test, gb_pred):.4f} | RMSE = Rs. {np.sqrt(mean_squared_error(y_test, gb_pred)):.2f}")

    joblib.dump({
        'linear_regression': lr_model,
        'random_forest': rf_model,
        'gradient_boosting': gb_model
    }, 'uber_models_bundle.pkl')
    print("All 3 models saved into uber_models_bundle.pkl successfully!")

if __name__ == '__main__':
    train_and_save_models()
