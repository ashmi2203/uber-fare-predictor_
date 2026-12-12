# Uber India Fare Predictor

A Flask + Machine Learning web app that predicts Uber ride fares (in INR ₹) for Pune based on pickup and dropoff coordinates, passenger count, time of day, and ride tier. Users can pick locations interactively on a Leaflet map (or via place search) and compare predictions across three regression models: **Random Forest**, **Gradient Boosting**, and **Linear Regression**.

> **Live Demo:** _Add your Render URL here once deployed (e.g., `https://uber-fare-predictor.onrender.com`)_

<!-- Add a screenshot or short GIF of the running app here:
![Uber Fare Predictor Demo](docs/demo.gif)
-->

## Features

- **Interactive Map & Search:** Click directly on the Leaflet/OpenStreetMap map or type pickup and dropoff locations.
- **Multi-Model Selection:** Switch between Random Forest Regressor, Gradient Boosting Regressor, and Linear Regression (OLS).
- **Indian Ride Tiers:** Supports Uber Moto, Uber Auto, Uber Go, Uber Premier, and Uber XL multipliers.
- **Haversine Distance & Peak Surge Modeling:** Calculates great-circle distance and accounts for peak office-hour pricing.
- **JSON API & Web UI:** Works both via the browser form and as a JSON `POST /predict` endpoint.

## Tech Stack

- **Backend:** Python, Flask, Gunicorn
- **Machine Learning:** scikit-learn, pandas, NumPy, joblib
- **Frontend:** HTML, CSS, Leaflet.js (OpenStreetMap)

## Project Structure

```text
.
├── app.py                # Flask web server and /predict endpoint
├── model.py              # Synthetic Pune dataset generator & multi-model training script
├── templates/
│   └── index.html        # Frontend UI with Leaflet map and fare form
├── static/
│   └── style.css         # Dark-mode styling
├── requirements.txt      # Python dependencies (including gunicorn)
├── Procfile              # Production start command for Render
├── .gitignore            # Git ignore rules
└── README.md             # Project documentation
```

## Run Locally

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd uber-fare-predictor_
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the models (optional)**
   `app.py` automatically runs `model.py` on first startup if `uber_models_bundle.pkl` is missing, or you can train manually:
   ```bash
   python model.py
   ```

5. **Start the app**
   ```bash
   python app.py
   ```
   Open [http://localhost:5000](http://localhost:5000) in your browser.
   *(To enable Flask debug mode locally, set `FLASK_DEBUG=true` before running `app.py`.)*

## API Usage

Send a `POST` request to `/predict` with JSON:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pickup_latitude": 18.5204,
    "pickup_longitude": 73.8567,
    "dropoff_latitude": 18.5679,
    "dropoff_longitude": 73.9143,
    "passenger_count": 2,
    "ride_tier": "uber_go",
    "ml_model": "random_forest"
  }'
```

## Deploy on Render

1. Push this repository to GitHub.
2. On [Render](https://render.com/), create a **New Web Service** connected to the repository.
3. Configure the service:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app` *(also defined in `Procfile`)*
4. Click **Create Web Service**. No database or environment secrets are required.
