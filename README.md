<div align="center">

# 🚕 Uber Fare Predictor

**An interactive machine-learning web app that predicts Indian ride fares in INR (₹) using multiple regression models and live map integration.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Visit_App-00B4D8?style=for-the-badge&logo=render&logoColor=white)](https://uber-fare-predictor-ovmm.onrender.com)
[![GitHub](https://img.shields.io/badge/GitHub-uber--fare--predictor__-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ashmi2203/uber-fare-predictor_)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit_Site-8A2BE2?style=for-the-badge&logo=vercel&logoColor=white)](https://portfolio-anhimf3em-ashmi7.vercel.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/ashmi-patil-661008415)

<br />

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white" />
<img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Leaflet.js-199900?style=flat-square&logo=leaflet&logoColor=white" />
<img src="https://img.shields.io/badge/Deployed_on-Render-46E3B7?style=flat-square&logo=render&logoColor=black" />

</div>

---

## 🌐 Live Preview
Try the deployed application here: **[https://uber-fare-predictor-ovmm.onrender.com](https://uber-fare-predictor-ovmm.onrender.com)**

*(Note: Because this app runs on Render's free tier, the server may take 30–50 seconds to wake up on the first load.)*

---

## ✨ Key Features
- **Multi-Model ML Engine:** Compare predictions across 3 regression models (including Random Forest) trained on trip distance, rider count, and time inputs.
- **INR (₹) Fare Adaptation:** Pricing logic tailored specifically to Indian ride-hailing fare conventions.
- **Interactive Map Integration:** Built with **Leaflet.js** and address autocomplete for picking pickup and drop-off locations across India.
- **Quick Location Pills:** Instant route testing for popular spots (e.g., Pune Airport, Hinjewadi IT Park, FC Road, Swargate) alongside custom location search.
- **Uber-Inspired UI:** Clean, responsive interface designed to mirror a modern ride-booking experience.

---

## 🛠️ Tech Stack

### Machine Learning & Backend
<p align="left">
  <img src="https://skillicons.dev/icons?i=python,flask,sklearn" />
</p>

### Frontend
<p align="left">
  <img src="https://skillicons.dev/icons?i=html,css,js" />
</p>

- **Data & ML:** Scikit-learn, Pandas, NumPy
- **Maps & UI:** Leaflet.js, Address Autocomplete
- **Production & Deployment:** Gunicorn, Render

---

## 📂 Project Structure

```text
uber-fare-predictor_/
├── app.py               # Flask application & ML inference routes
├── requirements.txt     # Python dependencies (incl. gunicorn)
├── Procfile             # Render production start command
├── templates/
│   └── index.html       # Main frontend UI & Leaflet map
└── static/
    └── style.css        # Custom Uber-inspired styling
