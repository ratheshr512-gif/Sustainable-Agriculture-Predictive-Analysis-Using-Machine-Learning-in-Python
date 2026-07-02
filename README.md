# 🌾 Sustainable Agriculture: Predictive Analysis Using Machine Learning in Python

> An AI-powered crop yield prediction system built with Python, Flask, and Scikit-learn.

---

## 📋 Project Overview

This project implements a **Machine Learning-based crop yield prediction system** that helps farmers and agronomists forecast crop output based on key environmental and agricultural inputs:

- 💧 **Rainfall** (mm)
- 🌡️ **Temperature** (°C)
- 🌿 **Fertilizer Usage** (kg/ha)

The system uses **Linear Regression** trained on a realistic agriculture dataset to predict **Crop Yield (ton/ha)**, providing actionable insights with a modern, interactive web dashboard.

---

## 🎓 Academic Details

| Field       | Detail                           |
|-------------|----------------------------------|
| Department  | IT and Cognitive Systems         |
| Class       | II MSc CT                        |
| Date        | 20 May 2026                      |
| Role        | Python Developer Intern          |

---

## 🛠️ Technologies Used

| Technology     | Purpose                          |
|----------------|----------------------------------|
| Python 3.8+    | Core programming language        |
| Flask          | Web framework / REST API         |
| Pandas         | Data loading and manipulation    |
| NumPy          | Numerical operations             |
| Scikit-learn   | ML pipeline (Regression, Scaler) |
| Matplotlib     | Chart generation                 |
| HTML5/CSS3     | Frontend structure & styling     |
| JavaScript     | Interactive UI, fetch API        |

---

## 📁 Project Structure

```
pro/
│
├── main.py                 # Flask application + ML pipeline
├── agriculture_data.csv    # Generated dataset (80 records)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## ⚙️ Installation Steps

### 1. Clone or Download the Project
```bash
# Navigate to the project folder
cd path/to/pro
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

```bash
python main.py
```

Then open your browser and go to:
```
http://127.0.0.1:5000/
```

---

## 🌐 Web Application Routes

| Route          | Method | Description                              |
|----------------|--------|------------------------------------------|
| `/`            | GET    | Main dashboard (all sections)            |
| `/predict`     | POST   | Crop yield prediction (JSON input)       |
| `/api/metrics` | GET    | Model metrics as JSON                    |

### Example `/predict` API Call

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"rainfall": 550, "temperature": 24.0, "fertilizer": 160}'
```

**Response:**
```json
{
  "yield": 4.217,
  "level": "Moderate",
  "message": "🌱 Moderate crop yield expected. Conditions are reasonably good for cultivation.",
  "badge": "badge-moderate",
  "rainfall": 550,
  "temperature": 24.0,
  "fertilizer": 160
}
```

---

## 🤖 Machine Learning Workflow

```
1. Load Dataset (agriculture_data.csv)
        ↓
2. Feature Extraction
   X = [Rainfall_mm, Temperature_C, Fertilizer_kg_ha]
   y = Crop_Yield_ton_ha
        ↓
3. Train/Test Split (80% / 20%)
        ↓
4. Feature Scaling (StandardScaler)
        ↓
5. Train Linear Regression Model
        ↓
6. Evaluate: MAE, MSE, RMSE, R²
        ↓
7. Generate Visualizations (5 charts)
        ↓
8. Serve via Flask Web App
```

---

## 📊 Visualizations

| Chart                         | Description                                      |
|-------------------------------|--------------------------------------------------|
| Actual vs Predicted           | Scatter plot comparing test vs model predictions |
| Residual Plot                 | Distribution of prediction errors                |
| Feature Distribution Histograms | Histogram for each feature + target           |
| Correlation Matrix            | Heatmap showing feature correlations             |
| Feature Coefficients          | Horizontal bar chart of model weights            |

---

## 📈 Dataset Information

- **File**: `agriculture_data.csv`
- **Records**: 80
- **Features**:
  - `Rainfall_mm` — Annual rainfall in millimetres (200–900 mm)
  - `Temperature_C` — Average temperature in Celsius (15–32 °C)
  - `Fertilizer_kg_ha` — Fertilizer applied in kg per hectare (60–300 kg/ha)
  - `Crop_Yield_ton_ha` — Crop yield in tonnes per hectare (1.8–7.3 ton/ha)

---

## 🎯 Prediction Interpretation

| Predicted Yield | Level    | Interpretation                                          |
|-----------------|----------|---------------------------------------------------------|
| < 3.0 ton/ha    | 🔴 Low    | Optimize irrigation and fertilizer usage                |
| 3.0 – 5.5 ton/ha| 🟡 Moderate | Reasonably good conditions for cultivation           |
| > 5.5 ton/ha   | 🟢 High   | Excellent growing conditions detected                   |

---

## 🖼️ Screenshots

> _Run the application and navigate to `http://127.0.0.1:5000/` to view the interactive dashboard._

**Dashboard** – Live ML metrics (R², RMSE, MAE, MSE) with animated metric cards  
**Dataset** – Paginated table of all 80 agriculture records  
**Charts** – 5 interactive visualizations rendered from Matplotlib  
**Predictor** – Real-time crop yield prediction form with example presets  

---

## 🚀 Future Improvements

- [ ] Add Random Forest and XGBoost models with comparison
- [ ] Integrate real-time weather API (OpenWeatherMap)
- [ ] Add soil type and crop variety as additional features
- [ ] Satellite imagery analysis for field health assessment
- [ ] User authentication and saved prediction history
- [ ] Mobile app deployment (React Native / Flutter)
- [ ] CSV upload feature for custom datasets
- [ ] Model retraining interface in the web app
- [ ] Export predictions as PDF reports
- [ ] Multi-language support

---

## 📝 Console Output Example

```
════════════════════════════════════════════════════════════
  🌾  Sustainable Agriculture ML System  —  Booting Up
════════════════════════════════════════════════════════════
  [✓] Dataset loaded — 80 records, 4 features
  [✓] Model trained  | MAE=0.0312  RMSE=0.0389  R²=0.9998
  
  📊  Pre-generating visualizations …
  [✓] 5 charts generated and cached

════════════════════════════════════════════════════════════
  ✅  System Ready  |  Navigate to http://127.0.0.1:5000/
════════════════════════════════════════════════════════════
```

---

## 📄 License

This project is developed for academic purposes as part of the II MSc CT curriculum,  
Department of IT and Cognitive Systems.

---

*Built with ❤️ using Python, Flask, and Scikit-learn*
