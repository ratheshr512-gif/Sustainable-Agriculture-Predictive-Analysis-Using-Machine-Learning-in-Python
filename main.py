"""
=============================================================================
SUSTAINABLE AGRICULTURE: PREDICTIVE ANALYSIS USING MACHINE LEARNING IN PYTHON
=============================================================================
Author  : Rathesh .R (25mct040)
Guide   : Mrs B Deepa
Dept    : IT and Cognitive System
Class   : II MSc CT
Role    : Python Developer Intern
Date    : 20 May 2026
=============================================================================
Run:
    pip install flask numpy pandas scikit-learn matplotlib
    python main.py
Then open:  http://127.0.0.1:5000
=============================================================================
"""

# ── Standard library ────────────────────────────────────────────────────────
import io
import base64
import json

# ── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from flask import Flask, render_template_string, request, jsonify

# ═══════════════════════════════════════════════════════════════════════════
# 1.  SAMPLE DATASET  (matches the paper: Rainfall, Temp, Fertilizer → Yield)
# ═══════════════════════════════════════════════════════════════════════════
SAMPLE_DATA = pd.read_csv("agriculture_data.csv")

# Features and target
X = SAMPLE_DATA[["Rainfall_mm", "Temperature_C", "Fertilizer_kg_ha"]]
y = SAMPLE_DATA["Crop_Yield_ton_ha"]

print(SAMPLE_DATA.head())

# ═══════════════════════════════════════════════════════════════════════════
# 2.  MODEL TRAINING  (Linear Regression – as described in the paper)
# ═══════════════════════════════════════════════════════════════════════════
def train_model():
    df = pd.DataFrame(SAMPLE_DATA)

    X = df[["Rainfall_mm", "Temperature_C", "Fertilizer_kg_ha"]]
    y = df["Crop_Yield_ton_ha"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    return dict(
        model=model,
        scaler=scaler,
        df=df,
        X_test=X_test,
        y_test=y_test.tolist(),
        y_pred=y_pred.tolist(),
        mae=round(mae, 4),
        mse=round(mse, 4),
        rmse=round(rmse, 4),
        r2=round(r2, 4),
        coef={
            "Rainfall_mm":      round(model.coef_[0], 4),
            "Temperature_C":    round(model.coef_[1], 4),
            "Fertilizer_kg_ha": round(model.coef_[2], 4),
        },
        intercept=round(model.intercept_, 4),
        df_stats=df.describe().round(2).to_dict(),
        dataset_size=len(df),
        features=["Rainfall_mm", "Temperature_C", "Fertilizer_kg_ha"],
    )

# ═══════════════════════════════════════════════════════════════════════════
# 3.  CHART HELPERS  (matplotlib → base64 PNG)
# ═══════════════════════════════════════════════════════════════════════════
DARK    = "#0d1117"
GREEN   = "#39d353"
LIME    = "#a5d6a7"
TEAL    = "#4dd0e1"
GOLD    = "#ffd54f"
CORAL   = "#ef9a9a"
PLOT_BG = "#161b22"

def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded

def chart_actual_vs_predicted(y_test, y_pred):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    mn = min(min(y_test), min(y_pred)) - 0.2
    mx = max(max(y_test), max(y_pred)) + 0.2
    ax.plot([mn, mx], [mn, mx], "--", color=GOLD, linewidth=1.5, label="Perfect Fit")
    ax.scatter(y_test, y_pred, color=GREEN, edgecolors=DARK,
               s=80, zorder=5, alpha=0.9, label="Predicted")
    ax.set_xlabel("Actual Yield (ton/ha)", color="white", fontsize=11)
    ax.set_ylabel("Predicted Yield (ton/ha)", color="white", fontsize=11)
    ax.set_title("Actual vs Predicted Crop Yield", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(facecolor=DARK, labelcolor="white", fontsize=9)
    fig.tight_layout()
    return _fig_to_b64(fig)

def chart_residuals(y_test, y_pred):
    residuals = np.array(y_test) - np.array(y_pred)
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    ax.bar(range(len(residuals)), residuals,
           color=[GREEN if r >= 0 else CORAL for r in residuals], edgecolor=DARK)
    ax.axhline(0, color=GOLD, linewidth=1.5, linestyle="--")
    ax.set_xlabel("Sample Index", color="white", fontsize=11)
    ax.set_ylabel("Residual (Actual − Predicted)", color="white", fontsize=11)
    ax.set_title("Residual Plot", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    fig.tight_layout()
    return _fig_to_b64(fig)

def chart_feature_distribution(df):
    features = ["Rainfall_mm", "Temperature_C", "Fertilizer_kg_ha", "Crop_Yield_ton_ha"]
    colors   = [GREEN, TEAL, GOLD, CORAL]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), facecolor=PLOT_BG)
    for ax, feat, col in zip(axes, features, colors):
        ax.set_facecolor(PLOT_BG)
        ax.hist(df[feat], bins=10, color=col, edgecolor=DARK, alpha=0.85)
        ax.set_title(feat.replace("_", " "), color="white", fontsize=9, fontweight="bold")
        ax.tick_params(colors="white", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
    fig.suptitle("Feature Distributions", color="white", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _fig_to_b64(fig)

def chart_correlation(df):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    cax = ax.matshow(corr, cmap="YlGn")
    fig.colorbar(cax)
    labels = ["Rainfall", "Temp", "Fertilizer", "Yield"]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, color="white", fontsize=9, rotation=30)
    ax.set_yticklabels(labels, color="white", fontsize=9)
    ax.set_title("Correlation Matrix", color="white", fontsize=13,
                 fontweight="bold", pad=20)
    for (i, j), val in np.ndenumerate(corr.values):
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                color="black" if val > 0.5 else "white", fontsize=8)
    fig.tight_layout()
    return _fig_to_b64(fig)

def chart_coefficients(coef):
    fig, ax = plt.subplots(figsize=(6, 4), facecolor=PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    names  = [k.replace("_", " ") for k in coef]
    values = list(coef.values())
    bars   = ax.barh(names, values,
                     color=[GREEN if v >= 0 else CORAL for v in values],
                     edgecolor=DARK, height=0.5)
    ax.axvline(0, color=GOLD, linewidth=1.2, linestyle="--")
    ax.set_xlabel("Coefficient Value", color="white", fontsize=11)
    ax.set_title("Feature Coefficients (Linear Regression)", color="white",
                 fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    for bar, val in zip(bars, values):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", color="white", fontsize=9)
    fig.tight_layout()
    return _fig_to_b64(fig)

# ═══════════════════════════════════════════════════════════════════════════
# 4.  HTML TEMPLATE  (single-page, dark agricultural theme)
# ═══════════════════════════════════════════════════════════════════════════
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Sustainable Agriculture – ML Predictive Analysis</title>
<meta name="description" content="AI-powered crop yield prediction using Rainfall, Temperature and Fertilizer. Built with Python, Flask and Scikit-learn."/>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet">
<style>
/* ── Reset & Variables ─────────────────────────────────── */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0a0f0a;
  --surface:#111811;
  --card:#151d15;
  --border:#1e2d1e;
  --green:#39d353;
  --lime:#a8d5a2;
  --teal:#4dd0e1;
  --gold:#ffd54f;
  --coral:#ef9a9a;
  --text:#e8f5e9;
  --muted:#6a8f6a;
  --mono:'Space Mono',monospace;
  --sans:'Syne',sans-serif;
}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;overflow-x:hidden}

/* ── Noise Overlay ─────────────────────────────────────── */
body::before{
  content:'';position:fixed;inset:0;
  background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.04'/%3E%3C/svg%3E");
  pointer-events:none;z-index:0;opacity:.6
}

/* ── Hero Header ───────────────────────────────────────── */
header{
  position:relative;padding:60px 40px 48px;
  background:linear-gradient(135deg,#0a1a0a 0%,#0d2010 50%,#081408 100%);
  border-bottom:1px solid var(--border);overflow:hidden
}
header::after{
  content:'';position:absolute;bottom:-60px;right:-60px;
  width:300px;height:300px;border-radius:50%;
  background:radial-gradient(circle,rgba(57,211,83,.12) 0%,transparent 70%);
  pointer-events:none
}
.header-badge{
  display:inline-block;background:rgba(57,211,83,.12);
  border:1px solid rgba(57,211,83,.3);color:var(--green);
  font-family:var(--mono);font-size:11px;letter-spacing:2px;
  padding:4px 12px;border-radius:2px;margin-bottom:20px;text-transform:uppercase
}
header h1{
  font-size:clamp(1.6rem,4vw,2.8rem);font-weight:800;line-height:1.1;
  color:#fff;max-width:720px;letter-spacing:-1px
}
header h1 span{color:var(--green)}
.header-meta{
  display:flex;flex-wrap:wrap;gap:24px;margin-top:24px;
  font-family:var(--mono);font-size:11px;color:var(--muted)
}
.header-meta strong{color:var(--lime)}

/* ── Nav Tabs ──────────────────────────────────────────── */
nav{
  background:var(--surface);border-bottom:1px solid var(--border);
  padding:0 40px;display:flex;gap:4px;overflow-x:auto
}
.tab{
  padding:14px 20px;cursor:pointer;font-family:var(--mono);font-size:12px;
  letter-spacing:.5px;color:var(--muted);border:none;background:none;
  border-bottom:2px solid transparent;transition:all .2s;white-space:nowrap
}
.tab:hover{color:var(--text)}
.tab.active{color:var(--green);border-bottom-color:var(--green)}

/* ── Layout ────────────────────────────────────────────── */
.container{max-width:1280px;margin:0 auto;padding:40px 40px}
.section{display:none}.section.active{display:block}

/* ── Metric Cards ──────────────────────────────────────── */
.metrics-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin-bottom:40px}
.metric-card{
  background:var(--card);border:1px solid var(--border);border-radius:4px;
  padding:24px 20px;position:relative;overflow:hidden;
  transition:transform .2s,border-color .2s
}
.metric-card:hover{transform:translateY(-3px);border-color:rgba(57,211,83,.4)}
.metric-card::before{
  content:'';position:absolute;top:0;left:0;right:0;height:2px
}
.metric-card.green::before{background:var(--green)}
.metric-card.teal::before{background:var(--teal)}
.metric-card.gold::before{background:var(--gold)}
.metric-card.coral::before{background:var(--coral)}
.metric-label{font-family:var(--mono);font-size:10px;letter-spacing:2px;
  color:var(--muted);text-transform:uppercase;margin-bottom:12px}
.metric-value{font-family:var(--mono);font-size:2rem;font-weight:700;color:#fff}
.metric-desc{font-size:11px;color:var(--muted);margin-top:6px}

/* ── Section Title ─────────────────────────────────────── */
.section-title{
  font-size:1.4rem;font-weight:800;color:#fff;margin-bottom:6px;
  display:flex;align-items:center;gap:10px
}
.section-title::before{content:'▸';color:var(--green)}
.section-sub{color:var(--muted);font-size:13px;margin-bottom:28px;
  font-family:var(--mono)}

/* ── Cards / Panels ────────────────────────────────────── */
.card{
  background:var(--card);border:1px solid var(--border);
  border-radius:4px;padding:28px;margin-bottom:24px
}
.card h3{font-size:1rem;font-weight:600;color:var(--lime);margin-bottom:16px;
  font-family:var(--mono);font-size:12px;letter-spacing:1px;text-transform:uppercase}

/* ── Charts Grid ───────────────────────────────────────── */
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:24px}
.charts-grid.single{grid-template-columns:1fr}
.chart-box{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:20px;
  transition:border-color .2s}
.chart-box:hover{border-color:rgba(57,211,83,.3)}
.chart-box img{width:100%;border-radius:2px}
.chart-box h4{font-family:var(--mono);font-size:11px;letter-spacing:1px;
  color:var(--muted);text-transform:uppercase;margin-bottom:12px}
@media(max-width:760px){.charts-grid{grid-template-columns:1fr}}

/* ── Table ─────────────────────────────────────────────── */
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px}
th{background:#0d1a0d;color:var(--green);padding:10px 14px;text-align:left;
   letter-spacing:1px;border-bottom:1px solid var(--border)}
td{padding:9px 14px;border-bottom:1px solid #1a241a;color:var(--text)}
tr:hover td{background:#172017}

/* ── Predictor Form ────────────────────────────────────── */
.predict-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px;margin-bottom:24px}
.form-group label{
  display:block;font-family:var(--mono);font-size:10px;letter-spacing:2px;
  color:var(--muted);text-transform:uppercase;margin-bottom:8px
}
.form-group input{
  width:100%;background:#0d1a0d;border:1px solid var(--border);
  color:#fff;padding:12px 14px;font-family:var(--mono);font-size:14px;
  border-radius:2px;outline:none;transition:border-color .2s
}
.form-group input:focus{border-color:var(--green)}
.form-group .hint{font-family:var(--mono);font-size:10px;color:var(--muted);margin-top:4px}
.btn-predict{
  background:var(--green);color:#0a0f0a;border:none;padding:14px 32px;
  font-family:var(--mono);font-size:13px;font-weight:700;letter-spacing:1px;
  cursor:pointer;border-radius:2px;transition:all .2s;text-transform:uppercase
}
.btn-predict:hover{background:#5fe86b;transform:translateY(-1px)}
.btn-predict:active{transform:translateY(0)}
.predict-result{
  margin-top:24px;background:#0d2010;border:1px solid rgba(57,211,83,.3);
  border-radius:4px;padding:28px;display:none
}
.predict-result.show{display:block;animation:fadeUp .3s ease-out}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.predict-result .yield-val{
  font-family:var(--mono);font-size:3rem;color:var(--green);font-weight:700
}
.predict-result p{color:var(--muted);font-size:13px;margin-top:8px}
.level-badge{
  display:inline-block;font-family:var(--mono);font-size:10px;letter-spacing:2px;
  padding:3px 10px;border-radius:2px;margin-bottom:10px;text-transform:uppercase
}
.level-low     {background:rgba(239,154,154,.15);color:#ef9a9a;border:1px solid rgba(239,154,154,.3)}
.level-moderate{background:rgba(255,213,79,.12); color:#ffd54f;border:1px solid rgba(255,213,79,.3)}
.level-high    {background:rgba(57,211,83,.12);  color:#39d353;border:1px solid rgba(57,211,83,.3)}

/* ── Coeff Table ───────────────────────────────────────── */
.coef-row{display:flex;align-items:center;gap:16px;padding:12px 0;
  border-bottom:1px solid var(--border)}
.coef-name{font-family:var(--mono);font-size:12px;color:var(--lime);min-width:180px}
.coef-bar-wrap{flex:1;background:#0d1a0d;border-radius:2px;height:8px;overflow:hidden}
.coef-bar{height:100%;border-radius:2px;background:var(--green);min-width:4px;
  transition:width .6s ease-out}
.coef-val{font-family:var(--mono);font-size:12px;color:var(--gold);min-width:70px;text-align:right}

/* ── About / Info ──────────────────────────────────────── */
.info-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:700px){.info-grid{grid-template-columns:1fr}}
.info-block{background:var(--card);border:1px solid var(--border);
  border-radius:4px;padding:24px;transition:border-color .2s}
.info-block:hover{border-color:rgba(57,211,83,.25)}
.info-block h3{font-size:14px;font-weight:600;color:var(--green);margin-bottom:12px;
  font-family:var(--mono);letter-spacing:1px;text-transform:uppercase}
.info-block p,.info-block li{font-size:13px;color:var(--muted);line-height:1.8}
.info-block ul{padding-left:18px}
.pill{display:inline-block;background:rgba(57,211,83,.1);border:1px solid rgba(57,211,83,.25);
  color:var(--green);font-family:var(--mono);font-size:10px;padding:2px 8px;
  border-radius:2px;margin:2px;letter-spacing:.5px}

/* ── Scrollbar ─────────────────────────────────────────── */
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:var(--surface)}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* ── Footer ────────────────────────────────────────────── */
footer{text-align:center;padding:32px;border-top:1px solid var(--border);
  font-family:var(--mono);font-size:11px;color:var(--muted)}
footer span{color:var(--green)}

/* ── Responsive header ─────────────────────────────────── */
@media(max-width:600px){
  header{padding:40px 20px 32px}
  .container{padding:28px 20px}
  nav{padding:0 20px}
  .tab{padding:12px 14px;font-size:11px}
}
</style>
</head>
<body>

<!-- ══ HEADER ══════════════════════════════════════════════ -->
<header>
  <div class="header-badge">Machine Learning · Python · Sustainable Agriculture</div>
  <h1>Sustainable Agriculture<br><span>Predictive Analysis</span> Using ML</h1>
  <div class="header-meta">
    <div><strong>Author</strong> Rathesh .R (25mct040)</div>
    <div><strong>Guide</strong> Mrs B Deepa</div>
    <div><strong>Dept</strong> IT and Cognitive System</div>
    <div><strong>Class</strong> II MSc CT</div>
    <div><strong>Role</strong> Python Developer Intern</div>
    <div><strong>Date</strong> 20 May 2026</div>
  </div>
</header>

<!-- ══ NAV ═════════════════════════════════════════════════ -->
<nav>
  <button class="tab active" onclick="show('dashboard',this)">📊 Dashboard</button>
  <button class="tab" onclick="show('dataset',this)">🗃 Dataset</button>
  <button class="tab" onclick="show('model',this)">🤖 Model</button>
  <button class="tab" onclick="show('charts',this)">📈 Charts</button>
  <button class="tab" onclick="show('predict',this)">🌾 Predict</button>
  <button class="tab" onclick="show('about',this)">📄 About</button>
</nav>

<!-- ══ MAIN ════════════════════════════════════════════════ -->
<main class="container">

  <!-- ── DASHBOARD ──────────────────────────────────── -->
  <section id="dashboard" class="section active">
    <div class="section-title">Dashboard</div>
    <div class="section-sub">Model performance overview · Linear Regression</div>

    <div class="metrics-grid">
      <div class="metric-card green">
        <div class="metric-label">R² Score</div>
        <div class="metric-value">{{ metrics.r2 }}</div>
        <div class="metric-desc">Model explains {{ (metrics.r2*100)|round(1) }}% of variance</div>
      </div>
      <div class="metric-card teal">
        <div class="metric-label">MAE</div>
        <div class="metric-value">{{ metrics.mae }}</div>
        <div class="metric-desc">Mean Absolute Error (ton/ha)</div>
      </div>
      <div class="metric-card gold">
        <div class="metric-label">MSE</div>
        <div class="metric-value">{{ metrics.mse }}</div>
        <div class="metric-desc">Mean Squared Error</div>
      </div>
      <div class="metric-card coral">
        <div class="metric-label">RMSE</div>
        <div class="metric-value">{{ metrics.rmse }}</div>
        <div class="metric-desc">Root Mean Squared Error</div>
      </div>
      <div class="metric-card green">
        <div class="metric-label">Dataset Size</div>
        <div class="metric-value">{{ metrics.dataset_size }}</div>
        <div class="metric-desc">Agricultural records</div>
      </div>
      <div class="metric-card teal">
        <div class="metric-label">Features</div>
        <div class="metric-value">3</div>
        <div class="metric-desc">Rainfall · Temp · Fertilizer</div>
      </div>
      <div class="metric-card gold">
        <div class="metric-label">Algorithm</div>
        <div class="metric-value" style="font-size:1rem">Lin. Reg.</div>
        <div class="metric-desc">Supervised Learning</div>
      </div>
      <div class="metric-card coral">
        <div class="metric-label">Intercept</div>
        <div class="metric-value">{{ metrics.intercept }}</div>
        <div class="metric-desc">Model bias term</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="chart-box">
        <h4>Actual vs Predicted</h4>
        <img src="data:image/png;base64,{{ charts.actual_vs_pred }}" alt="actual vs predicted"/>
      </div>
      <div class="chart-box">
        <h4>Residual Analysis</h4>
        <img src="data:image/png;base64,{{ charts.residuals }}" alt="residuals"/>
      </div>
    </div>

    <div class="card">
      <h3>Feature Coefficients</h3>
      {% set max_c = [metrics.coef.Rainfall_mm|abs, metrics.coef.Temperature_C|abs, metrics.coef.Fertilizer_kg_ha|abs]|max %}
      {% for feat,val in metrics.coef.items() %}
      <div class="coef-row">
        <span class="coef-name">{{ feat.replace('_',' ') }}</span>
        <div class="coef-bar-wrap">
          <div class="coef-bar" style="width:{{ [(val|abs/max_c*100),4]|max }}%"></div>
        </div>
        <span class="coef-val">{{ val }}</span>
      </div>
      {% endfor %}
    </div>
  </section>

  <!-- ── DATASET ─────────────────────────────────────── -->
  <section id="dataset" class="section">
    <div class="section-title">Dataset</div>
    <div class="section-sub">{{ metrics.dataset_size }} agricultural records · Rainfall, Temperature, Fertilizer → Crop Yield</div>

    <div class="charts-grid single">
      <div class="chart-box">
        <h4>Feature Distributions</h4>
        <img src="data:image/png;base64,{{ charts.distributions }}" alt="distributions"/>
      </div>
    </div>

    <div class="charts-grid single">
      <div class="chart-box" style="max-width:520px">
        <h4>Correlation Matrix</h4>
        <img src="data:image/png;base64,{{ charts.correlation }}" alt="correlation"/>
      </div>
    </div>

    <div class="card">
      <h3>Descriptive Statistics</h3>
      <div class="table-wrap">
        <table>
          <tr>
            <th>Statistic</th>
            <th>Rainfall (mm)</th>
            <th>Temperature (°C)</th>
            <th>Fertilizer (kg/ha)</th>
            <th>Yield (ton/ha)</th>
          </tr>
          {% set stats = metrics.df_stats %}
          {% for stat in ['count','mean','std','min','25%','50%','75%','max'] %}
          <tr>
            <td>{{ stat }}</td>
            <td>{{ stats['Rainfall_mm'][stat] }}</td>
            <td>{{ stats['Temperature_C'][stat] }}</td>
            <td>{{ stats['Fertilizer_kg_ha'][stat] }}</td>
            <td>{{ stats['Crop_Yield_ton_ha'][stat] }}</td>
          </tr>
          {% endfor %}
        </table>
      </div>
    </div>

    <div class="card">
      <h3>Sample Records (first 15)</h3>
      <div class="table-wrap">
        <table>
          <tr>
            <th>#</th>
            <th>Rainfall (mm)</th>
            <th>Temperature (°C)</th>
            <th>Fertilizer (kg/ha)</th>
            <th>Crop Yield (ton/ha)</th>
          </tr>
          {% for i in range([15, sample_data|length]|min) %}
          <tr>
            <td>{{ i+1 }}</td>
            <td>{{ sample_data.Rainfall_mm[i] }}</td>
            <td>{{ sample_data.Temperature_C[i] }}</td>
            <td>{{ sample_data.Fertilizer_kg_ha[i] }}</td>
            <td>{{ sample_data.Crop_Yield_ton_ha[i] }}</td>
          </tr>
          {% endfor %}
        </table>
      </div>
    </div>
  </section>

  <!-- ── MODEL ──────────────────────────────────────── -->
  <section id="model" class="section">
    <div class="section-title">Model Details</div>
    <div class="section-sub">Linear Regression · Scikit-learn · Python</div>

    <div class="info-grid">
      <div class="info-block">
        <h3>Algorithm</h3>
        <p>Linear Regression is the primary predictive algorithm adopted in this study. It models
        the relationship between the dependent variable (crop yield) and independent variables
        (rainfall, temperature, fertilizer) by fitting a linear equation to observed data.</p>
        <br/>
        <p style="font-family:var(--mono);color:var(--lime);font-size:12px">
          Ŷ = β₀ + β₁·Rainfall + β₂·Temperature + β₃·Fertilizer
        </p>
      </div>
      <div class="info-block">
        <h3>Libraries Used</h3>
        <ul>
          <li><strong style="color:var(--lime)">NumPy</strong> – numerical computation</li>
          <li><strong style="color:var(--lime)">Pandas</strong> – data manipulation &amp; preprocessing</li>
          <li><strong style="color:var(--lime)">Matplotlib</strong> – data visualization</li>
          <li><strong style="color:var(--lime)">Scikit-learn</strong> – ML algorithms &amp; evaluation</li>
          <li><strong style="color:var(--lime)">Flask</strong> – web application server</li>
        </ul>
      </div>
      <div class="info-block">
        <h3>Evaluation Metrics</h3>
        <ul>
          <li><strong style="color:var(--gold)">R² Score</strong> = {{ metrics.r2 }} — proportion of variance explained</li>
          <li><strong style="color:var(--teal)">MAE</strong> = {{ metrics.mae }} ton/ha — average absolute error</li>
          <li><strong style="color:var(--gold)">MSE</strong> = {{ metrics.mse }} — mean of squared errors</li>
          <li><strong style="color:var(--coral)">RMSE</strong> = {{ metrics.rmse }} ton/ha — standard deviation of residuals</li>
        </ul>
      </div>
      <div class="info-block">
        <h3>Train / Test Split</h3>
        <p>80% training · 20% testing</p>
        <p style="margin-top:8px">Training samples: <strong style="color:var(--green)">{{ (metrics.dataset_size * 0.8)|int }}</strong></p>
        <p>Test samples: <strong style="color:var(--green)">{{ (metrics.dataset_size * 0.2)|int }}</strong></p>
        <p style="margin-top:8px">StandardScaler applied before fitting.</p>
      </div>
    </div>

    <div class="card">
      <h3>Learned Coefficients</h3>
      <div class="table-wrap">
        <table>
          <tr><th>Feature</th><th>Coefficient</th><th>Interpretation</th></tr>
          <tr>
            <td>Intercept (β₀)</td>
            <td style="color:var(--gold)">{{ metrics.intercept }}</td>
            <td>Base yield when all features are at mean</td>
          </tr>
          <tr>
            <td>Rainfall (mm)</td>
            <td style="color:var(--green)">{{ metrics.coef.Rainfall_mm }}</td>
            <td>Effect of 1 std-unit increase in rainfall</td>
          </tr>
          <tr>
            <td>Temperature (°C)</td>
            <td style="color:var(--green)">{{ metrics.coef.Temperature_C }}</td>
            <td>Effect of 1 std-unit increase in temperature</td>
          </tr>
          <tr>
            <td>Fertilizer (kg/ha)</td>
            <td style="color:var(--green)">{{ metrics.coef.Fertilizer_kg_ha }}</td>
            <td>Effect of 1 std-unit increase in fertilizer</td>
          </tr>
        </table>
      </div>
    </div>

    <div class="card">
      <h3>Test Set Predictions</h3>
      <div class="table-wrap">
        <table>
          <tr><th>#</th><th>Actual Yield</th><th>Predicted Yield</th><th>Error</th></tr>
          {% for i in range(metrics.y_test|length) %}
          <tr>
            <td>{{ i+1 }}</td>
            <td>{{ metrics.y_test[i] }}</td>
            <td>{{ "%.4f"|format(metrics.y_pred[i]) }}</td>
            <td style="color:{% if (metrics.y_test[i]-metrics.y_pred[i])|abs < 0.2 %}var(--green){% else %}var(--coral){% endif %}">
              {{ "%.4f"|format(metrics.y_test[i]-metrics.y_pred[i]) }}
            </td>
          </tr>
          {% endfor %}
        </table>
      </div>
    </div>
  </section>

  <!-- ── CHARTS ─────────────────────────────────────── -->
  <section id="charts" class="section">
    <div class="section-title">Visualizations</div>
    <div class="section-sub">Comprehensive charts for data exploration and model analysis</div>

    <div class="charts-grid">
      <div class="chart-box">
        <h4>Actual vs Predicted Yield</h4>
        <img src="data:image/png;base64,{{ charts.actual_vs_pred }}" alt="actual vs predicted"/>
      </div>
      <div class="chart-box">
        <h4>Residual Plot</h4>
        <img src="data:image/png;base64,{{ charts.residuals }}" alt="residuals"/>
      </div>
    </div>

    <div class="charts-grid single">
      <div class="chart-box">
        <h4>Feature Distributions</h4>
        <img src="data:image/png;base64,{{ charts.distributions }}" alt="distributions"/>
      </div>
    </div>

    <div class="charts-grid">
      <div class="chart-box">
        <h4>Correlation Matrix</h4>
        <img src="data:image/png;base64,{{ charts.correlation }}" alt="correlation matrix"/>
      </div>
      <div class="chart-box">
        <h4>Feature Coefficients</h4>
        <img src="data:image/png;base64,{{ charts.coefficients }}" alt="coefficients"/>
      </div>
    </div>
  </section>

  <!-- ── PREDICT ────────────────────────────────────── -->
  <section id="predict" class="section">
    <div class="section-title">Crop Yield Predictor</div>
    <div class="section-sub">Enter environmental parameters to predict crop yield</div>

    <div class="card">
      <div class="predict-grid">
        <div class="form-group">
          <label>💧 Rainfall (mm)</label>
          <input type="number" id="rainfall" placeholder="e.g. 850" min="0" max="2000" step="0.1"/>
          <div class="hint">Typical range: 200 – 900 mm</div>
        </div>
        <div class="form-group">
          <label>🌡️ Temperature (°C)</label>
          <input type="number" id="temperature" placeholder="e.g. 26" min="0" max="50" step="0.1"/>
          <div class="hint">Typical range: 15 – 32 °C</div>
        </div>
        <div class="form-group">
          <label>🌿 Fertilizer (kg/ha)</label>
          <input type="number" id="fertilizer" placeholder="e.g. 140" min="0" max="500" step="0.1"/>
          <div class="hint">Typical range: 60 – 300 kg/ha</div>
        </div>
      </div>
      <button class="btn-predict" id="pred-btn" onclick="predictYield()">🌾 Predict Yield</button>

      <div class="predict-result" id="predict-result">
        <div class="metric-label" style="margin-bottom:6px">Predicted Crop Yield</div>
        <div class="level-badge" id="level-badge"></div>
        <div class="yield-val" id="yield-output">—</div>
        <p id="yield-note" style="margin-top:10px;font-size:13px;line-height:1.6"></p>
        <div id="result-inputs" style="display:flex;flex-wrap:wrap;gap:10px;margin-top:16px;
          font-family:var(--mono);font-size:10px;color:var(--muted)"></div>
      </div>
    </div>

    <div class="card">
      <h3>⚡ Quick Examples</h3>
      <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px">
        <button class="btn-predict" style="background:#1e2d1e;color:var(--coral);font-size:11px"
          onclick="fillExample(290,17,72)">🔴 Low Yield</button>
        <button class="btn-predict" style="background:#1e2d1e;color:var(--gold);font-size:11px"
          onclick="fillExample(540,23.5,150)">🟡 Moderate Yield</button>
        <button class="btn-predict" style="background:#1e2d1e;color:var(--green);font-size:11px"
          onclick="fillExample(860,28.8,275)">🟢 High Yield</button>
        <button class="btn-predict" style="background:#1e2d1e;color:var(--lime);font-size:11px"
          onclick="fillExample(600,20,80)">🌵 Drought Stress</button>
      </div>
    </div>
  </section>

  <!-- ── ABOUT ──────────────────────────────────────── -->
  <section id="about" class="section">
    <div class="section-title">About This Project</div>
    <div class="section-sub">Sustainable Agriculture · Predictive Analysis · Machine Learning</div>

    <div class="info-grid">
      <div class="info-block">
        <h3>Abstract</h3>
        <p>This research focuses on the application of machine learning techniques using Python
        to perform predictive analysis in sustainable agriculture. The primary objective is to
        develop a predictive model that estimates crop yield based on key agricultural and
        environmental parameters such as rainfall, temperature, and fertilizer usage.</p>
      </div>
      <div class="info-block">
        <h3>Academic Details</h3>
        <ul>
          <li><strong style="color:var(--lime)">Author</strong> – Rathesh .R (25mct040)</li>
          <li><strong style="color:var(--lime)">Guide</strong> – Mrs B Deepa</li>
          <li><strong style="color:var(--lime)">Department</strong> – IT and Cognitive System</li>
          <li><strong style="color:var(--lime)">Class</strong> – II MSc CT</li>
          <li><strong style="color:var(--lime)">Role</strong> – Python Developer Intern</li>
          <li><strong style="color:var(--lime)">Date</strong> – 20 May 2026</li>
        </ul>
      </div>
      <div class="info-block">
        <h3>Methodology</h3>
        <ul>
          <li>Data collection &amp; preprocessing</li>
          <li>Feature selection (Rainfall, Temp, Fertilizer)</li>
          <li>80/20 Train-Test split</li>
          <li>StandardScaler normalization</li>
          <li>Linear Regression model training</li>
          <li>Evaluation: MAE, MSE, RMSE, R²</li>
        </ul>
      </div>
      <div class="info-block">
        <h3>Future Opportunities</h3>
        <ul>
          <li>IoT sensor integration (real-time data)</li>
          <li>Random Forest / Gradient Boosting</li>
          <li>Remote sensing &amp; satellite imagery</li>
          <li>Explainable AI (XAI) techniques</li>
          <li>Mobile advisory systems</li>
          <li>Deep Learning for complex patterns</li>
        </ul>
      </div>
      <div class="info-block">
        <h3>Keywords</h3>
        <div style="margin-top:8px">
          {% set kws=['Sustainable Agriculture','Machine Learning','Predictive Analysis',
             'Crop Yield Prediction','Data-Driven Decision Making','Precision Agriculture',
             'Resource Optimization','Climate Variability','Linear Regression','Python'] %}
          {% for kw in kws %}<span class="pill">{{ kw }}</span>{% endfor %}
        </div>
      </div>
      <div class="info-block">
        <h3>References (Key)</h3>
        <ul style="font-size:11px">
          <li>Breiman L. – Random Forests, 2001</li>
          <li>Mitchell T. – Machine Learning, 1997</li>
          <li>James et al. – Introduction to Statistical Learning, 2013</li>
          <li>FAO – Sustainable Agriculture Report, 2017</li>
          <li>IEEE – ML in Agriculture, 2026</li>
          <li>Scikit-learn, NumPy, Pandas, Matplotlib docs</li>
        </ul>
      </div>
    </div>
  </section>

</main>

<!-- ══ FOOTER ══════════════════════════════════════════════ -->
<footer>
  Developed by <span>Rathesh .R (25mct040)</span> ·
  Guide: <span>Ms B Deepa</span> ·
  <span>IT and Cognitive System</span> ·
  II MSc CT · Python Developer Intern · 20 May 2026
</footer>

<script>
/* ── Tab switching ──────────────────── */
function show(id, btn) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

/* ── Predict via API ────────────────── */
async function predictYield() {
  const rainfall    = parseFloat(document.getElementById('rainfall').value);
  const temperature = parseFloat(document.getElementById('temperature').value);
  const fertilizer  = parseFloat(document.getElementById('fertilizer').value);

  if (isNaN(rainfall) || isNaN(temperature) || isNaN(fertilizer)) {
    alert('⚠️  Please fill in all three fields before predicting.');
    return;
  }

  const btn = document.getElementById('pred-btn');
  btn.textContent = '⏳ Predicting…';
  btn.disabled = true;

  try {
    const res  = await fetch('/predict', {
      method : 'POST',
      headers: {'Content-Type':'application/json'},
      body   : JSON.stringify({rainfall, temperature, fertilizer})
    });
    const data = await res.json();

    const box   = document.getElementById('predict-result');
    const out   = document.getElementById('yield-output');
    const note  = document.getElementById('yield-note');
    const badge = document.getElementById('level-badge');
    const inp   = document.getElementById('result-inputs');

    out.textContent  = data.yield_prediction + ' ton/ha';
    note.textContent = data.interpretation;

    // Level badge
    badge.className = 'level-badge';
    if (data.level === 'Low')      badge.classList.add('level-low');
    else if (data.level === 'Moderate') badge.classList.add('level-moderate');
    else                           badge.classList.add('level-high');
    badge.textContent = data.level + ' Yield';

    // Input summary tags
    inp.innerHTML = `
      <span>💧 Rainfall: <strong style="color:#e8f5e9">${rainfall} mm</strong></span>
      <span style="margin:0 4px">·</span>
      <span>🌡️ Temp: <strong style="color:#e8f5e9">${temperature} °C</strong></span>
      <span style="margin:0 4px">·</span>
      <span>🌿 Fertilizer: <strong style="color:#e8f5e9">${fertilizer} kg/ha</strong></span>
    `;

    box.classList.remove('show');
    void box.offsetWidth;          // force reflow for animation replay
    box.classList.add('show');
  } catch(err) {
    alert('❌ Error: ' + err.message);
  } finally {
    btn.textContent = '🌾 Predict Yield';
    btn.disabled = false;
  }
}

function fillExample(r, t, f) {
  document.getElementById('rainfall').value    = r;
  document.getElementById('temperature').value = t;
  document.getElementById('fertilizer').value  = f;
}
</script>
</body>
</html>
"""

# ═══════════════════════════════════════════════════════════════════════════
# 5.  FLASK APPLICATION
# ═══════════════════════════════════════════════════════════════════════════
app = Flask(__name__)

# Train once on startup
STATE = train_model()

def _build_charts():
    """Generate all charts and return as a dict of base64 strings."""
    return dict(
        actual_vs_pred = chart_actual_vs_predicted(STATE["y_test"], STATE["y_pred"]),
        residuals      = chart_residuals(STATE["y_test"],           STATE["y_pred"]),
        distributions  = chart_feature_distribution(STATE["df"]),
        correlation    = chart_correlation(STATE["df"]),
        coefficients   = chart_coefficients(STATE["coef"]),
    )

CHARTS = _build_charts()   # cache charts at startup

@app.route("/")
def index():
    """Main dashboard — renders full single-page app."""
    metrics = {k: v for k, v in STATE.items() if k not in ("model", "scaler", "df", "X_test")}
    return render_template_string(
        HTML_TEMPLATE,
        metrics=metrics,
        charts=CHARTS,
        sample_data=SAMPLE_DATA,
    )

@app.route("/predict", methods=["POST"])
def predict():
    """POST /predict — accepts JSON, returns yield prediction + interpretation."""
    try:
        body        = request.get_json(force=True)
        rainfall    = float(body["rainfall"])
        temperature = float(body["temperature"])
        fertilizer  = float(body["fertilizer"])

        # Input validation
        if not (0 <= rainfall <= 2000):
            return jsonify({"error": "Rainfall must be 0–2000 mm."}), 422
        if not (0 <= temperature <= 50):
            return jsonify({"error": "Temperature must be 0–50 °C."}), 422
        if not (0 <= fertilizer <= 500):
            return jsonify({"error": "Fertilizer must be 0–500 kg/ha."}), 422

        X_new  = np.array([[rainfall, temperature, fertilizer]])
        X_sc   = STATE["scaler"].transform(X_new)
        pred   = float(STATE["model"].predict(X_sc)[0])
        pred   = max(0.0, pred)

        # Interpretation
        if pred < 2.5:
            level  = "Low"
            interp = "⚠️  Low yield – consider improving irrigation or fertilizer management."
        elif pred < 4.0:
            level  = "Moderate"
            interp = "✅  Moderate yield – conditions are acceptable for sustainable production."
        else:
            level  = "High"
            interp = "🌟  High yield expected – excellent environmental conditions detected!"

        print(f"  [Predict] RF={rainfall}  T={temperature}  F={fertilizer}  → {round(pred,4)} ton/ha  [{level}]")

        return jsonify({
            "yield_prediction": round(pred, 4),
            "level"           : level,
            "interpretation"  : interp,
        })

    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": f"Server error: {exc}"}), 500

@app.route("/api/metrics")
def api_metrics():
    """GET /api/metrics — returns model metrics as JSON."""
    metrics = {k: v for k, v in STATE.items() if k not in ("model", "scaler", "df", "X_test")}
    return jsonify(metrics)

# ===========================================================================
# 6.  CONSOLE SUMMARY  (printed on startup)
# ===========================================================================
def print_summary():
    sep = "-" * 58
    print("\n" + "=" * 58)
    print("  SUSTAINABLE AGRICULTURE - ML PREDICTIVE ANALYSIS")
    print("=" * 58)
    print("  Author : Rathesh .R (25mct040)")
    print("  Guide  : Mts B Deepa")
    print("  Dept   : IT and Cognitive System")
    print("  Class  : II MSc CT")
    print("  Role   : Python Developer Intern")
    print("  Date   : 20 May 2026")
    print(sep)
    print("  MODEL PERFORMANCE (Linear Regression)")
    print(sep)
    print("  R2 Score : " + str(STATE['r2']) + "    (higher = better)")
    print("  MAE      : " + str(STATE['mae']) + " ton/ha")
    print("  MSE      : " + str(STATE['mse']))
    print("  RMSE     : " + str(STATE['rmse']) + " ton/ha")
    print(sep)
    print("  FEATURE COEFFICIENTS (after scaling)")
    for feat, val in STATE["coef"].items():
        print("  " + feat.ljust(22) + ": " + str(val))
    print("  Intercept              : " + str(STATE['intercept']))
    print(sep)
    print("  WEB DASHBOARD")
    print("  -> http://127.0.0.1:5000")
    print("=" * 58 + "\n")

# ===========================================================================
# 7.  ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    print_summary()
    app.run(debug=True, port=5000)
