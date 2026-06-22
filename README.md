# CustIntel: AI-Powered Smart Customer Intelligence Platform

CustIntel is an **end-to-end, production-style portfolio project** that turns the Olist Brazilian E‑Commerce dataset into a full-stack AI customer intelligence platform:

- **Data Engineering** → Normalized SQLite star schema
- **Classical ML** → Customer LTV regression + churn classification
- **Deep Learning (PyTorch)** → Next product category prediction
- **Generative AI (Groq / Llama 3.3 70B)** → Review summarisation + conversational BI chatbot
- **Streamlit Dashboard** → Dark, neon-themed, recruiter-grade UI

> **Currency note:** All monetary values are in **Brazilian Reais (R$)** — Olist is a Brazilian marketplace.

---

## 1. Project Structure

```text
FINAL-PROJECT/
│
├── app/
│   └── streamlit_app.py          ← self-contained; no utils/ folder needed
│   └── genai_utils.py
├── custintel_env/                ← Python virtual environment
│
├── data/
│   ├── category_mlp (1).pt       ← PyTorch MLP weights (from Notebook 3)
│   ├── custintel (2).db          ← SQLite star-schema database
│   ├── customer_features (2).csv
│   ├── customer_features_with_predictions.csv
│   ├── imputer_clf.pkl           ← imputer for churn classifier
│   ├── imputer_reg.pkl           ← imputer for LTV regressor
│   └── reviews_with_sentiment.csv
│
├── models/
│   ├── churn_model.pkl
│   ├── label_encoder (1).pkl
│   ├── ltv_model.pkl
│   ├── scaler_clf.pkl            ← scaler for classifier (separate from regressor)
│   ├── scaler_reg.pkl            ← scaler for regressor
│   └── scaler.pkl                ← legacy; kept for compatibility
│
├── notebooks/
│   ├── notebooks_01_data_engineering.ipynb
│   ├── notebooks_02_eda_classical_ml.ipynb
│   ├── notebooks_03_deep_learning_pytorch.ipynb
│   └── notebooks_04_genai_nlp.ipynb
│
├── plots/
│   ├── churn_confusion_matrices.png
│   ├── churn_feature_importance.png
│   ├── churn_roc_curves.png
│   ├── confusion_matrix_top10_categories (1).png
│   ├── ltv_feature_importance.png
│   ├── ltv_predicted_vs_actual.png
│   ├── plot_1_total_spend_distribution.png
│   ├── plot_2_Revenue_by_churn.png
│   ├── plot_3_correlation_heatmap.png
│   ├── plot_4_churn_rate_by_state.png
│   ├── plot_5_orders_vs_spend.png
│   ├── plot_6_churn_pie_chart.png
│   ├── plot_7_review_score_by_churn.png
│   ├── plot_8_monthly_revenue_trend.png
│   ├── sentiment_distribution.png
│   ├── training_validation_accuracy (1).png
│   └── training_validation_loss (1).png
│
├── chatbot_demo_outputs.txt
├── requirements.txt
└── README.md
```

---

## 2. Technology Stack and Screenshots

**Core Python stack**

| Package | Version | Purpose |
|---|---|---|
| `pandas` | 2.3.3 | Data manipulation |
| `numpy` | 2.4.6 | Numerical operations |
| `scikit-learn` | 1.6.1 | LTV & churn models |
| `matplotlib` | 3.10.0 | Static plots (notebooks) |
| `seaborn` | 0.13.2 | Static plots (notebooks) |
| `plotly` | latest | Interactive dashboard charts |
| `torch` | 2.10.0 | PyTorch MLP |
| `groq` | latest | Groq API (Llama 3.3 70B) |
| `streamlit` | latest | Dashboard |
| `joblib` | 1.5.3 | Model persistence |
| `statsmodels` | 0.14.6 | OLS diagnostics (Notebook 2) |

All versions pinned in `requirements.txt`.


## Screenshots

### Home Dashboard
Overview page showing platform KPIs, navigation, and architecture flow.

![Home Dashboard](screenshots/home_dashboard.jpg)

---

### EDA & Insights
Customer distribution, churn by state, feature relationships, and tabular exploration.

![EDA Insights 1](screenshots/eda_insights_1.jpg)
![EDA Insights 2](screenshots/eda_insights_2.jpg)

---

### Churn Prediction
High-risk customer identification and single-customer churn risk simulation.

![Churn Prediction 1](screenshots/churn_pred_1.jpg)
![Churn Prediction 2](screenshots/churn_pred_2.jpg)

---

### LTV Prediction
Top customers by predicted LTV and interactive revenue forecasting for a new customer.

![LTV Prediction 1](screenshots/ltv_pred_1.jpg)
![LTV Prediction 2](screenshots/ltv_pred_2.jpg)

---

### Deep Learning Insights
Next-category prediction using the PyTorch MLP model.

![Deep Learning Insights](screenshots/dl_insights.jpg)

---

### AI Chatbot
Groq-powered conversational BI assistant with suggested prompts and chat history.

![AI Chatbot 1](screenshots/chatbot_1.jpg)
![AI Chatbot 2](screenshots/chatbot_2.jpg)

---

### Reviews & Sentiment
Sentiment dashboard, review explorer, and review-level theme inspection.

![Reviews and Sentiment 1](screenshots/review_1.jpg)
![Reviews and Sentiment 2](screenshots/review_2.jpg)

---

## 3. Data & Notebooks (Kaggle)

### 3.1 Dataset

Source: **Brazilian E-Commerce Public Dataset by Olist**

On Kaggle:

1. Create a new Notebook.
2. Add data → search for **"Brazilian E-Commerce Public Dataset by Olist"**.
3. The CSVs will be available under:

```text
/kaggle/input/brazilian-ecommerce/
```

Key files used:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_order_payments_dataset.csv`
- `product_category_name_translation.csv`

---

### 3.2 Notebook 1 — Data Engineering & SQLite

File: `notebooks/notebooks_01_data_engineering.ipynb`

**What it does**

- Loads all 8 Olist CSVs from `/kaggle/input/brazilian-ecommerce/`.
- Applies cleaning: strips whitespace, parses timestamps, drops duplicates.
- Feature engineering per customer:
  - `total_revenue`, `num_orders`, `avg_order_revenue`
  - `days_since_last_purchase`
  - `avg_review_score`
  - `churn_label` = 1 if `days_since_last_purchase > 180` else 0
- Builds a **star schema** SQLite DB at `/kaggle/working/custintel.db`:
  - `Dim_Customers`, `Dim_Products`, `Dim_Reviews`, `Dim_Sellers`
  - `Fact_Orders`, `Customer_Features`
- All inserts use explicit `BEGIN TRANSACTION / COMMIT` blocks with error handling.
- Exports: `/kaggle/working/customer_features.csv` and `/kaggle/working/custintel.db`

> Download `custintel.db` → place in `data/` as **`custintel (2).db`** (keeping the filename from Kaggle output).

---

### 3.3 Notebook 2 — EDA & Classical ML

File: `notebooks/notebooks_02_eda_classical_ml.ipynb`

**Inputs:** `customer_features.csv` (uploaded to Kaggle as a dataset).

**What it does**

- EDA plots saved to `plots/` (8 PNG files).
- **Churn classification** (13 behavioural features):
  - Features: `num_orders`, `avg_order_revenue`, `std_order_revenue`, `avg_num_items`, `avg_freight_ratio`, `avg_payment_installments`, `avg_review_score`, `avg_delivery_days`, `avg_delivery_delta`, `pct_late_delivery`, `customer_tenure_days`, `avg_order_hour`, `avg_order_dayofweek`
  - Models: `LogisticRegression`, `KNeighborsClassifier`, `RandomForestClassifier`
  - Saves: `churn_model.pkl`, `scaler_clf.pkl`, `imputer_clf.pkl`
- **LTV regression** (10 features, log1p target):
  - Features: `num_orders`, `avg_num_items`, `avg_freight_ratio`, `avg_payment_installments`, `avg_review_score`, `avg_delivery_days`, `customer_tenure_days`, `std_order_revenue`, `pct_late_delivery`, `avg_order_month`
  - Models: `LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`
  - Target is `log1p(total_revenue)` — predictions must be inverse-transformed with `expm1()`
  - Saves: `ltv_model.pkl`, `scaler_reg.pkl`, `imputer_reg.pkl`
- Adds `predicted_churn`, `churn_probability` to customer features.
- Saves: `customer_features_with_predictions.csv`

> Download all `.pkl` files → `models/`. Download imputers → `data/`. Download CSV → `data/`.

**Expected model performance** (honest, no leakage):
- Churn AUC: ~0.65–0.72 (correct — 96% of Olist customers placed exactly one order, making churn hard to predict)
- LTV R²: varies by model

---

### 3.4 Notebook 3 — Deep Learning with PyTorch

File: `notebooks/notebooks_03_deep_learning_pytorch.ipynb`

**What it does**

- Builds customer purchase sequences (category sequences per customer, sorted by timestamp).
- Task: given last **5** categories, predict the **6th**.
- **Group-aware train/val/test split** (70/15/15) using `GroupShuffleSplit` by `customer_id` — prevents data leakage from overlapping windows of the same customer appearing in both train and test.
- `CategoryMLP` architecture:
  ```
  Input (5 indices) → Embedding(num_categories, 32) × 5 → Flatten [160]
  → Linear(256) → BatchNorm → ReLU → Dropout(0.3)
  → Linear(128) → BatchNorm → ReLU → Dropout(0.3)
  → Linear(64)  → ReLU → Linear(num_categories)
  ```
- Trained with Adam (lr=0.001, weight_decay=1e-4), CrossEntropyLoss, 30 epochs, early stopping patience=5.
- Baseline comparison: "predict most recent category" heuristic — reported honestly alongside model accuracy.
- Saves: `category_mlp (1).pt` → `data/`, `label_encoder (1).pkl` → `models/`

---

### 3.5 Notebook 4 — Generative AI & NLP

File: `notebooks/notebooks_04_genai_nlp.ipynb`

**What it does**

- Uses **Groq API (Llama 3.3 70B)** — replaces Gemini. No billing required; free tier available at https://console.groq.com.
- Loads `olist_order_reviews_dataset.csv`, filters to reviews with text > 10 characters, samples 500.
- Configures Groq:
  ```python
  from groq import Groq
  from kaggle_secrets import UserSecretsClient
  user_secrets = UserSecretsClient()
  GROQ_API_KEY = user_secrets.get_secret("GROQ_API_KEY")
  groq_client = Groq(api_key=GROQ_API_KEY)
  GROQ_MODEL = "llama-3.3-70b-versatile"
  ```
- `summarize_product_reviews(product_category, reviews_list)`:
  - Strict JSON prompt — returns `overall_sentiment`, `sentiment_score`, `top_praise_themes`, `top_complaint_themes`, `executive_summary`, `recommended_action`.
  - Handles JSON parse errors and retries.
- Sentiment labelling from star ratings (≥4 = Positive, 3 = Neutral, ≤2 = Negative).
- `extract_key_themes_batched()`: sends reviews in batches of 10 to Groq to extract one `key_theme` per review.
- `CustIntelChatbot` class (Groq-backed):
  - System prompt enforcing no hallucination, data-grounded answers, bullet-point responses.
  - Data context from `customer_features_with_predictions.csv` and reviews.
  - Runs demo queries and saves `chatbot_demo_outputs.txt`.
- Exports: `reviews_with_sentiment.csv`, `chatbot_demo_outputs.txt`

---

## 4. Local Setup

### 4.1 Create and activate environment

```bash
cd FINAL-PROJECT

python -m venv custintel_env
# Windows:
custintel_env\Scripts\activate
# macOS/Linux:
source custintel_env/bin/activate
```

### 4.2 Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
numpy==2.4.6
pandas==2.3.3
matplotlib==3.10.0
seaborn==0.13.2
scikit-learn==1.6.1
torch==2.10.0
joblib==1.5.3
statsmodels==0.14.6
groq
plotly
streamlit
```

### 4.3 Place data and models

All files go exactly where the folder structure shows:

```text
data/
├── category_mlp (1).pt
├── custintel (2).db
├── customer_features_with_predictions.csv
├── imputer_clf.pkl
├── imputer_reg.pkl
└── reviews_with_sentiment.csv

models/
├── churn_model.pkl
├── label_encoder (1).pkl
├── ltv_model.pkl
├── scaler_clf.pkl
├── scaler_reg.pkl
└── scaler.pkl
```

---

## 5. Running the Streamlit Dashboard

From the project root (the `FINAL-PROJECT/` folder):

```bash
streamlit run app/streamlit_app.py
```

> **Note:** `streamlit_app.py` is fully self-contained — it does not import from any `utils/` folder. All ML, DB, and GenAI logic is inlined.

---

## 6. Dashboard Pages

The app exposes **7 pages**:

### 🏠 Home / Executive Overview
- 4 KPI cards: Total Customers, Churn Rate %, Avg Revenue/Customer (R$), Avg Review Score
- **Pipeline architecture** displayed as clean coloured cards:
  `📁 Olist CSV → 🗄️ SQLite DB → 🤖 ML Models → 🧠 PyTorch MLP → 💬 Groq LLM → 📊 Streamlit UI`
- Quick-start guide for navigating the platform

### 📊 EDA & Insights
- Customer revenue distribution histogram (R$)
- Churn rate by Brazilian state (top 10)
- Feature correlation heatmap
- Orders vs Revenue scatter by churn label
- Review score boxplot by churn
- Data table explorer (top 500 rows)

### 🎯 Churn Prediction
- High-risk customers table (from precomputed `predicted_churn` in CSV), highlighted in red
- Single-customer live predictor with 6 sliders (num orders, avg revenue, review score, tenure, delivery days, % late)
- Churn probability gauge chart
- Model performance metrics (AUC, F1, Precision, Recall)

### 💰 LTV Prediction
- Top 15 customers by predicted LTV bar chart (R$, computed on the fly via `expm1` inverse transform)
- Single-customer LTV predictor with 6 sliders
- LTV segment pie: Low (<R$100), Medium (R$100–500), High (>R$500)

### 🧠 Deep Learning Insights
- 5 category selectboxes → "Predict Next Category" → top 3 results with probability bars
- Model architecture summary
- Training curve plots (loaded from `plots/` if present)

### 💬 AI Chatbot
- Groq API key input (or reads `GROQ_API_KEY` env var)
- Messenger-style chat bubbles with session history
- 4 suggested question buttons
- "Clear Chat" button
- Answers grounded strictly in precomputed data context (no hallucination)

### 📝 Reviews & Sentiment
- Note: reviews are in **Portuguese** (Brazilian dataset); AI summariser responds in English
- Sentiment KPIs: Positive/Neutral/Negative %
- Sentiment donut chart + top themes bar chart
- Review explorer with star rating + sentiment filter
- AI Review Summariser: select product category → Groq analyses up to 80 reviews → structured JSON output (sentiment, themes, executive summary, recommendation)

---

## 7. Groq API Key Setup

Groq is used in Notebook 4 and in the Streamlit dashboard (Chatbot + Review Summariser).

### Get a free Groq API key (no billing required)

1. Go to **https://console.groq.com**
2. Sign up with Google or email (free, no credit card)
3. Go to **API Keys** → **Create API Key** → copy it

### Kaggle (Notebooks)

1. In your Kaggle notebook, go to **Add-ons → Secrets**
2. Click **Add a new secret**: Label = `GROQ_API_KEY`, Value = your key
3. Toggle it **ON** for this notebook session
4. In code:
   ```python
   from kaggle_secrets import UserSecretsClient
   user_secrets = UserSecretsClient()
   GROQ_API_KEY = user_secrets.get_secret("GROQ_API_KEY")
   ```

### Local (Streamlit dashboard)

Set as environment variable before running:
```bash
# Windows CMD
set GROQ_API_KEY=your_key_here

# Windows PowerShell
$env:GROQ_API_KEY="your_key_here"

# macOS / Linux
export GROQ_API_KEY="your_key_here"
```

Or simply paste the key into the password field in the dashboard UI — it is used only for that session and never stored.

**Free tier limits (Groq, no billing):** ~30 requests/minute, 1,000+ requests/day — more than sufficient for this project.

---

## 8. Key Design Decisions & Honest Findings

- **Churn AUC of 0.65–0.72 is expected and correct** — 96% of Olist customers placed exactly one order, making forward-looking churn prediction genuinely difficult. A suspiciously high AUC (e.g. >0.95) would indicate data leakage.
- **Deep learning baseline comparison** — a trivial "predict most recent category" heuristic achieves ~97.5% accuracy on this dataset due to category persistence. The MLP (~92%) underperforms it with only 312 training sequences. This is reported honestly in Notebook 3 as a legitimate finding, not hidden.
- **Group-aware splitting** in Notebook 3 uses `GroupShuffleSplit` by `customer_id` to prevent overlapping sequence windows from the same customer leaking across train/test sets.
- **LTV target is log1p(revenue)** — the model predicts log-space values. All predictions must be inverse-transformed with `np.expm1()` before display.
- **Groq replaces Gemini** throughout — same functionality, no billing or credit card required.

---

## 9. Notes & Extensions

- `streamlit_app.py` is intentionally self-contained (no `utils/` imports) so the app runs without needing to set up a Python package structure.
- Swap any model in `models/` or `data/` without changing dashboard logic.
- The `plots/` folder plots from Notebooks 1–4 are automatically displayed in the Deep Learning page if present.
- `05_model_testing.ipynb` is reserved for robustness checks, drift analysis, and A/B evaluation of alternative models.

# END OF FILE: README.md
