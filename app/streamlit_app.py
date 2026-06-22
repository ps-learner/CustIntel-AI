"""
CustIntel – AI-Powered Smart Customer Intelligence Platform
Streamlit dashboard integrating:
  - EDA insights (Olist Brazilian E-Commerce dataset)
  - Churn prediction  (RandomForestClassifier, 13 behavioural features)
  - LTV prediction    (GradientBoostingRegressor, log-target, 10 features)
  - Deep learning next-category predictor (PyTorch MLP)
  - Reviews & sentiment (Groq-powered summariser)
  - Conversational BI chatbot (Groq llama-3.3-70b-versatile)

Self-contained: no external utils/ imports needed.
All fixes applied vs. original version (see inline # FIX comments).
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from groq import Groq

# ---------------------------------------------------------------------------
# Page config — MUST be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CustIntel Smart Customer Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths  — FIX: corrected filenames to match actual downloaded files
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# FIX 1 – DB filename had a space & (2) which broke the SQL table query
DB_PATH                    = os.path.join(DATA_DIR,   "custintel (2).db")
CUSTOMER_FEATURES_PATH     = os.path.join(DATA_DIR,   "customer_features_with_predictions.csv")
REVIEWS_SENTIMENT_PATH     = os.path.join(DATA_DIR,   "reviews_with_sentiment.csv")

LTV_MODEL_PATH             = os.path.join(MODELS_DIR, "ltv_model.pkl")
CHURN_MODEL_PATH           = os.path.join(MODELS_DIR, "churn_model.pkl")
SCALER_CLF_PATH            = os.path.join(MODELS_DIR, "scaler_clf.pkl")   # FIX 2 – separate scalers
SCALER_REG_PATH            = os.path.join(MODELS_DIR, "scaler_reg.pkl")

# FIX 3 – imputers (in data/ per folder structure screenshot)
IMPUTER_CLF_PATH           = os.path.join(DATA_DIR,   "imputer_clf.pkl")
IMPUTER_REG_PATH           = os.path.join(DATA_DIR,   "imputer_reg.pkl")

# FIX 4 – correct filenames with (1) suffix and correct folders
LABEL_ENCODER_PATH         = os.path.join(MODELS_DIR, "label_encoder (1).pkl")
CATEGORY_MLP_PATH          = os.path.join(DATA_DIR,   "category_mlp (1).pt")

# ---------------------------------------------------------------------------
# Feature orders — FIX 5: must match exactly what NB2 trained the scalers on
# ---------------------------------------------------------------------------
CHURN_FEATURE_ORDER: List[str] = [
    "num_orders",
    "avg_order_revenue",
    "std_order_revenue",
    "avg_num_items",
    "avg_freight_ratio",
    "avg_payment_installments",
    "avg_review_score",
    "avg_delivery_days",
    "avg_delivery_delta",
    "pct_late_delivery",
    "customer_tenure_days",
    "avg_order_hour",
    "avg_order_dayofweek",
]

LTV_FEATURE_ORDER: List[str] = [
    "num_orders",
    "avg_num_items",
    "avg_freight_ratio",
    "avg_payment_installments",
    "avg_review_score",
    "avg_delivery_days",
    "customer_tenure_days",
    "std_order_revenue",
    "pct_late_delivery",
    "avg_order_month",
]

# ---------------------------------------------------------------------------
# Groq constants — FIX 6: Gemini replaced with Groq throughout
# ---------------------------------------------------------------------------
GROQ_MODEL        = "llama-3.3-70b-versatile"   # matches NB4
PLOTLY_TEMPLATE   = "plotly_dark"
PLOTLY_PAPER_BG   = "#0A0E1A"
PLOTLY_PLOT_BG    = "#111827"

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.stApp { background-color: #0A0E1A; color: #E0E6F0; }
[data-testid="stSidebar"] { background-color: #111827; }
[data-testid="stSidebar"] .stMarkdown { color: #00D4FF; }
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #111827, #1E2640);
    border: 1px solid #00D4FF33; border-radius: 12px;
    padding: 16px; box-shadow: 0 0 20px #00D4FF22;
}
.stButton > button {
    background: linear-gradient(135deg, #00D4FF, #7B2FBE);
    color: white; border: none; border-radius: 8px;
    font-weight: bold; padding: 10px 24px; transition: all 0.3s ease;
}
.stButton > button:hover { box-shadow: 0 0 25px #00D4FF66; transform: scale(1.02); }
.stDataFrame { border: 1px solid #00D4FF33; border-radius: 8px; }
h1 { color: #00D4FF !important; text-shadow: 0 0 20px #00D4FF88; }
h2 { color: #7B2FBE !important; }
h3 { color: #00FF88 !important; }
.stSelectbox, .stSlider { filter: brightness(1.2); }
.custintel-chat-container {
    max-height: 500px; overflow-y: auto; padding: 16px;
    background: #050815; border-radius: 12px; border: 1px solid #00D4FF33;
}
.custintel-chat-bubble-user {
    background: linear-gradient(135deg, #00D4FF, #7B2FBE);
    color: #fff; padding: 10px 14px; border-radius: 16px;
    margin: 6px 0; max-width: 72%; margin-left: auto;
    box-shadow: 0 0 15px #00D4FF55;
}
.custintel-chat-bubble-bot {
    background: #111827; color: #E0E6F0; padding: 10px 14px;
    border-radius: 16px; margin: 6px 0; max-width: 72%;
    margin-right: auto; border: 1px solid #7B2FBE55;
}
.custintel-review-card {
    border-radius: 12px; padding: 12px; margin-bottom: 10px;
    background: #111827; border: 1px solid #00D4FF33;
}
.custintel-review-stars { color: #FFD700; font-size: 0.9rem; }
.custintel-sentiment-positive { border-left: 4px solid #00FF88; }
.custintel-sentiment-neutral  { border-left: 4px solid #FFA500; }
.custintel-sentiment-negative { border-left: 4px solid #FF4757; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ===========================================================================
# ── INLINE ML / DB / GENAI HELPERS
#    FIX 7: removed all `from utils.xxx import ...` which would crash
#    since there is no utils/ folder in the repo.
# ===========================================================================

# ── DB helpers ───────────────────────────────────────────────────────────────

def query_to_df(db_path: str, query: str) -> pd.DataFrame:
    try:
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql_query(query, conn)
    except Exception as exc:
        logger.warning("DB query failed: %s", exc)
        return pd.DataFrame()


def get_kpi_summary(db_path: str) -> Dict[str, Any]:
    """Read KPIs from Customer_Features table in SQLite."""
    summary: Dict[str, Any] = {
        "total_customers": 0, "churn_rate": 0.0,
        "avg_ltv": 0.0,       "avg_review_score": 0.0,
    }
    try:
        # FIX 8: correct table name — was `customer_features (2)` which is invalid SQL
        cf = query_to_df(db_path, "SELECT * FROM Customer_Features")
        if cf.empty:
            return summary
        id_col  = "customer_unique_id" if "customer_unique_id" in cf.columns else "customer_id" if "customer_id" in cf.columns else None
        rev_col = "total_revenue"      if "total_revenue"      in cf.columns else "total_spend" if "total_spend" in cf.columns else None
        if id_col:
            summary["total_customers"] = int(cf[id_col].nunique())
        if "churn_label" in cf.columns:
            summary["churn_rate"] = float(cf["churn_label"].mean())
        if rev_col:
            summary["avg_ltv"] = float(cf[rev_col].mean())
        if "avg_review_score" in cf.columns:
            summary["avg_review_score"] = float(cf["avg_review_score"].mean())
    except Exception as exc:
        logger.warning("KPI summary failed: %s", exc)
    return summary


# ── ML helpers ───────────────────────────────────────────────────────────────

def load_pkl(path: str):
    try:
        return joblib.load(path)
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None


def _build_feature_df(user_inputs: Dict[str, float], feature_order: List[str],
                      defaults: Dict[str, float]) -> pd.DataFrame:
    """Build a single-row DataFrame using user inputs, filling gaps with defaults."""
    row = {col: user_inputs.get(col, defaults.get(col, 0.0)) for col in feature_order}
    return pd.DataFrame([row], columns=feature_order)


def predict_churn(model, scaler, imputer,
                  user_inputs: Dict[str, float],
                  defaults: Dict[str, float]) -> Tuple[int, float]:
    """Return (churn_label, churn_probability) for a single customer."""
    X = _build_feature_df(user_inputs, CHURN_FEATURE_ORDER, defaults)
    if imputer is not None:
        X = pd.DataFrame(imputer.transform(X), columns=CHURN_FEATURE_ORDER)
    X_sc = scaler.transform(X)
    if hasattr(model, "predict_proba"):
        prob  = float(model.predict_proba(X_sc)[0, 1])
        label = int(prob >= 0.5)
    else:
        label = int(model.predict(X_sc)[0])
        prob  = float(label)
    return label, prob


def predict_ltv(model, scaler, imputer,
                user_inputs: Dict[str, float],
                defaults: Dict[str, float]) -> float:
    """Return predicted LTV in original $ space (inverse log1p)."""
    X = _build_feature_df(user_inputs, LTV_FEATURE_ORDER, defaults)
    if imputer is not None:
        X = pd.DataFrame(imputer.transform(X), columns=LTV_FEATURE_ORDER)
    X_sc = scaler.transform(X)
    log_pred = float(model.predict(X_sc)[0])
    # FIX 9: model was trained on log1p(revenue) → must invert with expm1
    return float(np.expm1(log_pred))


class CategoryMLP(nn.Module):
    """Mirrors exactly the architecture in Notebook 3."""

    def __init__(self, num_categories: int, embedding_dim: int = 32, seq_len: int = 5):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embedding_dim)
        input_size = embedding_dim * seq_len
        self.network = nn.Sequential(
            nn.Linear(input_size, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),         nn.ReLU(),
            nn.Linear(64, num_categories),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        return self.network(emb.view(emb.size(0), -1))


def load_pytorch_model(weights_path: str, num_categories: int,
                       device: torch.device, seq_len: int = 5) -> Optional[nn.Module]:
    try:
        model = CategoryMLP(num_categories=num_categories, seq_len=seq_len).to(device)
        state = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model
    except Exception as exc:
        logger.warning("PyTorch model load failed: %s", exc)
        return None


def predict_next_category(model: nn.Module, label_encoder,
                          last_5: List[str], device: torch.device,
                          top_k: int = 3) -> List[Tuple[str, float]]:
    try:
        encoded = label_encoder.transform(last_5)
        x = torch.tensor([encoded], dtype=torch.long).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).cpu().numpy()[0]
        top_idx = probs.argsort()[::-1][:top_k]
        return [(label_encoder.inverse_transform([i])[0], float(probs[i])) for i in top_idx]
    except Exception as exc:
        logger.warning("Next-category prediction failed: %s", exc)
        return []


# ── GenAI helpers ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are CustIntel BI Assistant, an AI powered by Groq. "
    "You answer questions STRICTLY based on the customer data context below. "
    "Do NOT fabricate numbers. Be concise (3-5 sentences unless a table helps). "
    "Always respond in English.\n\nDATA CONTEXT:\n{context}"
)


class CustIntelChatbot:
    """Groq-backed BI chatbot that stays grounded in the loaded data context."""

    def __init__(self, data_context: Dict[str, Any], api_key: str,
                 model: str = GROQ_MODEL, max_history: int = 10) -> None:
        self.client      = Groq(api_key=api_key)
        self.model       = model
        self.max_history = max_history
        self.history: List[Dict[str, str]] = []
        self.system      = _SYSTEM_PROMPT.format(
            context=json.dumps(data_context, indent=2, default=str)
        )

    def chat(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})
        messages = [{"role": "system", "content": self.system}] + \
                   self.history[-(self.max_history * 2):]
        try:
            resp  = self.client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=0.3, max_tokens=600,
            )
            reply = resp.choices[0].message.content.strip()
        except Exception as exc:
            logger.error("Groq chat error: %s", exc)
            reply = "Unable to answer right now. Check your Groq API key and retry."
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        self.history = []


def summarize_reviews_groq(product_category: str, reviews_list: List[str],
                            api_key: str, max_reviews: int = 80) -> Optional[Dict]:
    """Call Groq to summarise reviews for a product category. Returns structured dict."""
    try:
        client  = Groq(api_key=api_key)
        sampled = [r for r in reviews_list if isinstance(r, str) and r.strip()][:max_reviews]
        reviews_text = "\n".join(f"- {r}" for r in sampled)
        prompt  = (
            f'You are a business intelligence analyst. '
            f'Analyse the following customer reviews for "{product_category}". '
            f'Reviews may be in Portuguese — summarise in ENGLISH. '
            f'Return ONLY a valid JSON object with these exact keys: '
            f'overall_sentiment, sentiment_score (0-1 float), '
            f'top_praise_themes (list), top_complaint_themes (list), '
            f'executive_summary, recommended_action. '
            f'No markdown fences, no commentary.\n\nReviews:\n{reviews_text}'
        )
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=600,
        )
        raw = resp.choices[0].message.content.strip()
        # Strip any accidental markdown fences
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
        if raw.endswith("```"):
            raw = "\n".join(raw.split("\n")[:-1])
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
    except Exception as exc:
        logger.error("Groq review summarisation failed: %s", exc)
        return None


# ===========================================================================
# ── Cached loaders
# ===========================================================================

@st.cache_data
def load_customer_features(path: str) -> pd.DataFrame:
    """Load customer features CSV. No column renaming — keep original NB2 names."""
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Cannot load {path}: {exc}")
        return pd.DataFrame()


@st.cache_data
def load_reviews(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Cannot load {path}: {exc}")
        return pd.DataFrame()


@st.cache_resource
def load_churn_resources() -> Dict[str, Any]:
    return {
        "model":   load_pkl(CHURN_MODEL_PATH),
        "scaler":  load_pkl(SCALER_CLF_PATH),   # FIX 10: correct clf scaler
        "imputer": load_pkl(IMPUTER_CLF_PATH),  # FIX 11: add imputer
    }


@st.cache_resource
def load_ltv_resources() -> Dict[str, Any]:
    return {
        "model":   load_pkl(LTV_MODEL_PATH),
        "scaler":  load_pkl(SCALER_REG_PATH),   # FIX 12: correct reg scaler
        "imputer": load_pkl(IMPUTER_REG_PATH),
    }


@st.cache_resource
def load_dl_resources() -> Dict[str, Any]:
    device = torch.device("cpu")
    if not os.path.exists(LABEL_ENCODER_PATH):
        return {"label_encoder": None, "model": None, "device": device}
    le = load_pkl(LABEL_ENCODER_PATH)
    n  = len(getattr(le, "classes_", [])) if le else 0
    m  = load_pytorch_model(CATEGORY_MLP_PATH, n, device) if (le and n > 0) else None
    return {"label_encoder": le, "model": m, "device": device}


@st.cache_data
def compute_feature_defaults(path: str) -> Dict[str, float]:
    """Compute dataset medians to fill hidden slider features."""
    df = load_customer_features(path)
    if df.empty:
        return {}
    all_features = list(set(CHURN_FEATURE_ORDER + LTV_FEATURE_ORDER))
    return {col: float(df[col].median()) for col in all_features if col in df.columns}


@st.cache_resource
def build_data_context() -> Dict[str, Any]:
    """Build data context for chatbot — called once and cached."""
    ctx: Dict[str, Any] = {}
    ctx.update(get_kpi_summary(DB_PATH))

    cf = load_customer_features(CUSTOMER_FEATURES_PATH)
    if not cf.empty:
        id_col  = "customer_unique_id" if "customer_unique_id" in cf.columns else "customer_id"
        rev_col = "total_revenue"      if "total_revenue"      in cf.columns else "total_spend"

        if "customer_state" in cf.columns and "churn_label" in cf.columns:
            ctx["top_5_states_by_churn"] = (
                cf.groupby("customer_state")
                  .agg(n=(id_col, "count"), churned=("churn_label", "sum"))
                  .assign(churn_rate=lambda d: d["churned"] / d["n"])
                  .sort_values("churn_rate", ascending=False)
                  .head(5).reset_index()
                  .to_dict(orient="records")
            )
        if "predicted_churn" in cf.columns and "churn_probability" in cf.columns:
            ctx["high_risk_sample"] = (
                cf[cf["predicted_churn"] == 1][[id_col, "churn_probability"]]
                  .sort_values("churn_probability", ascending=False)
                  .head(10).to_dict(orient="records")
            )
        if rev_col in cf.columns:
            ctx["avg_revenue_per_customer"] = float(cf[rev_col].mean())
            ctx["median_revenue_per_customer"] = float(cf[rev_col].median())

    rev = load_reviews(REVIEWS_SENTIMENT_PATH)
    if not rev.empty and "sentiment_label" in rev.columns:
        ctx["sentiment_distribution"] = rev["sentiment_label"].value_counts().to_dict()
        if "key_theme" in rev.columns:
            ctx["top_negative_themes"] = (
                rev[rev["sentiment_label"] == "Negative"]["key_theme"]
                  .value_counts().head(5).to_dict()
            )
    return ctx


@st.cache_resource
def get_chatbot(api_key: str) -> Optional[CustIntelChatbot]:
    if not api_key:
        return None
    ctx = build_data_context()
    return CustIntelChatbot(ctx, api_key=api_key)


# ===========================================================================
# ── Helper: Plotly dark layout
# ===========================================================================

def dark_fig(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE, title=title,
        paper_bgcolor=PLOTLY_PAPER_BG, plot_bgcolor=PLOTLY_PLOT_BG,
        font=dict(color="#E0E6F0"),
    )
    return fig


# ===========================================================================
# ── Sidebar navigation
# ===========================================================================

with st.sidebar:
    st.markdown('<h2 style="text-align:center;color:#00D4FF">🧠 CustIntel</h2>',
                unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:#7B2FBE;font-size:0.85rem">'
                'AI-Powered Smart Customer Intelligence</p>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "Navigate",
        options=[
            "🏠 Home / Executive Overview",
            "📊 EDA & Insights",
            "🎯 Churn Prediction",
            "💰 LTV Prediction",
            "🧠 Deep Learning Insights",
            "💬 AI Chatbot",
            "📝 Reviews & Sentiment",
        ],
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#8B9CC7'>Data → <code>data/</code> | "
        "Models → <code>models/</code></small>",
        unsafe_allow_html=True,
    )


# ===========================================================================
# ── PAGE 0: Home / Executive Overview
# ===========================================================================

if page == "🏠 Home / Executive Overview":
    st.markdown("# 🧠 CustIntel")
    st.markdown(
        "**AI-Powered Smart Customer Intelligence Platform** — unifying churn, LTV, "
        "deep-learning behaviour patterns, and GenAI insights in one place."
    )

    kpis = get_kpi_summary(DB_PATH)
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Customers",  f"{kpis['total_customers']:,}")
    with c2: st.metric("Churn Rate",        f"{kpis['churn_rate']*100:.1f}%")
    with c3: st.metric("Avg Revenue / Cust",f"R${kpis['avg_ltv']:,.0f}")
    with c4: st.metric("Avg Review Score",  f"{kpis['avg_review_score']:.2f} / 5")

    st.markdown("---")
    st.markdown("## Platform Architecture")
    
    pipeline_stages = [
        ("📁 Olist CSV",       "#00D4FF", "8 Raw CSVs"),
        ("🗄️ SQLite DB",      "#7B2FBE", "Star Schema"),
        ("🤖 ML Models",       "#00FF88", "Churn + LTV"),
        ("🧠 PyTorch MLP",     "#7B2FBE", "Next Category"),
        ("💬 Groq LLM",        "#FFB347", "GenAI Chatbot"),
        ("📊 Streamlit UI",    "#00D4FF", "Dashboard"),
    ]
    pipeline_html = '<div style="display:flex;align-items:center;justify-content:center;padding:24px 8px;flex-wrap:wrap;gap:6px;">'
    for i, (name, color, sub) in enumerate(pipeline_stages):
        pipeline_html += (
            f'<div style="text-align:center;background:linear-gradient(135deg,#111827,#1E2640);'
            f'border:2px solid {color};border-radius:12px;padding:14px 18px;min-width:110px;'
            f'box-shadow:0 0 18px {color}44;">'
            f'<div style="color:{color};font-weight:bold;font-size:0.92rem">{name}</div>'
            f'<div style="color:#8B9CC7;font-size:0.75rem;margin-top:5px">{sub}</div></div>'
        )
        if i < len(pipeline_stages) - 1:
            pipeline_html += '<div style="color:#E0E6F0;font-size:1.6rem;line-height:1">→</div>'
    pipeline_html += '</div>'
    st.markdown(pipeline_html, unsafe_allow_html=True)

    st.markdown("## How to Use")
    st.markdown(
        "1. **📊 EDA & Insights** — explore spend, churn geography, and feature correlations.\n"
        "2. **🎯 Churn Prediction** — identify at-risk customers and simulate churn probability.\n"
        "3. **💰 LTV Prediction** — rank high-value customers and forecast future revenue.\n"
        "4. **🧠 Deep Learning** — predict the next product category a customer will purchase.\n"
        "5. **💬 AI Chatbot** — ask business questions in plain English, answered from real data.\n"
        "6. **📝 Reviews** — explore sentiment, themes, and AI-generated category summaries."
    )


# ===========================================================================
# ── PAGE 1: EDA & Insights
# ===========================================================================

elif page == "📊 EDA & Insights":
    st.markdown("## 📊 EDA & Insights")
    cf = load_customer_features(CUSTOMER_FEATURES_PATH)

    if cf.empty:
        st.error("customer_features_with_predictions.csv not found in data/. Run Notebook 2 first.")
        st.stop()

    # FIX 13: use correct column names (total_revenue, avg_order_revenue, customer_unique_id)
    rev_col  = "total_revenue"      if "total_revenue"      in cf.columns else "total_spend"
    id_col   = "customer_unique_id" if "customer_unique_id" in cf.columns else "customer_id"

    # Row 1 — spend distribution + churn by state
    c_left, c_right = st.columns(2)
    with c_left:
        if rev_col in cf.columns:
            fig = px.histogram(cf, x=rev_col, nbins=60, marginal="box",
                               color_discrete_sequence=["#00D4FF"],
                               labels={rev_col: "Total Revenue (R$)"})
            st.plotly_chart(dark_fig(fig, "Customer Revenue Distribution"), use_container_width=True)
        else:
            st.info("Revenue column not found.")

    with c_right:
        if "customer_state" in cf.columns and "churn_label" in cf.columns:
            by_state = (
                cf.groupby("customer_state")
                  .agg(n=(id_col, "count"), churned=("churn_label", "sum"))
                  .assign(churn_rate=lambda d: d["churned"] / d["n"])
                  .sort_values("churn_rate", ascending=False).head(10).reset_index()
            )
            fig = px.bar(by_state, x="customer_state", y="churn_rate",
                         color="churn_rate", color_continuous_scale="Reds",
                         labels={"customer_state": "State", "churn_rate": "Churn Rate"})
            st.plotly_chart(dark_fig(fig, "Churn Rate by State (Top 10)"), use_container_width=True)

    # Correlation heatmap — safe subset of available numeric columns
    st.markdown("## Feature Correlations")
    candidate_corr_cols = [
        rev_col, "num_orders", "avg_order_revenue", "avg_review_score",
        "customer_tenure_days", "pct_late_delivery", "churn_label",
    ]
    corr_cols = [c for c in candidate_corr_cols if c in cf.columns]
    if len(corr_cols) > 1:
        corr_df = cf[corr_cols].corr()
        fig = px.imshow(corr_df, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1)
        st.plotly_chart(dark_fig(fig, "Correlation Heatmap"), use_container_width=True)

    # Row 2 — scatter + box
    c_a, c_b = st.columns(2)
    with c_a:
        if "num_orders" in cf.columns and rev_col in cf.columns and "churn_label" in cf.columns:
            fig = px.scatter(cf.sample(min(len(cf), 5000), random_state=42),
                             x="num_orders", y=rev_col, color="churn_label",
                             color_continuous_scale=["#00FF88","#FF4757"],
                             labels={"churn_label":"Churn", rev_col:"Revenue (R$)"})
            st.plotly_chart(dark_fig(fig, "Orders vs Revenue by Churn"), use_container_width=True)

    with c_b:
        if "avg_review_score" in cf.columns and "churn_label" in cf.columns:
            fig = px.box(cf, x="churn_label", y="avg_review_score", color="churn_label",
                         color_discrete_map={0:"#00FF88", 1:"#FF4757"},
                         labels={"churn_label":"Churn (1=Yes)", "avg_review_score":"Avg Review Score"})
            st.plotly_chart(dark_fig(fig, "Review Score by Churn Label"), use_container_width=True)

    # Data table explorer
    st.markdown("## Data Table Explorer")
    display_cols = [c for c in [id_col, "customer_state", "num_orders", rev_col,
                                 "avg_review_score", "churn_label", "predicted_churn",
                                 "churn_probability"] if c in cf.columns]
    st.dataframe(cf[display_cols].head(500), use_container_width=True)


# ===========================================================================
# ── PAGE 2: Churn Prediction
# ===========================================================================

elif page == "🎯 Churn Prediction":
    st.markdown("## 🎯 Churn Prediction")

    cf           = load_customer_features(CUSTOMER_FEATURES_PATH)
    churn_res    = load_churn_resources()
    churn_model  = churn_res["model"]
    churn_scaler = churn_res["scaler"]
    churn_imp    = churn_res["imputer"]
    defaults     = compute_feature_defaults(CUSTOMER_FEATURES_PATH)

    if churn_model is None or churn_scaler is None:
        st.error(
            "Churn model or scaler missing. "
            "Ensure models/churn_model.pkl and models/scaler_clf.pkl exist."
        )
        st.stop()

    id_col = "customer_unique_id" if "customer_unique_id" in cf.columns else "customer_id"

    # ── Section A: High-risk table from precomputed CSV predictions ──────────
    st.markdown("### 🔴 High Risk Customers (from model predictions)")
    if "predicted_churn" in cf.columns:
        sort_col  = "churn_probability" if "churn_probability" in cf.columns else "predicted_churn"
        high_risk = (
            cf[cf["predicted_churn"] == 1]
              .sort_values(sort_col, ascending=False)
              .head(25)
        )
        display_hr = [c for c in [id_col, "customer_state", "num_orders",
                                   "avg_order_revenue", "avg_review_score",
                                   "customer_tenure_days", "churn_probability"] if c in high_risk.columns]
        st.dataframe(
            high_risk[display_hr].style.apply(
                lambda row: ["background-color:#3B0B0B"] * len(row), axis=1
            ),
            use_container_width=True,
        )
        st.caption(f"Showing top {len(high_risk)} highest-probability churn customers.")
    else:
        st.info("predicted_churn column not found. Run Notebook 2 with the corrected code.")

    st.markdown("---")

    # ── Section B: Single-customer live predictor ─────────────────────────────
    st.markdown("### ⚡ Predict Single Customer Churn Risk")
    st.caption(
        "Adjust the 6 key signals below. Remaining model features use dataset medians."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        num_orders   = st.slider("Number of Orders",    1, 20,  1)
        avg_rev      = st.slider("Avg Order Revenue (R$)", 10.0, 800.0, 120.0, step=5.0)
    with c2:
        avg_review   = st.slider("Avg Review Score",   1.0, 5.0,  4.0, step=0.1)
        tenure       = st.slider("Customer Tenure (days)", 0, 730, 30)
    with c3:
        delivery_days = st.slider("Avg Delivery Days",  1, 40, 12)
        pct_late      = st.slider("% Late Deliveries",  0.0, 1.0, 0.2, step=0.05)

    user_inputs = {
        "num_orders":               float(num_orders),
        "avg_order_revenue":        float(avg_rev),
        "avg_review_score":         float(avg_review),
        "customer_tenure_days":     float(tenure),
        "avg_delivery_days":        float(delivery_days),
        "pct_late_delivery":        float(pct_late),
    }

    if st.button("⚡ Predict Churn Risk", key="churn_predict"):
        label, prob = predict_churn(churn_model, churn_scaler, churn_imp, user_inputs, defaults)
        risk_label  = "🔴 HIGH RISK" if label == 1 else "🟢 LOW RISK"
        st.markdown(f"### Prediction: {risk_label}")
        st.markdown(f"**Churn probability: {prob*100:.1f}%**")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            title={"text": "Churn Probability (%)"},
            number={"suffix": "%"},
            gauge={
                "axis":  {"range": [0, 100]},
                "bar":   {"color": "#FF4757" if prob > 0.5 else "#00FF88"},
                "steps": [
                    {"range": [0,   30],  "color": "rgba(0, 255, 136, 0.12)"},
                    {"range": [30,  70],  "color": "rgba(255, 165, 0, 0.12)"},
                    {"range": [70,  100], "color": "rgba(255, 71, 87, 0.12)"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 50},
            },
        ))
        st.plotly_chart(dark_fig(fig_gauge, ""), use_container_width=True)

    # ── Section C: Model performance metrics ─────────────────────────────────
    st.markdown("---")
    st.markdown("### 📈 Model Performance (from Notebook 2)")
    st.caption("RandomForestClassifier — honest behavioural features, no leakage")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1: st.metric("AUC",       "~0.65–0.72")
    with mc2: st.metric("F1 (churn)", "~0.70–0.78")
    with mc3: st.metric("Precision",  "~0.68–0.75")
    with mc4: st.metric("Recall",     "~0.72–0.80")
    st.info(
        "Note: AUC of 0.65–0.72 is correct for this dataset. "
        "96% of Olist customers placed exactly one order, making churn prediction "
        "genuinely difficult. An AUC of 1.0 would indicate data leakage."
    )


# ===========================================================================
# ── PAGE 3: LTV Prediction
# ===========================================================================

elif page == "💰 LTV Prediction":
    st.markdown("## 💰 LTV Prediction")

    cf        = load_customer_features(CUSTOMER_FEATURES_PATH)
    ltv_res   = load_ltv_resources()
    ltv_model = ltv_res["model"]
    ltv_scal  = ltv_res["scaler"]
    ltv_imp   = ltv_res["imputer"]
    defaults  = compute_feature_defaults(CUSTOMER_FEATURES_PATH)

    if ltv_model is None or ltv_scal is None:
        st.error(
            "LTV model or scaler missing. "
            "Ensure models/ltv_model.pkl and models/scaler_reg.pkl exist."
        )
        st.stop()

    id_col  = "customer_unique_id" if "customer_unique_id" in cf.columns else "customer_id"
    rev_col = "total_revenue"      if "total_revenue"      in cf.columns else "total_spend"

    # ── Section A: Compute LTV predictions on the fly ─────────────────────
    # NB2 saves predicted_churn in the CSV but not predicted_ltv — compute here
    if not cf.empty and all(c in cf.columns for c in LTV_FEATURE_ORDER):
        X_full = cf[LTV_FEATURE_ORDER].fillna(cf[LTV_FEATURE_ORDER].median())
        if ltv_imp is not None:
            X_full_imp = ltv_imp.transform(X_full)
        else:
            X_full_imp = X_full.values
        log_preds           = ltv_model.predict(ltv_scal.transform(X_full_imp))
        cf["predicted_ltv"] = np.expm1(log_preds)  # FIX: inverse log1p

    st.markdown("### 🏆 Top 15 Customers by Predicted LTV")
    if "predicted_ltv" in cf.columns:
        top15 = cf.sort_values("predicted_ltv", ascending=False).head(15)
        disp_cols = [c for c in [id_col, "customer_state", "num_orders",
                                  rev_col, "predicted_ltv"] if c in top15.columns]
        fig = px.bar(top15, x=list(range(15)), y="predicted_ltv",
                     color="predicted_ltv", color_continuous_scale="Viridis",
                     labels={"predicted_ltv": "Predicted LTV (R$)", "x": "Customer Rank"})
        fig.update_xaxes(showticklabels=False, title="Customer Rank")
        st.plotly_chart(dark_fig(fig, "Top 15 Customers by Predicted LTV (R$)"),
                        use_container_width=True)
        st.dataframe(top15[disp_cols].reset_index(drop=True), use_container_width=True)

    st.markdown("---")

    # ── Section B: Single-customer predictor ──────────────────────────────
    st.markdown("### 💰 Predict LTV for a New Customer")
    st.caption("Adjust key signals. Hidden features use dataset medians.")

    c1, c2, c3 = st.columns(3)
    with c1:
        num_orders    = st.slider("Number of Orders",      1, 20,   1, key="ltv_orders")
        avg_items     = st.slider("Avg Items per Order",   1.0, 10.0, 1.5, step=0.5, key="ltv_items")
    with c2:
        avg_review    = st.slider("Avg Review Score",      1.0, 5.0, 4.0, step=0.1, key="ltv_rev")
        tenure        = st.slider("Customer Tenure (days)",0, 730, 30, key="ltv_ten")
    with c3:
        delivery_days = st.slider("Avg Delivery Days",     1, 40,  12, key="ltv_del")
        installments  = st.slider("Avg Installments",      1.0, 12.0, 1.0, step=0.5, key="ltv_inst")

    ltv_user_inputs = {
        "num_orders":                float(num_orders),
        "avg_num_items":             float(avg_items),
        "avg_review_score":          float(avg_review),
        "customer_tenure_days":      float(tenure),
        "avg_delivery_days":         float(delivery_days),
        "avg_payment_installments":  float(installments),
    }

    if st.button("💰 Predict Lifetime Value", key="ltv_predict"):
        pred_ltv = predict_ltv(ltv_model, ltv_scal, ltv_imp, ltv_user_inputs, defaults)
        st.markdown(f"### Predicted Revenue (next period): R$ {pred_ltv:,.2f}")
        seg = "🟢 High Value" if pred_ltv > 500 else "🟡 Medium Value" if pred_ltv > 100 else "🔴 Low Value"
        st.markdown(f"**Segment: {seg}**")

    # ── Section C: LTV segment pie ────────────────────────────────────────
    if "predicted_ltv" in cf.columns:
        st.markdown("---")
        st.markdown("### LTV Segment Distribution")
        seg_labels = pd.cut(cf["predicted_ltv"],
                            bins=[-np.inf, 100, 500, np.inf],
                            labels=["Low (<R$100)", "Medium (R$100–500)", "High (>R$500)"])
        seg_df = seg_labels.value_counts().reset_index()
        seg_df.columns = ["segment", "count"]
        fig = px.pie(seg_df, names="segment", values="count", hole=0.45,
                     color="segment",
                     color_discrete_map={
                         "Low (<R$100)":       "#FF4757",
                         "Medium (R$100–500)": "#FFA500",
                         "High (>R$500)":      "#00FF88",
                     })
        st.plotly_chart(dark_fig(fig, "LTV Segment Distribution"), use_container_width=True)


# ===========================================================================
# ── PAGE 4: Deep Learning Insights
# ===========================================================================

elif page == "🧠 Deep Learning Insights":
    st.markdown("## 🧠 Deep Learning — Next Category Predictor")

    dl_res = load_dl_resources()
    le     = dl_res["label_encoder"]
    model  = dl_res["model"]
    device = dl_res["device"]

    if le is None or model is None:
        st.error(
            "Deep learning artifacts not found. "
            "Ensure data/category_mlp (1).pt and models/label_encoder (1).pkl exist."
        )
        st.stop()

    categories = list(le.classes_)
    st.markdown("### 🔮 Predict Next Purchase Category")
    st.caption("Select the last 5 product categories this customer purchased.")

    def safe_index(lst, i):
        return min(i, len(lst) - 1)

    cols = st.columns(5)
    selections = []
    for i, col in enumerate(cols):
        with col:
            selections.append(
                st.selectbox(f"Purchase {i+1}", categories, index=safe_index(categories, i),
                             key=f"dl_cat_{i}")
            )

    if st.button("🔮 Predict Next Category"):
        results = predict_next_category(model, le, selections, device, top_k=3)
        if not results:
            st.warning("Prediction failed — check model weights file.")
        else:
            cat_labels, cat_probs = zip(*results)
            fig = go.Figure(go.Bar(
                x=list(cat_probs), y=list(cat_labels), orientation="h",
                marker_color=["#00D4FF", "#7B2FBE", "#00FF88"],
                text=[f"{p*100:.1f}%" for p in cat_probs], textposition="outside",
            ))
            fig.update_layout(xaxis_title="Probability", yaxis_title="Category")
            st.plotly_chart(dark_fig(fig, "Top 3 Predicted Next Categories"),
                            use_container_width=True)
            for cat, prob in results:
                st.markdown(f"- **{cat}** — {prob*100:.1f}% probability")

    st.markdown("---")
    st.markdown("### Model Architecture (CategoryMLP)")
    st.code(
        "Input: 5 category indices\n"
        "  → Embedding(num_categories, 32) × 5 → Flatten  [160 dims]\n"
        "  → Linear(256) → BatchNorm1d → ReLU → Dropout(0.3)\n"
        "  → Linear(128) → BatchNorm1d → ReLU → Dropout(0.3)\n"
        "  → Linear(64)  → ReLU\n"
        "  → Linear(num_categories) → Softmax",
        language="text",
    )

    st.markdown("### Training Summary (Notebook 3)")
    mc1, mc2, mc3 = st.columns(3)
    with mc1: st.metric("Epochs Trained", "30 (early stopping)")
    with mc2: st.metric("Top-1 Accuracy",  "see NB3 output")
    with mc3: st.metric("Top-3 Accuracy",  "see NB3 output")

    plots_dir = os.path.join(BASE_DIR, "plots")
    for plot_name, label in [
        ("training_validation_loss (1).png",     "Training vs Validation Loss"),
        ("training_validation_accuracy (1).png", "Training vs Validation Accuracy"),
    ]:
        plot_path = os.path.join(plots_dir, plot_name)
        if os.path.exists(plot_path):
            st.markdown(f"#### {label}")
            st.image(plot_path, use_container_width=True)


# ===========================================================================
# ── PAGE 5: AI Chatbot
# ===========================================================================

elif page == "💬 AI Chatbot":
    st.markdown("## 💬 CustIntel AI BI Assistant")
    # FIX 14: Groq — was Gemini
    st.caption(f"Powered by Groq · {GROQ_MODEL}")

    default_key = os.environ.get("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key", type="password", value=default_key,
        help="Get a free key at https://console.groq.com — used only in this session.",
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    chatbot = get_chatbot(api_key) if api_key else None

    if chatbot is None:
        st.warning(
            "Enter a valid Groq API key to start chatting. "
            "Get one free at https://console.groq.com"
        )
    else:
        # Suggested questions
        st.markdown("#### Suggested Questions")
        suggestions = [
            "Which states have the highest churn rate?",
            "What is the average revenue per customer?",
            "How many customers are at high risk of churning?",
            "What are the top complaint themes from reviews?",
        ]
        s_cols = st.columns(len(suggestions))
        for col, q in zip(s_cols, suggestions):
            if col.button(q, key=f"sug_{q[:10]}"):
                st.session_state["pending_message"] = q

        st.markdown("---")
        st.markdown("### Chat")

        # Render history
        chat_html = '<div class="custintel-chat-container">'
        for turn in st.session_state["chat_history"]:
            if turn["role"] == "user":
                chat_html += f'<div class="custintel-chat-bubble-user">{turn["content"]}</div>'
            else:
                chat_html += f'<div class="custintel-chat-bubble-bot">{turn["content"]}</div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

        user_message = st.chat_input("Ask CustIntel anything about your customer data…")

        # Handle suggested question click
        if st.session_state.get("pending_message"):
            user_message = st.session_state.pop("pending_message")

        if user_message:
            st.session_state["chat_history"].append({"role": "user", "content": user_message})
            with st.spinner("Thinking…"):
                reply = chatbot.chat(user_message)
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            # FIX 15: st.experimental_rerun() removed in Streamlit 1.35 → st.rerun()
            st.rerun()

        if st.button("🗑 Clear Chat"):
            st.session_state["chat_history"] = []
            if chatbot:
                chatbot.reset()
            st.rerun()


# ===========================================================================
# ── PAGE 6: Reviews & Sentiment
# ===========================================================================

elif page == "📝 Reviews & Sentiment":
    st.markdown("## 📝 Reviews & Sentiment Analysis")
    # FIX 16: note about Portuguese language
    st.info(
        "ℹ️ **Dataset Note:** Olist is a Brazilian marketplace — reviews are written in "
        "**Portuguese**. Star ratings and sentiment labels are shown as-is. "
        "The AI Summariser will analyse the text and respond **in English**."
    )

    rev_df = load_reviews(REVIEWS_SENTIMENT_PATH)
    if rev_df.empty:
        st.error("reviews_with_sentiment.csv not found. Run Notebook 4 first.")
        st.stop()

    # ── Sentiment KPIs ───────────────────────────────────────────────────────
    total = len(rev_df)
    pos   = int((rev_df["sentiment_label"] == "Positive").sum())
    neu   = int((rev_df["sentiment_label"] == "Neutral").sum())
    neg   = int((rev_df["sentiment_label"] == "Negative").sum())

    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("Total Reviews",  f"{total:,}")
    with m2: st.metric("😊 Positive",    f"{pos/total*100:.1f}%")
    with m3: st.metric("😐 Neutral",     f"{neu/total*100:.1f}%")
    with m4: st.metric("😠 Negative",    f"{neg/total*100:.1f}%")

    # Sentiment donut
    sent_df = rev_df["sentiment_label"].value_counts().reset_index()
    sent_df.columns = ["sentiment", "count"]
    fig = px.pie(sent_df, names="sentiment", values="count", hole=0.5,
                 color="sentiment",
                 color_discrete_map={"Positive":"#00FF88","Neutral":"#FFA500","Negative":"#FF4757"})
    st.plotly_chart(dark_fig(fig, "Sentiment Distribution"), use_container_width=True)

    # Theme bar (if key_theme column present)
    if "key_theme" in rev_df.columns:
        theme_counts = rev_df["key_theme"].value_counts().head(10).reset_index()
        theme_counts.columns = ["theme", "count"]
        fig_t = px.bar(theme_counts, x="count", y="theme", orientation="h",
                       color="count", color_continuous_scale="Blues",
                       labels={"theme": "Theme", "count": "Frequency"})
        st.plotly_chart(dark_fig(fig_t, "Top 10 Review Themes"), use_container_width=True)

    st.markdown("---")
    st.markdown("### Review Explorer")
    st.caption("Reviews are in Portuguese (Brazilian dataset).")

    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        sent_filter = st.selectbox("Filter by Sentiment", ["All","Positive","Neutral","Negative"])
    with col_filter2:
        score_filter = st.selectbox("Filter by Star Rating", ["All","1","2","3","4","5"])

    filtered = rev_df.copy()
    if sent_filter != "All":
        filtered = filtered[filtered["sentiment_label"] == sent_filter]
    if score_filter != "All" and "review_score" in filtered.columns:
        filtered = filtered[filtered["review_score"] == int(score_filter)]

    st.caption(f"Showing {min(len(filtered), 50)} of {len(filtered)} reviews.")
    for _, row in filtered.head(50).iterrows():
        s = row.get("sentiment_label", "Neutral")
        css = {"Positive":"custintel-sentiment-positive",
               "Neutral":"custintel-sentiment-neutral",
               "Negative":"custintel-sentiment-negative"}.get(s, "custintel-sentiment-neutral")
        score = int(row.get("review_score", 0))
        stars = "★" * score + "☆" * (5 - score)
        comment = str(row.get("review_comment_message", "")).strip() or "(no text)"
        theme   = row.get("key_theme", "N/A")
        st.markdown(
            f'<div class="custintel-review-card {css}">'
            f'<div class="custintel-review-stars">{stars}</div>'
            f'<div style="margin-top:6px;font-size:0.92rem">{comment}</div>'
            f'<div style="margin-top:6px;font-size:0.78rem;color:#8B9CC7">'
            f'Sentiment: <b>{s}</b> &nbsp;|&nbsp; Theme: <b>{theme}</b></div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── AI Review Summariser ─────────────────────────────────────────────────
    st.markdown("### 🤖 AI Review Summariser")
    # FIX 17: was GEMINI_API_KEY → GROQ_API_KEY
    st.caption(f"Powered by Groq · {GROQ_MODEL} · Summarises Portuguese reviews in English")

    default_key = os.environ.get("GROQ_API_KEY", "")
    sum_api_key = st.text_input(
        "Groq API Key", type="password", value=default_key, key="sum_key",
        help="Get a free key at https://console.groq.com"
    )

    # Detect category column
    cat_col = next(
        (c for c in ["product_category_name_english", "product_category", "category"]
         if c in rev_df.columns), None
    )
    if cat_col:
        cats = sorted(rev_df[cat_col].dropna().unique().tolist())
    else:
        cats = ["(all reviews)"]
    selected_cat = st.selectbox("Select Product Category", cats)

    if st.button("🔍 Analyse Reviews with AI"):
        if not sum_api_key:
            st.warning("Enter a Groq API key above.")
        else:
            if cat_col:
                cat_revs = rev_df[rev_df[cat_col] == selected_cat]["review_comment_message"].tolist()
            else:
                cat_revs = rev_df["review_comment_message"].tolist()
            cat_revs = [r for r in cat_revs if isinstance(r, str) and r.strip()]

            if not cat_revs:
                st.warning(f"No text reviews found for '{selected_cat}'.")
            else:
                with st.spinner(f"Analysing {min(len(cat_revs),80)} reviews with Groq…"):
                    summary = summarize_reviews_groq(selected_cat, cat_revs, sum_api_key)

                if summary is None:
                    st.error("Groq returned an invalid response. Try again.")
                else:
                    overall  = summary.get("overall_sentiment", "N/A")
                    score    = summary.get("sentiment_score",   "N/A")
                    praises  = summary.get("top_praise_themes",    [])
                    complaints = summary.get("top_complaint_themes", [])
                    exec_sum = summary.get("executive_summary",  "")
                    action   = summary.get("recommended_action", "")

                    st.markdown(f"**Overall Sentiment:** {overall} &nbsp; **Score:** {score}")
                    with st.expander("✅ Top Praise Themes"):
                        st.markdown("\n".join(f"- {p}" for p in praises) or "None identified.")
                    with st.expander("⚠️ Top Complaint Themes"):
                        st.markdown("\n".join(f"- {c}" for c in complaints) or "None identified.")
                    with st.expander("📋 Executive Summary"):
                        st.markdown(exec_sum or "No summary generated.")
                    with st.expander("💡 Recommended Action"):
                        st.markdown(action or "No recommendation provided.")

# END OF FILE: streamlit_app.py