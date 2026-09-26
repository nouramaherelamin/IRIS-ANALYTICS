from __future__ import annotations

import base64
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Machine-learning imports used by the live cross-validation and prediction
# sections. Keeping them at module level prevents NameError when the ML page
# is opened from the Home quick-access buttons.
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="IRIS ANALYTICS",
    page_icon="🪻",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent

# Resolve the project root from the app location instead of relying on the
# machine-specific folder used when the project was created.  This keeps the
# dashboard portable on Windows, macOS, Linux, Streamlit Cloud, and VS Code.
def find_project_root() -> Path:
    for candidate in (APP_DIR, *APP_DIR.parents):
        if (candidate / "data").is_dir() and (candidate / "models").is_dir():
            return candidate
    return APP_DIR.parent

ROOT = find_project_root()
DATA_DIR = ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
PROCESSED_DIR = DATA_DIR / "processed"
ASSETS = APP_DIR / "assets"

# -----------------------------------------------------------------------------
# Iris visual system — intentionally purple/lavender/white/gold only.
# -----------------------------------------------------------------------------
COLORS = {
    "deep": "#4B2E83",
    "dark": "#32145F",
    "violet": "#7651A8",
    "lavender": "#B9A0D9",
    "soft": "#EDE5F7",
    "very_light": "#F7F4FB",
    "bg": "#FAF9FC",
    "white": "#FFFFFF",
    "text": "#29233A",
    "muted": "#766F84",
    "border": "#E4DDEA",
    "gold": "#D9A928",
}

SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
SPECIES_LABELS = {
    "Iris-setosa": "Setosa",
    "Iris-versicolor": "Versicolor",
    "Iris-virginica": "Virginica",
}
SPECIES_COLORS = {
    "Iris-setosa": "#B89AD8",
    "Iris-versicolor": "#8E79B5",
    "Iris-virginica": "#56327F",
}
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
FEATURE_LABELS = {
    "SepalLengthCm": "Sepal Length",
    "SepalWidthCm": "Sepal Width",
    "PetalLengthCm": "Petal Length",
    "PetalWidthCm": "Petal Width",
}

# -----------------------------------------------------------------------------
# Load / cache
# -----------------------------------------------------------------------------
@st.cache_data

def load_data() -> pd.DataFrame:
    candidates = [
        CLEANED_DIR / "iris_cleaned.csv",
        DATA_DIR / "iris_cleaned.csv",
        APP_DIR / "data" / "iris_cleaned.csv",
        APP_DIR.parent / "data" / "iris_cleaned.csv",
        ROOT / "Iris.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)

    # Final portable fallback for common Phase folders.
    for base in [APP_DIR, APP_DIR.parent, APP_DIR.parent.parent, Path.cwd()]:
        if base.exists():
            matches = list(base.rglob("iris_cleaned.csv"))
            if matches:
                return pd.read_csv(matches[0])

    raise FileNotFoundError(
        "iris_cleaned.csv was not found. Put it under data/cleaned/iris_cleaned.csv "
        "or data/iris_cleaned.csv."
    )


@st.cache_data

def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / name)


@st.cache_data

def load_pca_scores() -> pd.DataFrame:
    path = PROCESSED_DIR / "pca_scores.csv"
    if not path.exists():
        path = DATA_DIR / "pca_scores.csv"
    return pd.read_csv(path)


@st.cache_data

def load_clusters() -> pd.DataFrame:
    path = PROCESSED_DIR / "cluster_assignments.csv"
    if not path.exists():
        path = DATA_DIR / "cluster_assignments.csv"
    return pd.read_csv(path)


@st.cache_resource

def load_model():
    with open(ROOT / "models" / "trained_model.pkl", "rb") as f:
        return pickle.load(f)


df = load_data()

# -----------------------------------------------------------------------------
# Guard against color-mapping fallback: px's color_discrete_map only works when
# the "Species" values match SPECIES_COLORS keys EXACTLY. If the CSV has a
# different casing/spelling (e.g. "setosa" instead of "Iris-setosa", or stray
# whitespace), Plotly silently ignores color_discrete_map and falls back to
# its own default qualitative palette — which is what produced the green
# Versicolor instead of the intended purple palette. Normalizing here makes
# every chart's species coloring deterministic and theme-safe.
# -----------------------------------------------------------------------------
def _normalize_species(value: str) -> str:
    key = str(value).strip().lower().replace("iris-", "").replace("iris_", "").replace(" ", "")
    mapping = {
        "setosa": "Iris-setosa",
        "versicolor": "Iris-versicolor",
        "virginica": "Iris-virginica",
    }
    return mapping.get(key, value)


if "Species" in df.columns:
    df["Species"] = df["Species"].map(_normalize_species)
    unmatched = sorted(set(df["Species"]) - set(SPECIES_ORDER))
    if unmatched:
        st.warning(
            "Species values not recognized (colors may fall back to defaults): "
            + ", ".join(unmatched)
        )

# -----------------------------------------------------------------------------
# Asset helpers
# -----------------------------------------------------------------------------
def asset_url(name: str) -> str:
    path = ASSETS / name
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


HERO = asset_url("hero_banner.png")
FLOWER_ICON = asset_url("section_flower.png")
LEAF_ICON = asset_url("section_leaf.png")
CHART_ICON = asset_url("section_chart.png")
SHARE_ICON = asset_url("section_share.png")
FLASK_ICON = asset_url("section_flask.png")
MEASURE_ICON = asset_url("measurement.png")
SETOSA = asset_url("setosa.png")
VERSICOLOR = asset_url("versicolor.png")
VIRGINICA = asset_url("virginica.png")

# -----------------------------------------------------------------------------
# Theme CSS
# -----------------------------------------------------------------------------
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&family=Caveat:wght@500;600&display=swap');

:root {{
  --deep: {COLORS['deep']};
  --dark: {COLORS['dark']};
  --violet: {COLORS['violet']};
  --lav: {COLORS['lavender']};
  --soft: {COLORS['soft']};
  --very-light: {COLORS['very_light']};
  --bg: {COLORS['bg']};
  --white: {COLORS['white']};
  --text: {COLORS['text']};
  --muted: {COLORS['muted']};
  --border: {COLORS['border']};
  --gold: {COLORS['gold']};
}}

html, body, [class*="css"] {{ font-family: Inter, sans-serif; }}
.stApp {{ background: var(--bg); color: var(--text); }}
.main .block-container {{ max-width: 1580px; padding: 20px 28px 44px; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
#MainMenu, footer {{ visibility: hidden; }}

/* Sidebar */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, var(--dark) 0%, #3D246E 58%, var(--deep) 100%);
  border-right: 1px solid rgba(255,255,255,.10);
}}
section[data-testid="stSidebar"] > div {{ padding: 18px 14px 14px; }}
.brand {{ text-align:center; padding: 8px 8px 20px; }}
.brand-flower {{ width: 66px; height: 66px; object-fit: contain; margin-bottom: 5px; filter: drop-shadow(0 7px 16px rgba(0,0,0,.16)); }}
.brand-name {{ font-family:'Playfair Display',serif; font-size:31px; line-height:.95; color:#fff; letter-spacing:.03em; }}
.brand-sub {{ color:#E9DDF7; font-size:10px; letter-spacing:.27em; margin-top:9px; }}
.nav-caption {{ color:#D9C9EE; font-size:9px; letter-spacing:.22em; font-weight:700; padding: 5px 12px 7px; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] > div {{ gap: 6px; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {{
  color:#F6F1FC !important; background:transparent; border-radius:14px; padding:9px 12px; margin:0;
  font-size:14px; font-weight:500; transition:.18s ease;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{ background:rgba(255,255,255,.10); }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
  background:linear-gradient(90deg, #B9A0D9, #9E7ACB); color:#fff !important; box-shadow:0 7px 20px rgba(0,0,0,.15);
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {{ color:inherit !important; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] input {{ display:none; }}
.sidebar-divider {{ height:1px; background:rgba(255,255,255,.16); margin:24px 10px 18px; }}
.dataset-title {{ color:#E9DDF7; font-size:9px; letter-spacing:.22em; font-weight:700; margin:0 10px 13px; }}
.dataset-item {{ display:flex; align-items:center; gap:9px; color:#fff; margin:10px 10px; }}
.dataset-item img {{ width:21px; height:21px; object-fit:contain; }}
.dataset-item strong {{ font-family:'Playfair Display',serif; font-size:17px; }}
.dataset-item span {{ color:#D7C9E8; font-size:11px; }}
.sidebar-note {{ margin:26px 10px 0; color:#C8B7DE; font-size:9px; line-height:1.6; letter-spacing:.05em; }}

/* Hero */
.hero {{
  height:255px; border-radius:20px; overflow:hidden; position:relative; margin-bottom:14px;
  background-image:url('{HERO}'); background-size:cover; background-position:center;
  border:1px solid var(--border); box-shadow:0 10px 30px rgba(75,46,131,.08);
}}
.hero::after {{
  content:""; position:absolute; inset:0; pointer-events:none;
  background:
    linear-gradient(90deg, rgba(250,249,252,.62) 0%, rgba(250,249,252,.28) 34%, rgba(250,249,252,0) 67%),
    linear-gradient(180deg, rgba(255,255,255,.10) 0%, rgba(255,255,255,0) 55%, rgba(255,255,255,.08) 100%);
}}
.hero-copy {{
  position:absolute; left:30px; top:52px; bottom:auto; z-index:2;
  color:var(--dark);
  padding:10px 18px 12px 0;
  max-width:590px;
  text-shadow:0 1px 2px rgba(255,255,255,.55);
}}
.hero-kicker {{
  font-size:11px; letter-spacing:.24em; font-weight:800; color:#4B2E83;
  margin-bottom:7px;
}}
.hero-title {{
  font-family:'Playfair Display',serif; font-size:44px; line-height:1.05;
  margin-top:0; color:#32145F; font-weight:700;
}}
.hero-sub {{
  font-size:14px; line-height:1.45; color:#40354F; margin-top:7px;
  font-weight:600;
}}

/* KPI */
.kpi {{ background:#fff; border:1px solid var(--border); border-radius:17px; min-height:84px; display:flex; align-items:center; overflow:hidden; box-shadow:0 6px 22px rgba(75,46,131,.055); }}
.kpi-icon {{ width:68px; align-self:stretch; display:flex; align-items:center; justify-content:center; background:var(--very-light); border-right:1px solid var(--border); }}
.kpi-icon img {{ width:35px; height:35px; object-fit:contain; }}
.kpi-body {{ padding:12px 8px 10px 14px; }}
.kpi-label {{ color:var(--muted); font-size:11px; font-weight:600; }}
.kpi-value {{ color:var(--dark); font-family:'Playfair Display',serif; font-size:27px; margin-top:2px; }}
.kpi-value span {{ color:var(--muted); font-family:Inter,sans-serif; font-size:10px; margin-left:4px; }}
.kpi-arrow {{ margin-left:auto; padding-right:15px; color:#A494B8; font-size:24px; }}

/* Cards */
.card {{ background:var(--white); border:1px solid var(--border); border-radius:18px; box-shadow:0 6px 22px rgba(75,46,131,.045); padding:12px 15px 10px; margin-bottom:14px; }}
.card-title {{ display:flex; align-items:center; gap:8px; color:var(--dark); font-family:'Playfair Display',serif; font-size:17px; font-weight:600; padding:2px 2px 7px; }}
.card-title img {{ width:24px; height:24px; object-fit:contain; }}
.section-kicker {{ color:var(--violet); font-size:9px; letter-spacing:.2em; font-weight:700; margin:16px 2px 2px; }}
.section-title {{ color:var(--dark); font-family:'Playfair Display',serif; font-size:29px; }}
.section-desc {{ color:var(--muted); font-size:12px; margin:3px 2px 11px; }}
.insight {{ background:linear-gradient(90deg,#F3ECF9,#FBF9FD); border:1px solid #E5D8EF; border-radius:14px; padding:12px 15px; color:#51485D; font-size:12px; margin-bottom:14px; }}
.insight strong {{ color:var(--deep); }}

/* Controls */
.stSelectbox label, .stMultiSelect label, .stNumberInput label, .stSlider label {{ color:var(--muted) !important; font-size:11px !important; font-weight:600 !important; }}
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input {{ background:#fff !important; border-color:var(--border) !important; border-radius:11px !important; }}
.stButton > button {{ border-radius:11px !important; font-weight:700 !important; }}
.stButton > button[kind="primary"] {{ background:var(--deep) !important; border-color:var(--deep) !important; color:#fff !important; }}
.stButton > button[kind="primary"]:hover {{ background:var(--dark) !important; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap:8px; background:transparent; border-bottom:1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ color:var(--muted); font-size:12px; padding:9px 15px; border-radius:10px 10px 0 0; }}
.stTabs [aria-selected="true"] {{ color:var(--deep) !important; font-weight:700; background:var(--soft); }}
.stTabs [data-baseweb="tab-highlight"] {{ background:var(--violet); }}

/* Tables */
.stDataFrame {{ border:1px solid var(--border); border-radius:12px; overflow:hidden; }}

/* REAL NAVIGATION BUTTONS */
section[data-testid="stSidebar"] .stButton > button {{
    width:100% !important; min-height:43px !important; margin:3px 0 !important;
    border-radius:13px !important; border:1px solid rgba(255,255,255,.10) !important;
    background:rgba(255,255,255,.035) !important; color:#F7F2FC !important;
    text-align:left !important; padding-left:15px !important; box-shadow:none !important;
}}
section[data-testid="stSidebar"] .stButton > button:hover {{
    background:rgba(185,160,217,.20) !important; border-color:rgba(255,255,255,.20) !important;
    transform:translateX(3px) !important;
}}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background:linear-gradient(100deg,#9B78C5,#7651A8) !important;
    border-color:#B9A0D9 !important; color:#FFFFFF !important;
    box-shadow:0 9px 22px rgba(0,0,0,.18) !important;
}}
.quick-nav-title {{ color:#8B7A9E; font-size:8px; letter-spacing:.24em; font-weight:800; margin:8px 2px 7px; }}
.quick-nav-title + div .stButton > button {{
    min-height:44px !important; border:1px solid #E4DDEA !important; background:#FFFFFF !important;
    color:#4B2E83 !important; box-shadow:0 6px 18px rgba(75,46,131,.06) !important;
}}
.quick-nav-title + div .stButton > button:hover {{
    background:#F7F4FB !important; border-color:#B9A0D9 !important; transform:translateY(-2px) !important;
}}

/* Species cards */
.species-card {{ background:#fff; border:1px solid var(--border); border-radius:16px; overflow:hidden; box-shadow:0 6px 18px rgba(75,46,131,.05); }}
.species-card img {{ width:100%; height:155px; object-fit:cover; display:block; }}
.species-body {{ padding:9px 11px 11px; text-align:center; }}
.species-name {{ font-family:'Playfair Display',serif; font-size:17px; color:var(--dark); }}
.species-desc {{ color:var(--muted); font-size:10px; margin-top:3px; line-height:1.4; }}

/* Horizontal flower gallery — third row */
.species-row-heading {{
  display:flex; align-items:baseline; justify-content:space-between;
  margin: 8px 2px 10px; padding: 0 2px;
}}
.species-row-heading span:first-child {{
  color:var(--dark); font-family:'Playfair Display',serif; font-size:19px; font-weight:600;
}}
.species-row-heading span:last-child {{
  color:var(--muted); font-size:10px; letter-spacing:.05em;
}}
.horizontal-species-card {{
  height:100%; margin-bottom:14px;
}}
.horizontal-species-card img {{
  width:100%; height:205px; object-fit:cover; display:block;
}}
.horizontal-species-card .species-body {{
  min-height:68px; display:flex; flex-direction:column; justify-content:center;
  padding:10px 12px 12px;
}}

/* Prediction */
.result {{ background:linear-gradient(135deg,#F7F1FC,#fff); border:1px solid var(--border); border-radius:18px; padding:22px; text-align:center; }}
.result img {{ width:115px; height:115px; object-fit:cover; border-radius:50%; border:3px solid #E3D4F0; }}
.result-label {{ color:var(--muted); font-size:10px; letter-spacing:.18em; margin-top:10px; }}
.result-name {{ color:var(--dark); font-family:'Playfair Display',serif; font-size:33px; margin-top:2px; }}
.prob {{ display:flex; justify-content:space-between; color:var(--muted); font-size:11px; margin-top:11px; }}
.track {{ height:7px; background:#EEE9F3; border-radius:99px; overflow:hidden; margin-top:4px; }}
.track span {{ display:block; height:100%; background:linear-gradient(90deg,var(--lav),var(--deep)); border-radius:99px; }}

/* Premium interaction layer */
.stApp .element-container {{ animation: irisReveal .45s ease both; }}
@keyframes irisReveal {{ from {{opacity:0; transform:translateY(8px)}} to {{opacity:1; transform:translateY(0)}} }}
.kpi, .card, .species-card {{ will-change: transform; }}
.kpi:hover, .species-card:hover {{ transform: translateY(-5px) scale(1.005); }}
.hero {{ animation: heroReveal .8s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes heroReveal {{ from {{opacity:0; transform:scale(.985) translateY(10px)}} to {{opacity:1; transform:scale(1) translateY(0)}} }}
.stButton > button {{ position:relative; overflow:hidden; }}
.stButton > button::after {{ content:""; position:absolute; inset:0; background:linear-gradient(110deg,transparent 20%,rgba(255,255,255,.24) 50%,transparent 80%); transform:translateX(-130%); transition:transform .55s ease; pointer-events:none; }}
.stButton > button:hover::after {{ transform:translateX(130%); }}


/* Strong, readable chart text and grid lines */
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text {{
  fill: #62586F !important;
  font-weight: 500 !important;
}}
.js-plotly-plot .plotly .gtitle,
.js-plotly-plot .plotly .xtitle,
.js-plotly-plot .plotly .ytitle {{
  fill: #4B2E83 !important;
}}

@media (max-width: 1100px) {{
  .main .block-container {{ padding:16px 18px 34px; }}
  .hero {{ height:220px; }}
}}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# Load the editable external theme as the final CSS layer.
# This guarantees that dashboard/theme.css is actually used.
THEME_FILE = APP_DIR / "theme.css"
if THEME_FILE.exists():
    st.markdown(
        f"<style>{THEME_FILE.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Reusable UI helpers
# -----------------------------------------------------------------------------
def card(title: str, icon: str | None = None):
    icon_html = f'<img src="{icon}">' if icon else ""
    st.markdown(f'<div class="card"><div class="card-title">{icon_html}<span>{title}</span></div>', unsafe_allow_html=True)


def close_card():
    st.markdown("</div>", unsafe_allow_html=True)


def section_heading(kicker: str, title: str, desc: str = ""):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>', unsafe_allow_html=True)
    if desc:
        st.markdown(f'<div class="section-desc">{desc}</div>', unsafe_allow_html=True)


def clean_fig(fig, height=310):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter", color="#4A4257", size=12),
        margin=dict(l=22, r=22, t=38, b=42),
        legend=dict(
            orientation="h",
            y=1.08,
            x=0,
            bgcolor="rgba(255,255,255,.88)",
            font=dict(color="#4B2E83", size=11),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#29233A", bordercolor="#B9A0D9"),
    )
    fig.update_xaxes(
        showgrid=False, showline=True, linecolor="#B9A0D9", linewidth=1.2,
        tickcolor="#B9A0D9", tickfont=dict(color="#62586F", size=11),
        title_font=dict(color="#4B2E83", size=12), zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="#D8CDE4", gridwidth=1,
        showline=True, linecolor="#B9A0D9", linewidth=1.1,
        tickcolor="#B9A0D9", tickfont=dict(color="#62586F", size=11),
        title_font=dict(color="#4B2E83", size=12), zeroline=False,
    )
    return fig


def species_scatter(data, x, y, height=320):
    fig = px.scatter(
        data, x=x, y=y, color="Species",
        category_orders={"Species": SPECIES_ORDER},
        color_discrete_map=SPECIES_COLORS,
        labels={x: FEATURE_LABELS.get(x, x) + " (cm)", y: FEATURE_LABELS.get(y, y) + " (cm)"},
        hover_data=["Id"],
    )
    fig.update_traces(marker=dict(size=8, opacity=.82, line=dict(width=.5, color="#fff")))
    return clean_fig(fig, height)


def species_box(data, feature, height=320):
    fig = px.box(
        data, x="Species", y=feature, color="Species", points="all",
        category_orders={"Species": SPECIES_ORDER}, color_discrete_map=SPECIES_COLORS,
        labels={feature: FEATURE_LABELS.get(feature, feature) + " (cm)", "Species": ""},
    )
    fig.update_traces(jitter=.25, pointpos=0, marker_size=4)
    return clean_fig(fig, height)


def correlation_fig(data):
    corr = data[FEATURES].corr()
    labels = [FEATURE_LABELS[x] for x in FEATURES]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
        colorscale=[[0,"#56327F"],[.5,"#F7F4FB"],[1,"#7651A8"]],
        text=np.round(corr.values, 2), texttemplate="%{text}",
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=330, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
        margin=dict(l=72, r=24, t=18, b=76),
        font=dict(family="Inter", color="#4A4257", size=12),
    )
    fig.update_xaxes(tickfont=dict(color="#5E536D", size=11),
                     title_font=dict(color="#4B2E83", size=12),
                     showline=True, linecolor="#B9A0D9", linewidth=1.1)
    fig.update_yaxes(tickfont=dict(color="#5E536D", size=11),
                     title_font=dict(color="#4B2E83", size=12),
                     showline=True, linecolor="#B9A0D9", linewidth=1.1)
    return fig


def logo_block():
    st.markdown(
        f'<div class="brand"><img class="brand-flower" src="{FLOWER_ICON}"><div class="brand-name">IRIS</div><div class="brand-sub">ANALYTICS</div></div>',
        unsafe_allow_html=True,
    )


def hero():
    st.markdown(
        f'''<div class="hero"><div class="hero-copy"><div class="hero-kicker">DATA SCIENCE&nbsp;&nbsp;|&nbsp;&nbsp;MACHINE LEARNING&nbsp;&nbsp;|&nbsp;&nbsp;EXPLORATION</div><div class="hero-title">IRIS ANALYTICS</div><div class="hero-sub">Exploring the Anatomy of Iris Species</div></div></div>''',
        unsafe_allow_html=True,
    )


def reset_prediction_inputs():
    """Reset prediction widgets safely before Streamlit instantiates them."""
    st.session_state["pred_sl"] = 5.8
    st.session_state["pred_sw"] = 3.0
    st.session_state["pred_pl"] = 4.2
    st.session_state["pred_pw"] = 1.3


# -----------------------------------------------------------------------------
# Sidebar — only four compact destinations.
# -----------------------------------------------------------------------------
with st.sidebar:
    logo_block()
    st.markdown('<div class="nav-caption">NAVIGATION</div>', unsafe_allow_html=True)
    nav_items = [
        ("Overview", "⌂"),
        ("Analysis", "✿"),
        ("Machine Learning", "▥"),
        ("Prediction", "✦"),
    ]
    page = st.session_state.get("page", "Overview")
    for nav_name, nav_icon in nav_items:
        active = nav_name == page
        if st.button(
            f"{nav_icon}  {nav_name}",
            key=f"nav_{nav_name.lower().replace(' ', '_')}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ) and nav_name != page:
            st.session_state["page"] = nav_name
            st.rerun()
    st.markdown('<div class="sidebar-divider"></div><div class="dataset-title">DATASET INFO</div>', unsafe_allow_html=True)
    for icon, value, label in [
        (BOOK_ICON := asset_url("samples_book.png"), len(df), "Samples"),
        (FLOWER_ICON, df["Species"].nunique(), "Species"),
        (DB_ICON := asset_url("features_database.png"), len(FEATURES), "Features"),
    ]:
        st.markdown(f'<div class="dataset-item"><img src="{icon}"><strong>{value}</strong><span>{label}</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-note">IRIS DATA ANALYTICS LAB<br>Scientific exploration • statistics • machine learning</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if page == "Overview":
    hero()

    st.markdown('<div class="quick-nav-title">QUICK ACCESS</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3, gap="medium")
    with b1:
        if st.button("✿  Open Analysis", key="quick_analysis", use_container_width=True, type="primary"):
            st.session_state["page"] = "Analysis"
            st.rerun()
    with b2:
        if st.button("▥  Compare Models", key="quick_ml", use_container_width=True):
            st.session_state["page"] = "Machine Learning"
            st.rerun()
    with b3:
        if st.button("✦  Try Prediction", key="quick_prediction", use_container_width=True):
            st.session_state["page"] = "Prediction"
            st.rerun()

    card("Interactive Species Explorer", FLOWER_ICON)
    e1, e2, e3 = st.columns([1, 1, 1.2])
    with e1:
        selected_species = st.multiselect("Species", SPECIES_ORDER, default=SPECIES_ORDER, format_func=lambda x: SPECIES_LABELS[x], key="overview_species")
    with e2:
        explorer_x = st.selectbox("X-axis", FEATURES, index=2, format_func=lambda x: FEATURE_LABELS[x], key="overview_x")
    with e3:
        explorer_y = st.selectbox("Y-axis", FEATURES, index=3, format_func=lambda x: FEATURE_LABELS[x], key="overview_y")
    explorer_df = df[df["Species"].isin(selected_species)]
    if explorer_df.empty:
        st.warning("Select at least one species.")
    else:
        st.plotly_chart(species_scatter(explorer_df, explorer_x, explorer_y, 380), use_container_width=True, config={"displayModeBar": False})
    close_card()

    kpi_data = [
        (FLOWER_ICON, "Total Samples", f"{len(df)}", "samples"),
        (LEAF_ICON, "Species", f"{df.Species.nunique()}", "classes"),
        (CHART_ICON, "Features", f"{len(FEATURES)}", "measurements"),
        (MEASURE_ICON, "Avg Petal Length", f"{df.PetalLengthCm.mean():.2f}", "cm"),
    ]
    cols = st.columns(4, gap="medium")
    for col, (icon, label, value, unit) in zip(cols, kpi_data):
        with col:
            st.markdown(f'<div class="kpi"><div class="kpi-icon"><img src="{icon}"></div><div class="kpi-body"><div class="kpi-label">{label}</div><div class="kpi-value">{value}<span>{unit}</span></div></div><div class="kpi-arrow">›</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.0, 1.18, 1.18], gap="medium")
    with c1:
        card("Species Distribution", FLOWER_ICON)
        counts = df.Species.value_counts().reindex(SPECIES_ORDER)
        fig = go.Figure(go.Pie(labels=[SPECIES_LABELS[s] for s in counts.index], values=counts.values, hole=.60, sort=False, marker=dict(colors=[SPECIES_COLORS[s] for s in SPECIES_ORDER], line=dict(color="#fff", width=2)), textinfo="percent", textfont=dict(size=12)))
        fig.update_layout(height=275, showlegend=True, legend=dict(orientation="v", x=.98, y=.5, font=dict(size=10)), paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=8,r=8,t=5,b=5), font=dict(family="Inter", color=COLORS["text"]))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        close_card()
    with c2:
        card("Sepal vs Petal Length", FLOWER_ICON)
        st.plotly_chart(species_scatter(df, "SepalLengthCm", "PetalLengthCm", 300), use_container_width=True, config={"displayModeBar": False})
        close_card()
    with c3:
        card("Feature Comparison", FLOWER_ICON)
        long = df.melt(id_vars="Species", value_vars=FEATURES, var_name="Feature", value_name="Measurement")
        long["Feature"] = long["Feature"].map(FEATURE_LABELS)
        fig = px.box(long, x="Feature", y="Measurement", color="Species", points=False, category_orders={"Species": SPECIES_ORDER}, color_discrete_map=SPECIES_COLORS)
        fig.update_layout(xaxis_title="", yaxis_title="Measurement (cm)")
        st.plotly_chart(clean_fig(fig, 300), use_container_width=True, config={"displayModeBar": False})
        close_card()

    # Wide analytical row: give the two charts the full width.
    # The flower cards move to their own horizontal row underneath.
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        card("Correlation Matrix", SHARE_ICON)
        st.plotly_chart(correlation_fig(df), use_container_width=True, config={"displayModeBar": False})
        close_card()

    with c2:
        card("Species Characteristics", LEAF_ICON)
        means = df.groupby("Species")[FEATURES].mean().reindex(SPECIES_ORDER).reset_index().melt(id_vars="Species")
        means["variable"] = means["variable"].map(FEATURE_LABELS)
        fig = px.bar(
            means,
            x="variable",
            y="value",
            color="Species",
            barmode="group",
            category_orders={"Species": SPECIES_ORDER},
            color_discrete_map=SPECIES_COLORS,
        )
        fig.update_layout(xaxis_title="", yaxis_title="Mean (cm)")
        st.plotly_chart(clean_fig(fig, 315), use_container_width=True, config={"displayModeBar": False})
        close_card()

    # Third row: all three Iris species cards displayed side-by-side.
    st.markdown('<div class="species-row-heading"><span>Iris Flower Species</span><span>Explore the three species</span></div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3, gap="large")
    species_cards = [
        (s1, SETOSA, "Setosa", "Small petals, distinctive profile"),
        (s2, VERSICOLOR, "Versicolor", "Intermediate measurements"),
        (s3, VIRGINICA, "Virginica", "Larger petal measurements"),
    ]
    for col, src, name, desc in species_cards:
        with col:
            st.markdown(
                f'<div class="species-card horizontal-species-card"><img src="{src}"><div class="species-body"><div class="species-name">{name}</div><div class="species-desc">{desc}</div></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="insight"><strong>Core analytical finding</strong> — Setosa is strongly separated in the feature space, while the main overlap boundary is between Versicolor and Virginica.</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Analysis — one compact section with tabs.
# -----------------------------------------------------------------------------
elif page == "Analysis":
    section_heading("ANALYSIS", "From exploration to evidence", "EDA, statistical testing, dimensionality reduction, and clustering live together here.")
    tabs = st.tabs(["EDA", "Statistics", "PCA", "Clustering"])

    with tabs[0]:
        c1, c2 = st.columns([1.15, 1], gap="medium")
        with c1:
            card("Feature Distribution", CHART_ICON)
            feature = st.selectbox("Measurement", FEATURES, format_func=lambda x: FEATURE_LABELS[x], key="eda_feature")
            fig = px.histogram(df, x=feature, color="Species", barmode="overlay", opacity=.68, color_discrete_map=SPECIES_COLORS, category_orders={"Species": SPECIES_ORDER}, labels={feature: FEATURE_LABELS[feature] + " (cm)"})
            st.plotly_chart(clean_fig(fig, 340), use_container_width=True, config={"displayModeBar": False})
            close_card()
        with c2:
            card("Species Comparison", FLOWER_ICON)
            st.plotly_chart(species_box(df, feature, 340), use_container_width=True, config={"displayModeBar": False})
            close_card()
        card("Relationships", SHARE_ICON)
        x = st.selectbox("X feature", FEATURES, index=2, format_func=lambda z: FEATURE_LABELS[z], key="eda_x")
        y = st.selectbox("Y feature", FEATURES, index=3, format_func=lambda z: FEATURE_LABELS[z], key="eda_y")
        st.plotly_chart(species_scatter(df, x, y, 360), use_container_width=True, config={"displayModeBar": False})
        close_card()

    with tabs[1]:
        anova = load_csv("anova_results.csv")
        ci = load_csv("confidence_intervals.csv")
        c1, c2 = st.columns([1.25, 1], gap="medium")
        with c1:
            card("One-Way ANOVA", FLASK_ICON)
            display = anova[[c for c in ["Feature", "F_Statistic", "P_Value", "Eta_Squared", "Omega_Squared"] if c in anova.columns]].copy()
            if "P_Value" in display:
                display["P_Value"] = display["P_Value"].map(lambda v: f"{v:.3e}")
            st.dataframe(display, use_container_width=True, hide_index=True, height=300)
            close_card()
        with c2:
            card("95% Confidence Intervals", MEASURE_ICON)
            st.dataframe(ci, use_container_width=True, hide_index=True, height=300)
            close_card()
        tukey = load_csv("tukey_results.csv") if (ROOT / "reports" / "tukey_results.csv").exists() else pd.DataFrame()
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            card("Tukey HSD", FLOWER_ICON)
            st.dataframe(tukey, use_container_width=True, hide_index=True, height=260)
            close_card()
        with c2:
            card("Variance / Assumptions", FLASK_ICON)
            variance_path = ROOT / "reports" / "variance_tests.csv"
            if variance_path.exists():
                st.dataframe(load_csv("variance_tests.csv"), use_container_width=True, hide_index=True, height=260)
            else:
                st.info("Variance-test report is not available in this Phase 7 package.")
            close_card()

    with tabs[2]:
        scores = load_pca_scores()
        ev = load_csv("pca_explained_variance.csv")
        loadings_path = ROOT / "reports" / "pca_loadings.csv"
        c1, c2 = st.columns([1.25, 1], gap="medium")
        with c1:
            card("PCA Species Projection", FLOWER_ICON)
            fig = px.scatter(scores, x="PC1", y="PC2", color="Species", category_orders={"Species": SPECIES_ORDER}, color_discrete_map=SPECIES_COLORS, hover_data=["Id"])
            fig.update_traces(marker=dict(size=8, opacity=.85))
            st.plotly_chart(clean_fig(fig, 355), use_container_width=True, config={"displayModeBar": False})
            close_card()
        with c2:
            card("Explained Variance", CHART_ICON)
            fig = px.bar(ev, x="Component", y="Explained_Variance_Ratio", text_auto=".1%", color_discrete_sequence=[COLORS["deep"]])
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Variance", xaxis_title="")
            st.plotly_chart(clean_fig(fig, 355), use_container_width=True, config={"displayModeBar": False})
            close_card()
        if loadings_path.exists():
            card("PC Loadings", MEASURE_ICON)
            st.dataframe(load_csv("pca_loadings.csv"), use_container_width=True, hide_index=True)
            close_card()

    with tabs[3]:
        clusters = load_clusters()
        c1, c2 = st.columns([1.2, 1], gap="medium")
        with c1:
            card("Cluster Visualization", FLOWER_ICON)
            if {"PC1", "PC2", "Cluster"}.issubset(clusters.columns):
                fig = px.scatter(clusters, x="PC1", y="PC2", color="Cluster", symbol="Species" if "Species" in clusters.columns else None)
                fig.update_traces(marker=dict(size=8))
                st.plotly_chart(clean_fig(fig, 360), use_container_width=True, config={"displayModeBar": False})
            else:
                st.dataframe(clusters, use_container_width=True, hide_index=True)
            close_card()
        with c2:
            card("Cluster Results", SHARE_ICON)
            st.dataframe(load_csv("clustering_results.csv"), use_container_width=True, hide_index=True, height=360)
            close_card()

# -----------------------------------------------------------------------------
# Machine Learning
# -----------------------------------------------------------------------------
elif page == "Machine Learning":
    section_heading(
        "MACHINE LEARNING",
        "Classification performance",
        "Leakage-safe comparison of the five requested classifiers."
    )

    # -------------------------------------------------------------------------
    # Live 5-fold cross-validation
    # -------------------------------------------------------------------------
    with st.expander("▶ Run live 5-fold cross-validation", expanded=True):
        model_options = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ]),
            "KNN": Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]),
            "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, random_state=42, n_jobs=-1
            ),
            "SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, random_state=42)),
            ]),
        }

        if st.button(
            "Evaluate All Models",
            type="primary",
            use_container_width=True,
            key="evaluate_all_models",
        ):
            from sklearn.model_selection import StratifiedKFold, cross_validate

            try:
                cv = StratifiedKFold(
                    n_splits=5,
                    shuffle=True,
                    random_state=42,
                )

                rows = []
                for name, model in model_options.items():
                    scores = cross_validate(
                        model,
                        df[FEATURES],
                        df["Species"],
                        cv=cv,
                        scoring={
                            "accuracy": "accuracy",
                            "precision": "precision_macro",
                            "recall": "recall_macro",
                            "f1": "f1_macro",
                        },
                        n_jobs=-1,
                        error_score="raise",
                    )

                    rows.append({
                        "Model": name,
                        "CV Accuracy": scores["test_accuracy"].mean(),
                        "Accuracy Std": scores["test_accuracy"].std(),
                        "CV Macro Precision": scores["test_precision"].mean(),
                        "CV Macro Recall": scores["test_recall"].mean(),
                        "CV Macro F1": scores["test_f1"].mean(),
                        "F1 Std": scores["test_f1"].std(),
                    })

                st.session_state["live_model_results"] = pd.DataFrame(rows)
                st.success("All five classifiers were evaluated successfully.")

            except Exception as exc:
                st.error(f"Model evaluation failed: {exc}")

        if "live_model_results" in st.session_state:
            live = st.session_state["live_model_results"]

            live_metric = st.selectbox(
                "Metric",
                [
                    "CV Accuracy",
                    "CV Macro Precision",
                    "CV Macro Recall",
                    "CV Macro F1",
                ],
                key="live_metric",
            )

            fig_live = px.bar(
                live,
                x="Model",
                y=live_metric,
                text_auto=".3f",
                color_discrete_sequence=[COLORS["deep"]],
            )
            fig_live.update_layout(
                xaxis_title="",
                yaxis_title=live_metric,
                yaxis_range=[0, 1.05],
            )

            st.plotly_chart(
                clean_fig(fig_live, 330),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.dataframe(live, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # Saved model-comparison report
    #
    # IMPORTANT:
    # The report uses Accuracy_Mean / Macro_F1_Mean, not CV_Accuracy_Mean.
    # The previous code fell back to the last column ("Tuning"), which contains
    # text/NaN values, so Plotly rendered an empty chart.
    # -------------------------------------------------------------------------
    model_df = load_csv("model_comparison.csv")

    metric_candidates = [
        "Accuracy_Mean",
        "CV_Accuracy_Mean",
        "Macro_F1_Mean",
        "CV_Macro_F1_Mean",
        "Accuracy",
        "Macro_F1",
    ]

    metric = next(
        (column for column in metric_candidates if column in model_df.columns),
        None,
    )

    if metric is None:
        numeric_columns = model_df.select_dtypes(include=np.number).columns.tolist()
        metric = numeric_columns[0] if numeric_columns else None

    c1, c2 = st.columns([1.25, 1], gap="medium")

    with c1:
        card("Cross-Validation Comparison", CHART_ICON)

        if metric is not None and "Model" in model_df.columns:
            chart_df = model_df[["Model", metric]].copy()
            chart_df[metric] = pd.to_numeric(
                chart_df[metric], errors="coerce"
            )
            chart_df = chart_df.dropna(subset=[metric])

            fig = px.bar(
                chart_df,
                x="Model",
                y=metric,
                text=metric,
                color_discrete_sequence=[COLORS["deep"]],
            )

            fig.update_traces(
                texttemplate="%{y:.3f}",
                textposition="outside",
                cliponaxis=False,
            )

            fig.update_layout(
                xaxis_title="",
                yaxis_title=metric.replace("_", " "),
                yaxis_tickformat=".2f",
                yaxis_range=[0, 1.08],
                margin=dict(l=45, r=25, t=28, b=85),
            )

            st.plotly_chart(
                clean_fig(fig, 360),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            st.caption(
                f"Displayed metric: {metric.replace('_', ' ')}"
            )
        else:
            st.warning(
                "No numeric model-performance metric was found in "
                "reports/model_comparison.csv."
            )

        close_card()

    with c2:
        card("Model Metrics", FLASK_ICON)
        st.dataframe(
            model_df,
            use_container_width=True,
            hide_index=True,
            height=360,
        )
        close_card()

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # Explainability — full-width row
    # -------------------------------------------------------------------------
    importance_path = ROOT / "reports" / "permutation_importance.csv"
    final_metrics_path = ROOT / "reports" / "final_test_metrics.csv"

    card("Explainability", MEASURE_ICON)

    if importance_path.exists():
        imp = load_csv("permutation_importance.csv").copy()

        feature_col = next(
            (x for x in ["Feature", "feature"] if x in imp.columns),
            imp.columns[0],
        )
        value_col = next(
            (x for x in ["Importance_Mean", "Mean_Importance", "importance_mean"] if x in imp.columns),
            imp.columns[-1],
        )

        imp[value_col] = pd.to_numeric(imp[value_col], errors="coerce")
        imp = imp.dropna(subset=[value_col])

        fig = px.bar(
            imp.sort_values(value_col),
            x=value_col,
            y=feature_col,
            orientation="h",
            text=value_col,
            color_discrete_sequence=[COLORS["violet"]],
        )

        fig.update_traces(
            texttemplate="%{x:.3f}",
            textposition="outside",
            cliponaxis=False,
        )

        fig.update_layout(
            xaxis_title="Permutation importance",
            yaxis_title="",
            height=430,
            margin=dict(l=95, r=60, t=25, b=50),
        )

        st.plotly_chart(
            clean_fig(fig, 430),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.info("Permutation-importance report is not available.")

    close_card()

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Final Evaluation — its own full-width row underneath Explainability
    # -------------------------------------------------------------------------
    card("Final Evaluation", SHARE_ICON)

    if final_metrics_path.exists():
        final_metrics = load_csv("final_test_metrics.csv").copy()

        if {"Metric", "Value"}.issubset(final_metrics.columns):
            final_metrics["Value"] = pd.to_numeric(
                final_metrics["Value"], errors="coerce"
            )

            metric_cols = st.columns(
                min(4, len(final_metrics)),
                gap="medium",
            )

            for col, (_, row) in zip(metric_cols, final_metrics.iterrows()):
                value = row["Value"]
                value_text = f"{value:.3f}" if pd.notna(value) else "—"
                with col:
                    st.markdown(
                        f"""
                        <div class="kpi" style="min-height:78px;">
                            <div class="kpi-body">
                                <div class="kpi-label">{row["Metric"]}</div>
                                <div class="kpi-value">{value_text}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        st.dataframe(
            final_metrics,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "Dedicated final-test metrics were not included in this Phase package. "
            "Showing a leakage-safe 5-fold out-of-fold evaluation of the saved classifier instead."
        )

        try:
            from sklearn.model_selection import StratifiedKFold, cross_val_predict
            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                confusion_matrix,
            )

            saved_model = load_model()
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            oof_pred = cross_val_predict(
                saved_model,
                df[FEATURES],
                df["Species"],
                cv=cv,
                n_jobs=-1,
            )

            oof_metrics = pd.DataFrame({
                "Metric": ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
                "Value": [
                    accuracy_score(df["Species"], oof_pred),
                    precision_score(df["Species"], oof_pred, average="macro", zero_division=0),
                    recall_score(df["Species"], oof_pred, average="macro", zero_division=0),
                    f1_score(df["Species"], oof_pred, average="macro", zero_division=0),
                ],
            })

            metric_cols = st.columns(4, gap="medium")
            for col, (_, row) in zip(metric_cols, oof_metrics.iterrows()):
                with col:
                    st.markdown(
                        f"""
                        <div class="kpi" style="min-height:78px;">
                            <div class="kpi-body">
                                <div class="kpi-label">{row["Metric"]}</div>
                                <div class="kpi-value">{row["Value"]:.3f}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            cm = confusion_matrix(df["Species"], oof_pred, labels=SPECIES_ORDER)

            cm_fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=[SPECIES_LABELS[x] for x in SPECIES_ORDER],
                    y=[SPECIES_LABELS[x] for x in SPECIES_ORDER],
                    colorscale=[[0, "#F7F4FB"], [1, "#7651A8"]],
                    text=cm,
                    texttemplate="%{text}",
                    hovertemplate=(
                        "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
                    ),
                )
            )
            cm_fig.update_layout(
                title="5-Fold Out-of-Fold Confusion Matrix",
                height=390,
                margin=dict(l=60, r=30, t=55, b=55),
            )

            e1, e2 = st.columns([1, 1], gap="large")
            with e1:
                st.dataframe(oof_metrics, use_container_width=True, hide_index=True)
            with e2:
                st.plotly_chart(
                    cm_fig,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

        except Exception as exc:
            st.warning(f"Out-of-fold evaluation could not be calculated: {exc}")

    close_card()

# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
elif page == "Prediction":
    section_heading("PREDICTION", "Predict Iris Species", "Enter four measurements. The saved model uses the four morphological features only.")
    model = load_model()
    c1, c2 = st.columns([.95, 1.25], gap="large")
    with c1:
        card("Specimen Measurements", MEASURE_ICON)
        sl = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, .1, key="pred_sl")
        sw = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, .1, key="pred_sw")
        pl = st.slider("Petal Length (cm)", 1.0, 7.0, 4.2, .1, key="pred_pl")
        pw = st.slider("Petal Width (cm)", .1, 2.6, 1.3, .1, key="pred_pw")
        predict = st.button("✦ Predict Species", type="primary", use_container_width=True)
        st.button("Reset measurements", use_container_width=True, on_click=reset_prediction_inputs)
        close_card()
    with c2:
        card("Prediction Result", FLOWER_ICON)
        if predict:
            X = pd.DataFrame([[sl, sw, pl, pw]], columns=FEATURES)
            pred = model.predict(X)[0]
            probs = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
            image_map = {"Iris-setosa": SETOSA, "Iris-versicolor": VERSICOLOR, "Iris-virginica": VIRGINICA}
            st.markdown(f'<div class="result"><img src="{image_map[pred]}"><div class="result-label">PREDICTED SPECIES</div><div class="result-name">{SPECIES_LABELS.get(pred, pred)}</div></div>', unsafe_allow_html=True)
            if probs is not None:
                for cls, probability in zip(model.classes_, probs):
                    st.markdown(f'<div class="prob"><span>{SPECIES_LABELS.get(cls, cls)}</span><strong>{probability:.1%}</strong></div><div class="track"><span style="width:{probability*100:.1f}%"></span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result"><div style="font-family:Playfair Display,serif;font-size:26px;color:#32145F">Ready to explore?</div><div style="color:#766F84;font-size:12px;margin-top:5px">Adjust the measurements and predict the species.</div></div>', unsafe_allow_html=True)
        close_card()