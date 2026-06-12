

# ════════════════════════════════════════════════════════════════════════════════
#                          IMPORTS & DEPENDENCIES
# ════════════════════════════════════════════════════════════════════════════════

# Standard library
import io
import time
import warnings
warnings.filterwarnings("ignore")

# Data manipulation & visualization
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Machine Learning (scikit-learn)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    silhouette_score,
)

# Optional: RDKit for molecular fingerprinting (chemistry features)
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    from rdkit.Chem import rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# Optional: ReportLab for PDF generation
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as rl_canvas
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ════════════════════════════════════════════════════════════════════════════════
#                          PAGE CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Drug Response Intelligence Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ════════════════════════════════════════════════════════════════════════════════
#                               THEME TOKENS
# ════════════════════════════════════════════════════════════════════════════════

THEME_PRIMARY = "#C084FC"
THEME_BG = "#09090B"
THEME_CARD = "#18181B"
THEME_TEXT = "#F4F4F5"
THEME_ACCENT = "#E879F9"
THEME_MUTED = "#A1A1AA"
THEME_BORDER = "rgba(192, 132, 252, 0.35)"
THEME_GRID = "rgba(244, 244, 245, 0.08)"
THEME_SHADOW = "0 14px 30px rgba(0, 0, 0, 0.35)"
THEME_GLASS = "rgba(24, 24, 27, 0.62)"
THEME_GLOW = "0 0 0 1px rgba(232, 121, 249, 0.18), 0 14px 32px rgba(12, 8, 18, 0.42)"
THEME_COLORWAY = [THEME_PRIMARY, THEME_ACCENT, "#A78BFA", "#F0ABFC", "#DDD6FE"]


# ════════════════════════════════════════════════════════════════════════════════
#                          CUSTOM CSS STYLING
# ════════════════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {{
    --primary: {THEME_PRIMARY};
    --bg: {THEME_BG};
    --card-bg: {THEME_CARD};
    --glass-bg: {THEME_GLASS};
    --text: {THEME_TEXT};
    --accent: {THEME_ACCENT};
    --muted: {THEME_MUTED};
    --border: {THEME_BORDER};
    --shadow: {THEME_SHADOW};
    --glow: {THEME_GLOW};
}}

html, body, [class*="css"] {{
    font-family: 'Outfit', sans-serif;
    color: var(--text);
}}
h1, h2, h3 {{
    font-family: 'Outfit', sans-serif;
    letter-spacing: -0.02em;
    color: var(--text);
}}
p, li, label, span {{ color: var(--text); }}

.stApp {{
    background:
        radial-gradient(circle at 15% -10%, rgba(232, 121, 249, 0.14), transparent 40%),
        radial-gradient(circle at 85% -25%, rgba(192, 132, 252, 0.14), transparent 45%),
        var(--bg);
}}
.main {{ background: transparent; }}
.block-container {{
    padding-top: 1.1rem;
    padding-bottom: 2.2rem;
    max-width: 100%;
}}

* {{ scrollbar-width: thin; scrollbar-color: rgba(232, 121, 249, 0.55) rgba(24, 24, 27, 0.75); }}
*::-webkit-scrollbar {{ width: 10px; height: 10px; }}
*::-webkit-scrollbar-track {{ background: rgba(24, 24, 27, 0.75); }}
*::-webkit-scrollbar-thumb {{
    background: linear-gradient(180deg, var(--primary), var(--accent));
    border-radius: 999px;
    border: 2px solid rgba(24, 24, 27, 0.9);
}}

[data-testid="stSidebar"] {{
    position: sticky;
    top: 0;
    height: 100vh;
}}

[data-testid="stSidebar"] {{
    background: var(--bg);
    border-right: 1px solid rgba(244, 244, 245, 0.08);
}}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
    color: var(--text);
}}
[data-testid="stSidebar"] [role="radiogroup"] > label {{
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 0.35rem 0.45rem;
    margin: 0.2rem 0;
    background: rgba(255, 255, 255, 0.01);
    transition: all 0.2s ease;
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {{
    border-color: rgba(232, 121, 249, 0.45);
    transform: translateX(2px);
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {{
    background: rgba(192, 132, 252, 0.14);
    border-color: rgba(232, 121, 249, 0.75);
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.22), 0 0 18px rgba(232, 121, 249, 0.25);
}}

.lux-header {{
    border: 1px solid rgba(244, 244, 245, 0.12);
    background:
        linear-gradient(120deg, rgba(192, 132, 252, 0.18), rgba(232, 121, 249, 0.08) 44%, rgba(24, 24, 27, 0.8));
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--glow);
    backdrop-filter: blur(14px) saturate(125%);
}}
.lux-kicker {{
    display: inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.45rem;
}}
.gradient-title {{
    background: linear-gradient(90deg, var(--primary), var(--accent));
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 18px rgba(232, 121, 249, 0.14));
}}
.lux-title {{
    margin: 0;
    font-size: clamp(1.35rem, 2.2vw, 2.05rem);
    font-weight: 650;
    letter-spacing: -0.02em;
}}
.lux-subtitle {{
    margin: 0.3rem 0 0;
    color: var(--muted);
    font-size: 0.95rem;
    letter-spacing: 0.02em;
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--glass-bg);
    border: 1px solid rgba(244, 244, 245, 0.1) !important;
    border-radius: 16px;
    box-shadow: var(--glow);
    backdrop-filter: blur(14px) saturate(120%);
    padding: 0.55rem 0.65rem;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    transform: translateY(-3px);
    border-color: rgba(232, 121, 249, 0.55) !important;
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.2), 0 24px 44px rgba(8, 6, 14, 0.52);
}}

[data-testid="stExpander"] {{
    background: rgba(255, 255, 255, 0.01);
    border: 1px solid rgba(244, 244, 245, 0.08);
    border-radius: 12px;
}}
[data-testid="stExpander"] details summary p {{
    color: var(--text);
    font-weight: 500;
}}

[data-testid="stFileUploaderDropzone"] {{
    border: 1px dashed rgba(232, 121, 249, 0.65);
    border-radius: 16px;
    background: rgba(232, 121, 249, 0.06);
    backdrop-filter: blur(12px);
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--accent);
    background: rgba(232, 121, 249, 0.1);
}}

div[data-testid="metric-container"] {{
    background: linear-gradient(160deg, rgba(24, 24, 27, 0.92), rgba(24, 24, 27, 0.75));
    border: 1px solid rgba(232, 121, 249, 0.3);
    border-radius: 14px;
    padding: 0.72rem 1rem;
    color: var(--text);
    box-shadow: inset 0 0 0 1px rgba(192, 132, 252, 0.08);
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}}
div[data-testid="metric-container"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.2), 0 10px 24px rgba(16, 11, 24, 0.46);
}}
div[data-testid="metric-container"] label {{
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: var(--text);
    font-size: 1.45rem;
    font-weight: 650;
}}

.stButton > button {{
    background: var(--primary);
    color: #141417;
    border: 1px solid rgba(232, 121, 249, 0.45);
    border-radius: 14px;
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 0.9rem;
    letter-spacing: 0.01em;
    padding: 0.55rem 1rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
}}
.stButton > button:hover {{
    background: var(--accent);
    transform: translateY(-2px);
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.26), 0 12px 24px rgba(232, 121, 249, 0.3);
}}

[data-testid="stDownloadButton"] button {{
    border-radius: 14px;
    border: 1px solid rgba(192, 132, 252, 0.42);
    background: rgba(192, 132, 252, 0.16);
    color: var(--text);
}}
[data-testid="stDownloadButton"] button:hover {{
    border-color: var(--accent);
    background: rgba(232, 121, 249, 0.24);
}}

.stTabs [data-baseweb="tab"] {{
    font-family: 'Outfit', sans-serif;
    font-size: 0.86rem;
    color: var(--muted);
    border: 1px solid transparent;
    border-radius: 999px;
    margin-right: 0.35rem;
    background: rgba(255, 255, 255, 0.01);
    transition: all 0.2s ease;
}}
.stTabs [data-baseweb="tab"]:hover {{
    border-color: rgba(232, 121, 249, 0.45);
}}
.stTabs [aria-selected="true"] {{
    color: var(--text) !important;
    background: rgba(192, 132, 252, 0.16) !important;
    border-color: rgba(232, 121, 249, 0.75) !important;
}}

[data-testid="stRadio"] [role="radiogroup"] {{
    gap: 0.4rem;
}}
[data-testid="stRadio"] [role="radiogroup"] > label {{
    border-radius: 999px;
    border: 1px solid rgba(244, 244, 245, 0.14);
    background: rgba(255, 255, 255, 0.02);
    padding: 0.3rem 0.7rem;
    transition: all 0.2s ease;
}}
[data-testid="stRadio"] [role="radiogroup"] > label:hover {{
    border-color: rgba(232, 121, 249, 0.5);
}}
[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {{
    border-color: rgba(232, 121, 249, 0.8);
    background: rgba(192, 132, 252, 0.16);
}}

[data-testid="stDataFrame"] {{
    border: 1px solid rgba(244, 244, 245, 0.08);
    border-radius: 14px;
    overflow: hidden;
}}
[data-testid="stDataFrame"] * {{ color: var(--text) !important; }}
[data-testid="stDataFrame"] [role="row"]:hover {{
    background: rgba(232, 121, 249, 0.08) !important;
}}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="base-input"] > div {{
    border-radius: 14px !important;
    background: rgba(255, 255, 255, 0.02) !important;
    border-color: rgba(244, 244, 245, 0.14) !important;
}}

.section-divider {{
    height: 1px;
    width: 100%;
    margin: 0.65rem 0 1rem;
    background: linear-gradient(90deg, transparent, rgba(232, 121, 249, 0.38), transparent);
}}

.workflow-strip {{
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin: 0.2rem 0 0.75rem;
}}
.workflow-step {{
    border-radius: 999px;
    padding: 0.34rem 0.7rem;
    font-size: 0.78rem;
    border: 1px solid rgba(244, 244, 245, 0.14);
    color: var(--muted);
    background: rgba(255, 255, 255, 0.02);
    transition: all 0.2s ease;
}}
.workflow-step.active {{
    color: var(--text);
    border-color: rgba(232, 121, 249, 0.7);
    background: rgba(232, 121, 249, 0.15);
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.25);
}}
.workflow-step.done {{
    color: #86efac;
    border-color: rgba(134, 239, 172, 0.55);
    background: rgba(34, 197, 94, 0.12);
}}

.status-row {{
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
    margin: 0.15rem 0 0.9rem;
}}
.status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    border-radius: 999px;
    padding: 0.22rem 0.62rem;
    font-size: 0.74rem;
    border: 1px solid rgba(244, 244, 245, 0.16);
}}
.status-badge.success {{
    color: #86efac;
    border-color: rgba(134, 239, 172, 0.5);
    background: rgba(34, 197, 94, 0.12);
}}
.status-badge.warning {{
    color: #facc15;
    border-color: rgba(250, 204, 21, 0.5);
    background: rgba(234, 179, 8, 0.12);
}}
.status-badge.active {{
    color: #f5d0fe;
    border-color: rgba(232, 121, 249, 0.65);
    background: rgba(232, 121, 249, 0.16);
}}

.fab {{
    position: fixed;
    right: 26px;
    bottom: 28px;
    width: 54px;
    height: 54px;
    border-radius: 999px;
    border: 1px solid rgba(232, 121, 249, 0.55);
    background: linear-gradient(145deg, rgba(192, 132, 252, 0.95), rgba(232, 121, 249, 0.95));
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.28), 0 16px 28px rgba(12, 8, 18, 0.55);
    color: #15151b;
    text-decoration: none;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    font-weight: 700;
    z-index: 999;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
.fab:hover {{
    transform: translateY(-3px);
    box-shadow: 0 0 0 1px rgba(232, 121, 249, 0.4), 0 18px 30px rgba(232, 121, 249, 0.35);
}}

.skeleton-wrap {{
    border-radius: 14px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(244, 244, 245, 0.08);
    padding: 0.85rem;
}}
.skeleton-line {{
    height: 12px;
    border-radius: 999px;
    margin: 0.55rem 0;
    background: linear-gradient(90deg, rgba(63, 63, 70, 0.6), rgba(232, 121, 249, 0.3), rgba(63, 63, 70, 0.6));
    background-size: 240% 100%;
    animation: shimmer 1.2s infinite linear;
}}
@keyframes shimmer {{
    from {{ background-position: 200% 0; }}
    to {{ background-position: -200% 0; }}
}}

[data-testid="stSpinner"] p {{ color: var(--muted); }}

.section-pill {{
    display: inline-block;
    background: linear-gradient(90deg, rgba(192, 132, 252, 0.2), rgba(232, 121, 249, 0.15));
    border: 1px solid rgba(232, 121, 249, 0.4);
    border-radius: 999px;
    padding: 0.3rem 0.88rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text);
    letter-spacing: 0.05em;
    margin-bottom: 0.8rem;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════════
#                          SESSION STATE INITIALIZATION
# ════════════════════════════════════════════════════════════════════════════════

def init_session_state(key: str, default_value):
    """Helper function to initialize session state variables safely."""
    if key not in st.session_state:
        st.session_state[key] = default_value


# Initialize all session state variables
init_session_state("df_raw", None)
init_session_state("df_clean", None)
init_session_state("X_scaled", None)
init_session_state("y", None)
init_session_state("feature_names", None)
init_session_state("target_col", None)
init_session_state("task_type", "Classification")
init_session_state("pca_components", None)
init_session_state("pca_model", None)
init_session_state("scaler", None)
init_session_state("trained_models", {})
init_session_state("predictions", {})


# ════════════════════════════════════════════════════════════════════════════════
#                          UTILITY FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def pill(label: str):
    """Display a styled section pill badge."""
    st.markdown(f'<div class="section-pill">{label}</div>', unsafe_allow_html=True)


def render_luxury_header():
    """Render top-level premium header area."""
    st.markdown(
        """
        <div id="top-anchor"></div>
        <div class="lux-header">
            <span class="lux-kicker">Precision Intelligence</span>
            <h1 class="lux-title gradient-title">🧬 Drug Response Intelligence Platform</h1>
            <p class="lux-subtitle">AI-powered precision medicine insights</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_heading(title: str):
    """Render a gradient-style page title."""
    st.markdown(f'<h2 class="gradient-title" style="margin:0 0 0.25rem;">{title}</h2>', unsafe_allow_html=True)


def render_section_divider():
    """Render a subtle luminous divider."""
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


def render_fab():
    """Render floating action button to jump to top."""
    st.markdown('<a class="fab" href="#top-anchor" title="Back to top">⚡</a>', unsafe_allow_html=True)


def render_skeleton(lines: int = 4, target=None):
    """Render shimmer skeleton lines for loading states."""
    bars = "".join([f'<div class="skeleton-line" style="width:{92 - (i % 3) * 17}%;"></div>' for i in range(lines)])
    html = f'<div class="skeleton-wrap">{bars}</div>'
    if target is None:
        st.markdown(html, unsafe_allow_html=True)
    else:
        target.markdown(html, unsafe_allow_html=True)


def render_kpi_overview():
    """Render top KPI strip with luxury cards."""
    sample_count = 0
    feature_count = 0
    if st.session_state.df_clean is not None:
        sample_count = int(st.session_state.df_clean.shape[0])
        feature_count = int(st.session_state.df_clean.shape[1])
    elif st.session_state.df_raw is not None:
        sample_count = int(st.session_state.df_raw.shape[0])
        feature_count = int(st.session_state.df_raw.shape[1])

    model_count = len(st.session_state.trained_models)

    c1, c2, c3 = st.columns(3)
    c1.metric("📊 Samples", f"{sample_count:,}")
    c2.metric("⚡ Features", f"{feature_count:,}")
    c3.metric("💊 Models", f"{model_count}")


def render_status_badges(current_page: str):
    """Render compact status badges (success/warning/active)."""
    data_ready = st.session_state.df_raw is not None
    model_ready = len(st.session_state.trained_models) > 0

    badges = [
        ("Data Ready" if data_ready else "Data Pending", "success" if data_ready else "warning"),
        ("Model Ready" if model_ready else "Model Pending", "success" if model_ready else "warning"),
        ("PDF Ready" if REPORTLAB_AVAILABLE else "PDF Disabled", "active" if REPORTLAB_AVAILABLE else "warning"),
        (f"{current_page}", "active"),
    ]

    html = '<div class="status-row">'
    for label, klass in badges:
        html += f'<span class="status-badge {klass}">{label}</span>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_workflow_indicator():
    """Render step-by-step workflow tracker."""
    step1_done = st.session_state.df_clean is not None
    step2_done = len(st.session_state.trained_models) > 0
    step3_done = step1_done and step2_done

    step1_cls = "done" if step1_done else "active"
    step2_cls = "done" if step2_done else ("active" if step1_done else "")
    step3_cls = "done" if step3_done else ("active" if step2_done else "")

    st.markdown(
        f"""
        <div class="workflow-strip">
            <span class="workflow-step {step1_cls}">Step 1: Data</span>
            <span class="workflow-step {step2_cls}">Step 2: Model</span>
            <span class="workflow-step {step3_cls}">Step 3: Analytics</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if hasattr(st, "dialog"):
    @st.dialog("Platform Workflow Guide")
    def open_workflow_modal():
        st.markdown("### End-to-End Flow")
        st.markdown("1. Data Center: Upload and preprocess data.")
        st.markdown("2. Model Arena: Train and evaluate models.")
        st.markdown("3. Analytics Suite: Inspect diagnostics and insights.")
        st.markdown("4. Export Center: Download artifacts and PDF report.")
        st.info("Tip: Complete steps in sequence for the smoothest workflow.")
else:
    def open_workflow_modal():
        st.info("Workflow guide modal is unavailable in this Streamlit version.")


def style_chart(fig: go.Figure, height: int | None = None):
    """Apply a unified premium chart style across all Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=THEME_TEXT, family="Outfit"),
        colorway=THEME_COLORWAY,
        legend=dict(
            bgcolor="rgba(24, 24, 27, 0.7)",
            bordercolor=THEME_BORDER,
            borderwidth=1,
            font=dict(color=THEME_TEXT),
        ),
        hoverlabel=dict(
            bgcolor=THEME_CARD,
            bordercolor=THEME_ACCENT,
            font=dict(color=THEME_TEXT),
        ),
        margin=dict(l=8, r=8, t=42, b=8),
    )

    if height is not None:
        fig.update_layout(height=height)

    fig.update_xaxes(
        showgrid=False,
        gridcolor="rgba(244, 244, 245, 0.04)",
        zeroline=False,
        linecolor="rgba(244, 244, 245, 0.18)",
        tickfont=dict(color=THEME_MUTED),
    )
    fig.update_yaxes(
        showgrid=False,
        gridcolor="rgba(244, 244, 245, 0.04)",
        zeroline=False,
        linecolor="rgba(244, 244, 245, 0.18)",
        tickfont=dict(color=THEME_MUTED),
    )

    if "scene" in fig.layout:
        fig.update_layout(
            scene=dict(
                bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor=THEME_GRID, backgroundcolor="rgba(0,0,0,0)"),
                yaxis=dict(gridcolor=THEME_GRID, backgroundcolor="rgba(0,0,0,0)"),
                zaxis=dict(gridcolor=THEME_GRID, backgroundcolor="rgba(0,0,0,0)"),
            )
        )

    return fig


def smiles_to_fingerprint(smiles_series: pd.Series, radius: int = 2, n_bits: int = 128) -> pd.DataFrame:
    """
    Convert a SMILES column to Morgan fingerprint columns using RDKit.
    
    Args:
        smiles_series (pd.Series): Column containing SMILES strings
        radius (int): Radius for Morgan fingerprint (default: 2)
        n_bits (int): Number of bits in fingerprint (default: 128)
    
    Returns:
        pd.DataFrame: DataFrame with fingerprint columns (fp_0, fp_1, ..., fp_127)
    """
    rows = []
    for smi in smiles_series:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                rows.append(list(fp))
            else:
                rows.append([0] * n_bits)
        except Exception:
            rows.append([0] * n_bits)
    
    cols = [f"fp_{i}" for i in range(n_bits)]
    return pd.DataFrame(rows, columns=cols, index=smiles_series.index)


def generate_demo_dataset(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic drug-response dataset for demonstration.
    
    Args:
        n (int): Number of samples (default: 300)
        seed (int): Random seed for reproducibility (default: 42)
    
    Returns:
        pd.DataFrame: Synthetic dataset with molecular properties and response labels
    """
    rng = np.random.default_rng(seed)
    
    # List of realistic drug name prefixes and suffixes (pharmaceutical naming convention)
    drug_prefixes = ["Apo", "Dex", "Flu", "Iso", "Lum", "Meth", "Phen", "Pro", "Taxi", "Vin", 
                     "Cef", "Ceph", "Chlor", "Tri", "Levo", "Dextro", "Para", "Meta", "Ortho"]
    drug_suffixes = ["idine", "azole", "olol", "ine", "amine", "anole", "ophen", "azine", 
                     "eptide", "sterol", "mycin", "cycline", "cillin", "sartan", "pril"]
    
    # Generate drug names
    drug_names = []
    for i in range(n):
        prefix = rng.choice(drug_prefixes)
        suffix = rng.choice(drug_suffixes)
        drug_names.append(f"{prefix}{suffix}_{i+1:03d}")
    
    # Generate molecular property features
    df = pd.DataFrame({
        "Drug_Name": drug_names,
        "molecular_weight": rng.uniform(100, 900, n),
        "logP": rng.uniform(-3, 7, n),
        "h_bond_donors": rng.integers(0, 8, n).astype(float),
        "h_bond_acceptors": rng.integers(0, 12, n).astype(float),
        "tpsa": rng.uniform(0, 200, n),
        "rotatable_bonds": rng.integers(0, 15, n).astype(float),
        "aromatic_rings": rng.integers(0, 6, n).astype(float),
        **{f"gene_expr_{i}": rng.normal(0, 1, n) for i in range(1, 21)},
    })
    
    # Generate synthetic IC50 values (drug efficacy)
    noise = rng.normal(0, 0.5, n)
    df["IC50"] = (
        0.003 * df["molecular_weight"]
        - 0.4 * df["logP"]
        + 0.2 * df["h_bond_donors"]
        + df["gene_expr_1"]
        - 0.5 * df["gene_expr_2"]
        + noise
    )
    
    # Generate binary classification target
    df["response"] = (df["IC50"] > df["IC50"].median()).map({
        True: "Resistant",
        False: "Sensitive"
    })
    
    return df


# ════════════════════════════════════════════════════════════════════════════════
#                          SIDEBAR NAVIGATION
# ════════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🧬 DrugML")
    st.markdown("*Drug Response Prediction Platform*")
    st.divider()

    # Page navigation selector
    page = st.radio(
        "Navigate to page",
        [
            "🗂️ Data Center",
            "🔬 Exploratory Lab",
            "🤖 Model Arena",
            "📊 Analytics Suite",
            "📦 Export Center"
        ],
        label_visibility="collapsed",
    )
    
    # Optional library warnings
    if not REPORTLAB_AVAILABLE:
        st.divider()
        st.caption("📄 ReportLab not found — PDF export disabled.")


render_luxury_header()
render_kpi_overview()
render_status_badges(page)

wf_col, guide_col = st.columns([5, 1])
with wf_col:
    render_workflow_indicator()
with guide_col:
    st.markdown("<div style='height: 0.1rem;'></div>", unsafe_allow_html=True)
    if st.button("ℹ️ Workflow", key="workflow_modal_btn", width='stretch'):
        open_workflow_modal()

render_fab()
render_section_divider()


# ════════════════════════════════════════════════════════════════════════════════
#                    PAGE 1: DATA CENTER (Upload & Preprocessing)
# ════════════════════════════════════════════════════════════════════════════════

if page == "🗂️ Data Center":
    render_page_heading("🗂️ Data Center")
    pill("UPLOAD · INSPECT · PREPROCESS")
    render_section_divider()

    with st.container(border=True):
        st.subheader("📥 Data Intake")
        col_upload, col_demo = st.columns([3, 1])

        with col_upload:
            uploaded = st.file_uploader(
                "Upload CSV dataset",
                type=["csv"],
                help="Drag and drop your dataset for preprocessing and model training.",
            )

        with col_demo:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("⚗️ Load Demo Dataset", width='stretch'):
                st.session_state.df_raw = generate_demo_dataset()
                st.success("✅ Demo dataset loaded (300 samples, 26 features).")

    # Load data from upload or use existing
    if uploaded:
        st.session_state.df_raw = pd.read_csv(uploaded)
        st.success(f"✅ Loaded: {uploaded.name} ({st.session_state.df_raw.shape[0]} rows × {st.session_state.df_raw.shape[1]} cols)")

    df = st.session_state.df_raw
    if df is None:
        with st.container(border=True):
            st.subheader("Awaiting Dataset")
            render_skeleton(lines=5)
            st.info("📥 Upload a CSV or click **Load Demo Dataset** to begin.")
        st.stop()

    with st.container(border=True):
        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(50), width='stretch')

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{df.shape[0]:,}")
        c2.metric("Columns", f"{df.shape[1]:,}")
        c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

    with st.container(border=True):
        st.subheader("⚙️ Configuration & Preprocessing")

        all_cols = df.columns.tolist()
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            default_target = all_cols.index("IC50") if "IC50" in all_cols else 0
            target_col = st.selectbox(
                "Target Column (y)",
                all_cols,
                index=default_target,
                help="Select the column to predict.",
            )

        with col_b:
            task_type = st.selectbox(
                "Task Type",
                ["Regression", "Classification"],
                help="Choose whether your target is continuous or categorical.",
            )

        with col_c:
            smiles_col = st.selectbox(
                "SMILES Column (optional)",
                ["None"] + all_cols,
                help="Select a SMILES column for molecular fingerprints when RDKit is available.",
            )

        # ═══════════════════════════════════════════════════════════════
        # AUTO-DETECT TASK TYPE BASED ON TARGET VARIABLE
        # ═══════════════════════════════════════════════════════════════
        y_raw = df[target_col].dropna().values
        unique_count = len(np.unique(y_raw))
        
        # Check if target is continuous or categorical
        # Safely check for decimals (only if numeric)
        try:
            y_numeric = pd.to_numeric(y_raw, errors='raise')
            has_decimals = np.any(np.mod(y_numeric, 1) != 0)
        except (ValueError, TypeError):
            # If conversion fails, it's likely categorical
            has_decimals = False
        
        is_continuous = unique_count > 10 or has_decimals  # More than 10 unique values or has decimals
        detected_task = "Regression" if is_continuous else "Classification"
        
        # Warn if user selection doesn't match detected type
        if task_type != detected_task:
            st.warning(f"""
            ⚠️ **Task Type Mismatch Detected!**
            
            - You selected: **{task_type}**
            - Your data appears to be: **{detected_task}**
            - Target column has {unique_count} unique values
            
            💡 **Suggestion:** Change task type to **{detected_task}** for accurate modeling.
            """)
            
            # Auto-correct if we're sure
            if detected_task == "Regression" and unique_count > 20:
                st.info("🔧 Auto-correcting to Regression mode...")
                task_type = "Regression"
        
        st.session_state.task_type = task_type
        st.session_state.target_col = target_col

        with st.expander("🧹 Preprocessing Controls", expanded=True):
            p1, p2, p3 = st.columns(3)

            with p1:
                fill_strategy = st.selectbox(
                    "Missing Value Strategy",
                    ["mean", "median", "drop rows"],
                    help="Strategy for handling missing numeric values.",
                )

            with p2:
                encode_cats = st.checkbox(
                    "Encode Categorical Features",
                    value=True,
                    help="Convert text columns to numeric using LabelEncoder.",
                )

            with p3:
                convert_smiles = st.checkbox(
                    "SMILES → Fingerprints",
                    value=RDKIT_AVAILABLE,
                    disabled=not RDKIT_AVAILABLE,
                    help="Convert SMILES strings to Morgan fingerprints.",
                )

        if st.button("▶ Run Preprocessing", type="primary", width='stretch'):
            with st.spinner("🔄 Preprocessing your data..."):
                df_c = df.copy()
                
                # Preserve drug names BEFORE any encoding/transformation
                drug_names_list = df_c["Drug_Name"].values.tolist() if "Drug_Name" in df_c.columns else [f"Compound_{i+1:03d}" for i in range(len(df_c))]

                if convert_smiles and smiles_col != "None" and RDKIT_AVAILABLE:
                    st.write("  ↳ Converting SMILES strings to Morgan fingerprints...")
                    fp_df = smiles_to_fingerprint(df_c[smiles_col])
                    df_c = pd.concat([df_c.drop(columns=[smiles_col]), fp_df], axis=1)

                if fill_strategy == "drop rows":
                    df_c.dropna(inplace=True)
                    # Also update drug_names_list when dropping rows
                    drug_names_list = [drug_names_list[i] for i in df_c.index]
                else:
                    for col in df_c.select_dtypes(include=np.number).columns:
                        if df_c[col].isna().any():
                            val = df_c[col].mean() if fill_strategy == "mean" else df_c[col].median()
                            df_c[col].fillna(val, inplace=True)

                # Encode categorical features (before target handling)
                if encode_cats:
                    for col in df_c.select_dtypes(include="object").columns:
                        if col != target_col and col != "Drug_Name":
                            df_c[col] = LabelEncoder().fit_transform(df_c[col].astype(str))

                # Handle NaN values in target column before processing
                if df_c[target_col].isna().any():
                    if fill_strategy == "drop rows":
                        df_c = df_c.dropna(subset=[target_col])
                    else:
                        # Fill target NaN values
                        if df_c[target_col].dtype not in [np.float64, np.int64, np.float32, np.int32, "object"]:
                            val = df_c[target_col].mean() if fill_strategy == "mean" else df_c[target_col].median()
                            df_c[target_col].fillna(val, inplace=True)
                        elif df_c[target_col].dtype == "object":
                            # For categorical target, fill with mode
                            df_c[target_col].fillna(df_c[target_col].mode()[0] if not df_c[target_col].mode().empty else "Unknown", inplace=True)
                        else:
                            val = df_c[target_col].mean() if fill_strategy == "mean" else df_c[target_col].median()
                            df_c[target_col].fillna(val, inplace=True)

                # Select all columns except target and Drug_Name as features
                # Include both numeric and encoded categorical columns, but exclude Drug_Name
                feature_cols = [c for c in df_c.columns if c != target_col and c != "Drug_Name"]
                
                # Extract X and y with explicit numpy conversion
                X = np.asarray(df_c[feature_cols].values)
                y_raw = np.asarray(df_c[target_col].values)

                # Check if target is categorical/object type and encode it
                label_encoder = None
                try:
                    # Try to convert to float - if it works, it's numeric
                    y_raw = np.array([float(x) for x in y_raw], dtype=np.float64)
                except (ValueError, TypeError):
                    # If conversion fails, it's categorical - encode it
                    label_encoder = LabelEncoder()
                    y_raw_str = np.asarray(y_raw, dtype=str)
                    y_raw = label_encoder.fit_transform(y_raw_str)
                    # Store class names for later use in predictions
                    st.session_state.class_names = label_encoder.classes_
                    st.session_state.label_encoder = label_encoder
                    # Ensure encoded values are float64
                    y_raw = np.array(y_raw, dtype=np.float64)

                # Ensure X is proper NumPy float64 array
                try:
                    X = np.asarray(X, dtype=np.float64)
                except (ValueError, TypeError):
                    # If direct conversion fails, try element-wise conversion
                    X_list = []
                    for row in X:
                        X_list.append([float(val) for val in row])
                    X = np.array(X_list, dtype=np.float64)

                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                st.session_state.df_clean = df_c
                st.session_state.X_scaled = X_scaled
                st.session_state.y = y_raw
                st.session_state.feature_names = feature_cols
                st.session_state.scaler = scaler
                
                # Store the actual drug names (before they were processed)
                st.session_state.drug_names = drug_names_list

                # ═══════════════════════════════════════════════════════════════
                # VALIDATE TASK TYPE MATCHES TARGET DATA
                # ═══════════════════════════════════════════════════════════════
                y_unique = len(np.unique(y_raw))
                is_continuous = y_unique > 10 or np.any(np.mod(y_raw, 1) != 0)
                selected_task = st.session_state.task_type
                
                if selected_task == "Classification" and is_continuous:
                    st.error("""
                    ❌ **TASK TYPE ERROR:**
                    
                    You selected **Classification** but your target has continuous values!
                    
                    - Target unique values: {} ({})
                    - Selected task: {}
                    
                    **Solution:** Go back and select **Regression** as the task type.
                    """.format(y_unique, "continuous" if is_continuous else "categorical", selected_task))
                    st.stop()
                
                elif selected_task == "Regression" and y_unique <= 5:
                    st.warning("""
                    ⚠️ **WARNING:**
                    
                    You selected **Regression** but your target looks categorical!
                    
                    - Target unique values: {} 
                    - Selected task: {}
                    
                    💡 Consider using **Classification** instead.
                    """.format(y_unique, selected_task))

            st.success(f"✅ Done! {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features ready for modeling.")

    if st.session_state.df_clean is not None:
        with st.container(border=True):
            st.subheader("📦 Cleaned Output")
            with st.expander("View Cleaned Dataset", expanded=False):
                st.dataframe(st.session_state.df_clean.head(30), width='stretch')

            csv_bytes = st.session_state.df_clean.to_csv(index=False).encode()
            st.download_button(
                "⬇ Download Cleaned CSV",
                csv_bytes,
                "cleaned_dataset.csv",
                "text/csv",
                width='stretch',
            )


# ════════════════════════════════════════════════════════════════════════════════
#               PAGE 2: EXPLORATORY LAB (PCA & Clustering)
# ════════════════════════════════════════════════════════════════════════════════

elif page == "🔬 Exploratory Lab":
    render_page_heading("🔬 Exploratory Lab")
    pill("PCA · CLUSTERING · DIMENSIONALITY REDUCTION")
    render_section_divider()

    if st.session_state.X_scaled is None:
        st.warning("⚠️ Run preprocessing first in **Data Center** to continue.")
        st.stop()

    X = np.asarray(st.session_state.X_scaled, dtype=np.float64)
    y = np.asarray(st.session_state.y, dtype=np.float64)

    with st.container(border=True):
        st.subheader("📐 Principal Component Analysis (PCA)")
        n_comp = st.slider(
            "Number of PCA Components",
            2,
            min(10, X.shape[1]),
            3,
            help="Select the number of principal components for dimensionality reduction",
        )

        if st.button("▶ Compute PCA", type="primary", width='stretch'):
            with st.spinner("Computing PCA..."):
                pca = PCA(n_components=n_comp)
                components = pca.fit_transform(X)
                st.session_state.pca_model = pca
                st.session_state.pca_components = components
            st.success("✅ PCA computed successfully!")

    pca_model = st.session_state.pca_model
    Z = st.session_state.pca_components

    if pca_model is None:
        st.info("Click **Compute PCA** to analyze variance in your data.")
        st.stop()

    with st.container(border=True):
        st.subheader("Explained Variance")
        ev = pca_model.explained_variance_ratio_

        fig_ev = go.Figure()
        fig_ev.add_trace(
            go.Bar(
                x=[f"PC{i+1}" for i in range(len(ev))],
                y=ev * 100,
                marker_color=THEME_PRIMARY,
                name="Individual",
                hovertemplate="<b>%{x}</b><br>Variance: %{y:.2f}%<extra></extra>",
            )
        )
        fig_ev.add_trace(
            go.Scatter(
                x=[f"PC{i+1}" for i in range(len(ev))],
                y=np.cumsum(ev) * 100,
                mode="lines+markers",
                line=dict(color=THEME_ACCENT, width=2.5),
                name="Cumulative",
                hovertemplate="<b>%{x}</b><br>Cumulative: %{y:.2f}%<extra></extra>",
            )
        )
        fig_ev.update_layout(yaxis_title="Variance Explained (%)", hovermode="x unified")
        style_chart(fig_ev, height=340)
        st.plotly_chart(fig_ev, width='stretch')

        tabs_pca = st.tabs(["2D Scatter", "3D Scatter"])

        target_labels = pd.Series(y, dtype=str).values
        pca_df = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Target": target_labels})
        if Z.shape[1] >= 3:
            pca_df["PC3"] = Z[:, 2]

        with tabs_pca[0]:
            fig2d = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color="Target",
                color_discrete_sequence=THEME_COLORWAY,
                title="PCA: 2D Projection",
            )
            style_chart(fig2d, height=440)
            st.plotly_chart(fig2d, width='stretch')

        with tabs_pca[1]:
            if Z.shape[1] >= 3:
                fig3d = px.scatter_3d(
                    pca_df,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color="Target",
                    color_discrete_sequence=THEME_COLORWAY,
                    title="PCA: 3D Projection",
                )
                style_chart(fig3d, height=500)
                st.plotly_chart(fig3d, width='stretch')
            else:
                st.info("ℹ️ Select ≥ 3 PCA components to enable 3D visualization.")

    with st.container(border=True):
        st.subheader("🔍 Clustering on PCA Components")

        clust_algo = st.selectbox(
            "Clustering Algorithm",
            ["K-Means", "DBSCAN"],
            help="Choose a clustering algorithm to group similar samples.",
        )

        if clust_algo == "K-Means":
            k = st.slider(
                "Number of Clusters (k)",
                2,
                10,
                3,
                help="Number of clusters to identify.",
            )
            if st.button("▶ Run K-Means", type="primary", width='stretch'):
                with st.spinner("Running K-Means clustering..."):
                    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
                    labels = km.fit_predict(Z)
                    sil = silhouette_score(Z, labels)
                    st.session_state.km_labels = labels
                    st.session_state.km_silhouette = sil
                    st.session_state.km_k = k
                st.success("✅ K-Means clustering completed!")

            # Display K-Means results if available
            if hasattr(st.session_state, 'km_labels'):
                c1, c2 = st.columns(2)
                c1.metric("Silhouette Score", f"{st.session_state.km_silhouette:.4f}")
                c2.metric("Number of Clusters", st.session_state.km_k)

                cluster_labels = pd.Series(st.session_state.km_labels, dtype=str).values
                km_df = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Cluster": cluster_labels})
                fig_km = px.scatter(
                    km_df,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    title=f"K-Means Clustering (k={st.session_state.km_k})",
                    color_discrete_sequence=THEME_COLORWAY,
                )
                style_chart(fig_km, height=420)
                st.plotly_chart(fig_km, width='stretch')

        else:
            c1, c2 = st.columns(2)
            eps = c1.slider(
                "Epsilon (ε)",
                0.1,
                5.0,
                0.5,
                0.1,
                help="Maximum distance between points in a cluster.",
            )
            min_samp = c2.slider(
                "Min Samples",
                2,
                20,
                5,
                help="Minimum number of points to form a cluster.",
            )

            if st.button("▶ Run DBSCAN", type="primary", width='stretch'):
                with st.spinner("Running DBSCAN clustering..."):
                    db = DBSCAN(eps=eps, min_samples=min_samp)
                    labels = db.fit_predict(Z)
                    n_clust = len(set(labels)) - (1 if -1 in labels else 0)
                    n_noise = (labels == -1).sum()
                    
                    st.session_state.db_labels = labels
                    st.session_state.db_eps = eps
                    st.session_state.db_min_samp = min_samp
                    st.session_state.db_n_clust = n_clust
                    st.session_state.db_n_noise = n_noise
                    
                    if n_clust > 1:
                        mask = labels != -1
                        st.session_state.db_silhouette = silhouette_score(Z[mask], labels[mask])
                st.success("✅ DBSCAN clustering completed!")

            # Display DBSCAN results if available
            if hasattr(st.session_state, 'db_labels'):
                c1, c2 = st.columns(2)
                c1.metric("Clusters Found", st.session_state.db_n_clust)
                c2.metric("Noise Points", st.session_state.db_n_noise)

                if hasattr(st.session_state, 'db_silhouette'):
                    st.metric("Silhouette Score (Excl. Noise)", f"{st.session_state.db_silhouette:.4f}")

                cluster_labels = pd.Series(st.session_state.db_labels, dtype=str).values
                db_df = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Cluster": cluster_labels})
                fig_db = px.scatter(
                    db_df,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    title="DBSCAN Clusters (-1 = Noise)",
                    color_discrete_sequence=THEME_COLORWAY,
                )
                style_chart(fig_db, height=420)
                st.plotly_chart(fig_db, width='stretch')


# ════════════════════════════════════════════════════════════════════════════════
#                  PAGE 3: MODEL ARENA (Training & Tuning)
# ════════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Model Arena":
    render_page_heading("🤖 Model Arena")
    pill("TRAIN · TUNE · PREDICT · COMPARE")
    render_section_divider()

    if st.session_state.X_scaled is None:
        st.warning("⚠️ Run preprocessing first in **Data Center** to continue.")
        st.stop()

    X = np.asarray(st.session_state.X_scaled, dtype=np.float64)
    y = np.asarray(st.session_state.y, dtype=np.float64)
    fnames = st.session_state.feature_names
    task = st.session_state.task_type
    drug_names = np.asarray(st.session_state.get("drug_names", [f"Compound_{i+1:03d}" for i in range(len(y))]))

    with st.container(border=True):
        st.subheader("Model Selection & Hyperparameters")

        test_size = st.slider(
            "Test Set Size (%)",
            10,
            40,
            20,
            help="Percentage of data to use for testing.",
        ) / 100
        
        # Use indices to preserve drug names
        indices = np.arange(len(X))
        X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
            X, y, indices, test_size=test_size, random_state=42
        )
        
        # Get test drug names
        test_drug_names = drug_names[idx_te]

        if task == "Regression":
            model_choice = "Linear Regression"
            st.info("Regression mode uses **Linear Regression**.")
        else:
            model_choice = st.radio(
                "Choose Model",
                ["Logistic Regression", "Support Vector Machine (SVM)", "Decision Tree"],
                horizontal=True,
                label_visibility="collapsed",
            )

        hp = {}
        with st.expander("⚙️ Hyperparameter Controls", expanded=True):
            if model_choice == "Linear Regression":
                hp["fit_intercept"] = st.checkbox(
                    "Fit Intercept",
                    value=True,
                    help="Whether to calculate the intercept for this model.",
                )
                hp["positive"] = st.checkbox(
                    "Force Positive Coefficients",
                    value=False,
                    help="When set to True, force all coefficients to be positive.",
                )
                st.info("💡 Linear Regression uses least squares fitting. No additional hyperparameters to tune.")

            elif model_choice == "Logistic Regression":
                hp["C"] = st.slider(
                    "Regularization C",
                    0.01,
                    10.0,
                    1.0,
                    help="Inverse of regularization strength (lower = stronger regularization).",
                )
                hp["max_iter"] = st.slider(
                    "Max Iterations",
                    100,
                    1000,
                    300,
                    help="Maximum number of iterations for solver convergence.",
                )

            elif model_choice == "Support Vector Machine (SVM)":
                hp["C"] = st.slider(
                    "C (Regularization)",
                    0.01,
                    20.0,
                    1.0,
                    help="Trade-off between margin and misclassification.",
                )
                hp["kernel"] = st.selectbox(
                    "Kernel Type",
                    ["rbf", "linear", "poly"],
                    help="Kernel function for non-linear transformation.",
                )

            elif model_choice == "Decision Tree":
                hp["max_depth"] = st.slider(
                    "Max Depth",
                    2,
                    20,
                    5,
                    help="Maximum depth of the tree.",
                )
                hp["min_samples_split"] = st.slider(
                    "Min Samples Split",
                    2,
                    20,
                    2,
                    help="Minimum samples required to split a node.",
                )

        if st.button("▶ Train Model", type="primary", width='stretch'):
            progress = st.progress(0, text="Initializing training pipeline...")
            stage = st.empty()
            skeleton_slot = st.empty()
            render_skeleton(lines=3, target=skeleton_slot)

            t0 = time.time()
            stage.info("Preparing model architecture...")
            progress.progress(15, text="Preparing model architecture...")
            time.sleep(0.12)

            if model_choice == "Linear Regression":
                model = LinearRegression(
                    fit_intercept=hp.get("fit_intercept", True),
                    positive=hp.get("positive", False)
                )
            elif model_choice == "Logistic Regression":
                model = LogisticRegression(C=hp["C"], max_iter=hp["max_iter"], random_state=42)
            elif model_choice == "Support Vector Machine (SVM)":
                model = SVC(C=hp["C"], kernel=hp["kernel"], probability=True, random_state=42)
            else:
                model = DecisionTreeClassifier(
                    max_depth=hp["max_depth"],
                    min_samples_split=hp["min_samples_split"],
                    random_state=42,
                )

            stage.info("Fitting model on training data...")
            progress.progress(45, text="Fitting model on training data...")
            model.fit(X_tr, y_tr)

            stage.info("Scoring and generating predictions...")
            progress.progress(78, text="Scoring and generating predictions...")
            y_pred = model.predict(X_te)

            elapsed = time.time() - t0

            st.session_state.trained_models[model_choice] = {
                "model": model,
                "y_pred": y_pred,
                "y_true": y_te,
                "X_tr": X_tr,
                "X_te": X_te,
                "test_drug_names": test_drug_names,
                "time": elapsed,
                "task": task,
                "hyperparams": hp,
            }
            st.session_state.predictions[model_choice] = y_pred

            progress.progress(100, text="Training completed")
            time.sleep(0.1)
            progress.empty()
            stage.empty()
            skeleton_slot.empty()
            st.success(f"✅ {model_choice} trained in {elapsed:.3f}s")

    if model_choice in st.session_state.trained_models:
        info = st.session_state.trained_models[model_choice]
        yp, yt = info["y_pred"], info["y_true"]

        with st.container(border=True):
            st.subheader("📈 Performance Snapshot")

            if task == "Regression":
                mse = mean_squared_error(yt, yp)
                rmse = np.sqrt(mse)
                r2 = r2_score(yt, yp)

                c1, c2, c3 = st.columns(3)
                c1.metric("MSE", f"{mse:.4f}")
                c2.metric("RMSE", f"{rmse:.4f}")
                c3.metric("R2", f"{r2:.4f}")

                fig_pred = px.scatter(
                    x=yt,
                    y=yp,
                    labels={"x": "Actual", "y": "Predicted"},
                    title="Predicted vs Actual Values",
                    trendline="ols",
                    color_discrete_sequence=[THEME_PRIMARY],
                )
                style_chart(fig_pred, height=380)
                st.plotly_chart(fig_pred, width='stretch')

                residuals = yt - yp
                fig_res = px.scatter(
                    x=yp,
                    y=residuals,
                    labels={"x": "Predicted", "y": "Residual"},
                    title="Residual Plot",
                    color_discrete_sequence=[THEME_ACCENT],
                )
                fig_res.add_hline(y=0, line_dash="dash", line_color=THEME_PRIMARY)
                style_chart(fig_res, height=360)
                st.plotly_chart(fig_res, width='stretch')

                # Sample-wise prediction trajectory
                pred_seq = pd.DataFrame(
                    {
                        "Sample": np.arange(len(yt)),
                        "Actual": np.asarray(yt),
                        "Predicted": np.asarray(yp),
                    }
                )
                fig_seq = go.Figure()
                fig_seq.add_trace(
                    go.Scatter(
                        x=pred_seq["Sample"],
                        y=pred_seq["Actual"],
                        mode="lines",
                        name="Actual",
                        line=dict(color=THEME_PRIMARY, width=2.2),
                    )
                )
                fig_seq.add_trace(
                    go.Scatter(
                        x=pred_seq["Sample"],
                        y=pred_seq["Predicted"],
                        mode="lines",
                        name="Predicted",
                        line=dict(color=THEME_ACCENT, width=2.2),
                    )
                )
                fig_seq.update_layout(title="Prediction Trend Across Test Samples")
                style_chart(fig_seq, height=350)
                st.plotly_chart(fig_seq, width='stretch')

            else:
                acc = accuracy_score(yt, yp)
                prec = precision_score(yt, yp, average="weighted", zero_division=0)
                rec = recall_score(yt, yp, average="weighted", zero_division=0)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{acc:.4f}")
                c2.metric("Precision", f"{prec:.4f}")
                c3.metric("Recall", f"{rec:.4f}")
                c4.metric("Train Time", f"{info['time']:.3f}s")

                st.markdown("### 🎯 Prediction Visualization")
                vis_tabs = st.tabs(["Distribution", "Confusion Matrix", "Confidence"])

                labels = pd.unique(
                    np.concatenate([
                        np.asarray(yt),
                        np.asarray(yp),
                    ])
                ).tolist()
                label_text = [str(l) for l in labels]

                with vis_tabs[0]:
                    actual_counts = pd.Series(np.asarray(yt).astype(str)).value_counts()
                    pred_counts = pd.Series(np.asarray(yp).astype(str)).value_counts()
                    classes = pd.Index(label_text)

                    fig_dist = go.Figure()
                    fig_dist.add_trace(
                        go.Bar(
                            x=classes,
                            y=actual_counts.reindex(classes, fill_value=0),
                            name="Actual",
                            marker_color=THEME_PRIMARY,
                        )
                    )
                    fig_dist.add_trace(
                        go.Bar(
                            x=classes,
                            y=pred_counts.reindex(classes, fill_value=0),
                            name="Predicted",
                            marker_color=THEME_ACCENT,
                        )
                    )
                    fig_dist.update_layout(
                        barmode="group",
                        title="Actual vs Predicted Class Distribution",
                        xaxis_title="Class",
                        yaxis_title="Count",
                    )
                    style_chart(fig_dist, height=360)
                    st.plotly_chart(fig_dist, width='stretch')

                with vis_tabs[1]:
                    cm_mat = confusion_matrix(yt, yp, labels=labels)
                    fig_cm = px.imshow(
                        cm_mat,
                        x=[f"Pred {l}" for l in label_text],
                        y=[f"True {l}" for l in label_text],
                        text_auto=True,
                        color_continuous_scale=[
                            [0.0, "#1E1B4B"],
                            [0.5, THEME_PRIMARY],
                            [1.0, THEME_ACCENT],
                        ],
                        title="Confusion Matrix",
                    )
                    style_chart(fig_cm, height=390)
                    st.plotly_chart(fig_cm, width='stretch')

                with vis_tabs[2]:
                    model_ref = info["model"]
                    if hasattr(model_ref, "predict_proba"):
                        try:
                            probs = model_ref.predict_proba(info["X_te"])
                            confidence = np.max(probs, axis=1)
                            outcome = np.where(np.asarray(yt) == np.asarray(yp), "Correct", "Incorrect")
                            conf_df = pd.DataFrame({"Confidence": confidence, "Outcome": outcome})

                            fig_conf = px.histogram(
                                conf_df,
                                x="Confidence",
                                color="Outcome",
                                nbins=20,
                                barmode="overlay",
                                opacity=0.8,
                                color_discrete_map={
                                    "Correct": THEME_PRIMARY,
                                    "Incorrect": THEME_ACCENT,
                                },
                                title="Prediction Confidence Distribution",
                            )
                            fig_conf.update_xaxes(range=[0, 1])
                            style_chart(fig_conf, height=350)
                            st.plotly_chart(fig_conf, width='stretch')
                        except Exception:
                            st.info("Confidence plot is unavailable for the current model output.")
                    else:
                        st.info("This model does not expose class probabilities for confidence visualization.")

    # ═══════════════════════════════════════════════════════════════════════════════
    # AUTO-DISPLAY: MODEL PREDICTIONS ON TEST DATA (WITHOUT CLICKING BUTTON)
    # ═══════════════════════════════════════════════════════════════════════════════
    
    with st.container(border=True):
        st.subheader("📋 Model Predictions Summary (Test Data)")
        
        if model_choice in st.session_state.trained_models:
            info = st.session_state.trained_models[model_choice]
            model = info["model"]
            yp = info["y_pred"]
            yt = info["y_true"]
            X_te = info["X_te"]
            
            if task == "Regression":
                # REGRESSION: Show IC50 predictions
                st.write("**Predicted IC50 Values (Test Set):**")
                
                pred_stats = {
                    "Min IC50": f"{np.min(yp):.4f}",
                    "Max IC50": f"{np.max(yp):.4f}",
                    "Mean IC50": f"{np.mean(yp):.4f}",
                    "Median IC50": f"{np.median(yp):.4f}",
                    "Std Dev": f"{np.std(yp):.4f}",
                }
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Minimum IC50", pred_stats["Min IC50"])
                with col2:
                    st.metric("Maximum IC50", pred_stats["Max IC50"])
                with col3:
                    st.metric("Mean IC50", pred_stats["Mean IC50"])
                
                # Show sample predictions vs actual
                st.divider()
                st.write("**Sample Predictions vs Actual Values:**")
                
                # Determine threshold using median of predicted values
                threshold = np.median(yp)
                
                # Get drug names from trained model info
                drug_names_test = info.get("test_drug_names", [f"Compound_{i+1:03d}" for i in range(len(yp))])
                
                # Create sample data with classification
                sample_list = []
                for i in range(min(10, len(yp))):
                    pred_val = float(yp[i])
                    actual_val = float(yt[i])
                    diff_val = abs(actual_val - pred_val)
                    
                    # Classify based on threshold
                    # Lower IC50 = Safe (drug works), Higher IC50 = Resistant (drug doesn't work)
                    pred_class = "🟢 Safe" if pred_val <= threshold else "🔴 Resistant"
                    
                    # Get actual drug name
                    drug_name = drug_names_test[i] if i < len(drug_names_test) else f"Compound_{i+1:03d}"
                    
                    sample_list.append({
                        "Drug Name": drug_name,
                        "Actual IC50": f"{actual_val:.4f}",
                        "Predicted IC50": f"{pred_val:.4f}",
                        "Resistant/Safe": pred_class,
                        "Difference": f"{diff_val:.4f}"
                    })
                
                sample_df = pd.DataFrame(sample_list)
                st.dataframe(sample_df, width='stretch', hide_index=True)
                
                # Show threshold explanation
                with st.expander("ℹ️ How Classification Works", expanded=False):
                    st.write(f"""
                    **Threshold Used:** {threshold:.4f} (Median IC50)
                    
                    - **🟢 Safe:** IC50 ≤ {threshold:.4f} (Drug is effective, low inhibition required)
                    - **🔴 Resistant:** IC50 > {threshold:.4f} (Drug is less effective, high inhibition required)
                    
                    **Interpretation:**
                    - Lower IC50 = Better drug efficacy ✓
                    - Higher IC50 = Drug resistance ✗
                    """)
                
            else:
                # CLASSIFICATION: Show predictions for all classes
                st.write("**Predicted Drug Classification (Test Set):**")
                
                # Get class names from session state (will be like ["drugA", "drugC", "drugX", "drugY", "drugB"])
                # or ["Sensitive", "Resistant"] for binary classification
                class_names = st.session_state.get("class_names", np.unique(yt.astype(int)))
                
                # Create mapping from numeric encoded values to class names
                label_names = {i: str(class_names[i]) if i < len(class_names) else str(int(i)) for i in range(len(class_names))}
                
                # Count predictions
                pred_counts = pd.Series(yp.astype(int)).value_counts().sort_index()
                actual_counts = pd.Series(yt.astype(int)).value_counts().sort_index()
                
                # Display metrics for each class
                n_classes = len(class_names)
                cols = st.columns(min(4, n_classes))
                
                for idx, class_name in enumerate(class_names):
                    with cols[idx % 4]:
                        pred_count = int(pred_counts.get(idx, 0))
                        actual_count = int(actual_counts.get(idx, 0))
                        st.metric(
                            f"Predicted: {class_name}",
                            f"{pred_count}",
                            delta=f"{(pred_count/len(yp)*100):.1f}%"
                        )
                
                # Show sample predictions
                st.divider()
                st.write("**Sample Predictions vs Actual (First 15 Test Samples):**")
                
                # Build sample dataframe
                sample_list = []
                for i in range(min(15, len(yp))):
                    actual_val = int(yt[i]) if not np.isnan(yt[i]) else 0
                    pred_val = int(yp[i]) if not np.isnan(yp[i]) else 0
                    
                    actual_class = label_names.get(actual_val, str(actual_val))
                    pred_class = label_names.get(pred_val, str(pred_val))
                    is_correct = "✅" if actual_val == pred_val else "❌"
                    
                    sample_list.append({
                        "Sample #": f"{i+1}",
                        "Actual": actual_class,
                        "Predicted": pred_class,
                        "✓ Correct": is_correct
                    })
                
                sample_df = pd.DataFrame(sample_list)
                st.dataframe(sample_df, width='stretch', hide_index=True)
                
                # Show prediction distribution chart
                st.divider()
                st.write("**Prediction Distribution:**")
                
                # Build distribution data for all classes
                pred_dist_data = {
                    "Class": [],
                    "Predicted Count": [],
                    "Actual Count": []
                }
                
                for idx, class_name in enumerate(class_names):
                    pred_dist_data["Class"].append(class_name)
                    pred_dist_data["Predicted Count"].append(int(pred_counts.get(idx, 0)))
                    pred_dist_data["Actual Count"].append(int(actual_counts.get(idx, 0)))
                
                pred_dist = pd.DataFrame(pred_dist_data)
                
                fig_dist = px.bar(
                    pred_dist,
                    x="Class",
                    y=["Predicted Count", "Actual Count"],
                    barmode="group",
                    color_discrete_map={
                        "Predicted Count": THEME_ACCENT,
                        "Actual Count": THEME_PRIMARY
                    },
                    title="Predicted vs Actual Class Distribution",
                    labels={"value": "Count", "variable": "Type"}
                )
                style_chart(fig_dist, height=300)
                st.plotly_chart(fig_dist, width='stretch')
        else:
            st.info("Train a model first to see predictions.")

    with st.container(border=True):
        st.subheader("🔮 What-If Analysis (Real-Time Prediction)")

        if model_choice in st.session_state.trained_models:
            model = st.session_state.trained_models[model_choice]["model"]
            n_feats = X.shape[1]
            display_feats = fnames[:min(8, len(fnames))]

            st.write("Enter feature values to make a prediction:")
            wi_vals = {}
            cols_wi = st.columns(min(4, len(display_feats)))

            for i, fname in enumerate(display_feats):
                col_idx = i % 4
                col_mean = float(np.mean(X[:, i]))
                wi_vals[fname] = cols_wi[col_idx].number_input(
                    fname,
                    value=round(col_mean, 3),
                    key=f"wi_{fname}",
                    help=f"Mean value: {col_mean:.3f}",
                )

            if st.button("🔮 Make Prediction", type="primary", width='stretch'):
                row = np.zeros((1, n_feats))
                for i, fname in enumerate(display_feats):
                    row[0, i] = wi_vals[fname]

                pred = model.predict(row)[0]

                # ═══════════════════════════════════════════════════════════════
                # ENHANCED OUTPUT WITH EXPLANATION
                # ═══════════════════════════════════════════════════════════════
                
                with st.container(border=True):
                    if task == "Regression":
                        # LINEAR REGRESSION OUTPUT
                        st.success(f"✅ **PREDICTED IC50: {pred:.4f}**")
                        st.divider()
                        
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.write("**📊 Prediction Details:**")
                            st.text(f"IC50 Value: {pred:.4f}")
                            st.text(f"Model: {model_choice}")
                            st.text(f"Task Type: Regression (Continuous Value)")
                        
                        with col2:
                            st.write("**🧬 Input Features Used:**")
                            for i, fname in enumerate(display_feats):
                                st.text(f"  • {fname}: {wi_vals[fname]:.3f}")
                        
                        st.divider()
                        st.write("**🤔 How This Prediction Was Made:**")
                        st.markdown(f"""
                        **Model Formula (Linear Regression):**
                        ```
                        Predicted IC50 = β₀ + β₁×{display_feats[0]} + β₂×{display_feats[1]} + ... + βₙ×{display_feats[-1]}
                        ```
                        
                        **Step-by-Step Calculation:**
                        1. Input values were normalized using StandardScaler
                        2. Model applied learned coefficients (weights) to each feature
                        3. Summed all weighted features: {pred:.4f}
                        4. This value represents the predicted drug potency (IC50)
                        
                        **Interpretation:**
                        - Lower IC50 = More potent drug (works at lower concentration) ✅
                        - Higher IC50 = Less potent drug (needs higher concentration) ⚠️
                        - Your predicted IC50 of {pred:.4f} indicates drug potency level
                        """)
                    
                    else:
                        # CLASSIFICATION OUTPUT (Logistic Regression, SVM, Decision Tree)
                        label_map = {0: "Sensitive", 1: "Resistant"}
                        prediction_label = label_map.get(int(pred), str(pred))
                        
                        # Get probability if available
                        try:
                            probs = model.predict_proba(row)[0]
                            prob_sensitive = probs[0] * 100
                            prob_resistant = probs[1] * 100
                            confidence = max(probs) * 100
                        except:
                            prob_sensitive = 0
                            prob_resistant = 0
                            confidence = 0
                        
                        # MAIN PREDICTION DISPLAY
                        st.success(f"✅ **PREDICTED RESPONSE: {prediction_label.upper()}**")
                        
                        # CONFIDENCE INDICATOR
                        if confidence > 0:
                            st.metric("Confidence Score", f"{confidence:.1f}%")
                        
                        st.divider()
                        
                        # TWO COLUMN LAYOUT
                        col1, col2 = st.columns([1, 1])
                        
                        with col1:
                            st.write("**📊 Prediction Details:**")
                            st.text(f"Result: {prediction_label}")
                            st.text(f"Model Type: {model_choice}")
                            st.text(f"Task Type: Classification (Categorical)")
                        
                        with col2:
                            st.write("**🧬 Input Features Used:**")
                            for i, fname in enumerate(display_feats):
                                st.text(f"  • {fname}: {wi_vals[fname]:.3f}")
                        
                        st.divider()
                        
                        # DETAILED PROBABILITY BREAKDOWN
                        st.write("**📈 Class Probability Distribution:**")
                        col_p1, col_p2 = st.columns(2)
                        with col_p1:
                            st.metric("🟢 Sensitive Probability", f"{prob_sensitive:.1f}%")
                        with col_p2:
                            st.metric("🔴 Resistant Probability", f"{prob_resistant:.1f}%")
                        
                        st.divider()
                        
                        # HOW THE PREDICTION WAS MADE
                        st.write("**🤔 How This Prediction Was Made:**")
                        
                        if model_choice == "Logistic Regression":
                            st.markdown(f"""
                            **Model Logic (Logistic Regression):**
                            ```
                            Step 1: Linear Combination
                            z = β₀ + β₁×{display_feats[0]} + β₂×{display_feats[1]} + ... + βₙ×{display_feats[-1]}
                            
                            Step 2: Apply Sigmoid Function
                            P(Resistant) = 1 / (1 + e^(-z))
                            P(Resistant) = {prob_resistant:.1f}%
                            
                            Step 3: Decision Threshold (0.5)
                            If P(Resistant) > 0.5 → Predict "RESISTANT" ✅
                            If P(Resistant) ≤ 0.5 → Predict "SENSITIVE"
                            ```
                            
                            **Interpretation:**
                            - Model calculated probability that response is **RESISTANT**: {prob_resistant:.1f}%
                            - This probability is **{"ABOVE" if prob_resistant > 50 else "BELOW"}** the 0.5 threshold
                            - **Final Prediction: {prediction_label.upper()}** 🎯
                            """)
                        
                        elif model_choice == "Support Vector Machine (SVM)":
                            st.markdown(f"""
                            **Model Logic (Support Vector Machine):**
                            ```
                            Step 1: Kernel Transformation
                            Apply {model.kernel if hasattr(model, 'kernel') else 'rbf'} kernel to map features to higher dimension
                            
                            Step 2: Decision Function
                            f(x) = Σ αᵢ × K(xᵢ, x) + b
                            
                            Step 3: Make Decision
                            If f(x) > 0 → Predict "RESISTANT" ✅
                            If f(x) ≤ 0 → Predict "SENSITIVE"
                            ```
                            
                            **Interpretation:**
                            - Model transformed features using {model.kernel if hasattr(model, 'kernel') else 'rbf'} kernel
                            - Evaluated decision boundary to classify drug response
                            - **Probability Estimate: Resistant {prob_resistant:.1f}%, Sensitive {prob_sensitive:.1f}%**
                            - **Final Prediction: {prediction_label.upper()}** 🎯
                            """)
                        
                        elif model_choice == "Decision Tree":
                            st.markdown(f"""
                            **Model Logic (Decision Tree):**
                            ```
                            Step 1: Traverse Decision Tree
                            Root → Question 1: Is feature_A > threshold_1? 
                            └─ Question 2: Is feature_B > threshold_2?
                               └─ Question 3: Is feature_C > threshold_3?
                                  └─ LEAF NODE: {prediction_label.upper()} ({confidence:.1f}% confidence)
                            
                            Step 2: Reach Leaf Node
                            At this leaf, majority class is "{prediction_label.upper()}"
                            Class distribution: Resistant {prob_resistant:.1f}%, Sensitive {prob_sensitive:.1f}%
                            ```
                            
                            **Interpretation:**
                            - Model followed decision path based on feature values
                            - Each feature was compared against learned thresholds
                            - Reached leaf node predicting: **{prediction_label.upper()}**
                            - **Confidence Score: {confidence:.1f}%** 🎯
                            """)
                        
                        else:  # Generic explanation
                            st.markdown(f"""
                            **Prediction Logic:**
                            - Input features were processed by the trained {model_choice} model
                            - Model applied learned patterns from {len(st.session_state.trained_models[model_choice].get('X_tr', []))} training samples
                            - Based on feature values, probability calculated:
                              - **Sensitive: {prob_sensitive:.1f}%**
                              - **Resistant: {prob_resistant:.1f}%**
                            - Model chose class with highest probability: **{prediction_label.upper()}**
                            """)
        else:
            st.info("Train a model first to run what-if analysis.")

    with st.container(border=True):
        st.subheader("📊 Model Comparison")
        tm = st.session_state.trained_models

        if len(tm) >= 1:
            rows = []
            for name, info in tm.items():
                if info["task"] == "Classification":
                    rows.append(
                        {
                            "Model": name,
                            "Accuracy": round(accuracy_score(info["y_true"], info["y_pred"]), 4),
                            "Precision": round(
                                precision_score(info["y_true"], info["y_pred"], average="weighted", zero_division=0),
                                4,
                            ),
                            "Recall": round(
                                recall_score(info["y_true"], info["y_pred"], average="weighted", zero_division=0),
                                4,
                            ),
                            "Train Time (s)": round(info["time"], 4),
                        }
                    )
                else:
                    mse = mean_squared_error(info["y_true"], info["y_pred"])
                    rows.append(
                        {
                            "Model": name,
                            "MSE": round(mse, 4),
                            "RMSE": round(np.sqrt(mse), 4),
                            "R2": round(r2_score(info["y_true"], info["y_pred"]), 4),
                            "Train Time (s)": round(info["time"], 4),
                        }
                    )

            st.dataframe(pd.DataFrame(rows).set_index("Model"), width='stretch')
        else:
            st.info("Train at least one model to see comparison metrics.")


# ════════════════════════════════════════════════════════════════════════════════
#                    PAGE 4: ANALYTICS SUITE (EDA & Evaluation)
# ════════════════════════════════════════════════════════════════════════════════

elif page == "📊 Analytics Suite":
    render_page_heading("📊 Analytics Suite")
    pill("EDA · CONFUSION MATRIX · FEATURE IMPORTANCE")
    render_section_divider()

    df = st.session_state.df_clean
    if df is not None:
        with st.container(border=True):
            st.subheader("🔭 Exploratory Data Analysis")
            num_df = df.select_dtypes(include=np.number)

            eda_tabs = st.tabs(["Distributions", "Correlation Heatmap", "Feature Importance"])

            with eda_tabs[0]:
                st.write("**Feature Distribution**")
                col_sel = st.selectbox("Select Feature", num_df.columns.tolist(), key="eda_hist")
                fig_hist = px.histogram(
                    num_df,
                    x=col_sel,
                    nbins=40,
                    title=f"Distribution of {col_sel}",
                    color_discrete_sequence=[THEME_PRIMARY],
                )
                style_chart(fig_hist, height=420)
                st.plotly_chart(fig_hist, width='stretch')

            with eda_tabs[1]:
                st.write("**Correlation Heatmap** (first 20 features)")
                corr = num_df.iloc[:, :20].corr()
                fig_hm = px.imshow(
                    corr,
                    aspect="auto",
                    color_continuous_scale=[
                        [0.0, "#312E81"],
                        [0.5, THEME_PRIMARY],
                        [1.0, THEME_ACCENT],
                    ],
                    title="Feature Correlation Matrix",
                )
                style_chart(fig_hm, height=500)
                st.plotly_chart(fig_hm, width='stretch')

            with eda_tabs[2]:
                st.write("**Model Feature Importance**")
                imp_models = {
                    k: v
                    for k, v in st.session_state.trained_models.items()
                    if hasattr(v["model"], "feature_importances_") or hasattr(v["model"], "coef_")
                }

                if imp_models and st.session_state.feature_names:
                    sel_fi = st.selectbox(
                        "Choose Model",
                        list(imp_models.keys()),
                        key="fi_sel_tab",
                        help="Only models with feature importance are shown.",
                    )
                    mdl = imp_models[sel_fi]["model"]
                    fnames = st.session_state.feature_names

                    if hasattr(mdl, "feature_importances_"):
                        imps = mdl.feature_importances_
                    else:
                        imps = np.abs(mdl.coef_[0]) if mdl.coef_.ndim > 1 else np.abs(mdl.coef_)

                    min_len = min(len(imps), len(fnames))
                    fi_df = pd.DataFrame({"Feature": fnames[:min_len], "Importance": imps[:min_len]})
                    fi_df = fi_df.sort_values("Importance", ascending=False).head(20)

                    fig_fi = px.bar(
                        fi_df,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Importance",
                        color_continuous_scale=[
                            [0.0, "#312E81"],
                            [0.6, THEME_PRIMARY],
                            [1.0, THEME_ACCENT],
                        ],
                        title=f"Top 20 Features — {sel_fi}",
                    )
                    fig_fi.update_layout(yaxis=dict(autorange="reversed"))
                    style_chart(fig_fi, height=520)
                    st.plotly_chart(fig_fi, width='stretch')
                else:
                    st.info("ℹ️ Train a Decision Tree or Logistic Regression to view feature importance.")

    with st.container(border=True):
        st.subheader("🗂️ Confusion Matrix")

        cls_models = {k: v for k, v in st.session_state.trained_models.items() if v["task"] == "Classification"}

        if cls_models:
            sel = st.selectbox("Choose Model", list(cls_models.keys()), key="cm_sel")
            info = cls_models[sel]
            labels = pd.unique(
                np.concatenate([
                    np.asarray(info["y_true"]),
                    np.asarray(info["y_pred"]),
                ])
            ).tolist()
            cm_mat = confusion_matrix(info["y_true"], info["y_pred"], labels=labels)

            fig_cm = px.imshow(
                cm_mat,
                x=[f"Pred {l}" for l in labels],
                y=[f"True {l}" for l in labels],
                text_auto=True,
                color_continuous_scale=[
                    [0.0, "#1E1B4B"],
                    [0.5, THEME_PRIMARY],
                    [1.0, THEME_ACCENT],
                ],
                title=f"Confusion Matrix — {sel}",
            )
            style_chart(fig_cm, height=390)
            st.plotly_chart(fig_cm, width='stretch')

            with st.expander("View Full Classification Report"):
                report = classification_report(info["y_true"], info["y_pred"], output_dict=True)
                st.dataframe(pd.DataFrame(report).T.round(3), width='stretch')
        else:
            st.info("ℹ️ Train a classification model first to view confusion matrix.")

# ════════════════════════════════════════════════════════════════════════════════
#                    PAGE 5: EXPORT CENTER (Download Results)
# ════════════════════════════════════════════════════════════════════════════════

elif page == "📦 Export Center":
    render_page_heading("📦 Export Center")
    pill("DOWNLOAD DATA · PREDICTIONS · REPORTS")
    render_section_divider()

    with st.container(border=True):
        st.subheader("1️⃣ Cleaned Dataset")
        df_c = st.session_state.df_clean

        if df_c is not None:
            csv = df_c.to_csv(index=False).encode()
            st.download_button(
                "⬇ Download cleaned_dataset.csv",
                csv,
                "cleaned_dataset.csv",
                "text/csv",
                width='stretch',
                key="dl_clean",
            )
            st.success(f"✅ Dataset ready for download ({len(df_c)} rows × {len(df_c.columns)} cols)")
        else:
            st.info("ℹ️ No cleaned dataset yet — run preprocessing first in **Data Center**.")

    with st.container(border=True):
        st.subheader("2️⃣ Model Predictions")

        if st.session_state.trained_models:
            for mname, info in st.session_state.trained_models.items():
                pred_df = pd.DataFrame({
                    "actual": info["y_true"],
                    "predicted": info["y_pred"],
                })
                pred_csv = pred_df.to_csv(index=False).encode()

                st.download_button(
                    f"⬇ Download {mname} predictions",
                    pred_csv,
                    f"{mname.replace(' ', '_')}_predictions.csv",
                    "text/csv",
                    width='stretch',
                    key=f"dl_pred_{mname}",
                )
        else:
            st.info("ℹ️ Train a model first to download predictions.")

    with st.container(border=True):
        st.subheader("3️⃣ PDF Summary Report")

        if REPORTLAB_AVAILABLE:
            if st.button("📄 Generate PDF Report", type="primary", width='stretch'):
                with st.spinner("Generating PDF report..."):
                    buf = io.BytesIO()
                    c = rl_canvas.Canvas(buf, pagesize=letter)
                    width, height = letter

                    c.setFont("Helvetica-Bold", 18)
                    c.drawString(60, height - 60, "🧬 DrugML Platform — Summary Report")

                    c.setFont("Helvetica", 11)
                    c.drawString(60, height - 85, f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

                    y_pos = height - 120

                    if st.session_state.df_clean is not None:
                        df_c = st.session_state.df_clean
                        c.setFont("Helvetica-Bold", 13)
                        c.drawString(60, y_pos, "Dataset Summary")
                        y_pos -= 20
                        c.setFont("Helvetica", 11)
                        c.drawString(70, y_pos, f"Rows: {df_c.shape[0]}   Columns: {df_c.shape[1]}")
                        y_pos -= 20
                        c.drawString(70, y_pos, f"Target: {st.session_state.target_col}   Task: {st.session_state.task_type}")
                        y_pos -= 30

                    for mname, info in st.session_state.trained_models.items():
                        c.setFont("Helvetica-Bold", 13)
                        c.drawString(60, y_pos, f"Model: {mname}")
                        y_pos -= 18
                        c.setFont("Helvetica", 10)

                        if info["task"] == "Classification":
                            acc = accuracy_score(info["y_true"], info["y_pred"])
                            prec = precision_score(info["y_true"], info["y_pred"], average="weighted", zero_division=0)
                            rec = recall_score(info["y_true"], info["y_pred"], average="weighted", zero_division=0)
                            c.drawString(70, y_pos, f"Accuracy: {acc:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}")
                        else:
                            mse = mean_squared_error(info["y_true"], info["y_pred"])
                            r2 = r2_score(info["y_true"], info["y_pred"])
                            c.drawString(70, y_pos, f"MSE: {mse:.4f}  RMSE: {np.sqrt(mse):.4f}  R²: {r2:.4f}")

                        y_pos -= 25

                        if y_pos < 80:
                            c.showPage()
                            y_pos = height - 60

                    c.save()
                    pdf_bytes = buf.getvalue()

                st.download_button(
                    "⬇ Download Report PDF",
                    pdf_bytes,
                    "drugml_report.pdf",
                    "application/pdf",
                    width='stretch',
                )
                st.success("✅ PDF generated successfully!")
                st.balloons()
        else:
            st.warning("⚠️ ReportLab not installed. Install with: `pip install reportlab`")
