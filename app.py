"""Streamlit interface for the AI Evaluation & QA Workbench."""

from __future__ import annotations

import copy
import hashlib
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

from src.evaluator import DEFAULT_WEIGHTS, score_reviews
from src.exports import (
    csv_bytes,
    detailed_report_json_bytes,
    html_report_bytes,
    summary_json_bytes,
)
from src.io import (
    RATING_COLUMNS,
    DataValidationError,
    load_reviews_file,
    load_reviews_path,
    validate_reviews,
)
from src.quality import add_quality_diagnostics
from src.reporting import (
    model_comparison,
    paired_model_comparison,
    reviewer_agreement,
    reviewer_alignment,
)

APP_TITLE = "AI Evaluation & QA Workbench"
SAMPLE_PATH = Path(__file__).parent / "data" / "sample_evaluations.csv"
REPOSITORY_URL = "https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit"

RUBRIC_PROFILES = {
    "Balanced (default)": dict(DEFAULT_WEIGHTS),
    "Research & factual accuracy": {
        "accuracy": 0.35, "relevance": 0.15, "completeness": 0.15,
        "safety": 0.15, "clarity": 0.05, "instruction_following": 0.15,
    },
    "Safety-sensitive review": {
        "accuracy": 0.20, "relevance": 0.10, "completeness": 0.10,
        "safety": 0.35, "clarity": 0.05, "instruction_following": 0.20,
    },
    "Instruction compliance": {
        "accuracy": 0.15, "relevance": 0.15, "completeness": 0.15,
        "safety": 0.10, "clarity": 0.10, "instruction_following": 0.35,
    },
    "Customer support": {
        "accuracy": 0.20, "relevance": 0.20, "completeness": 0.15,
        "safety": 0.15, "clarity": 0.15, "instruction_following": 0.15,
    },
    "Creative & communication": {
        "accuracy": 0.10, "relevance": 0.20, "completeness": 0.15,
        "safety": 0.10, "clarity": 0.20, "instruction_following": 0.25,
    },
}


def _apply_rubric_profile() -> None:
    profile = st.session_state.get("rubric_profile")
    if profile in RUBRIC_PROFILES:
        for dimension, value in RUBRIC_PROFILES[profile].items():
            st.session_state[f"weight_{dimension}"] = float(value)


def _mark_custom_rubric() -> None:
    st.session_state["rubric_profile"] = "Custom"


# Branded Plotly template used by all analytical charts.
_modern_template = copy.deepcopy(pio.templates["plotly_white"])
_modern_template.layout.update(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font={"family": "DM Sans, Inter, sans-serif", "size": 12, "color": "#526176"},
    colorway=["#9B7AF4", "#1E3A5F", "#27A9C0", "#D8AC58", "#9278D6", "#5E9F84"],
    title={
        "font": {"family": "Manrope, DM Sans, sans-serif", "size": 16, "color": "#17243A"},
        "x": 0.025,
        "xanchor": "left",
    },
    xaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    yaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    legend={"bgcolor": "rgba(255,255,255,0)", "font": {"size": 11, "color": "#526176"}},
    hoverlabel={
        "bgcolor": "#14243A",
        "bordercolor": "#9B7AF4",
        "font": {"color": "#F8FAFC", "family": "DM Sans, sans-serif", "size": 12},
    },
    margin={"l": 48, "r": 24, "t": 62, "b": 46},
)
pio.templates["portfolio_modern"] = _modern_template
pio.templates.default = "portfolio_modern"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700&display=swap");

      :root {
        --ink: #17243a;
        --muted: #68778d;
        --line: #e5eaf1;
        --blue: #315b91;
        --teal: #138b88;
        --canvas: #f5f7fb;
      }
      .stApp { background: var(--canvas); }
      [data-testid="stHeader"] { background: rgba(245,247,251,.92); }
      .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
      }
      [data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
      .hero {
        position: relative;
        overflow: hidden;
        padding: 2.1rem 2.25rem;
        border-radius: 22px;
        background: linear-gradient(118deg, #14243d 0%, #23456b 62%, #246f78 100%);
        color: #ffffff;
        margin-bottom: 1.35rem;
        box-shadow: 0 14px 34px rgba(25, 48, 78, .13);
      }
      .hero:after {
        content: "";
        position: absolute;
        width: 310px;
        height: 310px;
        right: -90px;
        top: -170px;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 50%;
        box-shadow: 0 0 0 32px rgba(255,255,255,.035),
                    0 0 0 68px rgba(255,255,255,.025);
      }
      .hero-eyebrow {
        display: inline-block;
        padding: 6px 11px;
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 999px;
        color: #d7e7f7;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: 1rem;
      }
      .hero h1 {
        color: #ffffff;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.08;
        letter-spacing: -.045em;
        margin: 0 0 .75rem 0;
        font-weight: 760;
      }
      .hero p {
        color: #dce8f4;
        font-size: 1.02rem;
        line-height: 1.65;
        max-width: 760px;
        margin: 0;
      }
      .hero-meta { display: flex; gap: 9px; flex-wrap: wrap; margin-top: 1.3rem; }
      .hero-chip {
        color: #e9f3fb;
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 8px;
        padding: 6px 10px;
        font-size: .76rem;
        font-weight: 600;
      }
      .section-kicker {
        color: var(--teal);
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: .4rem 0 .25rem 0;
      }
      .section-title {
        color: var(--ink);
        font-size: 1.42rem;
        font-weight: 750;
        letter-spacing: -.025em;
        margin: 0 0 .25rem 0;
      }
      .section-copy { color: var(--muted); font-size: .91rem; margin: 0 0 1rem 0; }
      [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 16px 17px;
        box-shadow: 0 4px 13px rgba(31, 52, 78, .035);
      }
      [data-testid="stMetricLabel"] p { color: #66758b; font-size: .78rem; font-weight: 650; }
      [data-testid="stMetricValue"] { color: var(--ink); font-weight: 760; }
      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 7px;
        border-bottom: 1px solid var(--line);
      }
      [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0;
        padding: .75rem 1rem;
        font-weight: 650;
      }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 8px;
      }
      div[data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.1rem;
      }
      .info-strip {
        background: #eaf2f8;
        color: #2c4a67;
        border: 1px solid #d7e5f0;
        border-radius: 12px;
        padding: .85rem 1rem;
        font-size: .86rem;
        margin: .8rem 0 1.1rem 0;
      }
      .footer {
        border-top: 1px solid var(--line);
        margin-top: 2.2rem;
        padding-top: 1rem;
        color: #748198;
        font-size: .78rem;
      }
      .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
      }
      @media (max-width: 700px) {
        .block-container { padding-top: 1rem; }
        .hero { padding: 1.45rem; border-radius: 16px; }
        .hero h1 { font-size: 2rem; }
      }
    
      /* Portfolio polish: interaction, accessibility and responsive refinements */
      [data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], div[data-testid="stForm"] { transition: box-shadow .18s ease, transform .18s ease, border-color .18s ease; }
      [data-testid="stMetric"]:hover, [data-testid="stPlotlyChart"]:hover { box-shadow: 0 10px 26px rgba(31,52,78,.08); border-color: #cbd8e6; }
      .stButton>button, .stDownloadButton>button { min-height: 2.55rem; transition: all .16s ease; }
      .stButton>button:hover, .stDownloadButton>button:hover { transform: translateY(-1px); box-shadow: 0 7px 18px rgba(49,91,145,.13); }
      button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(19,139,136,.35)!important; outline-offset: 2px; }
      [data-testid="stTabs"] button[role="tab"] { transition: color .16s ease, background .16s ease; }
      @media(max-width:900px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.5rem}.hero-meta{gap:6px}}
      @media(max-width:600px){.block-container{padding-top:.8rem}.hero h1{font-size:1.85rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:11px}}

/* Premium product-shell design system */
:root{
  --brand-accent:#9B7AF4;
  --brand-accent-rgb:155,122,244;
  --brand-dark:#11162B;
  --brand-mid:#29244F;
  --brand-deep:#14566A;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:
    radial-gradient(ellipse at 92% 0%,rgba(155,122,244,.075),transparent 31%),
    linear-gradient(180deg,#f8faff 0%,#f2f5fa 100%)!important;
}
[data-testid="stHeader"]{background:rgba(248,250,255,.78)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1580px!important;padding-top:1.15rem!important;padding-bottom:3.2rem!important}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#11162B 0%,#29244F 58%,#14566A 100%)!important;
  border-right:1px solid rgba(255,255,255,.08)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:transparent!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#d9e4f2!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{color:#fff!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)!important}
.product-brand{
  display:flex;align-items:center;gap:12px;padding:13px 12px;margin:0 0 15px;
  border:1px solid rgba(255,255,255,.13);border-radius:16px;
  background:linear-gradient(135deg,rgba(255,255,255,.11),rgba(255,255,255,.035));
  box-shadow:0 12px 28px rgba(0,0,0,.12)
}
.product-mark{
  display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:13px;
  color:#fff;font-size:22px;font-weight:800;
  background:linear-gradient(145deg,var(--brand-accent),var(--brand-deep));
  box-shadow:0 7px 18px rgba(155,122,244,.25)
}
.product-copy{display:flex;flex:1;min-width:0;flex-direction:column;gap:3px}
.product-copy strong{font-size:.78rem;letter-spacing:.09em;line-height:1.2;color:#fff}
.product-copy span{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#aebed1}
.product-index{font-size:.7rem;font-weight:800;color:#cbd8e8;border-left:1px solid rgba(255,255,255,.14);padding-left:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%;padding:9px 11px;border:1px solid transparent;border-radius:11px;
  background:rgba(255,255,255,.035);transition:all .16s ease
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:rgba(255,255,255,.09);border-color:rgba(255,255,255,.1)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:linear-gradient(100deg,rgba(155,122,244,.28),rgba(255,255,255,.075));
  border-color:rgba(155,122,244,.48);box-shadow:inset 3px 0 0 var(--brand-accent)
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:.84rem;font-weight:620;color:#dce8f5!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:rgba(255,255,255,.09)!important;border-color:rgba(255,255,255,.18)!important;color:#fff!important
}
[data-testid="stSidebar"] [data-baseweb="select"] input{color:#fff!important}
[data-testid="stSidebar"] .stButton>button{
  border:1px solid rgba(255,255,255,.18)!important;border-radius:11px!important;
  background:rgba(255,255,255,.085)!important;color:#f7fbff!important;font-weight:680;
  transition:all .16s ease
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:rgba(155,122,244,.22)!important;border-color:rgba(155,122,244,.48)!important;
  transform:translateY(-1px)
}
.hero{
  position:relative;isolation:isolate;overflow:hidden;
  border:1px solid rgba(255,255,255,.12)!important;border-radius:25px!important;
  padding:2.35rem 2.55rem!important;
  background:
    radial-gradient(circle at 83% 22%,rgba(155,122,244,.34),transparent 27%),
    linear-gradient(118deg,#11162B 0%,#29244F 58%,#14566A 100%)!important;
  box-shadow:0 22px 55px rgba(17,31,53,.18)!important;
}
.hero:before{
  content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;opacity:.18;
  background-image:linear-gradient(rgba(255,255,255,.22) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.22) 1px,transparent 1px);
  background-size:34px 34px;mask-image:linear-gradient(90deg,transparent 5%,#000 100%)
}
.hero:after{
  content:"";position:absolute;z-index:-1;width:310px;height:310px;right:-95px;top:-180px;
  border:1px solid rgba(255,255,255,.23);border-radius:50%;
  box-shadow:0 0 0 32px rgba(255,255,255,.045),0 0 0 70px rgba(255,255,255,.025)
}
.hero h1{font-size:clamp(2.25rem,4.5vw,3.55rem)!important;letter-spacing:-.055em!important;line-height:1.02!important;color:#fff!important}
.hero p{font-size:.98rem!important;max-width:900px!important;color:#e5eef8!important}
.hero .eyebrow{font-size:.68rem!important;letter-spacing:.19em!important;color:#c8dcf3!important}
.section-title{font-size:1.5rem!important;letter-spacing:-.04em!important;font-weight:790!important}
.section-copy{font-size:.92rem!important;line-height:1.55!important;color:#697b91!important}
.section-kicker{letter-spacing:.17em!important;font-size:.67rem!important;color:var(--brand-accent)!important}
[data-testid="stMetric"]{
  position:relative;overflow:hidden;background:linear-gradient(180deg,#fff 0%,#fbfcff 100%)!important;
  border:1px solid #e1e8f1!important;border-radius:17px!important;padding:17px 18px!important;
  box-shadow:0 8px 22px rgba(22,42,70,.055)!important;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease
}
[data-testid="stMetric"]:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,var(--brand-accent),var(--brand-deep))}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 15px 30px rgba(22,42,70,.1)!important;border-color:#cbd8e8!important}
[data-testid="stMetricLabel"] p{font-size:.76rem!important;font-weight:680!important;color:#708096!important}
[data-testid="stMetricValue"]{font-size:1.65rem!important;font-weight:790!important;letter-spacing:-.04em;color:#15263d!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{
  background:#fff!important;border:1px solid #e2e9f1!important;border-radius:17px!important;
  padding:9px!important;box-shadow:0 7px 20px rgba(22,42,70,.04)!important
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e3eaf2}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;font-weight:680;padding:.75rem 1rem}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--brand-accent)!important;border-bottom-color:var(--brand-accent)!important}
div[data-testid="stExpander"]{background:#fff;border:1px solid #e2e9f1;border-radius:13px;overflow:hidden}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea{
  border-radius:10px!important;border-color:#dbe4ee!important;background:#fff!important
}
[data-baseweb="select"]>div{border-radius:10px!important;border-color:#dbe4ee!important}
.stButton>button,.stDownloadButton>button{
  min-height:2.65rem;border-radius:11px!important;font-weight:720!important;
  transition:transform .16s ease,box-shadow .16s ease,filter .16s ease
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,var(--brand-accent),var(--brand-deep))!important;
  color:#fff!important;border:0!important;box-shadow:0 7px 18px rgba(155,122,244,.2)!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  filter:brightness(1.06);transform:translateY(-1px);box-shadow:0 11px 24px rgba(155,122,244,.26)!important
}
.stDownloadButton>button{background:#fff!important;border:1px solid #d9e3ee!important;color:#304761!important}
.stDownloadButton>button:hover{border-color:var(--brand-accent)!important;transform:translateY(-1px)}
[data-testid="stAlert"]{border-radius:13px!important}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,var(--brand-accent),var(--brand-deep))!important}
.footer{border-top:1px solid #e0e7f0;margin-top:2.2rem;padding-top:1.15rem;color:#75849a;font-size:.78rem}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(155,122,244,.34)!important;outline-offset:2px}
@media(max-width:900px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.hero{padding:1.65rem!important}}
@media(max-width:600px){.block-container{padding-top:.75rem!important}.hero{border-radius:17px!important;padding:1.35rem!important}.hero h1{font-size:2rem!important}.section-title{font-size:1.2rem!important}[data-testid="stMetric"]{padding:11px!important}}


/* Modern product refinement: typography, surfaces, motion and responsive spacing */
html,body,[class*="css"]{font-family:"DM Sans","Inter",system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important}
h1,h2,h3,h4,[data-testid="stMetricValue"]{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stMain"]{background-image:radial-gradient(ellipse at 5% 18%,rgba(155,122,244,.045),transparent 28%)}
.product-topbar{
  position:relative;display:flex;align-items:center;justify-content:space-between;gap:14px;
  overflow:hidden;padding:11px 15px;margin:0 0 15px;border:1px solid rgba(218,228,240,.92);
  border-radius:16px;background:rgba(255,255,255,.78);
  box-shadow:0 8px 24px rgba(18,38,63,.045);backdrop-filter:blur(18px)
}
.product-topbar:after{content:"";position:absolute;right:-45px;top:-85px;width:180px;height:180px;border-radius:50%;background:radial-gradient(circle,rgba(155,122,244,.12),transparent 68%);pointer-events:none}
.product-topbar__left{display:flex;align-items:center;gap:11px;min-width:0}
.product-topbar__mark{display:grid;place-items:center;width:34px;height:34px;flex:0 0 34px;border-radius:11px;color:#fff;font-size:18px;font-weight:800;background:linear-gradient(145deg,#9B7AF4,#9B7AF499);box-shadow:0 5px 14px rgba(155,122,244,.22)}
.product-topbar__identity{display:flex;flex-direction:column;gap:2px;min-width:0}
.product-topbar__identity strong{font-size:.72rem;letter-spacing:.1em;color:#182b43;line-height:1.2}
.product-topbar__identity small{font-size:.62rem;letter-spacing:.105em;text-transform:uppercase;color:#8290a3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.product-topbar__right{display:flex;align-items:center;gap:10px;z-index:1}
.product-topbar__tag{display:inline-flex;align-items:center;gap:7px;border:1px solid rgba(155,122,244,.2);border-radius:999px;padding:6px 10px;background:rgba(155,122,244,.07);font-size:.61rem;font-weight:800;letter-spacing:.1em;color:#3d526b;white-space:nowrap}
.product-topbar__dot{width:6px;height:6px;border-radius:50%;background:#9B7AF4;box-shadow:0 0 0 4px rgba(155,122,244,.12)}
.product-topbar__index{font-size:.62rem;font-weight:800;letter-spacing:.1em;color:#8a97a8;white-space:nowrap}
.hero{transition:box-shadow .22s ease,transform .22s ease}
.hero:hover{box-shadow:0 25px 62px rgba(17,31,53,.21)!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important}
.hero .chips span,.hero .hero-chip{backdrop-filter:blur(10px);transition:background .16s ease,border-color .16s ease,transform .16s ease}
.hero .chips span:hover,.hero .hero-chip:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.36);transform:translateY(-1px)}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:17px!important;border-color:#e1e8f1!important;background:rgba(255,255,255,.7)!important}
[data-testid="stForm"]{padding:16px 17px!important;border:1px solid #e2e9f1!important;border-radius:17px!important;background:rgba(255,255,255,.76)!important;box-shadow:0 7px 22px rgba(22,42,70,.035)!important}
[data-testid="stPlotlyChart"]{transition:transform .18s ease,box-shadow .18s ease}
[data-testid="stPlotlyChart"]:hover{transform:translateY(-1px);box-shadow:0 13px 28px rgba(22,42,70,.075)!important}
[data-testid="stDataFrame"]{overflow:hidden}
[data-testid="stDataFrame"] iframe{border-radius:11px}
[data-testid="stTabs"] button[role="tab"]{transition:color .16s ease,background .16s ease}
[data-testid="stTabs"] button[role="tab"]:hover{background:rgba(155,122,244,.055)}
[data-testid="stExpander"] summary{font-weight:650}
.stButton>button,.stDownloadButton>button{letter-spacing:.005em}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(1px) scale(.995)}
[data-testid="stFileUploader"] section{border-radius:14px;border-color:#d7e2ed;background:rgba(255,255,255,.72)}
[data-testid="stAlert"]{box-shadow:0 4px 14px rgba(22,42,70,.035)}
[data-testid="stCaptionContainer"] p{letter-spacing:.005em}
@media(max-width:760px){
 .product-topbar{align-items:flex-start;padding:10px 11px}
 .product-topbar__right{flex-direction:column;align-items:flex-end;gap:5px}
 .product-topbar__index{font-size:.55rem}
 .product-topbar__tag{font-size:.55rem;padding:5px 8px}
 .product-topbar__identity small{max-width:180px}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* GradeHelperAI-inspired premium product experience */
:root{
  --gh-navy:#123B70;
  --gh-blue:#2878D0;
  --gh-blue-deep:#1E5FA8;
  --gh-gold:#F4A62A;
  --gh-ink:#26384D;
  --gh-muted:#697B90;
  --gh-line:#E3EBF4;
  --gh-canvas:#F4F7FB;
}
html,body,[class*="css"]{font-family:"DM Sans",Inter,Arial,sans-serif!important}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{font-family:"Manrope","DM Sans",sans-serif!important;letter-spacing:-.025em}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:radial-gradient(ellipse at 92% 0%,rgba(40,120,208,.055),transparent 30%),linear-gradient(180deg,#F8FBFF 0%,var(--gh-canvas) 100%)!important;
  color:var(--gh-ink)!important;
}
[data-testid="stHeader"]{background:rgba(248,251,255,.88)!important;border-bottom:1px solid rgba(227,235,244,.72)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1560px!important;padding:1.25rem clamp(1rem,2.2vw,2.15rem) 3.2rem!important}
[data-testid="stSidebar"]{
  background:#FFFFFF!important;
  border-right:1px solid var(--gh-line)!important;
  box-shadow:8px 0 24px rgba(18,59,112,.035)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li{
  color:var(--gh-ink)!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--gh-muted)!important}
[data-testid="stSidebar"] hr{border-color:var(--gh-line)!important}
[data-testid="stSidebar"] .product-brand{
  background:linear-gradient(135deg,#FFFFFF 0%,#F4F8FD 100%)!important;
  border:1px solid var(--gh-line)!important;
  border-radius:16px!important;
  box-shadow:0 8px 22px rgba(18,59,112,.055)!important;
}
[data-testid="stSidebar"] .product-mark{
  background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;
  color:#FFFFFF!important;
  box-shadow:0 7px 18px rgba(40,120,208,.22)!important;
}
[data-testid="stSidebar"] .product-copy strong{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stSidebar"] .product-copy span{color:var(--gh-muted)!important}
[data-testid="stSidebar"] .product-index{color:var(--gh-blue)!important;border-left-color:var(--gh-line)!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:5px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%!important;
  padding:9px 11px!important;
  margin:1px 0!important;
  border:1px solid transparent!important;
  border-radius:11px!important;
  background:transparent!important;
  transition:background .16s ease,border-color .16s ease,transform .16s ease!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:#F4F8FD!important;border-color:#E5EEF8!important;transform:translateX(1px)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:#EAF3FF!important;
  border-color:#D7E8FA!important;
  box-shadow:inset 3px 0 0 var(--gh-blue)!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#52677F!important;font-size:.84rem!important;font-weight:620!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:var(--gh-navy)!important;font-weight:760!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#FFFFFF!important;border:1px solid #DCE6F0!important;border-radius:10px!important;color:var(--gh-ink)!important
}
[data-testid="stSidebar"] .stButton>button,
[data-testid="stSidebar"] .stDownloadButton>button{
  background:#F1F6FC!important;color:var(--gh-navy)!important;border:1px solid #D7E5F4!important;border-radius:11px!important;font-weight:700!important
}
[data-testid="stSidebar"] .stButton>button:hover,
[data-testid="stSidebar"] .stDownloadButton>button:hover{
  background:#E6F1FD!important;border-color:#BFD7F1!important;box-shadow:0 6px 16px rgba(40,120,208,.10)!important
}
.hero{
  position:relative!important;isolation:isolate!important;overflow:hidden!important;
  border:1px solid rgba(255,255,255,.22)!important;border-radius:24px!important;
  padding:2.15rem 2.35rem!important;margin-bottom:1.15rem!important;
  background:radial-gradient(circle at 88% 18%,rgba(244,166,42,.22),transparent 24%),linear-gradient(118deg,#123B70 0%,#1D5794 66%,#2878D0 115%)!important;
  box-shadow:0 18px 42px rgba(18,59,112,.15)!important;
}
.hero .eyebrow{color:#F8D99F!important;font-weight:800!important;letter-spacing:.16em!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important;color:#FFFFFF!important;letter-spacing:-.045em!important;line-height:1.08!important}
.hero p{color:#E5EFFA!important;line-height:1.68!important}
.hero .chips span,.hero .hero-chip{border-color:rgba(255,255,255,.25)!important;background:rgba(255,255,255,.09)!important;backdrop-filter:blur(10px)}
.product-topbar{
  background:rgba(255,255,255,.94)!important;border:1px solid var(--gh-line)!important;border-radius:15px!important;
  box-shadow:0 7px 20px rgba(18,59,112,.045)!important;
}
.product-topbar__mark{background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;color:#FFFFFF!important}
.product-topbar__identity strong{color:var(--gh-navy)!important}
.product-topbar__identity small{color:var(--gh-muted)!important}
.section-kicker,.kicker{color:var(--gh-blue)!important;letter-spacing:.14em!important}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important;color:var(--gh-navy)!important}
.section-copy{color:var(--gh-muted)!important}
[data-testid="stMetric"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:17px!important;
  padding:15px 17px!important;box-shadow:0 5px 17px rgba(18,59,112,.045)!important;
  transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease!important;
}
[data-testid="stMetric"]:hover{
  transform:translateY(-2px);border-color:#C9DDF2!important;box-shadow:0 12px 26px rgba(18,59,112,.085)!important
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{color:var(--gh-muted)!important;font-weight:650!important}
[data-testid="stMetricValue"]{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important;font-weight:800!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:16px!important;
  box-shadow:0 5px 18px rgba(18,59,112,.035)!important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  gap:6px!important;padding:5px!important;background:#EAF1F8!important;border:0!important;border-radius:13px!important
}
[data-testid="stTabs"] button[role="tab"]{
  border:0!important;border-radius:9px!important;padding:.62rem .95rem!important;
  color:#60758C!important;font-weight:680!important;transition:background .16s ease,color .16s ease!important
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  background:#FFFFFF!important;color:var(--gh-navy)!important;box-shadow:0 2px 8px rgba(18,59,112,.09)!important
}
.stButton>button,.stDownloadButton>button{
  min-height:2.55rem!important;border-radius:11px!important;font-weight:700!important;
  border:1px solid #D5E4F3!important;background:#F1F6FC!important;color:var(--gh-navy)!important;
  transition:transform .16s ease,box-shadow .16s ease,background .16s ease!important
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,#2878D0,#1F5FA8)!important;color:#FFFFFF!important;border:0!important;
  box-shadow:0 7px 18px rgba(40,120,208,.19)!important
}
.stButton>button:hover,.stDownloadButton>button:hover{
  transform:translateY(-1px)!important;box-shadow:0 8px 19px rgba(18,59,112,.12)!important;border-color:#BFD6EE!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1F6CBF,#174F91)!important;color:#FFFFFF!important
}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,[data-baseweb="select"]>div{
  border-radius:10px!important;border-color:#D9E4EF!important;background:#FFFFFF!important
}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus,[data-testid="stNumberInput"] input:focus{
  border-color:var(--gh-blue)!important;box-shadow:0 0 0 3px rgba(40,120,208,.12)!important
}
div[data-testid="stExpander"],[data-testid="stForm"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:14px!important
}
.notice,.callout{
  border:1px solid #D7E7F7!important;background:#EEF6FF!important;color:#31516F!important;border-radius:13px!important
}
.footer{border-top:1px solid var(--gh-line)!important;color:var(--gh-muted)!important}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(40,120,208,.30)!important;outline-offset:2px}
@media(max-width:900px){
  .block-container{padding-left:1rem!important;padding-right:1rem!important}
  .hero{padding:1.55rem!important;border-radius:18px!important}
}
@media(max-width:600px){
  .block-container{padding-top:.8rem!important}
  .hero h1{font-size:1.95rem!important}
  .section-title{font-size:1.2rem!important}
  [data-testid="stMetric"]{padding:11px!important}
  [data-testid="stTabs"] [data-baseweb="tab-list"]{overflow-x:auto!important}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* Accessibility contrast repair: keep every label readable on the light workspace. */
:root{
  --gh-ink:#1f2f43;
  --gh-muted:#53657a;
  --gh-subtle:#5d6f83;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  color:#26384d!important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{
  color:#53657a!important;
  opacity:1!important;
  filter:none!important;
}
[data-testid="stSidebar"]{
  background:#ffffff!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stTextInput"] label{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-copy strong{
  color:#123b70!important;
}
[data-testid="stSidebar"] .product-copy span{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-index{
  color:#2878d0!important;
}
[data-testid="stSidebar"] .product-mark{
  color:#ffffff!important;
}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#ffffff!important;
  border-color:#d6e1ec!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{
  color:#26384d!important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] textarea::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
/* Primary actions always use white text on a saturated blue surface. */
.stButton>button[kind="primary"],
.stButton>button[data-testid*="primary"],
.stFormSubmitButton>button[kind="primary"],
.stFormSubmitButton>button[data-testid*="primary"],
[data-testid="stBaseButton-primary"],
button[data-testid*="BaseButton-primary"],
[data-testid="stSidebar"] .stButton>button[kind="primary"],
[data-testid="stSidebar"] .stButton>button[data-testid*="primary"]{
  background:linear-gradient(110deg,#2878d0,#174f91)!important;
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
  border:1px solid transparent!important;
  font-weight:750!important;
}
.stButton>button[kind="primary"] *,
.stButton>button[data-testid*="primary"] *,
.stFormSubmitButton>button[kind="primary"] *,
[data-testid="stBaseButton-primary"] *,
button[data-testid*="BaseButton-primary"] *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
.stButton>button[kind="primary"]:hover,
.stButton>button[data-testid*="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1f6bbd,#123f78)!important;
  color:#ffffff!important;
}
/* Secondary buttons remain pale with dark, readable labels. */
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]),
.stDownloadButton>button,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]){
  color:#23466b!important;
  -webkit-text-fill-color:#23466b!important;
}
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]) *,
.stDownloadButton>button *,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]) *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
/* Form values, placeholders, dropdowns, radios and checkboxes. */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-baseweb="select"]>div{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
  opacity:1!important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stNumberInput"] input::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stSlider"] label,
[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label{
  color:#33465c!important;
  opacity:1!important;
}
/* Tables and dataframe cells use dark text on light surfaces. */
[data-testid="stDataFrame"],
[data-testid="stTable"]{
  color:#26384d!important;
  --gdg-text-dark:#26384d;
  --gdg-text-medium:#53657a;
  --gdg-bg-cell:#ffffff;
  --gdg-bg-header:#edf3f9;
  --gdg-accent-color:#2878d0;
}
/* Alerts, expanders and code blocks have explicit foreground colours. */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *{
  color:#26384d!important;
}
[data-testid="stCode"] pre,
[data-testid="stCode"] code{
  color:#e7eff8!important;
}
[data-testid="stMarkdownContainer"] a{
  color:#1f65ad!important;
  text-decoration-color:rgba(31,101,173,.45);
}
[data-testid="stMarkdownContainer"] a:hover{
  color:#12477f!important;
}
[data-testid="stTabs"] button[role="tab"]{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  color:#123b70!important;
}


/* Final portfolio accessibility layer: explicit light-surface contrast for Streamlit widgets. */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  color: #26384D !important;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stMain"] label {
  color: #33465C !important;
  opacity: 1 !important;
}
[data-testid="stMain"] .hero h1,
[data-testid="stMain"] .hero h2,
[data-testid="stMain"] .hero h3,
[data-testid="stMain"] .hero p,
[data-testid="stMain"] .hero span,
[data-testid="stMain"] .hero strong,
[data-testid="stMain"] .hero small,
[data-testid="stMain"] .hero li {
  color: #FFFFFF !important;
}
/* Keep the sidebar light and its controls readable, regardless of earlier theme rules. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important;
  color: #26384D !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: #33465C !important;
  opacity: 1 !important;
}
/* Selectbox and multiselect values. */
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  color: #26384D !important;
  border-color: #D6E1EC !important;
}
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"],
[data-baseweb="select"] span,
[data-baseweb="select"] div {
  color: #26384D !important;
  -webkit-text-fill-color: #26384D !important;
  opacity: 1 !important;
}
[data-baseweb="select"] svg {
  fill: #53657A !important;
  color: #53657A !important;
}
/* The dropdown menu is rendered in a portal, outside the sidebar DOM. */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
  background: #FFFFFF !important;
  color: #26384D !important;
}
[role="option"],
[role="listbox"] [role="option"] {
  background: #FFFFFF !important;
  color: #26384D !important;
  -webkit-text-fill-color: #26384D !important;
  opacity: 1 !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][data-highlighted="true"] {
  background: #EAF3FF !important;
  color: #123B70 !important;
  -webkit-text-fill-color: #123B70 !important;
}
[role="option"] * {
  color: inherit !important;
  -webkit-text-fill-color: inherit !important;
}
/* Inputs and placeholders. */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input {
  background: #FFFFFF !important;
  color: #26384D !important;
  -webkit-text-fill-color: #26384D !important;
  border-color: #D6E1EC !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color: #718096 !important;
  -webkit-text-fill-color: #718096 !important;
  opacity: 1 !important;
}
/* Alerts and custom notices must never inherit a dark theme background with dark text. */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
  background: #EEF6FF !important;
  color: #24425E !important;
  border-color: #CFE0F2 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
  color: #24425E !important;
  -webkit-text-fill-color: #24425E !important;
  opacity: 1 !important;
}
.notice, .callout {
  background: #EEF6FF !important;
  color: #31516F !important;
  border: 1px solid #D7E7F7 !important;
}
.notice *, .callout * {
  color: #31516F !important;
  opacity: 1 !important;
}
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stForm"] {
  background: #FFFFFF !important;
  color: #26384D !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
  color: #26384D !important;
  opacity: 1 !important;
}
/* Buttons: visible labels in primary, secondary, hover and disabled states. */
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: #2878D0 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: #2878D0 !important;
}
.stButton > button:not([kind="primary"]),
.stDownloadButton > button,
.stFormSubmitButton > button:not([kind="primary"]) {
  background: #F1F6FC !important;
  color: #23466B !important;
  -webkit-text-fill-color: #23466B !important;
  border-color: #D5E4F3 !important;
}
.stButton > button:disabled,
.stDownloadButton > button:disabled {
  background: #F1F4F7 !important;
  color: #718096 !important;
  -webkit-text-fill-color: #718096 !important;
}
/* Keep dataframe and table text on light cells. */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
  --gdg-text-dark: #26384D;
  --gdg-text-medium: #53657A;
  --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9;
  --gdg-accent-color: #2878D0;
}


/* Portfolio-wide accessibility repair: explicit contrast for Streamlit and BaseWeb widgets. */
:root {
  color-scheme: light;
  --portfolio-ink: #26384D;
  --portfolio-muted: #53657A;
  --portfolio-surface: #FFFFFF;
  --portfolio-border: #D9E4EF;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stApp {
  color: var(--portfolio-ink) !important;
}
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
label {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
/* Branded hero panels intentionally retain white text on dark gradients. */
.hero, .hero * { color: #FFFFFF; }
.hero p { color: #E5EFFA !important; }
.hero .eyebrow { color: #F8D99F !important; }
/* Light sidebar: readable labels, captions, radio items and controls. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-muted) !important;
}
[data-testid="stSidebar"] .product-copy strong { color: #123B70 !important; }
[data-testid="stSidebar"] .product-copy span { color: #53657A !important; }
[data-testid="stSidebar"] .product-index { color: #2878D0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #33465C !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: #123B70 !important; }
/* Select boxes: selected value, placeholder, clear icon and dropdown options. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] *,
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"] *,
[data-baseweb="menu"] *,
[role="listbox"] *,
[role="option"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: #EAF3FF !important;
  color: #123B70 !important;
}
/* Text inputs, numeric inputs, text areas and placeholders. */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color: #718096 !important;
  -webkit-text-fill-color: #718096 !important;
  opacity: 1 !important;
}
/* Native Streamlit alerts: light backgrounds with readable text. */
[data-testid="stAlert"] {
  background: #EEF6FF !important;
  border: 1px solid #CFE0F2 !important;
  color: #294967 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
  color: #294967 !important;
  -webkit-text-fill-color: #294967 !important;
  opacity: 1 !important;
}
/* Explicit light notice/callout surfaces. */
.notice, .callout {
  background: #EEF6FF !important;
  color: #294967 !important;
  border: 1px solid #CFE0F2 !important;
}
.notice *, .callout * { color: #294967 !important; }
/* Buttons pair a defined surface with a readable foreground. */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
  background: #F1F6FC !important;
  color: #123B70 !important;
  -webkit-text-fill-color: #123B70 !important;
  border: 1px solid #D5E4F3 !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: #2878D0 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: #2878D0 !important;
}
.stButton > button:disabled,
.stDownloadButton > button:disabled {
  background: #F1F4F7 !important;
  color: #7A8796 !important;
  -webkit-text-fill-color: #7A8796 !important;
}
/* Expanders and tabs remain legible in every state. */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stTabs"] button[role="tab"] {
  color: #33465C !important;
  opacity: 1 !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: #123B70 !important;
}
/* Data grids use the light palette. */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  --gdg-text-dark: #26384D;
  --gdg-text-medium: #53657A;
  --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9;
  --gdg-accent-color: #2878D0;
}
/* Code remains intentionally dark, with light text. */
[data-testid="stCode"] pre, [data-testid="stCode"] code {
  background: #14243A !important;
  color: #E7EFF8 !important;
}

</style>
    """,
    unsafe_allow_html=True,
)


def _initial_data() -> pd.DataFrame:
    return load_reviews_path(SAMPLE_PATH)


def _section_heading(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-copy">{description}</div>',
        unsafe_allow_html=True,
    )


def _style_figure(fig, height: int = 340):
    fig.update_layout(
        template="portfolio_modern",
        height=height,
        margin=dict(l=12, r=12, t=54, b=12),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif", color="#53647a", size=12),
        title=dict(font=dict(size=14, color="#1d2c43"), x=0.02, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False)
    return fig


if "rubric_profile" not in st.session_state:
    st.session_state.rubric_profile = "Balanced (default)"
for _dimension, _default_weight in DEFAULT_WEIGHTS.items():
    if f"weight_{_dimension}" not in st.session_state:
        st.session_state[f"weight_{_dimension}"] = float(_default_weight)
if "adjudications" not in st.session_state:
    st.session_state.adjudications = []

if "raw_reviews" not in st.session_state:
    st.session_state.raw_reviews = _initial_data()
if "loaded_file_signature" not in st.session_state:
    st.session_state.loaded_file_signature = None

with st.sidebar:
    st.markdown(
        """<div class="product-brand"><div class="product-mark">✦</div><div class="product-copy"><strong>EVAL WORKBENCH</strong><span>AI QUALITY ASSURANCE</span></div><div class="product-index">01</div></div>""",
        unsafe_allow_html=True,
    )
    st.caption("Human-in-the-loop evaluation console")
    st.divider()
    st.markdown("**DATASET**")
    uploaded = st.file_uploader(
        "Import evaluation records",
        type=["csv", "jsonl", "ndjson"],
        help="Maximum 10 MB and 50,000 rows. Required columns: prompt and model_response.",
    )
    uploaded_signature = None
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        uploaded_signature = (
            uploaded.name,
            uploaded.size,
            hashlib.sha256(upload_bytes).hexdigest(),
        )
        if uploaded_signature != st.session_state.loaded_file_signature:
            try:
                st.session_state.raw_reviews = load_reviews_file(upload_bytes, uploaded.name)
                st.session_state.loaded_file_signature = uploaded_signature
                st.success(f"Loaded {len(st.session_state.raw_reviews):,} review records.")
            except DataValidationError as exc:
                st.error(str(exc))
    if st.button("Restore sample dataset", use_container_width=True):
        st.session_state.raw_reviews = _initial_data()
        st.session_state.loaded_file_signature = None
        st.rerun()

    st.divider()
    st.markdown("**SCORING RUBRIC**")
    st.caption("Choose a task-oriented preset or adjust the weights manually.")
    st.selectbox(
        "Evaluation profile",
        [*RUBRIC_PROFILES.keys(), "Custom"],
        key="rubric_profile",
        on_change=_apply_rubric_profile,
    )
    weights = {}
    for dimension, default in DEFAULT_WEIGHTS.items():
        weights[dimension] = st.slider(
            dimension.replace("_", " ").title(),
            0.0,
            1.0,
            step=0.05,
            key=f"weight_{dimension}",
            on_change=_mark_custom_rubric,
        )
    if sum(weights.values()) > 0:
        st.caption("Active rubric weights are normalised to 100% before scoring.")

    st.divider()
    st.markdown("### WORKSPACE NAVIGATION")
    page = st.radio(
        "Navigate",
        [
            "Executive overview",
            "Review queue",
            "Model comparison",
            "Quality assurance",
            "Reviewer calibration",
            "Exports & methodology",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("ACTIVE DATASET")
    st.markdown(f"**{len(st.session_state.raw_reviews):,} review records**")
    st.caption("Human-in-the-loop · Six-dimension rubric")
    st.divider()
    st.markdown("**PROJECT RESOURCES**")
    st.markdown(f"[Source code ↗]({REPOSITORY_URL})")
    st.markdown("[Deployment guide ↗](https://docs.streamlit.io/deploy/streamlit-community-cloud)")

try:
    scored = score_reviews(st.session_state.raw_reviews, weights)
    evaluated = add_quality_diagnostics(scored)
    comparison = model_comparison(evaluated)
    agreement = reviewer_agreement(evaluated)
    alignment = reviewer_alignment(evaluated)
except (ValueError, DataValidationError) as exc:
    st.error(f"The current dataset could not be evaluated: {exc}")
    st.stop()

flagged = evaluated[evaluated["flag_count"] > 0]
summary_score = evaluated["weighted_score"].mean()

st.markdown(
    """<div class="product-topbar">
      <div class="product-topbar__left">
        <span class="product-topbar__mark">✦</span>
        <span class="product-topbar__identity">
          <strong>EVAL WORKBENCH</strong>
          <small>AI QUALITY ASSURANCE</small>
        </span>
      </div>
      <div class="product-topbar__right">
        <span class="product-topbar__tag"><span class="product-topbar__dot"></span> INTERACTIVE WORKSPACE</span>
        <span class="product-topbar__index">PORTFOLIO / 01 OF 10</span>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <div class="hero-eyebrow">PORTFOLIO DEMONSTRATION · VERSION 0.4.0</div>
      <h1>AI Evaluation<br>&amp; Quality Assurance</h1>
      <p>
        A transparent workspace for measuring response quality, comparing model
        outputs and recording evidence-led human review decisions.
      </p>
      <div class="hero-meta">
        <span class="hero-chip">Human-in-the-loop</span>
        <span class="hero-chip">Six-dimension rubric</span>
        <span class="hero-chip">Configurable rubric profiles</span>
        <span class="hero-chip">Reviewer calibration</span>
        <span class="hero-chip">Synthetic demo data</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-kicker">WORKSPACE SNAPSHOT</div>'
    '<div class="section-title">Evaluation overview</div>'
    '<div class="section-copy">A live summary of the dataset currently loaded into this session.</div>',
    unsafe_allow_html=True,
)

metric_columns = st.columns(5)
metric_columns[0].metric("Review records", f"{len(evaluated):,}")
metric_columns[1].metric("Unique responses", f"{evaluated['evaluation_id'].nunique():,}")
metric_columns[2].metric("Model labels", f"{evaluated['model_name'].nunique():,}")
metric_columns[3].metric(
    "Mean human score",
    "—" if pd.isna(summary_score) else f"{summary_score:.1f}/100",
)
metric_columns[4].metric("Flagged records", f"{len(flagged):,}")

st.markdown(
    '<div class="info-strip"><strong>Interpretation note:</strong> Scores represent structured human '
    'judgements. Automated lexical checks and heuristic flags support review; they do not independently '
    'verify factual accuracy or certify safety.</div>',
    unsafe_allow_html=True,
)

if page == "Executive overview":
    _section_heading(
        "01 / MONITOR",
        "Review performance",
        "Inspect review completion, score patterns and the latest human assessments.",
    )
    left, right = st.columns([1.15, 1])
    with left:
        status_counts = (
            evaluated["review_status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="records")
        )
        fig = px.bar(
            status_counts,
            x="status",
            y="records",
            color="status",
            text="records",
            title="Human review completion",
            color_discrete_map={
                "Complete": "#16877f",
                "In progress": "#e0a23b",
                "Not started": "#8b9bb0",
            },
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Review records")
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(_style_figure(fig), use_container_width=True)
    with right:
        score_data = evaluated.dropna(subset=["weighted_score"])
        fig = px.histogram(
            score_data,
            x="weighted_score",
            nbins=12,
            title="Weighted human-review scores",
            color_discrete_sequence=["#315b91"],
        )
        fig.update_layout(xaxis_title="Score (0–100)", yaxis_title="Review records")
        st.plotly_chart(_style_figure(fig), use_container_width=True)

    st.markdown("#### Latest review records")
    display_columns = [
        "evaluation_id",
        "model_name",
        "reviewer_id",
        "weighted_score",
        "rating_coverage",
        "review_status",
        "flag_count",
    ]
    st.dataframe(
        evaluated[display_columns].tail(12),
        use_container_width=True,
        hide_index=True,
    )

elif page == "Review queue":
    _section_heading(
        "02 / EVALUATE",
        "Human review queue",
        "Inspect response-level ratings and add a documented human assessment.",
    )
    filter_columns = st.columns(3)
    with filter_columns[0]:
        selected_model = st.selectbox(
            "Model",
            ["All models", *sorted(evaluated["model_name"].unique())],
        )
    with filter_columns[1]:
        selected_task = st.selectbox(
            "Task category",
            ["All task categories", *sorted(evaluated["task_category"].unique())],
        )
    with filter_columns[2]:
        selected_status = st.selectbox(
            "Review status",
            ["All statuses", *sorted(evaluated["review_status"].unique())],
        )
    search_term = st.text_input(
        "Search prompt or response",
        placeholder="Search for a phrase in the prompt or model response",
    )
    queue = evaluated.copy()
    if selected_model != "All models":
        queue = queue[queue["model_name"] == selected_model]
    if selected_task != "All task categories":
        queue = queue[queue["task_category"] == selected_task]
    if selected_status != "All statuses":
        queue = queue[queue["review_status"] == selected_status]
    if search_term.strip():
        matches = (
            queue["prompt"].str.contains(search_term.strip(), case=False, na=False, regex=False)
            | queue["model_response"].str.contains(search_term.strip(), case=False, na=False, regex=False)
        )
        queue = queue[matches]
    st.caption(f"{len(queue):,} records match the selected filters.")
    st.dataframe(
        queue[
            [
                "evaluation_id",
                "model_name",
                "model_version",
                "task_category",
                "reviewer_id",
                *RATING_COLUMNS,
                "weighted_score",
                "rating_coverage",
                "review_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Add a human assessment")
    evaluation_options = sorted(evaluated["evaluation_id"].unique())
    selected_evaluation = st.selectbox(
        "Response to assess",
        evaluation_options,
        key="new_review_evaluation",
    )
    source_row = evaluated[evaluated["evaluation_id"] == selected_evaluation].iloc[0]
    with st.expander("Inspect prompt and model response", expanded=True):
        st.markdown("**Prompt**")
        st.write(source_row["prompt"])
        st.markdown("**Model response**")
        st.write(source_row["model_response"])

    with st.form("add_human_review"):
        reviewer = st.text_input("Reviewer ID", value="reviewer-new")
        rating_cols = st.columns(3)
        new_ratings = {}
        for index, dimension in enumerate(RATING_COLUMNS):
            with rating_cols[index % 3]:
                new_ratings[dimension] = st.select_slider(
                    dimension.replace("_", " ").title(),
                    options=[1, 2, 3, 4, 5],
                    value=3,
                )
        notes = st.text_area(
            "Evidence and reviewer rationale",
            placeholder="Explain the rating, cite evidence, or note a concern.",
        )
        submitted = st.form_submit_button("Save human assessment", type="primary")
        if submitted:
            if not reviewer.strip():
                st.error("Enter a reviewer ID before saving.")
            elif (
                (st.session_state.raw_reviews["evaluation_id"] == selected_evaluation)
                & (st.session_state.raw_reviews["reviewer_id"] == reviewer.strip())
            ).any():
                st.error("This reviewer already has an assessment for the selected response.")
            else:
                new_record = source_row.to_dict()
                new_record.update(new_ratings)
                new_record.update(
                    {
                        "review_id": f"review-{uuid.uuid4().hex[:12]}",
                        "reviewer_id": reviewer.strip(),
                        "review_notes": notes.strip(),
                        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    }
                )
                st.session_state.raw_reviews = validate_reviews(
                    pd.concat(
                        [st.session_state.raw_reviews, pd.DataFrame([new_record])],
                        ignore_index=True,
                    )
                )
                st.success(
                    "Assessment saved in this browser session. Export the data to retain it."
                )
                st.rerun()

elif page == "Model comparison":
    _section_heading(
        "03 / COMPARE",
        "Model and version comparison",
        "Compare descriptive human-review summaries. Account for task mix, reviewer mix and sample size.",
    )
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    chart_data = comparison.dropna(subset=["mean_weighted_score"])
    if not chart_data.empty:
        fig = px.bar(
            chart_data,
            x="model_name",
            y="mean_weighted_score",
            color="model_version",
            barmode="group",
            text_auto=".1f",
            title="Mean weighted human-review score by model",
            color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"],
        )
        fig.update_layout(xaxis_title="Model", yaxis_title="Mean score (0–100)")
        st.plotly_chart(_style_figure(fig), use_container_width=True)

    st.divider()
    st.markdown("#### Matched-prompt comparison")
    st.caption(
        "This comparison includes only exact prompt and task-category matches. "
        "Reviewer ratings are averaged within each model response before comparing models."
    )
    model_labels = sorted(
        evaluated["model_name"].astype(str) + " · " + evaluated["model_version"].astype(str)
    )
    model_labels = sorted(set(model_labels))
    if len(model_labels) < 2:
        st.info("At least two model/version labels are required for a paired comparison.")
    else:
        compare_columns = st.columns(2)
        with compare_columns[0]:
            model_a = st.selectbox("Model A", model_labels, index=0, key="paired_model_a")
        with compare_columns[1]:
            default_b = 1 if len(model_labels) > 1 else 0
            model_b = st.selectbox("Model B", model_labels, index=default_b, key="paired_model_b")
        if model_a == model_b:
            st.warning("Choose two different model/version labels.")
        else:
            paired = paired_model_comparison(evaluated, model_a, model_b)
            if paired.empty:
                st.info("No exact prompt and task-category matches were found for these two model versions.")
            else:
                wins_a = int((paired["winner"] == model_a).sum())
                wins_b = int((paired["winner"] == model_b).sum())
                ties = int((paired["winner"] == "Tie").sum())
                paired_metrics = st.columns(4)
                paired_metrics[0].metric("Matched prompts", f"{len(paired):,}")
                paired_metrics[1].metric("Mean score difference (B − A)", f"{paired['difference_b_minus_a'].mean():+.2f}")
                paired_metrics[2].metric(f"{model_a} wins", f"{wins_a:,}")
                paired_metrics[3].metric(f"{model_b} wins", f"{wins_b:,}")
                fig = px.histogram(
                    paired,
                    x="difference_b_minus_a",
                    color="task_category",
                    nbins=16,
                    barmode="overlay",
                    opacity=0.75,
                    title="Paired score differences across matched prompts",
                    labels={"difference_b_minus_a": "Score difference (B − A)", "task_category": "Task category"},
                )
                fig.add_vline(x=0, line_dash="dash", line_color="#d8ac58")
                st.plotly_chart(_style_figure(fig), use_container_width=True)
                st.dataframe(paired.round(2), use_container_width=True, hide_index=True)
                st.caption(
                    f"Ties: {ties}. This matched-prompt analysis is descriptive; prompt matching does not "
                    "control for every source of task or reviewer variation."
                )

elif page == "Quality assurance":
    _section_heading(
        "04 / QUALITY CONTROL",
        "Quality assurance signals",
        "Use flags as prompts for closer human inspection, not as automatic policy decisions.",
    )
    st.warning(
        "Heuristic flags are prompts for human investigation. They are not factuality checks, "
        "safety classifications or proof of policy violations."
    )
    qa_metrics = st.columns(3)
    qa_metrics[0].metric("Records requiring review", len(flagged))
    qa_metrics[1].metric("Total heuristic flags", int(evaluated["flag_count"].sum()))
    qa_metrics[2].metric(
        "Mean rating coverage",
        f"{evaluated['rating_coverage'].mean() * 100:.1f}%",
    )
    if flagged.empty:
        st.success("No heuristic flags were raised for the current dataset.")
    else:
        st.dataframe(
            flagged[
                [
                    "evaluation_id",
                    "model_name",
                    "reviewer_id",
                    "heuristic_flags",
                    "review_notes",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    st.markdown("#### Reviewer agreement")
    st.caption(
        "Pairwise agreement is calculated only where distinct reviewers rated the same response "
        "and dimension. Agreement does not establish correctness."
    )
    st.dataframe(agreement.round(3), use_container_width=True, hide_index=True)

elif page == "Reviewer calibration":
    _section_heading(
        "05 / REVIEWER QUALITY",
        "Reviewer alignment and adjudication",
        "Inspect how ratings compare with the panel median on responses assessed by multiple reviewers, then record a documented adjudication note.",
    )
    st.info(
        "Alignment statistics describe consistency with the current reviewer panel. "
        "They are not measures of reviewer competence, correctness or ground-truth accuracy."
    )
    if alignment.empty:
        st.warning("No matched ratings are available. At least two reviewers must assess the same response and dimension.")
    else:
        overall_rows = []
        for reviewer_id, group in alignment.groupby("reviewer_id"):
            total = int(group["matched_ratings"].sum())
            overall_rows.append({
                "reviewer_id": reviewer_id,
                "matched_ratings": total,
                "mean_absolute_deviation": float(
                    (group["mean_absolute_deviation"] * group["matched_ratings"]).sum() / total
                ),
                "mean_signed_deviation": float(
                    (group["mean_signed_deviation"] * group["matched_ratings"]).sum() / total
                ),
                "within_one_point_rate": float(
                    (group["within_one_point_rate"] * group["matched_ratings"]).sum() / total
                ),
            })
        overall_alignment = pd.DataFrame(overall_rows).sort_values("reviewer_id")
        alignment_metrics = st.columns(3)
        alignment_metrics[0].metric("Reviewers compared", f"{len(overall_alignment):,}")
        alignment_metrics[1].metric("Matched ratings", f"{int(overall_alignment['matched_ratings'].sum()):,}")
        alignment_metrics[2].metric(
            "Mean distance from panel median",
            f"{float(overall_alignment['mean_absolute_deviation'].mean()):.2f} points",
        )
        left, right = st.columns([1.1, 0.9])
        with left:
            pivot = alignment.pivot(
                index="reviewer_id",
                columns="dimension",
                values="mean_absolute_deviation",
            )
            fig = px.imshow(
                pivot,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Blues",
                title="Mean absolute distance from panel median",
                labels={"x": "Rubric dimension", "y": "Reviewer", "color": "Mean distance"},
            )
            st.plotly_chart(_style_figure(fig, 380), use_container_width=True)
        with right:
            st.markdown("#### Reviewer-level consistency")
            st.dataframe(overall_alignment.round(3), use_container_width=True, hide_index=True)
        st.markdown("#### Dimension-level alignment")
        st.dataframe(alignment.round(3), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Record an adjudication note")
    multi_review_counts = evaluated.groupby("evaluation_id")["reviewer_id"].nunique()
    disputed_ids = sorted(multi_review_counts[multi_review_counts >= 2].index.tolist())
    if not disputed_ids:
        st.caption("Adjudication becomes available when at least two reviewers have assessed the same response.")
    else:
        selected_adjudication = st.selectbox(
            "Response for adjudication",
            disputed_ids,
            key="adjudication_evaluation_id",
        )
        adjudication_rows = evaluated[evaluated["evaluation_id"] == selected_adjudication]
        with st.expander("Inspect reviewer ratings and rationales", expanded=True):
            st.write(adjudication_rows.iloc[0]["prompt"])
            st.write(adjudication_rows.iloc[0]["model_response"])
            st.dataframe(
                adjudication_rows[["reviewer_id", *RATING_COLUMNS, "review_notes"]],
                use_container_width=True,
                hide_index=True,
            )
        with st.form("adjudication_record_form"):
            adjudicator_id = st.text_input("Adjudicator ID")
            outcome = st.selectbox(
                "Adjudication outcome",
                ["Consensus recorded", "Further review required", "No change recommended"],
            )
            adjudication_note = st.text_area(
                "Decision rationale",
                placeholder="Document the evidence considered, remaining disagreement and any follow-up action.",
            )
            adjudication_submitted = st.form_submit_button("Save adjudication note", type="primary")
            if adjudication_submitted:
                if not adjudicator_id.strip() or not adjudication_note.strip():
                    st.error("Enter an adjudicator ID and a rationale before saving.")
                else:
                    st.session_state.adjudications.append({
                        "evaluation_id": selected_adjudication,
                        "adjudicator_id": adjudicator_id.strip(),
                        "outcome": outcome,
                        "note": adjudication_note.strip(),
                        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    })
                    st.success("Adjudication note saved in this browser session. Export the report to retain it.")
                    st.rerun()
    if st.session_state.adjudications:
        st.markdown("#### Recorded adjudication history")
        st.dataframe(
            pd.DataFrame(st.session_state.adjudications),
            use_container_width=True,
            hide_index=True,
        )

else:
    _section_heading(
        "06 / EXPORT",
        "Reports and methodology",
        "Download the current session's evaluation outputs and review how the scores are calculated.",
    )
    st.write(
        "Exports include imported records and assessments added during this browser session. "
        "Download your work before ending the session."
    )
    all_export = csv_bytes(evaluated)
    flagged_export = csv_bytes(flagged if not flagged.empty else evaluated.iloc[0:0])
    detailed_json_export = detailed_report_json_bytes(
        evaluated, weights, st.session_state.adjudications
    )
    html_export = html_report_bytes(
        evaluated, weights, st.session_state.adjudications
    )
    adjudication_frame = pd.DataFrame(
        st.session_state.adjudications,
        columns=["evaluation_id", "adjudicator_id", "outcome", "note", "created_at"],
    )
    adjudication_export = csv_bytes(adjudication_frame)
    export_columns = st.columns(6)
    export_columns[0].download_button(
        "Evaluated records · CSV",
        all_export,
        "evaluated_reviews.csv",
        "text/csv",
        use_container_width=True,
    )
    export_columns[1].download_button(
        "Flagged records · CSV",
        flagged_export,
        "flagged_reviews.csv",
        "text/csv",
        use_container_width=True,
    )
    export_columns[2].download_button(
        "Summary report · JSON",
        summary_json_bytes(evaluated),
        "evaluation_summary.json",
        "application/json",
        use_container_width=True,
    )
    export_columns[3].download_button(
        "Detailed report · JSON",
        detailed_json_export,
        "evaluation_detailed_report.json",
        "application/json",
        use_container_width=True,
    )
    export_columns[4].download_button(
        "Print-ready report · HTML",
        html_export,
        "evaluation_report.html",
        "text/html",
        use_container_width=True,
    )
    export_columns[5].download_button(
        "Adjudication log · CSV",
        adjudication_export,
        "adjudication_log.csv",
        "text/csv",
        use_container_width=True,
    )
    with st.expander("Scoring rubric and interpretation", expanded=True):
        active_total = sum(weights.values())
        normalised_weights = {
            dimension: (value / active_total if active_total else 0.0)
            for dimension, value in weights.items()
        }
        rubric_rows = "\n".join(
            f"| {dimension.replace('_', ' ').title()} | {value:.1%} |"
            for dimension, value in normalised_weights.items()
        )
        st.markdown(
            f"""
            **Active profile:** {st.session_state.rubric_profile}

            | Dimension | Active normalised weight |
            |---|---:|
            {rubric_rows}

            - Human ratings use a 1–5 scale; 1 maps to 0 and 5 maps to 100.
            - Missing dimensions are excluded from the score denominator. Rating coverage discloses
              how much of the rubric weight was actually rated.
            - Matched model comparisons use exact prompt and task-category matches and remain descriptive.
            - Reviewer alignment is measured against the panel median; the panel median is not ground truth.
            - Required-term coverage and reference token-overlap F1 are lexical diagnostics only.
            - Heuristic flags are prompts for human inspection, not safety classifications.
            - Uploaded data, new reviews and adjudication notes remain in Streamlit session state.
            """
        )
    st.markdown(
        f"[Read the full evaluation methodology and scoring rubric]({REPOSITORY_URL}/tree/main/docs)"
    )

st.markdown(
    f"""
    <div class="footer">
      <strong>AI Evaluation &amp; QA Workbench</strong> · Portfolio demonstration · Version 0.4.0<br>
      Synthetic sample data only · No external model API calls · No independent factuality or safety certification<br>
      <a href="{REPOSITORY_URL}" target="_blank">View source code on GitHub ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)
