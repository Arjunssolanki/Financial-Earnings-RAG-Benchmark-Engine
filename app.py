"""Financial Earnings RAG Benchmark Engine — streamlit run app.py"""
import streamlit as st

from ui.state import init_session_state
from ui.sidebar import render_sidebar
from ui.tabs.catalog import render_catalog_tab
from ui.tabs.goldens import render_goldens_tab
from ui.tabs.pipeline import render_pipeline_tab
from ui.tabs.results import render_results_tab

st.set_page_config(
    page_title="Financial Earnings RAG Benchmark Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Financial Earnings — RAG Evaluation & 3-Model Benchmark Engine")
st.caption(
    "Audit SEC filings and uploaded PDFs across **3 Open-Source LLMs** (`GPT-OSS-20B`, `Qwen3.8-27B`, `GPT-OSS-120B`), "
    "evaluated with a **16-Metric Suite** logged to **MySQL**, **MLflow**, and **AWS S3**."
)

init_session_state()
render_sidebar()

tab_catalog, tab_goldens, tab_pipeline, tab_results = st.tabs(
    ["📚 Catalog", "🎯 Goldens & Arena", "🚀 Run Evaluation", "📊 Results"]
)

with tab_catalog:
    render_catalog_tab()

with tab_goldens:
    render_goldens_tab()

with tab_pipeline:
    render_pipeline_tab()

with tab_results:
    render_results_tab()
