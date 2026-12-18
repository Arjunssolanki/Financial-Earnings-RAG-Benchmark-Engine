import os
import json
import streamlit as st
from dotenv import load_dotenv

from s3_manager import S3Manager
from ingest import FinancialDocumentIngestor
from orchestrator import FinancialRAGOrchestrator
from db_logger import MySQLTelemetryLogger

load_dotenv()


@st.cache_resource
def get_core_services():
    orch = FinancialRAGOrchestrator()
    ingestor = FinancialDocumentIngestor.__new__(FinancialDocumentIngestor)
    ingestor.dataset_path = "data/financebench_merged.jsonl"
    ingestor.vector_db_path = "./vector_db"
    ingestor.collection_name = "financebench_sec_filings"
    ingestor.pdf_collection_name = "uploaded_financial_pdfs"
    ingestor.embedding_model_name = "BAAI/bge-small-en-v1.5"
    ingestor.embedder = orch.retriever.embedder
    ingestor.chroma_client = orch.retriever.chroma_client
    db = MySQLTelemetryLogger()
    return orch, ingestor, db


@st.cache_data
def load_golden_records():
    path = "data/financebench_merged.jsonl"
    if not os.path.exists(path):
        S3Manager().ensure_dataset_available(local_path=path)
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def init_session_state():
    if "groq_api_key" not in st.session_state:
        st.session_state["groq_api_key"] = os.getenv("GROQ_API_KEY", "")
    if "judge_groq_key" not in st.session_state:
        st.session_state["judge_groq_key"] = ""
    if "source_type" not in st.session_state:
        st.session_state["source_type"] = "financebench"
    if "top_k" not in st.session_state:
        st.session_state["top_k"] = 4
    if "company_filter" not in st.session_state:
        st.session_state["company_filter"] = "All"
    if "doc_filter" not in st.session_state:
        st.session_state["doc_filter"] = "All"
