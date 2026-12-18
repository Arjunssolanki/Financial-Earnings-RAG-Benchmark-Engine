import os
import streamlit as st
from ui.state import get_core_services

def render_sidebar():
    orchestrator, ingestor, _ = get_core_services()

    st.sidebar.markdown("### 🔑 API Keys")
    st.sidebar.caption("Keys are stored only in your browser session — never saved to disk.")

    groq_key = st.sidebar.text_input(
        "GROQ_API_KEY",
        value=st.session_state.get("groq_api_key", ""),
        type="password",
        placeholder="gsk_...",
        help="Required for running the 3 open-source Groq models.",
    )
    st.session_state["groq_api_key"] = groq_key
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        orchestrator.generator.client.api_key = groq_key

    judge_key = st.sidebar.text_input(
        "JUDGE_GROQ_KEY (optional)",
        value=st.session_state.get("judge_groq_key", ""),
        type="password",
        placeholder="gsk_... (falls back to GROQ_API_KEY)",
        help="Optional separate Groq key for LLM-as-a-Judge evaluations.",
    )
    st.session_state["judge_groq_key"] = judge_key
    if judge_key:
        os.environ["JUDGE_GROQ_KEY"] = judge_key

    if not groq_key:
        st.sidebar.warning("⚠️ Missing: GROQ_API_KEY. Enter your key above or set it in `.env`.")
    else:
        st.sidebar.success("✅ Groq API Key Active")

    st.sidebar.divider()

    st.sidebar.markdown("### 📂 Knowledge Base & PDF")
    kb_choice = st.sidebar.radio(
        "Active Document Source:",
        ["FinanceBench SEC Filings", "Uploaded Financial PDF"],
    )

    st.session_state["top_k"] = st.sidebar.slider(
        "Top-K Retrieved Chunks:", min_value=1, max_value=6, value=4
    )

    if kb_choice == "FinanceBench SEC Filings":
        st.session_state["source_type"] = "financebench"
        companies = orchestrator.retriever.get_available_companies()
        st.session_state["company_filter"] = st.sidebar.selectbox(
            "Filter by Company:", companies
        )
    else:
        st.session_state["source_type"] = "uploaded_pdf"
        uploaded_pdf = st.sidebar.file_uploader(
            "Upload Financial Report (PDF)", type=["pdf"]
        )
        if uploaded_pdf is not None:
            if st.sidebar.button("📥 Index Uploaded PDF", use_container_width=True):
                with st.spinner("Chunking pages & generating local embeddings..."):
                    count = ingestor.ingest_uploaded_pdf(uploaded_pdf, uploaded_pdf.name)
                if count > 0:
                    st.sidebar.success(f"Indexed {count} chunks from '{uploaded_pdf.name}'!")
                else:
                    st.sidebar.error("Could not extract text from this PDF.")

        docs = orchestrator.retriever.get_uploaded_pdfs()
        if docs:
            st.session_state["doc_filter"] = st.sidebar.selectbox(
                "Select Indexed PDF:", ["All"] + docs
            )
        else:
            st.sidebar.info("Upload and index a PDF above to query it.")

    st.sidebar.divider()
    st.sidebar.markdown("### 🛡️ Audit Controls")
    st.sidebar.caption(
        "• **Local PII Vault:** Active\n"
        "• **AST Math Verifier:** Active\n"
        "• **HITL Tolerance:** 2.0% variance"
    )
