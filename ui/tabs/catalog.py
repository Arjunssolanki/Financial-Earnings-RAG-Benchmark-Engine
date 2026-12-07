import pandas as pd
import streamlit as st
from ui.state import load_golden_records, get_core_services


def render_catalog_tab():
    orchestrator, _, _ = get_core_services()
    records = load_golden_records()

    st.subheader("Knowledge Base — FinanceBench SEC Filings & Uploaded PDFs")
    st.caption(
        "150 verified SEC 10-K/10-Q evidence passages across major public companies, plus any custom PDFs you upload in the sidebar."
    )

    if not records:
        st.warning("Dataset `data/financebench_merged.jsonl` not found locally.")
        return

    df = pd.DataFrame(
        [
            {
                "ID": r.get("financebench_id", ""),
                "Company": r.get("company", "Unknown"),
                "Question Type": r.get("question_type", "general"),
                "Document": r.get("doc_name", "Unknown"),
                "Evidence Snippet": (
                    r.get("evidence", [{}])[0].get("evidence_text", "")[:240] + "..."
                    if isinstance(r.get("evidence"), list) and r.get("evidence")
                    else ""
                ),
            }
            for r in records
        ]
    )

    all_types = sorted(df["Question Type"].unique().tolist())
    selected_types = st.multiselect(
        "Filter by question category:",
        options=all_types,
        default=all_types,
    )

    all_companies = sorted(df["Company"].unique().tolist())
    selected_companies = st.multiselect(
        "Filter by company (leave empty for all):",
        options=all_companies,
        default=[],
    )

    filtered = df[df["Question Type"].isin(selected_types)]
    if selected_companies:
        filtered = filtered[filtered["Company"].isin(selected_companies)]

    st.dataframe(filtered, use_container_width=True, hide_index=True)

    uploaded_docs = orchestrator.retriever.get_uploaded_pdfs()
    if uploaded_docs:
        st.divider()
        st.markdown("### 📄 Indexed Custom PDFs in ChromaDB")
        for doc in uploaded_docs:
            st.success(f"Ready for querying: **{doc}**")
