import streamlit as st
from ui.state import load_golden_records, get_core_services


def render_goldens_tab():
    orchestrator, _, db_logger = get_core_services()
    records = load_golden_records()

    st.subheader("🎯 Goldens & 3-Model Live Query Arena")
    st.caption(
        "Test any golden FinanceBench question or query your uploaded PDF across all 3 open-source models side-by-side."
    )

    source_type = st.session_state.get("source_type", "financebench")
    top_k = st.session_state.get("top_k", 3)
    company_filter = st.session_state.get("company_filter", "All")
    doc_filter = st.session_state.get("doc_filter", "All")

    gold_answer_ref = ""
    default_q = ""

    if source_type == "financebench" and records:
        options = ["Custom Question..."] + [
            f"[{r.get('company', 'N/A')}] {r.get('question', '')[:90]}..."
            for r in records[:50]
        ]
        choice = st.selectbox("Select a Golden Benchmark Question:", options)
        if choice != "Custom Question...":
            idx = options.index(choice) - 1
            default_q = records[idx].get("question", "")
            gold_answer_ref = records[idx].get("answer", "")

    query = st.text_area(
        "Financial Audit Query:",
        value=default_q,
        height=85,
        placeholder="e.g., What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
    )

    if st.button("⚔️ Run 3-Model Comparison", type="primary"):
        if not query.strip():
            st.warning("Please enter a question first.")
        elif not st.session_state.get("groq_api_key"):
            st.error("Missing GROQ_API_KEY! Please enter it in the left sidebar.")
        else:
            with st.spinner("Running Guardrails -> Vector Search -> 3 Open-Source Models..."):
                res = orchestrator.run_comparison_pipeline(
                    query=query,
                    top_k=top_k,
                    company_filter=company_filter,
                    source_type=source_type,
                    doc_filter=doc_filter,
                )
            st.session_state["arena_res"] = res
            st.session_state["arena_query"] = query
            st.session_state["arena_gold"] = gold_answer_ref

    if "arena_res" in st.session_state:
        res = st.session_state["arena_res"]
        asked_q = st.session_state["arena_query"]
        stored_gold = st.session_state.get("arena_gold", "")

        if res["blocked"]:
            st.error(
                f"🛡️ Blocked by Safety Gate ({res['guardrail_category']}): {res['message']}"
            )
            return

        if stored_gold:
            st.info(f"**Verified Ground-Truth Answer (Golden Reference):** {stored_gold}")

        with st.expander(
            f"📚 Inspect Retrieved Evidence Chunks ({len(res['retrieved_chunks'])} chunks)",
            expanded=False,
        ):
            for i, c in enumerate(res["retrieved_chunks"], 1):
                meta = c["metadata"]
                st.markdown(
                    f"**Rank {i}** | Similarity: `{c['similarity_score']}` | Doc: `{meta.get('doc_name')}` | Page: `{meta.get('page_num')}`"
                )
                st.text(c["text"])
                st.divider()

        st.markdown("### 🤖 Side-by-Side Model Outputs")
        cols = st.columns(3)
        for idx, m_out in enumerate(res["model_outputs"]):
            with cols[idx]:
                st.markdown(f"#### {m_out['model_label']}")
                c1, c2 = st.columns(2)
                c1.metric("Latency", f"{m_out['latency_sec']}s")
                c2.metric("Tokens", f"{m_out['total_tokens']}")

                st.success(f"**Extracted Figure:** {m_out['extracted_value']}")
                st.markdown(f"**Answer:** {m_out['answer']}")
                st.caption(f"📌 **Citation:** {m_out['citation']}")
                st.caption(f"🧠 **Reasoning:** {m_out['reasoning']}")

                if st.button("👍 Vote Best Model", key=f"vote_{idx}_{m_out['model_id']}"):
                    db_logger.log_user_feedback(
                        source_type=source_type,
                        question=asked_q,
                        winning_model_label=m_out["model_label"],
                        winning_model_id=m_out["model_id"],
                    )
                    st.toast(f"Saved vote for {m_out['model_label']} to MySQL!")
