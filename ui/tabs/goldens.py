import streamlit as st
from hitl_logger import HitlAuditLogger
from ui.state import load_golden_records, get_core_services


@st.cache_resource
def get_hitl_logger():
    return HitlAuditLogger()


def render_goldens_tab():
    orchestrator, _, db_logger = get_core_services()
    hitl_logger = get_hitl_logger()
    records = load_golden_records()

    st.subheader("🎯 Goldens & 3-Model Live Query Arena")
    st.caption(
        "Test any golden FinanceBench question or query your uploaded PDF across all 3 open-source models side-by-side."
    )

    source_type = st.session_state.get("source_type", "financebench")
    top_k = st.session_state.get("top_k", 4)
    company_filter = st.session_state.get("company_filter", "All")
    doc_filter = st.session_state.get("doc_filter", "All")

    gold_answer_ref = ""
    default_q = ""

    if source_type == "financebench" and records:
        subset = records[:50]
        options = ["Custom Question..."] + [
            f"[{r.get('company', 'N/A')}] {r.get('question', '')[:90]}..."
            for r in subset
        ]
        selected_idx = st.selectbox(
            "Select a Golden Benchmark Question:",
            range(len(options)),
            format_func=lambda i: options[i],
        )
        if selected_idx > 0:
            default_q = subset[selected_idx - 1].get("question", "")
            gold_answer_ref = subset[selected_idx - 1].get("answer", "")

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
            with st.spinner("Running Guardrails & PII Vault -> Vector Search -> 3 Models -> AST Math Check..."):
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

        pii_count = res.get("pii_redacted_count", 0)
        if pii_count > 0:
            st.info(
                f"🔐 **Local PII Vault Active:** Masked **{pii_count}** sensitive entity(ies) before calling Groq APIs and rehydrated locally."
            )

        if res.get("needs_human_review"):
            st.warning(
                f"⚠️ **Human-in-the-Loop Escalation Triggered:** {res.get('escalation_reason')}"
            )
        else:
            st.success(
                f"✅ **Audit Consensus Verified:** {res.get('escalation_reason')}"
            )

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

                ast_checks = m_out.get("ast_verified_math", [])
                if ast_checks:
                    formatted_checks = ", ".join(
                        [f"`{c['expression']} = {c['ast_result']}`" for c in ast_checks]
                    )
                    st.caption(f"🧮 **AST Verified Math:** {formatted_checks}")

                if st.button("👍 Vote Best Model", key=f"vote_{idx}_{m_out['model_id']}"):
                    db_logger.log_user_feedback(
                        source_type=source_type,
                        question=asked_q,
                        winning_model_label=m_out["model_label"],
                        winning_model_id=m_out["model_id"],
                    )
                    st.toast(f"Saved vote for {m_out['model_label']} to MySQL!")

        if res.get("needs_human_review"):
            st.divider()
            st.markdown("### 🧑‍⚖️ Human-in-the-Loop Audit Sign-Off")
            with st.form("hitl_signoff_form"):
                model_choices = [m["model_label"] for m in res["model_outputs"]] + ["Manual Override"]
                chosen_model = st.selectbox("Select Authoritative Source:", model_choices)
                default_val = ""
                for m in res["model_outputs"]:
                    if m["model_label"] == chosen_model:
                        default_val = str(m.get("extracted_value", ""))
                approved_val = st.text_input("Approved Final Figure:", value=default_val)
                reviewer_notes = st.text_input(
                    "Auditor Sign-Off Notes:",
                    placeholder="e.g., Verified against Note 12 table on Page 59.",
                )
                submitted = st.form_submit_button("✅ Approve & Log Audit Sign-Off to MySQL")
                if submitted:
                    esc_id = hitl_logger.log_escalation(
                        source_type=source_type,
                        question=asked_q,
                        escalation_reason=res.get("escalation_reason", ""),
                        approved_value=approved_val,
                        approved_model=chosen_model,
                        reviewer_notes=reviewer_notes,
                    )
                    st.success(f"Audit escalation **{esc_id}** signed off and saved to MySQL!")
