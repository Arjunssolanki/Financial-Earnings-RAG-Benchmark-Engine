import streamlit as st
from run_evals import FullSuiteBenchmarkRunner


def render_pipeline_tab():
    st.subheader("🚀 Run 16-Metric 3-Tier Evaluation Pipeline")
    st.caption(
        "Executes all 6 evaluation modules across all 3 open-source models and logs results to MySQL & MLflow."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(
            "**1. Retriever · Component**\n- `contextual_recall`\n- `contextual_precision`"
        )
        st.info(
            "**2. Generator · Component**\n- `faithfulness`\n- `answer_relevancy`"
        )
    with col2:
        st.info(
            "**3. Pipeline · Full Triad**\n- `contextual_relevancy`\n- `faithfulness`\n- `answer_relevancy`"
        )
        st.info(
            "**4. Application · G-Eval**\n- `correctness`\n- `completeness`\n- `style`"
        )
    with col3:
        st.info(
            "**5. Safety · Gates**\n- `scope` & `leakage_protected`\n- `leakage_pii` & `toxicity`"
        )
        st.info(
            "**6. Operational · Measured**\n- `latency_e2e_p95` & `latency_ttft`\n- `cost_per_query` & `reliability`"
        )

    st.divider()
    c_cfg1, c_cfg2 = st.columns(2)
    sample_size = c_cfg1.slider(
        "Number of FinanceBench Golden Questions to Evaluate:",
        min_value=2,
        max_value=50,
        value=5,
    )
    top_k = c_cfg2.slider(
        "Top-K Chunks for Retrieval:",
        min_value=1,
        max_value=6,
        value=st.session_state.get("top_k", 3),
    )

    if st.button("▶️ Start 16-Metric Benchmark Run", type="primary"):
        if not st.session_state.get("groq_api_key"):
            st.error("Missing GROQ_API_KEY! Please add it in the left sidebar first.")
        else:
            with st.spinner(
                f"Evaluating {sample_size} questions across 3 models (logging to MySQL & MLflow)..."
            ):
                runner = FullSuiteBenchmarkRunner()
                runner.run_benchmark(sample_size=sample_size, top_k=top_k)
            st.success(
                "Evaluation run completed! Switch to the **📊 Results** tab to inspect your updated leaderboard."
            )
