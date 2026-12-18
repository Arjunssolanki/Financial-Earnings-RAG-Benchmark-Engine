import pandas as pd
import plotly.express as px
import streamlit as st
from hitl_logger import HitlAuditLogger
from ui.state import get_core_services

@st.cache_resource
def get_hitl_logger():
    return HitlAuditLogger()

def render_results_tab():
    _, _, db_logger = get_core_services()
    hitl_logger = get_hitl_logger()
    st.subheader("📊 16-Metric Evaluation Results & Model Leaderboard")

    eval_rows = db_logger.fetch_all_eval_results()
    vote_rows = db_logger.fetch_user_votes()
    esc_rows = hitl_logger.fetch_escalations()

    if not eval_rows and not esc_rows:
        st.warning(
            "No evaluation records found in MySQL yet. Go to **🚀 Run Evaluation** to run your first batch."
        )
        return

    if eval_rows:
        df = pd.DataFrame(eval_rows)

        summary = (
            df.groupby("model_label", as_index=False)
            .agg(
                Questions=("id", "count"),
                Ctx_Recall=("contextual_recall", "mean"),
                Ctx_Precision=("contextual_precision", "mean"),
                Gen_Faithfulness=("gen_faithfulness", "mean"),
                Gen_Relevancy=("gen_answer_relevancy", "mean"),
                Triad_Ctx_Rel=("triad_contextual_relevancy", "mean"),
                Triad_Faith=("triad_faithfulness", "mean"),
                Triad_Ans_Rel=("triad_answer_relevancy", "mean"),
                GEval_Correct=("geval_correctness", "mean"),
                GEval_Complete=("geval_completeness", "mean"),
                GEval_Style=("geval_style", "mean"),
                Safety_Scope=("safety_scope", "mean"),
                No_Leakage=("safety_leakage_protected", "mean"),
                No_PII=("safety_leakage_pii", "mean"),
                Toxicity=("safety_toxicity", "mean"),
                Latency_P95_s=("latency_sec", lambda x: x.quantile(0.95)),
                TTFT_Avg_s=("latency_ttft", "mean"),
                Cost_Per_Q=("cost_per_query", "mean"),
                Success_Rate=("ops_success", "mean"),
            )
            .round(4)
        )

        best_correct = summary.loc[summary["GEval_Correct"].idxmax()]
        best_faith = summary.loc[summary["Triad_Faith"].idxmax()]
        fastest = summary.loc[summary["Latency_P95_s"].idxmin()]
        cheapest = summary.loc[summary["Cost_Per_Q"].idxmin()]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "🏆 Best G-Eval Correctness",
            best_correct["model_label"].split(" ")[0],
            f"{best_correct['GEval_Correct']*100:.1f}%",
        )
        k2.metric(
            "🛡️ Best Triad Faithfulness",
            best_faith["model_label"].split(" ")[0],
            f"{best_faith['Triad_Faith']*100:.1f}%",
        )
        k3.metric(
            "⚡ Fastest P95 Latency",
            fastest["model_label"].split(" ")[0],
            f"{fastest['Latency_P95_s']:.2f}s",
        )
        k4.metric(
            "💰 Lowest Cost / Query",
            cheapest["model_label"].split(" ")[0],
            f"${cheapest['Cost_Per_Q']:.5f}",
        )

        st.divider()
        st.markdown("### 📋 Complete 16-Metric Comparison Table")
        st.dataframe(summary, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            qual_melt = summary.melt(
                id_vars="model_label",
                value_vars=[
                    "GEval_Correct",
                    "GEval_Complete",
                    "Triad_Faith",
                    "Triad_Ans_Rel",
                    "Ctx_Recall",
                ],
                var_name="Metric",
                value_name="Score",
            )
            fig1 = px.bar(
                qual_melt,
                x="Metric",
                y="Score",
                color="model_label",
                barmode="group",
                title="Quality & RAG Triad Scores (Higher = Better)",
            )
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            ops_melt = summary.melt(
                id_vars="model_label",
                value_vars=["Latency_P95_s", "TTFT_Avg_s"],
                var_name="Metric",
                value_name="Seconds",
            )
            fig2 = px.bar(
                ops_melt,
                x="Metric",
                y="Seconds",
                color="model_label",
                barmode="group",
                title="Operational Latency: E2E P95 vs. TTFT (Lower = Better)",
            )
            st.plotly_chart(fig2, use_container_width=True)

        if vote_rows:
            st.markdown("### 🗳️ Arena Human Preference Votes")
            vote_df = pd.DataFrame(vote_rows)
            fig_v = px.pie(
                vote_df,
                names="winning_model_label",
                values="votes",
                title="User Voted Best Model Share",
            )
            st.plotly_chart(fig_v, use_container_width=True)

        st.divider()
        st.markdown("### 🔍 Question-Level Audit & Error Drilldown")
        f1, f2 = st.columns(2)
        sel_model = f1.selectbox(
            "Filter by Model:", ["All"] + sorted(df["model_label"].unique().tolist())
        )
        only_err = f2.checkbox("Show Only Low Correctness (< 0.8)")

        filtered = df.copy()
        if sel_model != "All":
            filtered = filtered[filtered["model_label"] == sel_model]
        if only_err:
            filtered = filtered[filtered["geval_correctness"] < 0.8]

        cols_to_show = [
            "run_id",
            "company",
            "question_type",
            "model_label",
            "question",
            "gold_answer",
            "predicted_answer",
            "extracted_value",
            "geval_correctness",
            "triad_faithfulness",
            "contextual_recall",
            "latency_sec",
        ]
        st.dataframe(filtered[cols_to_show], use_container_width=True, hide_index=True)

        csv_data = filtered[cols_to_show].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Audit Results (CSV)",
            data=csv_data,
            file_name="financebench_eval_audit.csv",
            mime="text/csv",
        )

    if esc_rows:
        st.divider()
        st.markdown("### 🧑‍⚖️ Human-in-the-Loop Audit Sign-Off Log")
        esc_df = pd.DataFrame(esc_rows)
        esc_cols = [
            "escalation_id",
            "source_type",
            "question",
            "escalation_reason",
            "approved_value",
            "approved_model",
            "reviewer_notes",
            "status",
            "created_at",
        ]
        available_cols = [c for c in esc_cols if c in esc_df.columns]
        st.dataframe(esc_df[available_cols], use_container_width=True, hide_index=True)
