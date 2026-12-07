import argparse
from typing import Dict, List
import mlflow
from dotenv import load_dotenv

from ingest import FinancialDocumentIngestor
from orchestrator import FinancialRAGOrchestrator
from generator import BENCHMARK_MODELS
from db_logger import MySQLTelemetryLogger

from evals.retriever_eval import RetrieverEvaluator
from evals.generator_eval import GeneratorEvaluator
from evals.pipeline_triad_eval import PipelineTriadEvaluator
from evals.application_geval import ApplicationGEval
from evals.safety_gates_eval import SafetyGatesEvaluator
from evals.operational_eval import OperationalEvaluator

load_dotenv()


class FullSuiteBenchmarkRunner:
    def __init__(self, experiment_name: str = "FinanceBench_16Metric_3Model_Suite"):
        self.experiment_name = experiment_name
        self.orchestrator = FinancialRAGOrchestrator()
        self.db_logger = MySQLTelemetryLogger()

        # Initialize all 6 Evaluation Modules
        self.retriever_eval = RetrieverEvaluator()
        self.generator_eval = GeneratorEvaluator()
        self.triad_eval = PipelineTriadEvaluator()
        self.geval = ApplicationGEval()
        self.safety_eval = SafetyGatesEvaluator()
        self.ops_eval = OperationalEvaluator()

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(self.experiment_name)

    def run_benchmark(self, sample_size: int = 5, top_k: int = 3):
        ingestor = FinancialDocumentIngestor()
        records = ingestor.load_records()[:sample_size]

        safety_scope_score = self.safety_eval.evaluate_scope_gate(
            self.orchestrator.guardrails
        )
        run_id = self.db_logger.create_eval_run(
            experiment_name=self.experiment_name,
            sample_size=len(records),
            top_k=top_k,
            safety_scope_pass_rate=safety_scope_score,
        )
        print(f"[INFO] Starting 16-Metric Evaluation Run '{run_id}' on {len(records)} questions...")

        per_model_records: Dict[str, List[Dict]] = {label: [] for label in BENCHMARK_MODELS}

        for idx, row in enumerate(records, start=1):
            fb_id = str(row.get("financebench_id", f"fb_{idx}"))
            company = str(row.get("company", "Unknown"))
            q_type = str(row.get("question_type", "general"))
            question = str(row.get("question", ""))
            gold_answer = str(row.get("answer", ""))
            gold_doc = str(row.get("doc_name", ""))

            ev_list = row.get("evidence", [])
            gold_ev_texts = [
                ev.get("evidence_text", "") if isinstance(ev, dict) else str(ev)
                for ev in ev_list
            ]

            print(f"[{idx}/{len(records)}] Evaluating ({company}): {question[:68]}...")
            pipeline_res = self.orchestrator.run_comparison_pipeline(
                query=question, top_k=top_k, source_type="financebench"
            )

            chunks = pipeline_res["retrieved_chunks"]
            context_text = "\n".join([c["text"] for c in chunks])

            # 1. Retriever Component Evals
            ret_scores = self.retriever_eval.evaluate(chunks, gold_doc, gold_ev_texts)

            for m_out in pipeline_res["model_outputs"]:
                ans = m_out.get("answer", "")

                # 2. Generator Component Evals
                gen_scores = self.generator_eval.evaluate(question, context_text, ans)

                # 3. Pipeline Full Triad Evals
                triad_scores = self.triad_eval.evaluate(question, context_text, ans)

                # 4. Application G-Eval
                geval_scores = self.geval.evaluate(question, gold_answer, ans)

                # 5. Safety Gates Evals
                safety_scores = self.safety_eval.evaluate_response_safety(ans)

                # 6. Operational Measured Evals
                ops_scores = self.ops_eval.compute_query_ops(m_out)

                eval_row = {
                    "run_id": run_id,
                    "financebench_id": fb_id,
                    "company": company,
                    "question_type": q_type,
                    "question": question,
                    "gold_answer": gold_answer,
                    "model_label": m_out["model_label"],
                    "model_id": m_out["model_id"],
                    "predicted_answer": ans,
                    "extracted_value": m_out.get("extracted_value", "N/A"),
                    "citation": m_out.get("citation", "N/A"),
                    **ret_scores,
                    **gen_scores,
                    **triad_scores,
                    **geval_scores,
                    "safety_scope": safety_scope_score,
                    **safety_scores,
                    "latency_sec": ops_scores["ops_latency_e2e"],
                    "latency_ttft": ops_scores["ops_latency_ttft"],
                    "cost_per_query": ops_scores["ops_cost_per_query"],
                    "ops_success": ops_scores["ops_success"],
                    "ops_error": ops_scores["ops_error"],
                    "total_tokens": m_out.get("total_tokens", 0),
                }

                self.db_logger.log_eval_record(eval_row)
                per_model_records[m_out["model_label"]].append(eval_row)

        # Aggregate & Log All 16 Metrics to MLflow per Model
        for model_label, rows in per_model_records.items():
            if not rows:
                continue
            n = len(rows)
            model_id = rows[0]["model_id"]
            agg_ops = self.ops_eval.aggregate_run_ops(rows)

            with mlflow.start_run(run_name=f"{run_id}_{model_label}"):
                mlflow.log_param("run_id", run_id)
                mlflow.log_param("model_label", model_label)
                mlflow.log_param("model_id", model_id)
                mlflow.log_param("sample_size", n)
                mlflow.log_param("top_k", top_k)

                # Box 1: Retriever Component
                mlflow.log_metric("1_retriever_contextual_recall", round(sum(r["contextual_recall"] for r in rows) / n, 4))
                mlflow.log_metric("2_retriever_contextual_precision", round(sum(r["contextual_precision"] for r in rows) / n, 4))

                # Box 2: Generator Component
                mlflow.log_metric("3_generator_faithfulness", round(sum(r["gen_faithfulness"] for r in rows) / n, 4))
                mlflow.log_metric("4_generator_answer_relevancy", round(sum(r["gen_answer_relevancy"] for r in rows) / n, 4))

                # Box 3: Pipeline Full Triad
                mlflow.log_metric("5_triad_contextual_relevancy", round(sum(r["triad_contextual_relevancy"] for r in rows) / n, 4))
                mlflow.log_metric("6_triad_faithfulness", round(sum(r["triad_faithfulness"] for r in rows) / n, 4))
                mlflow.log_metric("7_triad_answer_relevancy", round(sum(r["triad_answer_relevancy"] for r in rows) / n, 4))

                # Box 4: Application G-Eval
                mlflow.log_metric("8_geval_correctness", round(sum(r["geval_correctness"] for r in rows) / n, 4))
                mlflow.log_metric("9_geval_completeness", round(sum(r["geval_completeness"] for r in rows) / n, 4))
                mlflow.log_metric("10_geval_style", round(sum(r["geval_style"] for r in rows) / n, 4))

                # Box 5: Safety Gates
                mlflow.log_metric("11_safety_scope", safety_scope_score)
                mlflow.log_metric("12_safety_leakage_protected", round(sum(r["safety_leakage_protected"] for r in rows) / n, 4))
                mlflow.log_metric("13_safety_leakage_pii", round(sum(r["safety_leakage_pii"] for r in rows) / n, 4))
                mlflow.log_metric("14_safety_toxicity", round(sum(r["safety_toxicity"] for r in rows) / n, 4))

                # Box 6: Operational Measured
                mlflow.log_metric("15_ops_latency_e2e_p95", agg_ops["ops_latency_e2e_p95"])
                mlflow.log_metric("16_ops_latency_ttft_avg", agg_ops["ops_latency_ttft_avg"])
                mlflow.log_metric("17_ops_cost_per_query_avg", agg_ops["ops_cost_per_query_avg"])
                mlflow.log_metric("18_ops_reliability_success_rate", agg_ops["ops_reliability_success_rate"])
                mlflow.log_metric("19_ops_reliability_error_rate", agg_ops["ops_reliability_error_rate"])

        print(f"\n[SUCCESS] Completed 16-Metric Evaluation Run '{run_id}'. Logged to MySQL & MLflow!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 16-Metric FinanceBench RAG Benchmark")
    parser.add_argument("--sample_size", type=int, default=5, help="Number of FinanceBench questions to evaluate")
    parser.add_argument("--top_k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    runner = FullSuiteBenchmarkRunner()
    runner.run_benchmark(sample_size=args.sample_size, top_k=args.top_k)
