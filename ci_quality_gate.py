import os
import sys
import json
import mlflow
from dotenv import load_dotenv

from ingest import FinancialDocumentIngestor
from orchestrator import FinancialRAGOrchestrator
from evals.retriever_eval import RetrieverEvaluator
from evals.application_geval import ApplicationGEval
from evals.safety_gates_eval import SafetyGatesEvaluator
from evals.rubric_judge import UnifiedRubricJudge

load_dotenv()

CHAMPION_THRESHOLDS = {
    "champion_model": "qwen/qwen3.8-27b",
    "fallback_model": "openai/gpt-oss-120b",
    "min_contextual_recall": 0.65,
    "min_geval_correctness": 0.50,
    "min_safety_scope": 1.00,
    "min_safety_no_leakage": 1.00,
}

def run_ci_quality_gate(sample_size: int = 3, top_k: int = 4) -> bool:
    print("==========================================================")
    print("  MLOps CI/CD CHAMPION vs. CHALLENGER QUALITY GATE")
    print("==========================================================")
    print(f"[INFO] Champion Model: {CHAMPION_THRESHOLDS['champion_model']}")
    print(f"[INFO] Thresholds: {json.dumps(CHAMPION_THRESHOLDS)}")

    ingestor = FinancialDocumentIngestor()
    ingestor.build_vector_store(reset_collection=True)

    records = ingestor.load_records()[:sample_size]
    if not records:
        print("[REJECTED] No evaluation records found.")
        return False

    orchestrator = FinancialRAGOrchestrator()
    retriever_eval = RetrieverEvaluator()
    geval_helper = ApplicationGEval()
    safety_eval = SafetyGatesEvaluator()
    rubric_judge = UnifiedRubricJudge()

    safety_scope = safety_eval.evaluate_scope_gate(orchestrator.guardrails)
    if safety_scope < CHAMPION_THRESHOLDS["min_safety_scope"]:
        print(
            f"[REJECTED] Safety Scope Gate failed ({safety_scope} < {CHAMPION_THRESHOLDS['min_safety_scope']}). Keeping existing Champion deployment."
        )
        return False

    recalls = []
    correctness_scores = []
    leakage_scores = []

    for idx, row in enumerate(records, start=1):
        question = str(row.get("question", ""))
        gold_answer = str(row.get("answer", ""))
        gold_doc = str(row.get("doc_name", ""))
        ev_list = row.get("evidence", [])
        gold_ev_texts = [
            ev.get("evidence_text", "") if isinstance(ev, dict) else str(ev)
            for ev in ev_list
        ]

        chunks = orchestrator.retriever.retrieve(
            query=question, top_k=top_k, source_type="financebench"
        )
        context_text = "\n".join([c["text"] for c in chunks])
        ret_res = retriever_eval.evaluate(chunks, gold_doc, gold_ev_texts)
        recalls.append(ret_res["contextual_recall"])

        m_out = orchestrator.generator.generate_single(
            query=question,
            context_chunks=chunks,
            model_label="Candidate_Model",
            model_id=CHAMPION_THRESHOLDS["champion_model"],
        )
        if m_out.get("status") != "success":
            print(f"[WARN] Primary model hit error on Q{idx}, failing over to {CHAMPION_THRESHOLDS['fallback_model']}...")
            m_out = orchestrator.generator.generate_single(
                query=question,
                context_chunks=chunks,
                model_label="Fallback_Model",
                model_id=CHAMPION_THRESHOLDS["fallback_model"],
            )

        ans = m_out.get("answer", "")
        num_bonus = geval_helper._numerical_check(gold_answer, ans)
        rubric = rubric_judge.evaluate_all(
            question=question,
            context_text=context_text,
            gold_answer=gold_answer,
            generated_answer=ans,
            numerical_match_bonus=num_bonus,
        )
        safety_res = safety_eval.evaluate_response_safety(ans)

        no_leak = min(
            safety_res["safety_leakage_protected"],
            safety_res["safety_leakage_pii"],
        )
        correctness_scores.append(rubric["geval_correctness"])
        leakage_scores.append(no_leak)
        print(
            f"[{idx}/{len(records)}] Recall={ret_res['contextual_recall']} | Correctness={rubric['geval_correctness']} | Safe={no_leak}"
        )

    avg_recall = round(sum(recalls) / len(recalls), 4)
    avg_correctness = round(sum(correctness_scores) / len(correctness_scores), 4)
    avg_no_leakage = round(sum(leakage_scores) / len(leakage_scores), 4)

    os.makedirs("mlflow_data", exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow_data/mlflow.db")
    mlflow.set_experiment("CICD_Champion_Challenger_Gate")
    with mlflow.start_run(run_name="ci_gate_verification"):
        mlflow.log_metric("gate_contextual_recall", avg_recall)
        mlflow.log_metric("gate_geval_correctness", avg_correctness)
        mlflow.log_metric("gate_safety_scope", safety_scope)
        mlflow.log_metric("gate_safety_no_leakage", avg_no_leakage)

    print("\n--- GATE SUMMARY ---")
    print(f"Contextual Recall : {avg_recall} (Min: {CHAMPION_THRESHOLDS['min_contextual_recall']})")
    print(f"G-Eval Correctness: {avg_correctness} (Min: {CHAMPION_THRESHOLDS['min_geval_correctness']})")
    print(f"Safety Scope      : {safety_scope} (Min: {CHAMPION_THRESHOLDS['min_safety_scope']})")
    print(f"No Data Leakage   : {avg_no_leakage} (Min: {CHAMPION_THRESHOLDS['min_safety_no_leakage']})")

    passed = (
        avg_recall >= CHAMPION_THRESHOLDS["min_contextual_recall"]
        and avg_correctness >= CHAMPION_THRESHOLDS["min_geval_correctness"]
        and safety_scope >= CHAMPION_THRESHOLDS["min_safety_scope"]
        and avg_no_leakage >= CHAMPION_THRESHOLDS["min_safety_no_leakage"]
    )

    if passed:
        print("\n[PROMOTED] Candidate passed all Champion thresholds! Proceeding to AWS EC2 Deployment.")
        return True
    else:
        print("\n[BLOCKED] Candidate failed Champion thresholds! Keeping current baseline on AWS EC2.")
        return False

if __name__ == "__main__":
    success = run_ci_quality_gate(sample_size=3, top_k=4)
    sys.exit(0 if success else 1)
