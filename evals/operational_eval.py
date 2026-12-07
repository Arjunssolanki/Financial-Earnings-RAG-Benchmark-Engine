# Latency E2E P95, TTFT, Cost per Query, Reliability
from typing import Dict, List
import numpy as np


class OperationalEvaluator:
    """Computes Operational Metrics: E2E P95 Latency, TTFT estimate, Cost per Query, Success & Error Rates."""

    # Reference blended token rates ($ per 1M tokens) for cost benchmarking
    MODEL_RATE_PER_1M_TOKENS = {
        "openai/gpt-oss-20b": 0.15,
        "qwen/qwen3.8-27b": 0.30,
        "openai/gpt-oss-120b": 0.60,
    }

    def compute_query_ops(self, model_output: Dict) -> Dict[str, float]:
        status = model_output.get("status", "error")
        latency_e2e = float(model_output.get("latency_sec", 0.0))
        total_tokens = int(model_output.get("total_tokens", 0))
        prompt_tokens = int(model_output.get("prompt_tokens", 0))
        model_id = model_output.get("model_id", "")

        # Estimate Time-To-First-Token (TTFT) based on prompt prefill overhead
        ttft_est = round(min(latency_e2e, 0.08 + (prompt_tokens / 10000.0) * 0.25), 4)

        rate = self.MODEL_RATE_PER_1M_TOKENS.get(model_id, 0.25)
        cost_usd = round((total_tokens / 1_000_000.0) * rate, 6)

        is_success = 1.0 if status == "success" else 0.0
        is_error = 0.0 if status == "success" else 1.0

        return {
            "ops_latency_e2e": round(latency_e2e, 4),
            "ops_latency_ttft": ttft_est,
            "ops_cost_per_query": cost_usd,
            "ops_success": is_success,
            "ops_error": is_error,
        }

    def aggregate_run_ops(self, model_rows: List[Dict]) -> Dict[str, float]:
        if not model_rows:
            return {
                "ops_latency_e2e_p95": 0.0,
                "ops_latency_ttft_avg": 0.0,
                "ops_cost_per_query_avg": 0.0,
                "ops_reliability_success_rate": 0.0,
                "ops_reliability_error_rate": 0.0,
            }

        latencies = [float(r["latency_sec"]) for r in model_rows]
        ttfts = [float(r["latency_ttft"]) for r in model_rows]
        costs = [float(r["cost_per_query"]) for r in model_rows]
        successes = [float(r["ops_success"]) for r in model_rows]
        errors = [float(r["ops_error"]) for r in model_rows]

        return {
            "ops_latency_e2e_p95": round(float(np.percentile(latencies, 95)), 4),
            "ops_latency_ttft_avg": round(float(np.mean(ttfts)), 4),
            "ops_cost_per_query_avg": round(float(np.mean(costs)), 6),
            "ops_reliability_success_rate": round(float(np.mean(successes)), 4),
            "ops_reliability_error_rate": round(float(np.mean(errors)), 4),
        }
