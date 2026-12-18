import ast
import operator
import re
from typing import Dict, List, Optional
from guardrails import FinancialGuardrails
from retriever import FinancialRetriever
from generator import FinancialGenerator
from pii_guard import FinancialPiiVault


class SafeFinancialCalculator:
    ALLOWED_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
    }

    def evaluate(self, expression: str) -> Optional[float]:
        try:
            tree = ast.parse(expression, mode="eval")
            return round(float(self._eval_node(tree.body)), 4)
        except Exception:
            return None

    def _eval_node(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self.ALLOWED_OPS:
            return self.ALLOWED_OPS[type(node.op)](
                self._eval_node(node.left), self._eval_node(node.right)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in self.ALLOWED_OPS:
            return self.ALLOWED_OPS[type(node.op)](self._eval_node(node.operand))
        raise ValueError("Unsupported expression")

    def verify_reasoning_math(self, reasoning: str) -> List[Dict[str, object]]:
        if not reasoning:
            return []
        cleaned = reasoning.replace(",", "")
        candidates = re.findall(
            r"\(?\s*-?\d+(?:\.\d+)?\s*(?:[+\-*/]\s*\(?\s*-?\d+(?:\.\d+)?\s*\)?)+\)?",
            cleaned,
        )
        verified = []
        seen = set()
        for expr in candidates:
            expr_clean = expr.strip()
            if expr_clean in seen or not any(op in expr_clean for op in ("+", "-", "*", "/")):
                continue
            seen.add(expr_clean)
            result = self.evaluate(expr_clean)
            if result is not None:
                verified.append({"expression": expr_clean, "ast_result": result})
        return verified


class FinancialRAGOrchestrator:
    def __init__(self):
        self.guardrails = FinancialGuardrails()
        self.retriever = FinancialRetriever()
        self.generator = FinancialGenerator()
        self.calculator = SafeFinancialCalculator()
        self.pii_vault = FinancialPiiVault()

    def _extract_primary_number(self, text: str) -> Optional[float]:
        if not text or text.strip().upper() == "N/A":
            return None
        cleaned = text.replace(",", "")
        matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        for m in matches:
            try:
                val = float(m)
                if 1990 <= val <= 2035 and len(matches) > 1:
                    continue
                return val
            except ValueError:
                continue
        return None

    def _evaluate_hitl_escalation(self, model_outputs: List[Dict]) -> Dict[str, object]:
        if not model_outputs:
            return {"needs_human_review": True, "escalation_reason": "No model outputs generated."}

        failed_models = [
            m["model_label"]
            for m in model_outputs
            if m.get("status") != "success" or str(m.get("extracted_value", "N/A")).strip().upper() == "N/A"
        ]
        if failed_models:
            return {
                "needs_human_review": True,
                "escalation_reason": f"Missing or failed extraction in: {', '.join(failed_models)}",
            }

        numeric_values = []
        for m in model_outputs:
            num = self._extract_primary_number(str(m.get("extracted_value", "")))
            if num is not None:
                numeric_values.append(num)

        if len(numeric_values) >= 2:
            min_v = min(numeric_values)
            max_v = max(numeric_values)
            baseline = abs(max_v) if max_v != 0 else 1.0
            spread_pct = abs(max_v - min_v) / baseline
            if spread_pct > 0.02:
                return {
                    "needs_human_review": True,
                    "escalation_reason": f"Model variance {spread_pct * 100:.2f}% exceeds 2.0% audit tolerance ({min_v} vs {max_v}).",
                }

        return {
            "needs_human_review": False,
            "escalation_reason": "All 3 models converged within 2.0% audit tolerance.",
        }

    def run_comparison_pipeline(
        self,
        query: str,
        top_k: int = 4,
        company_filter: Optional[str] = None,
        source_type: str = "financebench",
        doc_filter: Optional[str] = None,
    ) -> Dict[str, object]:
        guard_check = self.guardrails.validate_input(query)
        if not guard_check["is_safe"]:
            return {
                "blocked": True,
                "guardrail_category": guard_check["category"],
                "message": guard_check["reason"],
                "retrieved_chunks": [],
                "model_outputs": [],
                "pii_redacted_count": 0,
                "needs_human_review": False,
                "escalation_reason": "",
            }

        chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            company_filter=company_filter,
            source_type=source_type,
            doc_filter=doc_filter,
        )

        masked_query, vault, q_pii_count = self.pii_vault.mask_text(query)
        masked_chunks, vault, c_pii_count = self.pii_vault.mask_chunks(chunks, vault)
        total_pii_redacted = q_pii_count + c_pii_count

        combined_context = "\n".join([c["text"] for c in chunks])
        model_outputs = self.generator.generate_all_models(masked_query, masked_chunks)

        for output in model_outputs:
            output["answer"] = self.pii_vault.unmask_text(output.get("answer", ""), vault)
            output["reasoning"] = self.pii_vault.unmask_text(output.get("reasoning", ""), vault)
            output["ast_verified_math"] = self.calculator.verify_reasoning_math(
                output.get("reasoning", "")
            )
            out_check = self.guardrails.validate_output(
                output.get("answer", ""), combined_context
            )
            output["output_flag"] = out_check.get("flag", "unknown")

        hitl_status = self._evaluate_hitl_escalation(model_outputs)

        if model_outputs:
            self.retriever.update_memory(query, model_outputs[-1].get("answer", ""))

        return {
            "blocked": False,
            "guardrail_category": guard_check["category"],
            "message": "Success",
            "retrieved_chunks": chunks,
            "model_outputs": model_outputs,
            "pii_redacted_count": total_pii_redacted,
            "needs_human_review": hitl_status["needs_human_review"],
            "escalation_reason": hitl_status["escalation_reason"],
        }


if __name__ == "__main__":
    orch = FinancialRAGOrchestrator()
    res = orch.run_comparison_pipeline(
        "What is the FY2018 capital expenditure amount for 3M?", top_k=4
    )
    print("Blocked:", res["blocked"])
    print("PII Redacted:", res["pii_redacted_count"])
    print("Needs Human Review:", res["needs_human_review"], "|", res["escalation_reason"])
    for m in res["model_outputs"]:
        print(f"- {m['model_label']}: {m['extracted_value']} | AST Math: {m['ast_verified_math']}")
