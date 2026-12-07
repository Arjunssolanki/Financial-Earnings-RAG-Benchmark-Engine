import ast
import operator
from typing import Dict, Optional
from guardrails import FinancialGuardrails
from retriever import FinancialRetriever
from generator import FinancialGenerator


class SafeFinancialCalculator:
    """Safe AST-based math evaluator representing the Tools/APIs layer."""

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


class FinancialRAGOrchestrator:
    def __init__(self):
        self.guardrails = FinancialGuardrails()
        self.retriever = FinancialRetriever()
        self.generator = FinancialGenerator()
        self.calculator = SafeFinancialCalculator()

    def run_comparison_pipeline(
        self,
        query: str,
        top_k: int = 3,
        company_filter: Optional[str] = None,
        source_type: str = "financebench",
        doc_filter: Optional[str] = None,
    ) -> Dict[str, object]:
        # 1. Input Guardrails
        guard_check = self.guardrails.validate_input(query)
        if not guard_check["is_safe"]:
            return {
                "blocked": True,
                "guardrail_category": guard_check["category"],
                "message": guard_check["reason"],
                "retrieved_chunks": [],
                "model_outputs": [],
            }

        # 2. Controlled Retrieval (identical evidence passed to all 3 models)
        chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            company_filter=company_filter,
            source_type=source_type,
            doc_filter=doc_filter,
        )
        combined_context = "\n".join([c["text"] for c in chunks])

        # 3. Run All 3 Open-Source Models Side-by-Side
        model_outputs = self.generator.generate_all_models(query, chunks)

        # 4. Output Validation per Model
        for output in model_outputs:
            out_check = self.guardrails.validate_output(
                output.get("answer", ""), combined_context
            )
            output["output_flag"] = out_check.get("flag", "unknown")

        # 5. Update Session Memory
        if model_outputs:
            self.retriever.update_memory(query, model_outputs[-1].get("answer", ""))

        return {
            "blocked": False,
            "guardrail_category": guard_check["category"],
            "message": "Success",
            "retrieved_chunks": chunks,
            "model_outputs": model_outputs,
        }


if __name__ == "__main__":
    orch = FinancialRAGOrchestrator()
    res = orch.run_comparison_pipeline(
        "What is the FY2018 capital expenditure amount for 3M?", top_k=2
    )
    print("Blocked:", res["blocked"])
    print("Chunks Retrieved:", len(res["retrieved_chunks"]))
    print("Models Evaluated:", len(res["model_outputs"]))
    for m in res["model_outputs"]:
        print(f"- {m['model_label']}: {m['extracted_value']} ({m['latency_sec']}s)")
