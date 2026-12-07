import os
import json
import time
from typing import Dict, List
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

BENCHMARK_MODELS = {
    "GPT-OSS-20B (Fast Baseline)": "openai/gpt-oss-20b",
    "Qwen3.8-27B (Table Specialist)": "qwen/qwen3.8-27b",
    "GPT-OSS-120B (Flagship Reasoning)": "openai/gpt-oss-120b",
}


class FinancialGenerator:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing in your .env file.")
        self.client = Groq(api_key=api_key)

    def _build_prompt(self, query: str, context_chunks: List[Dict]) -> str:
        formatted_context = "\n\n---\n\n".join(
            [
                f"[Source {i+1} | {c['metadata'].get('doc_name', 'Unknown')} | Page {c['metadata'].get('page_num', 'N/A')}]\n{c['text']}"
                for i, c in enumerate(context_chunks)
            ]
        )

        return f"""You are a precise Financial Data Analyst auditing SEC filings and financial reports.
Answer the user's question using ONLY the provided document context below.
Do NOT guess or use outside financial knowledge. If the answer is not in the context, state "Not provided in the context."

Return your response strictly as a valid JSON object with these exact keys:
{{
  "answer": "Clear, concise answer directly addressing the question.",
  "extracted_value": "Exact numerical figure if applicable (e.g., '$1,577 million' or '12.4%'), otherwise 'N/A'",
  "citation": "Document name and page number used (e.g., '3M_2018_10K, Page 60')",
  "reasoning": "Brief 1-2 sentence explanation of how the answer was derived from the text/table."
}}

DOCUMENT CONTEXT:
{formatted_context}

USER QUESTION:
{query}
"""

    def generate_single(
        self, query: str, context_chunks: List[Dict], model_label: str, model_id: str
    ) -> Dict[str, object]:
        if not context_chunks:
            return {
                "model_label": model_label,
                "model_id": model_id,
                "status": "empty_context",
                "answer": "Not provided in the context (no matching document chunks found).",
                "extracted_value": "N/A",
                "citation": "N/A",
                "reasoning": "No relevant context was retrieved.",
                "latency_sec": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        prompt = self._build_prompt(query, context_chunks)
        start_time = time.perf_counter()

        try:
            response = self.client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a strict financial filing auditor. Always respond in valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=600,
                response_format={"type": "json_object"},
            )
            latency_sec = round(time.perf_counter() - start_time, 3)
            raw_content = response.choices[0].message.content or "{}"
            usage = response.usage

            parsed = json.loads(raw_content)
            return {
                "model_label": model_label,
                "model_id": model_id,
                "status": "success",
                "answer": parsed.get("answer", ""),
                "extracted_value": parsed.get("extracted_value", "N/A"),
                "citation": parsed.get("citation", "N/A"),
                "reasoning": parsed.get("reasoning", ""),
                "latency_sec": latency_sec,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }

        except Exception as e:
            latency_sec = round(time.perf_counter() - start_time, 3)
            return {
                "model_label": model_label,
                "model_id": model_id,
                "status": "error",
                "answer": f"Generation Error: {str(e)}",
                "extracted_value": "N/A",
                "citation": "N/A",
                "reasoning": "",
                "latency_sec": latency_sec,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

    def generate_all_models(
        self, query: str, context_chunks: List[Dict]
    ) -> List[Dict[str, object]]:
        results = []
        for label, model_id in BENCHMARK_MODELS.items():
            res = self.generate_single(query, context_chunks, label, model_id)
            results.append(res)
        return results


if __name__ == "__main__":
    from retriever import FinancialRetriever

    ret = FinancialRetriever()
    gen = FinancialGenerator()
    q = "What is the FY2018 capital expenditure amount for 3M?"
    chunks = ret.retrieve(q, top_k=2)
    outputs = gen.generate_all_models(q, chunks)
    for out in outputs:
        print(f"\n=== {out['model_label']} ({out['latency_sec']}s | {out['total_tokens']} tokens) ===")
        print("Answer:", out["answer"])
        print("Value:", out["extracted_value"], "| Citation:", out["citation"])
