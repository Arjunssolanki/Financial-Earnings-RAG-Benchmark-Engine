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

        return f"""You are a Senior Financial Data Analyst auditing SEC 10-K and 10-Q filings.
Answer the user's question using ONLY the provided document context below.
Follow these strict rules:
1. Extract exact line-item figures and check table column headers (e.g., 'in millions' vs 'in thousands' and exact fiscal years FY2018 vs FY2022).
2. Perform any required arithmetic (ratios, margins, YoY % change, averages) step-by-step inside "reasoning" BEFORE writing the final answer.
3. Never guess or fabricate numbers. If the required figures are missing from the context, state "Not provided in the context."

Return strictly a valid JSON object with these exact keys in this order:
{{
  "reasoning": "Step-by-step extraction of raw figures, unit check, and exact math calculation.",
  "extracted_value": "Exact final numerical figure with units (e.g., '$1,577 million' or '5.11%'), or 'N/A'",
  "answer": "Clear, direct conclusion stating the exact figure, unit, fiscal period, and analytical takeaway.",
  "citation": "Document name and page number used (e.g., '3M_2018_10K, Page 59')"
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
                        "content": "You are a senior financial filing auditor. Perform exact step-by-step math and respond in valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=3000,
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
