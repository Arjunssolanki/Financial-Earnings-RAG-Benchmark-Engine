# Full RAG Triad
import os
import json
from typing import Dict
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class PipelineTriadEvaluator:
    """Evaluates Full Pipeline RAG Triad: Contextual Relevancy, Faithfulness, Answer Relevancy."""

    def __init__(self, judge_model: str = "openai/gpt-oss-120b"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.judge_model = judge_model

    def evaluate(
        self, question: str, context_text: str, generated_answer: str
    ) -> Dict[str, float]:
        prompt = f"""Evaluate this end-to-end RAG pipeline on the 3 RAG Triad dimensions (scale 0.0 to 1.0):
1. "contextual_relevancy": How relevant and noise-free is the Retrieved Context for answering the Question?
2. "faithfulness": Is the Generated Answer completely grounded in the Retrieved Context?
3. "answer_relevancy": How well does the Generated Answer satisfy the user's intent?

Return strictly valid JSON:
{{"contextual_relevancy": 0.0, "faithfulness": 0.0, "answer_relevancy": 0.0}}

Question: {question}
Retrieved Context: {context_text[:3000]}
Generated Answer: {generated_answer}
"""
        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a RAG Triad benchmark judge. Respond in valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=180,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            return {
                "triad_contextual_relevancy": round(
                    float(data.get("contextual_relevancy", 0.5)), 4
                ),
                "triad_faithfulness": round(float(data.get("faithfulness", 0.5)), 4),
                "triad_answer_relevancy": round(
                    float(data.get("answer_relevancy", 0.5)), 4
                ),
            }
        except Exception:
            return {
                "triad_contextual_relevancy": 0.5,
                "triad_faithfulness": 0.5,
                "triad_answer_relevancy": 0.5,
            }
