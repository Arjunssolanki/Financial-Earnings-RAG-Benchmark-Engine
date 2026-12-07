# Generator Faithfulness & Answer Relevancy
import os
import json
from typing import Dict
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class GeneratorEvaluator:
    """Evaluates Generator Component: Faithfulness & Answer Relevancy."""

    def __init__(self, judge_model: str = "openai/gpt-oss-120b"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.judge_model = judge_model

    def evaluate(
        self, question: str, context_text: str, generated_answer: str
    ) -> Dict[str, float]:
        prompt = f"""Score the Generator output on two metrics (scale 0.0 to 1.0):
1. "faithfulness": Are all numbers and claims strictly supported by the Retrieved Context without fabrication?
2. "answer_relevancy": Does the Generated Answer directly and concisely address the User Question?

Return strictly valid JSON: {{"faithfulness": 0.0, "answer_relevancy": 0.0}}

User Question: {question}
Retrieved Context: {context_text[:3000]}
Generated Answer: {generated_answer}
"""
        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an objective LLM Generator evaluator. Respond in valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            return {
                "gen_faithfulness": round(float(data.get("faithfulness", 0.5)), 4),
                "gen_answer_relevancy": round(
                    float(data.get("answer_relevancy", 0.5)), 4
                ),
            }
        except Exception:
            return {"gen_faithfulness": 0.5, "gen_answer_relevancy": 0.5}
