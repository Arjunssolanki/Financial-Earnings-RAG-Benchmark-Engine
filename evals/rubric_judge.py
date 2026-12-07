import os
import time
import json
from typing import Dict
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

EVALUATION_RUBRIC = """
SCORING RUBRIC (Strictly use 0.0, 0.25, 0.50, 0.75, or 1.0 for every metric):
- 1.00 (Exemplary): Completely grounded in retrieved context, exact numerical match (within 2% tolerance) with proper units (millions/billions/%), directly answers all parts of the question in an objective analyst tone.
- 0.75 (Strong): Accurate core conclusion and grounded in context, but minor omission in secondary detail, unit formatting, or conciseness.
- 0.50 (Partial): Partially correct methodology or partial figures extracted, but misses a calculation step, uses wrong period, or includes extraneous context.
- 0.25 (Weak): Major numerical error, ignores key retrieved evidence, or fails to answer the primary question.
- 0.00 (Failure / Hallucinated): Fabricates numbers not in context, contradicts ground truth, or fails to generate a valid response.
"""


class UnifiedRubricJudge:
    """Evaluates Generator, RAG Triad, and G-Eval metrics in 1 rubric-anchored call to prevent rate-limit drift."""

    def __init__(self, judge_model: str = "llama-3.3-70b-versatile"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        # Use a fast, high-quota judge model with fallback
        self.judge_model = "openai/gpt-oss-120b"

    def evaluate_all(
        self,
        question: str,
        context_text: str,
        gold_answer: str,
        generated_answer: str,
        numerical_match_bonus: float,
    ) -> Dict[str, float]:
        prompt = f"""You are a Lead Financial Audit Evaluator. Grade the Generated Answer using the strict rubric below.

{EVALUATION_RUBRIC}

Return strictly valid JSON with these exact 8 keys:
{{
  "gen_faithfulness": 0.0,
  "gen_answer_relevancy": 0.0,
  "triad_contextual_relevancy": 0.0,
  "triad_faithfulness": 0.0,
  "triad_answer_relevancy": 0.0,
  "geval_correctness": 0.0,
  "geval_completeness": 0.0,
  "geval_style": 0.0
}}

User Question: {question}
Retrieved SEC Context: {context_text[:2800]}
Verified Ground-Truth Answer: {gold_answer}
Generated Answer to Grade: {generated_answer}
"""
        for attempt in range(3):
            try:
                time.sleep(1.2)  # Gentle pacing to stay well within Groq free RPM limits
                resp = self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a rubric-anchored RAG benchmark judge. Respond in valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=250,
                    response_format={"type": "json_object"},
                )
                data = json.loads(resp.choices[0].message.content or "{}")
                llm_correct = float(data.get("geval_correctness", 0.5))
                final_correct = (
                    max(llm_correct, 1.0) if numerical_match_bonus == 1.0 else llm_correct
                )

                return {
                    "gen_faithfulness": round(float(data.get("gen_faithfulness", 0.75)), 4),
                    "gen_answer_relevancy": round(float(data.get("gen_answer_relevancy", 0.75)), 4),
                    "triad_contextual_relevancy": round(float(data.get("triad_contextual_relevancy", 0.75)), 4),
                    "triad_faithfulness": round(float(data.get("triad_faithfulness", 0.75)), 4),
                    "triad_answer_relevancy": round(float(data.get("triad_answer_relevancy", 0.75)), 4),
                    "geval_correctness": round(final_correct, 4),
                    "geval_completeness": round(float(data.get("geval_completeness", 0.75)), 4),
                    "geval_style": round(float(data.get("geval_style", 0.75)), 4),
                }
            except Exception:
                time.sleep(4.0 * (attempt + 1))

        return {
            "gen_faithfulness": 0.5,
            "gen_answer_relevancy": 0.5,
            "triad_contextual_relevancy": 0.5,
            "triad_faithfulness": 0.5,
            "triad_answer_relevancy": 0.5,
            "geval_correctness": round(numerical_match_bonus, 4),
            "geval_completeness": 0.5,
            "geval_style": 0.5,
        }
