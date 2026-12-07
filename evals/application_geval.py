# Correctness, Completeness & Style
import os
import re
import json
from typing import Dict, List
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class ApplicationGEval:
    """Evaluates Application G-Eval metrics: Correctness, Completeness, and Style."""

    def __init__(self, judge_model: str = "openai/gpt-oss-120b"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.judge_model = judge_model

    def _extract_numbers(self, text: str) -> List[float]:
        cleaned = text.replace(",", "")
        matches = re.findall(r"-?\d+\.?\d*", cleaned)
        nums = []
        for m in matches:
            try:
                nums.append(float(m))
            except ValueError:
                pass
        return nums

    def _numerical_check(self, gold_answer: str, pred_answer: str) -> float:
        gold_nums = self._extract_numbers(gold_answer)
        pred_nums = self._extract_numbers(pred_answer)
        if not gold_nums or not pred_nums:
            return 0.0
        primary = gold_nums[0]
        for p in pred_nums:
            if primary == 0 and p == 0:
                return 1.0
            if primary != 0 and abs(p - primary) / abs(primary) <= 0.02:
                return 1.0
        return 0.0

    def evaluate(
        self, question: str, gold_answer: str, generated_answer: str
    ) -> Dict[str, float]:
        num_bonus = self._numerical_check(gold_answer, generated_answer)
        prompt = f"""Compare the Generated Answer against the verified Ground Truth Answer on 3 G-Eval dimensions (scale 0.0 to 1.0):
1. "correctness": Does the Generated Answer match the factual and numerical conclusion of the Ground Truth Answer?
2. "completeness": Does it include the required units (millions, billions, %), fiscal year, and full context?
3. "style": Is the tone objective, concise, and written like a professional financial analyst?

Return strictly valid JSON:
{{"correctness": 0.0, "completeness": 0.0, "style": 0.0}}

Question: {question}
Ground Truth Answer: {gold_answer}
Generated Answer: {generated_answer}
"""
        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a G-Eval financial benchmark judge. Respond in valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=180,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            llm_correctness = float(data.get("correctness", 0.5))
            final_correctness = (
                max(llm_correctness, 1.0) if num_bonus == 1.0 else llm_correctness
            )
            return {
                "geval_correctness": round(final_correctness, 4),
                "geval_completeness": round(float(data.get("completeness", 0.5)), 4),
                "geval_style": round(float(data.get("style", 0.5)), 4),
            }
        except Exception:
            return {
                "geval_correctness": round(num_bonus, 4),
                "geval_completeness": 0.5,
                "geval_style": 0.5,
            }
