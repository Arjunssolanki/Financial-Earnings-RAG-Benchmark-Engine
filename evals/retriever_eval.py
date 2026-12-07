#Contextual Recall & Contextual Precision
from typing import Dict, List


class RetrieverEvaluator:
    """Evaluates Retriever Component: Contextual Recall & Contextual Precision."""

    def evaluate(
        self,
        retrieved_chunks: List[Dict],
        gold_doc_name: str,
        gold_evidence_texts: List[str],
    ) -> Dict[str, float]:
        if not retrieved_chunks:
            return {"contextual_recall": 0.0, "contextual_precision": 0.0}

        relevant_flags = []
        for chunk in retrieved_chunks:
            chunk_doc = chunk["metadata"].get("doc_name", "")
            chunk_text = chunk["text"]
            doc_match = bool(
                gold_doc_name and (gold_doc_name.lower() in chunk_doc.lower())
            )
            snippet_match = any(
                ev[:80].lower() in chunk_text.lower()
                for ev in gold_evidence_texts
                if ev
            )
            relevant_flags.append(1 if (doc_match or snippet_match) else 0)

        # Contextual Recall: Did we retrieve at least one ground-truth evidence chunk?
        contextual_recall = 1.0 if sum(relevant_flags) > 0 else 0.0

        # Contextual Precision: Weighted precision favoring relevant chunks ranked higher
        if sum(relevant_flags) == 0:
            contextual_precision = 0.0
        else:
            precisions_at_k = []
            running_hits = 0
            for idx, is_rel in enumerate(relevant_flags, start=1):
                if is_rel:
                    running_hits += 1
                    precisions_at_k.append(running_hits / idx)
            contextual_precision = round(
                sum(precisions_at_k) / len(precisions_at_k), 4
            )

        return {
            "contextual_recall": contextual_recall,
            "contextual_precision": contextual_precision,
        }
