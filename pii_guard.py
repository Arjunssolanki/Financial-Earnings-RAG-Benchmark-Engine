import re
from typing import Dict, List, Tuple


class FinancialPiiVault:
    def __init__(self):
        self.patterns = [
            ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
            ("EIN", r"\b\d{2}-\d{7}\b"),
            ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            ("PHONE", r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
            ("ACCOUNT", r"\b(?:ACCT|ACCOUNT|IBAN)[-:\s#]*[A-Z0-9]{6,18}\b"),
        ]

    def mask_text(
        self, text: str, vault: Dict[str, str] | None = None
    ) -> Tuple[str, Dict[str, str], int]:
        if vault is None:
            vault = {}
        if not text:
            return text, vault, 0

        masked = text
        redacted_count = 0

        for label, pattern in self.patterns:
            def _replacer(match, lbl=label):
                nonlocal redacted_count
                raw_val = match.group(0)
                for existing_token, stored_val in vault.items():
                    if stored_val == raw_val:
                        return existing_token
                token = f"[PII_{lbl}_{len(vault) + 1}]"
                vault[token] = raw_val
                redacted_count += 1
                return token

            masked = re.sub(pattern, _replacer, masked, flags=re.IGNORECASE)

        return masked, vault, redacted_count

    def mask_chunks(
        self, chunks: List[Dict], vault: Dict[str, str] | None = None
    ) -> Tuple[List[Dict], Dict[str, str], int]:
        if vault is None:
            vault = {}
        total_redacted = 0
        masked_chunks: List[Dict] = []

        for chunk in chunks:
            copied = dict(chunk)
            masked_text, vault, count = self.mask_text(copied.get("text", ""), vault)
            copied["text"] = masked_text
            total_redacted += count
            masked_chunks.append(copied)

        return masked_chunks, vault, total_redacted

    def unmask_text(self, text: str, vault: Dict[str, str]) -> str:
        if not text or not vault:
            return text
        restored = text
        for token, raw_val in vault.items():
            restored = restored.replace(token, raw_val)
        return restored
