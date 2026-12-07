"""Pre-flight prompt secret redactor to prevent leaking keys or account IDs to LLM APIs."""
from __future__ import annotations

import re
from typing import Iterable


class PromptLeakError(ValueError):
    """Raised when `PromptRedactor(mode='block')` detects a secret in outbound messages."""


DEFAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("XAI_KEY", re.compile(r"\bxai-[A-Za-z0-9_-]{16,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("ENV_SECRET", re.compile(r"(?i)\b(?:api_key|secret_key|bot_token|password)\s*=\s*\S{6,}")),
    ("ACCOUNT_ID", re.compile(r"(?i)\b(?:account_id|acct_no|client_id)\s*[:=#]\s*[A-Za-z0-9_-]{4,}")),
)


class PromptRedactor:
    """Scans or redacts outbound chat message contents before HTTP dispatch."""

    def __init__(
        self,
        *,
        mode: str = "mask",  # "mask" | "block"
        extra_patterns: Iterable[tuple[str, re.Pattern[str] | str]] | None = None,
    ) -> None:
        if mode not in ("mask", "block"):
            raise ValueError("mode must be 'mask' or 'block'")
        self.mode = mode
        pats: list[tuple[str, re.Pattern[str]]] = list(DEFAULT_PATTERNS)
        if extra_patterns:
            for name, p in extra_patterns:
                pats.append((str(name), p if isinstance(p, re.Pattern) else re.compile(p)))
        self.patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(pats)

    def sanitize_text(self, text: str) -> str:
        out = text or ""
        matched_rules: list[str] = []
        for name, pat in self.patterns:
            if pat.search(out):
                matched_rules.append(name)
                if self.mode == "mask":
                    out = pat.sub(f"[REDACTED:{name}]", out)
        if matched_rules and self.mode == "block":
            raise PromptLeakError(f"Blocked prompt containing sensitive pattern(s): {', '.join(matched_rules)}")
        return out

    def sanitize_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for msg in messages:
            copy = dict(msg)
            if isinstance(copy.get("content"), str):
                copy["content"] = self.sanitize_text(copy["content"])
            cleaned.append(copy)
        return cleaned
