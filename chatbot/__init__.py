"""Intent-based expense analytics chatbot package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "ChatbotEntities",
    "ChatbotResponse",
    "ExpenseChatbot",
]

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "ChatbotEntities": ("chatbot.bot", "ChatbotEntities"),
    "ChatbotResponse": ("chatbot.bot", "ChatbotResponse"),
    "ExpenseChatbot": ("chatbot.bot", "ExpenseChatbot"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve exported chatbot symbols to avoid runpy warnings."""
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    return getattr(import_module(module_name), attr_name)
