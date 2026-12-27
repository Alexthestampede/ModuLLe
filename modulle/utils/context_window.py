"""
Context-window budgeting utilities.

Estimate token usage and trim a chat conversation so it fits a model's
context window, keeping the newest turns.
"""

from typing import Any, Dict, List, Tuple

# Conservative chars-per-token estimate for English text. Real tokenizers
# average ~4 chars/token; this is deliberately approximate.
CHARS_PER_TOKEN = 4

# Minimum context assumed when a model's window is unknown.
DEFAULT_CONTEXT_TOKENS = 8192


def estimate_tokens(text: str) -> int:
    """
    Estimate the token count of a string.

    Args:
        text: Text to estimate

    Returns:
        Approximate token count (at least 1 for non-empty text)
    """
    return max(1, len(text or "") // CHARS_PER_TOKEN) if text else 0


def fit_messages(
    system: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    reserve_tokens: int = 512,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Trim a conversation so it fits within a context window.

    Drops the oldest messages first, then a leading assistant message (so
    the conversation starts with a user turn), and finally truncates the
    system prompt. The newest message is always kept.

    Args:
        system: System prompt (may be empty)
        messages: Conversation messages, oldest first
        max_tokens: Context window size in tokens (e.g. from
            ``OllamaClient.context_length()``)
        reserve_tokens: Tokens to leave free for the model's reply

    Returns:
        Tuple of (system, messages) that fit the budget. If ``messages`` is
        empty, a generic user turn ("Continue.") is returned.

    Example:
        >>> ctx = client.context_length("qwen3.5:4b") or 8192
        >>> system, msgs = fit_messages(system, msgs, max_tokens=ctx)
        >>> processor.chat(msgs, num_ctx=ctx)
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if reserve_tokens < 0:
        raise ValueError("reserve_tokens must not be negative")

    budget_chars = max(2000, (max_tokens - reserve_tokens) * CHARS_PER_TOKEN)

    kept: List[Dict[str, Any]] = [dict(message) for message in messages if message.get("content")]
    if not kept:
        kept = [{"role": "user", "content": "Continue."}]

    total = len(system) + sum(len(message["content"]) for message in kept)

    # Drop the oldest turns first, but never the last message.
    while total > budget_chars and len(kept) > 1:
        removed = kept.pop(0)
        total -= len(removed["content"])

    # A conversation should not begin with an assistant turn.
    if kept and kept[0].get("role") == "assistant" and len(kept) > 1:
        total -= len(kept.pop(0)["content"])

    # If it still does not fit, truncate the system prompt.
    if total > budget_chars:
        remaining = max(
            1000,
            budget_chars - sum(len(message["content"]) for message in kept) - 16,
        )
        system = system[:remaining]

    return system, kept
