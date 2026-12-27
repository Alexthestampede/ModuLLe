"""
Utilities for cleaning LLM responses.

Thinking models (Qwen3, Qwen3.8, DeepSeek-R1, GLM, Nemotron, etc.) often emit
chain-of-thought reasoning either inside explicit tags or as plain text. This
module strips reasoning traces so applications receive only the final answer.
"""

import re
from typing import Optional

# Thinking tag patterns. Angle chars are written as \x3c/\x3e so tooling
# cannot mangle them. Tolerate whitespace/attributes (<think x=1>, /think >)
# and HTML-escaped forms (&lt;think&gt; / &lt;/think&gt;) that arrive
# pre-escaped from renderers. Matches open and close variants.
_THINK_OPEN_TAG_RE = re.compile(r"(?:&lt;|\x3c)\s*think\b[^\x3e]*?(?:&gt;|\x3e)", re.IGNORECASE)
_THINK_CLOSE_TAG_RE = re.compile(r"(?:&lt;|\x3c)\s*/\s*think[^\x3e]*?(?:&gt;|\x3e)", re.IGNORECASE)
_THINK_OPEN_TAG = _THINK_OPEN_TAG_RE.pattern
_THINK_CLOSE_TAG = _THINK_CLOSE_TAG_RE.pattern

# Closed thinking blocks: open...close pair (Qwen3, DeepSeek-R1, GLM)
_THINK_BLOCK_RE = re.compile(_THINK_OPEN_TAG + r".*?" + _THINK_CLOSE_TAG, re.DOTALL | re.IGNORECASE)

# Unclosed thinking block: open tag with no closing tag
_THINK_OPEN_RE = re.compile(_THINK_OPEN_TAG + r".*", re.DOTALL | re.IGNORECASE)

# Closing tag with no matching opener: the model reasoned as plain text and
# only marked where the thinking ended. Everything up to and including the
# closer is reasoning.
_THINK_LONE_CLOSE_RE = re.compile(r"\A.*?" + _THINK_CLOSE_TAG, re.DOTALL | re.IGNORECASE)

# Common chain-of-thought openers seen on Qwen3.8 / Nemotron / Ornith family
# models when tags are missing entirely (e.g. "We need answer user: ...")
# NOTE: "okay" alone must not count - plain answers routinely start with
# "Okay!"/"Okay, ..." and were being discarded. It only counts as reasoning
# when followed by a reasoning continuation ("okay, let's ...", "okay so ...").
_REASONING_START_RE = re.compile(
    r"^(?:we need (?:to )?(?:answer|respond|generate|summarize|analyze|determine)|"
    r"okay,?\s+(?:let'?s|so|now|we (?:need|should|will)|i (?:will|'ll|need|should))\b|"
    r"let'?s (?:think|analyze|break|see|me)|"
    r"(?:the|this) (?:user|question|article|request) (?:wants|asks|is)|"
    r"i (?:will|'ll|should|need to) (?:answer|respond|summarize|generate|analyze)|"
    r"first,?(?: let'?s| i)?)\b",
    re.IGNORECASE,
)


# Trailing narration: model announces its next action at the end of the
# response instead of doing it (e.g. "Let me write a professional summary.")
_REASONING_TAIL_RE = re.compile(
    r"\n+(?:okay|so|now|next|then|finally|alright)?,?\s*"
    r"let'?s?(?: me)? (?:write|draft|create|generate|produce|summarize"
    r"|make|start|begin|formulate|now)\b.*$",
    re.IGNORECASE | re.DOTALL,
)


def strip_think_tags(text: Optional[str]) -> str:
    """
    Remove thinking blocks (closed and unclosed) from a response.

    Args:
        text: Raw model response

    Returns:
        Text with thinking blocks removed
    """
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    # Closing tag(s) with no opener anywhere: the opener was lost (model
    # never emitted it, or a stream/server stripped it). Everything before
    # each closer is part of the reasoning trace.
    while _THINK_CLOSE_TAG_RE.search(cleaned) and not _THINK_OPEN_TAG_RE.search(cleaned):
        cleaned = _THINK_LONE_CLOSE_RE.sub("", cleaned, count=1)
    return cleaned


def looks_like_reasoning(text: str) -> bool:
    """
    Heuristic check for untagged chain-of-thought reasoning.

    Args:
        text: Response text (should already have think tags stripped)

    Returns:
        True if the text starts with a known reasoning opener
    """
    if not text:
        return False
    return bool(_REASONING_START_RE.match(text.strip()))


def clean_response(text: Optional[str]) -> Optional[str]:
    """
    Clean a raw LLM response, stripping reasoning traces.

    Handles:
    - <think>...</think> blocks (tagged thinking models)
    - Unclosed <think> blocks (truncated/malformed output)
    - Leading plain-text reasoning ("We need answer...", "Let's think...")
      followed by a separated final answer

    Returns None when the response is empty or is pure unrecoverable
    reasoning, so callers can skip the item instead of publishing garbage.

    Args:
        text: Raw model response

    Returns:
        Cleaned response text, or None if nothing usable remains
    """
    if not text:
        return None

    cleaned = strip_think_tags(text).strip()
    if not cleaned:
        return None

    if looks_like_reasoning(cleaned):
        # Reasoning-first responses: the final answer usually follows a
        # paragraph break after the reasoning block. Try to salvage the
        # tail; if it is the only paragraph, it is unrecoverable.
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        if len(paragraphs) > 1:
            tail = "\n\n".join(paragraphs[1:]).strip()
            if tail and not looks_like_reasoning(tail):
                return _REASONING_TAIL_RE.sub("", tail).strip() or None
        return None

    # Drop trailing "Let me..." narration left by chatty models
    return _REASONING_TAIL_RE.sub("", cleaned).strip() or None


def parse_yes_no(text: Optional[str]) -> Optional[bool]:
    """
    Parse a yes/no classification from a model response.

    Accepts bare verdicts ('yes', 'no'), verdicts embedded in short
    sentences ('No, it is not clickbait'), and tagged responses. Rejects
    long reasoning text that merely mentions 'yes' or 'no' in passing.

    Args:
        text: Raw model response

    Returns:
        True for 'yes', False for 'no', None if the answer is unclear
    """
    cleaned = clean_response(text)
    if not cleaned:
        return None

    normalized = cleaned.strip().strip("\"'`*.").lower()

    # Exact single-token answer (ideal case)
    if normalized in ("yes", "y", "true"):
        return True
    if normalized in ("no", "n", "false"):
        return False

    # Sentence-form verdict: starts with an unambiguous yes/no
    # (e.g. "No, the article is factual reporting.")
    first_token = normalized.split()[0] if normalized.split() else ""
    first_token = first_token.strip(",.;:!?\"'`()")
    if first_token in ("yes", "yeah", "yep", "true"):
        return True
    if first_token in ("no", "nope", "false", "not"):
        return False

    # Negated/affirmed phrasing without a leading token, only for short
    # verdict-like responses (long text that mentions "is not" mid-reasoning
    # must not be treated as a verdict)
    if len(normalized) <= 80 and re.search(
        r"\b(?:is|are|it's|this is|article is)\s+not\b", normalized
    ):
        return False

    # Fallback: find a lone yes/no token among short noise (e.g. quoting
    # the question). A token adjacent to reasoning sentences is rejected.
    tokens = re.findall(r"\b(yes|no)\b", normalized)
    if len(tokens) == 1 and len(normalized) <= 40:
        return tokens[0] == "yes"

    return None
