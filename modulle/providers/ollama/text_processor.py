"""
Generic text processing with Ollama.

Provides a thin wrapper around Ollama's text generation API.
All application logic should be built on top of this generic interface.
"""

from typing import Any, Dict, List, Optional

from modulle.base import BaseTextProcessor
from modulle.config import DEFAULT_TEMPERATURE
from modulle.utils.logging_config import get_logger

from .client import OllamaClient

logger = get_logger(__name__.replace("modulle.providers.", ""))


class OllamaTextProcessor(BaseTextProcessor):
    """
    Generic text processor using Ollama.

    Implements the BaseTextProcessor interface for Ollama models.
    Applications build domain-specific logic by crafting prompts.
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        request_timeout: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Ollama text processor.

        Args:
            model: Ollama model name to use
            base_url: Ollama server URL (optional, uses default if not provided)
            request_timeout: Timeout in seconds for API requests (optional, uses config default)
            api_key: Ollama Cloud API key (https://ollama.com only; optional)
        """
        self.model = model
        if base_url or api_key:
            self.client = OllamaClient(
                base_url=base_url, request_timeout=request_timeout, api_key=api_key
            )
        else:
            self.client = OllamaClient(request_timeout=request_timeout)
        logger.info(f"Ollama text processor initialized with model: {model}")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        keep_alive: Optional[str] = None,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_last_n: Optional[int] = None,
    ) -> Optional[str]:
        """
        Generate text from a prompt using Ollama.

        Routed through the chat API: with chat-template models (Ornith,
        Qwen3, Nemotron, etc.) /api/generate can truncate mid-response and
        produce chatty or chain-of-thought output, while /api/chat applies
        the proper template and returns clean responses.

        This is the primary method for all text generation tasks.
        Applications build their logic by crafting appropriate prompts.

        Args:
            prompt: User prompt/instruction
            system_prompt: System prompt to set model behavior (optional)
            temperature: Sampling temperature (0.0=deterministic, 1.0=creative)
            max_tokens: Maximum tokens to generate (optional, passed as num_predict)
            keep_alive: How long the model stays loaded (e.g. "30m")
            think: False disables reasoning output on supported models
            num_ctx: Context window size in tokens (e.g. 8192)
            top_p: Nucleus sampling probability (e.g. 0.9)
            top_k: Top-k sampling cutoff (e.g. 40)
            repeat_last_n: Tokens considered by the repetition penalty (e.g. 512)

        Returns:
            Generated text string, or None on error
        """
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat(
                model=self.model,
                messages=messages,
                temperature=temperature,
                keep_alive=keep_alive,
                think=think,
                num_predict=max_tokens,
                repeat_penalty=1.1 if max_tokens else None,
                num_ctx=num_ctx,
                top_p=top_p,
                top_k=top_k,
                repeat_last_n=repeat_last_n,
            )

            if not response:
                logger.warning("Empty response from Ollama generate")
                return None

            return response

        except Exception as e:
            logger.error(f"Error in Ollama text generation: {e}")
            return None

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        keep_alive: Optional[str] = None,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_last_n: Optional[int] = None,
    ) -> Optional[str]:
        """
        Multi-turn chat interaction using Ollama.

        Args:
            messages: Conversation history as list of message dicts
            temperature: Sampling temperature (0.0=deterministic, 1.0=creative)
            max_tokens: Maximum tokens to generate (optional)
            keep_alive: How long the model stays loaded (e.g. "30m")
            think: False disables reasoning output on supported models
            num_ctx: Context window size in tokens (e.g. 8192)
            top_p: Nucleus sampling probability (e.g. 0.9)
            top_k: Top-k sampling cutoff (e.g. 40)
            repeat_last_n: Tokens considered by the repetition penalty (e.g. 512)

        Returns:
            Generated response string, or None on error
        """
        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                temperature=temperature,
                keep_alive=keep_alive,
                think=think,
                num_predict=max_tokens,
                repeat_penalty=1.1 if max_tokens else None,
                num_ctx=num_ctx,
                top_p=top_p,
                top_k=top_k,
                repeat_last_n=repeat_last_n,
            )

            if not response:
                logger.warning("Empty response from Ollama chat")
                return None

            return response

        except Exception as e:
            logger.error(f"Error in Ollama chat: {e}")
            return None


# Backward compatibility alias
OllamaTextClient = OllamaTextProcessor
