"""
Generic vision processing with Ollama.

Provides image analysis capabilities using Ollama vision models.
All application logic should be built on top of this generic interface.
"""

from typing import Optional

from modulle.base import BaseVisionProcessor
from modulle.config import DEFAULT_TEMPERATURE
from modulle.utils.logging_config import get_logger

from .client import OllamaClient

logger = get_logger(__name__.replace("modulle.providers.", ""))


class OllamaVisionProcessor(BaseVisionProcessor):
    """
    Generic vision processor using Ollama.

    Implements the BaseVisionProcessor interface for Ollama vision models.
    Applications build domain-specific image processing by crafting prompts.
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        request_timeout: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Ollama vision processor.

        Args:
            model: Ollama vision model name (llava, bakllava, etc.)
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
        logger.info(f"Ollama vision processor initialized with model: {model}")

    def analyze_image(
        self,
        image_data: str,
        prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        keep_alive: Optional[str] = None,
        think: Optional[bool] = None,
        system_prompt: Optional[str] = None,
        num_ctx: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_last_n: Optional[int] = None,
    ) -> Optional[str]:
        """
        Analyze an image with a custom prompt using Ollama.

        This is the primary method for all vision tasks. Applications
        build their logic by crafting appropriate prompts.

        Examples:
            # Image description
            result = processor.analyze_image(
                image_data=base64_image,
                prompt="Describe this image in detail"
            )

            # OCR / Text extraction
            result = processor.analyze_image(
                image_data=base64_image,
                prompt="Extract all text from this image"
            )

            # Object detection
            result = processor.analyze_image(
                image_data=base64_image,
                prompt="List all objects visible in this image"
            )

        Args:
            image_data: Base64-encoded image data
            prompt: Instruction describing what to analyze
            temperature: Sampling temperature (0.0=deterministic, 1.0=creative)
            max_tokens: Maximum tokens to generate (optional, passed as num_predict)
            keep_alive: How long the model stays loaded (e.g. "30m")
            think: False disables reasoning output on supported models
            system_prompt: System prompt; use this for long instructions so
                small instruct models follow them instead of continuing them
            num_ctx: Context window size in tokens (e.g. 8192)
            top_p: Nucleus sampling probability (e.g. 0.9)
            top_k: Top-k sampling cutoff (e.g. 40)
            repeat_last_n: Tokens considered by the repetition penalty (e.g. 512)

        Returns:
            Analysis result as text string, or None on error
        """
        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                images=[image_data],
                keep_alive=keep_alive,
                think=think,
                system=system_prompt,
                num_predict=max_tokens,
                num_ctx=num_ctx,
                top_p=top_p,
                top_k=top_k,
                repeat_last_n=repeat_last_n,
            )

            if not response:
                logger.warning("Empty response from Ollama vision analysis")
                return None

            return response

        except Exception as e:
            logger.error(f"Error in Ollama vision analysis: {e}")
            return None


# Backward compatibility alias
OllamaVisionClient = OllamaVisionProcessor
