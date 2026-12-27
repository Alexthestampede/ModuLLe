"""
Base Ollama client for RSS Feed Processor
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from modulle.config import OLLAMA_BASE_URL, REQUEST_TIMEOUT
from modulle.utils.logging_config import get_logger
from modulle.utils.response_cleaner import clean_response

logger = get_logger(__name__.replace("modulle.providers.", ""))

# /api/show metadata cache: (base_url, model) -> (fetched_at, info)
_MODEL_INFO_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_MODEL_INFO_TTL = 300  # seconds


class OllamaClient:
    """
    Base client for interacting with Ollama API.
    """

    def __init__(
        self,
        base_url=OLLAMA_BASE_URL,
        request_timeout: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Ollama client.

        Args:
            base_url: Ollama server base URL (local server or https://ollama.com)
            request_timeout: Timeout in seconds for API requests.
                Generation calls use 3x this value. Defaults to the
                REQUEST_TIMEOUT config value (MODULLE_REQUEST_TIMEOUT env var)
                when not provided.
            api_key: API key for Ollama Cloud (https://ollama.com). When set,
                an 'Authorization: Bearer <key>' header is sent with every
                request. Unneeded for local servers.
        """
        self.base_url = base_url.rstrip("/")
        self.api_url = f"{self.base_url}/api"
        self.request_timeout = request_timeout or REQUEST_TIMEOUT
        self.api_key = api_key
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def health_check(self):
        """
        Check if Ollama server is available.

        Returns:
            True if server is available, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5, headers=self._headers)
            response.raise_for_status()
            logger.info("Ollama server is available")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama server is not available: {e}")
            return False

    def list_models(self):
        """
        List available models on the Ollama server.

        Returns:
            List of model names, or empty list on error
        """
        try:
            response = requests.get(
                f"{self.api_url}/tags", timeout=self.request_timeout, headers=self._headers
            )
            response.raise_for_status()
            data = response.json()
            models = [model["name"] for model in data.get("models", [])]
            logger.info(f"Available models: {models}")
            return models
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to list models: {e}")
            return []

    def unload_model(self, model, timeout=None):
        """
        Unload a model from memory immediately (frees its VRAM).

        Useful when switching between models (e.g. a decision model and a
        generative model) that would otherwise compete for VRAM and force one
        of them to run partially in system RAM.

        Args:
            model: Model name to unload
            timeout: Request timeout in seconds (defaults to request_timeout)

        Returns:
            True if the unload request succeeded, False on error
        """
        try:
            response = requests.post(
                f"{self.api_url}/generate",
                json={"model": model, "keep_alive": 0},
                timeout=timeout if timeout is not None else self.request_timeout,
                headers=self._headers,
            )
            if not response.ok:
                logger.warning(f"Failed to unload model {model}: HTTP {response.status_code}")
                return False
            data = response.json()
            if data.get("done_reason") == "unload" or data.get("done"):
                logger.info(f"Unloaded model: {model}")
                return True
            logger.debug(f"Unload request for {model} returned: {data}")
            return True
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to unload model {model}: {e}")
            return False
        except Exception as e:
            logger.warning(f"Unexpected error unloading model {model}: {e}")
            return False

    def model_info(self, model: str) -> Dict[str, Any]:
        """
        Return model metadata from Ollama's /api/show.

        Results are cached for 5 minutes per (server, model). On error an
        empty dict is returned.

        Returns:
            Dict with keys:
                - 'context_length': max context window in tokens, or None
                - 'family': model family (e.g. 'qwen35')
                - 'parameter_size': e.g. '4B'
                - 'quantization': e.g. 'Q4_K_M'
                - 'capabilities': e.g. ['completion', 'tools', 'vision']
        """
        cache_key = (self.base_url, model)
        now = time.time()
        cached = _MODEL_INFO_CACHE.get(cache_key)
        if cached and now - cached[0] < _MODEL_INFO_TTL:
            return dict(cached[1])

        try:
            response = requests.post(
                f"{self.api_url}/show",
                json={"model": model, "verbose": False},
                timeout=self.request_timeout,
                headers=self._headers,
            )
            if not response.ok:
                logger.error(f"Ollama show failed: {_error_message(response)}")
                return {}
            payload = response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to read model info for {model}: {e}")
            return {}
        except Exception as e:
            logger.error(f"Unexpected error reading model info: {e}")
            return {}

        # Context length is stored under family-specific keys such as
        # 'qwen35.context_length'; take the largest value present.
        model_info = payload.get("model_info") or {}
        context = 0
        for key, value in model_info.items():
            if key.endswith("context_length") and isinstance(value, (int, float)):
                context = max(context, int(value))

        details = payload.get("details") or {}
        info = {
            "context_length": context or None,
            "family": details.get("family") or "",
            "parameter_size": details.get("parameter_size") or "",
            "quantization": details.get("quantization_level") or "",
            "capabilities": payload.get("capabilities") or [],
        }
        _MODEL_INFO_CACHE[cache_key] = (now, info)
        logger.debug(
            f"Model info for {model}: context={info['context_length']}, "
            f"capabilities={info['capabilities']}"
        )
        return dict(info)

    def context_length(self, model: str) -> Optional[int]:
        """
        Return a model's maximum context window in tokens, or None if unknown.

        Use this to pick a sane ``num_ctx`` instead of guessing:

            >>> ctx = client.context_length("qwen3.5:4b") or 8192
        """
        return self.model_info(model).get("context_length")

    def generate(
        self,
        model,
        prompt,
        system=None,
        temperature=0.3,
        images=None,
        keep_alive=None,
        think=None,
        num_predict=None,
        repeat_penalty=None,
        stop=None,
        num_ctx=None,
        top_p=None,
        top_k=None,
        repeat_last_n=None,
    ):
        """
        Generate text using Ollama.

        Args:
            model: Model name to use
            prompt: User prompt
            system: System prompt (optional)
            temperature: Generation temperature
            images: List of base64-encoded images (for vision models)
            keep_alive: How long the model stays loaded (e.g. "30m"). Ollama
                unloads after 5 minutes idle, so without this every call after
                a pause pays a full cold start.
            think: False disables reasoning output on models that support it;
                Ollama ignores it for models that do not.
            num_predict: Cap on generated tokens. Without a cap a looping model
                can echo the whole context back.
            repeat_penalty: Sampling repetition penalty.
            stop: Optional list of stop sequences.
            num_ctx: Context window size (tokens). Sets how much prompt +
                history the model can see; Ollama's default is often too
                small (2048/4096) for long prompts.
            top_p: Nucleus sampling probability (e.g. 0.9).
            top_k: Top-k sampling cutoff (e.g. 40).
            repeat_last_n: How many recent tokens the repetition penalty
                looks back over (e.g. 512).

        Returns:
            Generated text, or None on error
        """
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            }

            if num_predict is not None:
                payload["options"]["num_predict"] = int(num_predict)
            if repeat_penalty is not None:
                payload["options"]["repeat_penalty"] = float(repeat_penalty)
            if stop:
                payload["options"]["stop"] = list(stop)
            if num_ctx is not None:
                payload["options"]["num_ctx"] = int(num_ctx)
            if top_p is not None:
                payload["options"]["top_p"] = float(top_p)
            if top_k is not None:
                payload["options"]["top_k"] = int(top_k)
            if repeat_last_n is not None:
                payload["options"]["repeat_last_n"] = int(repeat_last_n)

            if system:
                payload["system"] = system

            if images:
                payload["images"] = images

            if keep_alive:
                payload["keep_alive"] = keep_alive
            if think is not None:
                payload["think"] = think

            logger.debug(f"Sending request to Ollama model: {model}")
            response = requests.post(
                f"{self.api_url}/generate",
                json=payload,
                timeout=self.request_timeout * 3,  # Generation needs longer than health/list calls
                headers=self._headers,
            )

            # Check for errors and try to get detailed error message from Ollama
            if not response.ok:
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    logger.error(f"Ollama generation failed: {error_msg}")
                except Exception:
                    logger.error(f"Ollama generation failed: HTTP {response.status_code}")
                return None

            data = response.json()
            generated_text = clean_response(data.get("response", ""))

            logger.debug(f"Generated {len(generated_text or '')} characters")
            return generated_text

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama generation failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in Ollama generation: {e}")
            return None

    def chat(
        self,
        model,
        messages,
        temperature=0.3,
        keep_alive=None,
        think=None,
        num_predict=None,
        repeat_penalty=None,
        num_ctx=None,
        top_p=None,
        top_k=None,
        repeat_last_n=None,
    ):
        """
        Chat using Ollama chat API.

        Args:
            model: Model name to use
            messages: List of message dicts with 'role' and 'content'
            temperature: Generation temperature
            keep_alive: How long the model stays loaded (e.g. "30m")
            think: False disables reasoning output on supported models
            num_predict: Cap on generated tokens (loop protection)
            repeat_penalty: Sampling repetition penalty
            num_ctx: Context window size (tokens)
            top_p: Nucleus sampling probability (e.g. 0.9)
            top_k: Top-k sampling cutoff (e.g. 40)
            repeat_last_n: Tokens considered by the repetition penalty
                (e.g. 512)

        Returns:
            Generated response, or None on error
        """
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            }

            if num_predict is not None:
                payload["options"]["num_predict"] = int(num_predict)
            if repeat_penalty is not None:
                payload["options"]["repeat_penalty"] = float(repeat_penalty)
            if num_ctx is not None:
                payload["options"]["num_ctx"] = int(num_ctx)
            if top_p is not None:
                payload["options"]["top_p"] = float(top_p)
            if top_k is not None:
                payload["options"]["top_k"] = int(top_k)
            if repeat_last_n is not None:
                payload["options"]["repeat_last_n"] = int(repeat_last_n)

            if keep_alive:
                payload["keep_alive"] = keep_alive
            if think is not None:
                payload["think"] = think

            logger.debug(f"Sending chat request to Ollama model: {model}")
            response = requests.post(
                f"{self.api_url}/chat",
                json=payload,
                timeout=self.request_timeout * 3,
                headers=self._headers,
            )

            # Check for errors and try to get detailed error message from Ollama
            if not response.ok:
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    logger.error(f"Ollama chat failed: {error_msg}")
                except Exception:
                    logger.error(f"Ollama chat failed: HTTP {response.status_code}")
                return None

            data = response.json()
            message = data.get("message", {})
            content = clean_response(message.get("content", ""))

            logger.debug(f"Generated {len(content or '')} characters")
            return content

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama chat failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in Ollama chat: {e}")
            return None

    def chat_with_tools(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Chat with tool calling support.

        Ollama supports tool calling in compatible models. The model can
        choose to call tools, and the results can be fed back into the
        conversation.

        Args:
            model: Model name to use (must support tool calling)
            messages: List of message dicts with 'role' and 'content'
            tools: List of tool definitions in Ollama format
            temperature: Generation temperature

        Returns:
            Dict with keys:
                - 'content': Generated text (if any)
                - 'tool_calls': List of tool calls (if model wants to call tools)
                - 'finish_reason': Why generation stopped ('stop' or 'tool_calls')
                - 'message': Full message dict from Ollama

        Example:
            >>> tools = [{"type": "function", "function": {...}}]
            >>> result = client.chat_with_tools(model, messages, tools)
            >>> if result['tool_calls']:
            ...     for call in result['tool_calls']:
            ...         # Execute tool and add result to messages
            ...         pass
        """
        try:
            payload = {
                "model": model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": {"temperature": temperature},
            }

            logger.debug(f"Sending chat with tools request to Ollama model: {model}")
            logger.debug(f"Available tools: {[t['function']['name'] for t in tools]}")

            response = requests.post(
                f"{self.api_url}/chat",
                json=payload,
                timeout=self.request_timeout * 3,
                headers=self._headers,
            )

            # Check for errors
            if not response.ok:
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    logger.error(f"Ollama chat with tools failed: {error_msg}")
                except Exception:
                    logger.error(f"Ollama chat with tools failed: HTTP {response.status_code}")
                return {
                    "content": None,
                    "tool_calls": [],
                    "finish_reason": "error",
                    "message": None,
                }

            data = response.json()
            message = data.get("message", {})
            # Cloud responses may return content as null/whitespace when the
            # model emits only tool calls; guard len() below.
            content = clean_response(message.get("content") or "")
            tool_calls_raw = message.get("tool_calls", [])

            # Parse tool calls
            tool_calls = []
            if tool_calls_raw:
                logger.debug(f"Model requested {len(tool_calls_raw)} tool call(s)")
                for tc in tool_calls_raw:
                    function = tc.get("function", {})
                    tool_calls.append(
                        {
                            "id": tc.get("id", f"call_{len(tool_calls)}"),
                            "name": function.get("name", ""),
                            "arguments": function.get("arguments", {}),
                        }
                    )

            # Determine finish reason
            finish_reason = "tool_calls" if tool_calls else "stop"

            logger.debug(
                f"Generated {len(content or '')} characters, finish_reason: {finish_reason}"
            )

            return {
                "content": content if content else None,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "message": message,
            }

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama chat with tools failed: {e}")
            return {"content": None, "tool_calls": [], "finish_reason": "error", "message": None}
        except Exception as e:
            logger.error(f"Unexpected error in Ollama chat with tools: {e}")
            return {"content": None, "tool_calls": [], "finish_reason": "error", "message": None}

    def system_one(
        self,
        model: str,
        state: Any,
        questions: Dict[str, Dict[str, Any]],
        images: Optional[List[str]] = None,
        keep_alive: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Decision-model API (e.g. clef / clef-flash) via Ollama's /v1/systemone endpoint.

        Decision models score every option of every question jointly in a single
        non-autoregressive pass. Requires Ollama >= 0.35.1.

        Args:
            model: Model name to use (e.g. 'clef-flash')
            state: Text (or JSON-serializable object/array) to judge
            questions: Dict of 1-64 named questions. Each question needs a 'type'
                ('noul', 'choice', or 'score'), 'instructions', and usually
                'criteria' (choice: option->description, 2-26 options;
                score: list of level descriptions lowest-first, 2-26 levels;
                noul: optionally {"true": "...", "false": "..."})
            images: Optional list of base64-encoded PNG/JPEG/WebP images shared
                by all questions (URLs and data URLs are not supported)
            keep_alive: Optional keep-alive duration for the model
            timeout: Request timeout in seconds (defaults to request_timeout * 3)

        Returns:
            Dict with keys:
                - 'model': Model name
                - 'answers': Dict mapping each question name to its typed answer
                    (noul: {'type', 'noul'}, choice: {'type', 'choice',
                    'probabilities', 'confidence'}, score: {'type', 'score',
                    'legend', 'probabilities', 'confidence'})
                - 'usage': Token usage dict

            None on error.

        Example:
            >>> result = client.system_one(
            ...     model='clef-flash',
            ...     state='Checkout failing for all customers',
            ...     questions={
            ...         'urgent': {'type': 'noul', 'instructions': 'Is this urgent?'},
            ...         'team': {'type': 'choice', 'instructions': 'Which team?',
            ...                  'criteria': {'billing': 'Payments', 'technical': 'Outages'}}
            ...     }
            ... )
            >>> result['answers']['team']['choice']
            'technical'
        """
        try:
            payload: Dict[str, Any] = {"model": model, "state": state, "questions": questions}

            if images:
                payload["images"] = images
            if keep_alive:
                payload["keep_alive"] = keep_alive

            logger.debug(f"Sending systemone request to decision model: {model}")
            response = requests.post(
                f"{self.base_url}/v1/systemone",
                json=payload,
                timeout=timeout if timeout is not None else self.request_timeout * 3,
                headers=self._headers,
            )

            # Check for errors and try to get detailed error message from Ollama
            if not response.ok:
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    logger.error(f"Ollama systemone failed: {error_msg}")
                except Exception:
                    logger.error(f"Ollama systemone failed: HTTP {response.status_code}")
                return None

            data = response.json()
            answers = data.get("answers", {})
            logger.debug(f"Got {len(answers)} answer(s) from decision model")
            return data

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama systemone failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in Ollama systemone: {e}")
            return None

    def speech(
        self,
        model: str,
        text: str,
        voice: str = "default",
        response_format: str = "wav",
        timeout: Optional[int] = None,
    ) -> Optional[bytes]:
        """
        Generate speech audio from text (text-to-speech).

        Uses Ollama's OpenAI-compatible ``/v1/audio/speech`` endpoint.
        Requires a speech-capable model (e.g. ``phonon``) and Ollama >= 0.40.9.
        Speech models can be used for nothing else: chat/completion requests
        to them return a 400 error.

        Args:
            model: Speech model name (e.g. 'phonon')
            text: Text to speak (max 4096 characters per request; see
                ``OllamaSpeechProcessor`` for automatic chunking)
            voice: Voice name (case-insensitive). 'default' uses the
                checkpoint's own voice; ``list_voices()`` lists options.
            response_format: 'wav' (16-bit mono 24 kHz) or 'pcm'
                (raw 16-bit little-endian, mono, 24 kHz, no header)
            timeout: Request timeout in seconds (defaults to
                request_timeout * 3)

        Returns:
            Audio bytes, or None on error.

        Example:
            >>> audio = client.speech(model='phonon', text='Hello world')
            >>> open('hello.wav', 'wb').write(audio)
        """
        if response_format not in ("wav", "pcm"):
            raise ValueError("response_format must be 'wav' or 'pcm'")

        try:
            payload = {
                "model": model,
                "input": text,
                "voice": voice,
                "response_format": response_format,
            }

            logger.debug(f"Sending speech request to Ollama model: {model} ({voice})")
            response = requests.post(
                f"{self.base_url}/v1/audio/speech",
                json=payload,
                timeout=timeout if timeout is not None else self.request_timeout * 3,
                headers=self._headers,
            )

            if not response.ok:
                logger.error(f"Ollama speech failed: {_error_message(response)}")
                return None

            logger.debug(f"Generated {len(response.content)} bytes of audio")
            return response.content

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama speech failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in Ollama speech: {e}")
            return None

    def list_voices(self, model: str) -> List[str]:
        """
        List the voices a speech model supports (via /api/show).

        Args:
            model: Speech model name (e.g. 'phonon')

        Returns:
            List of voice names, or an empty list on error.
        """
        try:
            response = requests.post(
                f"{self.api_url}/show",
                json={"model": model},
                timeout=self.request_timeout,
                headers=self._headers,
            )
            if not response.ok:
                logger.error(f"Ollama show failed: {_error_message(response)}")
                return []
            data = response.json()
            voices = data.get("voices") or []
            return list(voices)
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to list voices for {model}: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error listing voices: {e}")
            return []


def _error_message(response) -> str:
    """Extract a human-readable error from an Ollama/OpenAI-style response."""
    try:
        data = response.json()
    except Exception:
        return f"HTTP {response.status_code}"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return error.get("message") or f"HTTP {response.status_code}"
        if isinstance(error, str):
            return error
    return f"HTTP {response.status_code}"
