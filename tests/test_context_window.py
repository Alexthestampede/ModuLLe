"""
Tests for context-window discovery and budgeting.
"""

from unittest.mock import MagicMock, patch

import pytest

from modulle.providers.ollama import client as client_module
from modulle.providers.ollama.client import OllamaClient
from modulle.utils import DEFAULT_CONTEXT_TOKENS, estimate_tokens, fit_messages


def _show_response(payload):
    response = MagicMock()
    response.ok = True
    response.status_code = 200
    response.json.return_value = payload
    return response


SHOW_PAYLOAD = {
    "model_info": {
        "general.architecture": "qwen35",
        "qwen35.context_length": 32768,
        "qwen35.embedding_length": 2560,
    },
    "details": {
        "family": "qwen35",
        "parameter_size": "4B",
        "quantization_level": "Q4_K_M",
    },
    "capabilities": ["completion", "tools", "vision"],
}


class TestModelInfo:
    def setup_method(self):
        client_module._MODEL_INFO_CACHE.clear()

    def test_parses_context_and_details(self):
        client = OllamaClient(base_url="http://localhost:11434")
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_show_response(SHOW_PAYLOAD),
        ) as mock_post:
            info = client.model_info("qwen3.5:4b")

        assert info["context_length"] == 32768
        assert info["family"] == "qwen35"
        assert info["parameter_size"] == "4B"
        assert info["quantization"] == "Q4_K_M"
        assert "vision" in info["capabilities"]
        assert mock_post.call_args.args[0].endswith("/api/show")
        assert mock_post.call_args.kwargs["json"]["model"] == "qwen3.5:4b"

    def test_picks_largest_context_length_key(self):
        payload = dict(SHOW_PAYLOAD)
        payload["model_info"] = {
            "a.context_length": 8192,
            "b.context_length": 131072,
        }
        client = OllamaClient()
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_show_response(payload),
        ):
            assert client.context_length("m") == 131072

    def test_result_is_cached(self):
        client = OllamaClient()
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_show_response(SHOW_PAYLOAD),
        ) as mock_post:
            client.context_length("m")
            client.context_length("m")
        assert mock_post.call_count == 1

    def test_cache_is_per_model(self):
        client = OllamaClient()
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_show_response(SHOW_PAYLOAD),
        ) as mock_post:
            client.context_length("m1")
            client.context_length("m2")
        assert mock_post.call_count == 2

    def test_error_returns_empty_and_none(self):
        client = OllamaClient()
        bad = MagicMock(ok=False, status_code=404)
        bad.json.return_value = {"error": "model not found"}
        with patch("modulle.providers.ollama.client.requests.post", return_value=bad):
            assert client.model_info("nope") == {}
            assert client.context_length("nope") is None

    def test_network_error_returns_empty(self):
        import requests

        client = OllamaClient()
        with patch(
            "modulle.providers.ollama.client.requests.post",
            side_effect=requests.exceptions.ConnectionError("boom"),
        ):
            assert client.model_info("m") == {}


class TestEstimateTokens:
    def test_approximate(self):
        assert estimate_tokens("a" * 400) == 100

    def test_empty(self):
        assert estimate_tokens("") == 0


class TestFitMessages:
    def test_small_conversation_unchanged(self):
        system = "Be nice."
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "How are you?"},
        ]
        out_system, out_messages = fit_messages(system, messages, max_tokens=8192)
        assert out_system == system
        assert out_messages == messages

    def test_drops_oldest_first_and_keeps_last(self):
        messages = [
            {"role": "user", "content": "old " * 1200},
            {"role": "assistant", "content": "mid " * 1200},
            {"role": "user", "content": "newest"},
        ]
        _system, out = fit_messages("", messages, max_tokens=2000, reserve_tokens=0)
        assert out[-1] == {"role": "user", "content": "newest"}
        assert len(out) < len(messages)

    def test_never_drops_last_message(self):
        messages = [{"role": "user", "content": "x" * 100000}]
        _system, out = fit_messages("", messages, max_tokens=1000, reserve_tokens=0)
        assert out == messages

    def test_drops_leading_assistant(self):
        messages = [
            {"role": "assistant", "content": "stale " * 300},
            {"role": "user", "content": "question"},
        ]
        _system, out = fit_messages("", messages, max_tokens=500, reserve_tokens=0)
        assert out[0]["role"] == "user"

    def test_truncates_system_when_needed(self):
        system = "s" * 5000
        messages = [{"role": "user", "content": "hi"}]
        out_system, _out = fit_messages(system, messages, max_tokens=500, reserve_tokens=0)
        assert len(out_system) < len(system)

    def test_empty_messages_get_continue(self):
        system, messages = fit_messages("", [], max_tokens=8192)
        assert system == ""
        assert messages == [{"role": "user", "content": "Continue."}]

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            fit_messages("", [], max_tokens=0)
        with pytest.raises(ValueError):
            fit_messages("", [], max_tokens=100, reserve_tokens=-1)

    def test_default_context_constant(self):
        assert DEFAULT_CONTEXT_TOKENS >= 2048
