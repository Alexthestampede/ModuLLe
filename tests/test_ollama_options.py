"""
Tests for Ollama generation options: keep_alive, think, num_predict, sampling
controls (num_ctx, top_p, top_k, repeat_last_n).
"""

from unittest.mock import MagicMock, patch

import pytest

from modulle.providers.ollama.client import OllamaClient
from modulle.providers.ollama.text_processor import OllamaTextProcessor
from modulle.providers.ollama.vision_processor import OllamaVisionProcessor


def _ok(payload):
    response = MagicMock()
    response.ok = True
    response.status_code = 200
    response.json.return_value = payload
    return response


def _generate_payload():
    return {"response": "hello"}


def _chat_payload():
    return {"message": {"role": "assistant", "content": "hello"}}


class TestClientGenerateOptions:
    def test_forwarded_into_request(self):
        client = OllamaClient(base_url="http://localhost:11434")
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_ok(_generate_payload()),
        ) as mock_post:
            client.generate(
                model="m",
                prompt="hi",
                keep_alive="30m",
                think=False,
                num_predict=64,
                repeat_penalty=1.1,
                stop=["\n\n"],
                num_ctx=8192,
                top_p=0.9,
                top_k=40,
                repeat_last_n=512,
            )
        sent = mock_post.call_args.kwargs["json"]
        assert sent["keep_alive"] == "30m"
        assert sent["think"] is False
        assert sent["options"]["num_predict"] == 64
        assert sent["options"]["repeat_penalty"] == pytest.approx(1.1)
        assert sent["options"]["stop"] == ["\n\n"]
        assert sent["options"]["num_ctx"] == 8192
        assert sent["options"]["top_p"] == pytest.approx(0.9)
        assert sent["options"]["top_k"] == 40
        assert sent["options"]["repeat_last_n"] == 512

    def test_omitted_when_unset(self):
        client = OllamaClient(base_url="http://localhost:11434")
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_ok(_generate_payload()),
        ) as mock_post:
            client.generate(model="m", prompt="hi")
        sent = mock_post.call_args.kwargs["json"]
        assert "keep_alive" not in sent
        assert "think" not in sent
        for option in ("num_predict", "num_ctx", "top_p", "top_k", "repeat_last_n", "stop"):
            assert option not in sent["options"]


class TestClientChatOptions:
    def test_forwarded_into_request(self):
        client = OllamaClient(base_url="http://localhost:11434")
        with patch(
            "modulle.providers.ollama.client.requests.post",
            return_value=_ok(_chat_payload()),
        ) as mock_post:
            client.chat(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                keep_alive="30m",
                think=False,
                num_predict=32,
                repeat_penalty=1.05,
                num_ctx=4096,
                top_p=0.8,
                top_k=20,
                repeat_last_n=256,
            )
        sent = mock_post.call_args.kwargs["json"]
        assert sent["keep_alive"] == "30m"
        assert sent["think"] is False
        assert sent["options"]["num_predict"] == 32
        assert sent["options"]["repeat_penalty"] == pytest.approx(1.05)
        assert sent["options"]["num_ctx"] == 4096
        assert sent["options"]["top_p"] == pytest.approx(0.8)
        assert sent["options"]["top_k"] == 20
        assert sent["options"]["repeat_last_n"] == 256


class TestTextProcessorForwarding:
    def test_generate_uses_chat_with_options(self):
        tp = OllamaTextProcessor(model="m", base_url="http://localhost:11434")
        with patch.object(tp.client, "chat", return_value="ok") as mock_chat:
            out = tp.generate(
                prompt="hi",
                max_tokens=16,
                keep_alive="10m",
                think=False,
                num_ctx=8192,
                top_p=0.9,
                top_k=40,
                repeat_last_n=512,
            )
        assert out == "ok"
        kwargs = mock_chat.call_args.kwargs
        assert kwargs["keep_alive"] == "10m"
        assert kwargs["think"] is False
        assert kwargs["num_predict"] == 16
        assert kwargs["num_ctx"] == 8192
        assert kwargs["top_p"] == pytest.approx(0.9)
        assert kwargs["top_k"] == 40
        assert kwargs["repeat_last_n"] == 512

    def test_chat_does_not_crash_and_forwards_options(self):
        # Regression: chat() referenced undefined keep_alive/think and
        # returned None because of a NameError.
        tp = OllamaTextProcessor(model="m", base_url="http://localhost:11434")
        with patch.object(tp.client, "chat", return_value="ok") as mock_chat:
            out = tp.chat(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=8,
                keep_alive="30m",
                think=True,
                num_ctx=4096,
                top_p=0.8,
                top_k=20,
                repeat_last_n=256,
            )
        assert out == "ok"
        kwargs = mock_chat.call_args.kwargs
        assert kwargs["keep_alive"] == "30m"
        assert kwargs["think"] is True
        assert kwargs["num_predict"] == 8
        assert kwargs["num_ctx"] == 4096
        assert kwargs["top_p"] == pytest.approx(0.8)
        assert kwargs["top_k"] == 20
        assert kwargs["repeat_last_n"] == 256


class TestVisionProcessorForwarding:
    def test_analyze_image_forwards_options(self):
        vp = OllamaVisionProcessor(model="m", base_url="http://localhost:11434")
        with patch.object(vp.client, "generate", return_value="a cat") as mock_gen:
            out = vp.analyze_image(
                image_data="<b64>",
                prompt="What is it?",
                max_tokens=20,
                keep_alive="30m",
                think=False,
                system_prompt="Be terse",
                num_ctx=8192,
                top_p=0.9,
                top_k=40,
                repeat_last_n=512,
            )
        assert out == "a cat"
        kwargs = mock_gen.call_args.kwargs
        assert kwargs["keep_alive"] == "30m"
        assert kwargs["think"] is False
        assert kwargs["system"] == "Be terse"
        assert kwargs["num_predict"] == 20
        assert kwargs["images"] == ["<b64>"]
        assert kwargs["num_ctx"] == 8192
        assert kwargs["top_p"] == pytest.approx(0.9)
        assert kwargs["top_k"] == 40
        assert kwargs["repeat_last_n"] == 512
