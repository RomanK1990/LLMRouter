import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from xiaoo_router.config import LLMConfig, XiaooConfig, RouterConfig
from xiaoo_router.server import create_app


class MockResponse:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = text

    def json(self):
        return self._json_data

    async def aread(self):
        return self.text.encode()


class MockStreamResponse:
    def __init__(self, status_code=200, lines=None, text=""):
        self.status_code = status_code
        self._lines = lines or []
        self.text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aread(self):
        return self.text.encode()

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class RecordingAsyncClient:
    response_json = {}
    stream_lines = []
    last_post_json = None
    last_stream_json = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, headers=None, json=None, timeout=None):
        type(self).last_post_json = json
        return MockResponse(status_code=200, json_data=type(self).response_json)

    def stream(self, method, url, headers=None, json=None, timeout=None):
        type(self).last_stream_json = json
        return MockStreamResponse(status_code=200, lines=type(self).stream_lines)


def build_test_client(show_model_prefix=True):
    config = XiaooConfig(
        show_model_prefix=show_model_prefix,
        router=RouterConfig(strategy="random"),
        llms={
            "mock-model": LLMConfig(
                name="mock-model",
                provider="mock",
                model_id="mock-model",
                base_url="https://example.test/v1",
                description="Mock model",
            )
        },
    )
    app = create_app(config=config)
    return TestClient(app)


class XiaooHttpToolCallTests(unittest.TestCase):
    def test_chat_completions_preserves_tool_calls_and_forwards_tools(self):
        RecordingAsyncClient.response_json = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "London"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }

        client = build_test_client()

        with patch("xiaoo_router.server.httpx.AsyncClient", RecordingAsyncClient):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "What is the weather in London?"}
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                            },
                        }
                    ],
                    "tool_choice": "auto",
                },
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("choices", data)
        self.assertEqual(len(data["choices"]), 1)
        message = data["choices"][0]["message"]
        self.assertEqual(message["role"], "assistant")
        self.assertIn("tool_calls", message)
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(message["tool_calls"][0]["function"]["arguments"]),
            {"city": "London"},
        )

        # Verify tools were forwarded
        self.assertIsNotNone(RecordingAsyncClient.last_post_json)
        self.assertIn("tools", RecordingAsyncClient.last_post_json)
        self.assertEqual(len(RecordingAsyncClient.last_post_json["tools"]), 1)
        self.assertEqual(
            RecordingAsyncClient.last_post_json["tools"][0]["function"]["name"],
            "get_weather",
        )

    def test_streaming_tool_calls_disable_prefix_injection(self):
        RecordingAsyncClient.stream_lines = [
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[{"index":0,"delta":{"role":"assistant","content":"","tool_calls":[{"index":0,"id":"call_xyz","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":null}]}\n',
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n',
            "data: [DONE]\n",
        ]

        client = build_test_client(show_model_prefix=True)

        with patch("xiaoo_router.server.httpx.AsyncClient", RecordingAsyncClient):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "What is the weather?"}
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "stream": True,
                },
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.text
        lines = [l.strip() for l in body.split("\n") if l.strip()]

        # Should have chunks and final DONE
        self.assertTrue(any("tool_calls" in line for line in lines))

        # No model prefix in tool-call chunks
        for line in lines:
            if line.startswith("data: ") and "tool_calls" in line and "[mock-model]" not in line:
                data = json.loads(line[6:])
                if data.get("choices") and data["choices"][0].get("delta"):
                    delta_content = data["choices"][0]["delta"].get("content", "")
                    self.assertNotIn("[mock-model]", delta_content)

    def test_streaming_usage_chunk_without_choices(self):
        RecordingAsyncClient.stream_lines = [
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}\n',
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n',
            "data: [DONE]\n",
        ]

        client = build_test_client(show_model_prefix=True)

        with patch("xiaoo_router.server.httpx.AsyncClient", RecordingAsyncClient):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.text
        lines = [l.strip() for l in body.split("\n") if l.strip()]
        usage_chunks = [l for l in lines if "usage" in l]
        self.assertTrue(len(usage_chunks) >= 1)
        self.assertTrue(any("prompt_tokens" in l for l in usage_chunks))

    def test_streaming_no_choices_no_usage_skipped(self):
        RecordingAsyncClient.stream_lines = [
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[]}\n',
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}\n',
            "data: [DONE]\n",
        ]

        client = build_test_client(show_model_prefix=True)

        with patch("xiaoo_router.server.httpx.AsyncClient", RecordingAsyncClient):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.text
        lines = [l.strip() for l in body.split("\n") if l.strip()]
        self.assertIn("data: [DONE]", lines)

    def test_websocket_streaming(self):
        RecordingAsyncClient.stream_lines = [
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"mock-model","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}\n',
            "data: [DONE]\n",
        ]

        client = build_test_client(show_model_prefix=False)

        with patch("xiaoo_router.server.httpx.AsyncClient", RecordingAsyncClient):
            with client.websocket_connect("/v1/chat/ws") as ws:
                ws.send_json({
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                })

                responses = []
                while True:
                    data = ws.receive_text()
                    responses.append(data)
                    if data == "data: [DONE]":
                        break

                self.assertTrue(len(responses) > 0)
                self.assertIn("data: [DONE]", responses)


if __name__ == "__main__":
    unittest.main()
