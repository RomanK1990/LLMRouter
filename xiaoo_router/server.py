"""
Xiaoo Router Server
====================
OpenAI-compatible API server with intelligent LLM routing for XiaoO.

Usage:
    llmrouter serve --config .configs/xiaoo_router/xiaoo_example.yaml

Or directly:
    python -m xiaoo_router --config config.yaml
"""

import json
import os
import re
import sys
import time
from typing import AsyncGenerator, Optional, Dict, Any, List

try:
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.responses import StreamingResponse, JSONResponse
    from pydantic import BaseModel
    import httpx
    import uvicorn
except ImportError:
    print("Please install: pip install fastapi uvicorn httpx pydantic")
    sys.exit(1)

try:
    from .config import XiaooConfig, LLMConfig, MODELS_WITHOUT_SYSTEM_ROLE, MODEL_CONTEXT_LIMITS
    from .routers import XiaooRouter, _safe_log
    from .metrics import get_metrics_store, CallRecord
    from .dashboard import register_dashboard_routes
except ImportError:
    from config import XiaooConfig, LLMConfig, MODELS_WITHOUT_SYSTEM_ROLE, MODEL_CONTEXT_LIMITS
    from routers import XiaooRouter, _safe_log
    from metrics import get_metrics_store, CallRecord
    from dashboard import register_dashboard_routes


# ============================================================
# Request/Response Models
# ============================================================

class Message(BaseModel):
    role: str
    content: Optional[Any] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    function_call: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: List[Message]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = 4096
    stream: Optional[bool] = False
    user: Optional[str] = None
    session_id: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    stream_options: Optional[Dict[str, Any]] = None


# ============================================================
# Message Processing
# ============================================================

def normalize_content(content: Any) -> str:
    """Convert multimodal content to plain string"""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                elif "text" in part:
                    text_parts.append(part.get("text", ""))
            elif isinstance(part, str):
                text_parts.append(part)
        return "\n".join(text_parts)
    return str(content) if content else ""


def normalize_messages(messages: List[Dict], model_id: str = "") -> List[Dict]:
    """Normalize message format for compatibility"""
    normalized = []
    system_content = ""

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_content(msg.get("content", ""))
        normalized_msg = {"role": role, "content": content}

        if msg.get("tool_calls") is not None:
            normalized_msg["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id") is not None:
            normalized_msg["tool_call_id"] = msg["tool_call_id"]
        if msg.get("function_call") is not None:
            normalized_msg["function_call"] = msg["function_call"]

        if role == "system":
            system_content = content
        else:
            normalized.append(normalized_msg)

    if system_content and model_id in MODELS_WITHOUT_SYSTEM_ROLE:
        if normalized and normalized[0]["role"] == "user":
            normalized[0]["content"] = f"[System Instructions]\n{system_content}\n\n[User Message]\n{normalized[0]['content']}"
        else:
            normalized.insert(0, {"role": "user", "content": f"[System Instructions]\n{system_content}"})
    elif system_content:
        normalized.insert(0, {"role": "system", "content": system_content})

    return normalized


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def adjust_max_tokens(messages: List[Dict], model_id: str, requested_max: int) -> int:
    context_limit = MODEL_CONTEXT_LIMITS.get(model_id, 32768)
    input_text = " ".join(m.get("content", "") for m in messages)
    input_tokens = estimate_tokens(input_text)
    available = context_limit - input_tokens - 100
    if available < 100:
        available = 100
    result = min(requested_max, available)
    if model_id in MODELS_WITHOUT_SYSTEM_ROLE:
        result = min(result, 1024)
    return result


def clean_response(result: Dict) -> Dict:
    usage = _clean_usage(result.get("usage"))
    cleaned = {
        "id": result.get("id", ""),
        "object": result.get("object", "chat.completion"),
        "model": result.get("model", ""),
        "choices": [],
        "usage": usage
    }
    for choice in result.get("choices", []):
        cleaned_choice = {"index": choice.get("index", 0), "finish_reason": choice.get("finish_reason", "stop")}
        if "message" in choice:
            msg = choice["message"]
            cleaned_choice["message"] = {"role": msg.get("role", "assistant"), "content": msg.get("content")}
            if msg.get("tool_calls") is not None:
                cleaned_choice["message"]["tool_calls"] = msg["tool_calls"]
            if msg.get("function_call") is not None:
                cleaned_choice["message"]["function_call"] = msg["function_call"]
        cleaned["choices"].append(cleaned_choice)
    return cleaned


def _message_has_tool_calls(message: Optional[Dict[str, Any]]) -> bool:
    return bool(message and (message.get("tool_calls") or message.get("function_call")))


def _delta_has_tool_calls(delta: Optional[Dict[str, Any]]) -> bool:
    return bool(delta and (delta.get("tool_calls") or delta.get("function_call")))


def _clean_usage_value(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            cleaned_item = _clean_usage_value(item)
            if cleaned_item is not None:
                cleaned[key] = cleaned_item
        return cleaned
    if isinstance(value, list):
        cleaned = []
        for item in value:
            cleaned_item = _clean_usage_value(item)
            if cleaned_item is not None:
                cleaned.append(cleaned_item)
        return cleaned
    if value is None:
        return None
    return value


def _clean_usage(usage_raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not usage_raw:
        return {}
    if not isinstance(usage_raw, dict):
        return {}
    cleaned_usage = _clean_usage_value(usage_raw)
    return cleaned_usage if isinstance(cleaned_usage, dict) else {}


def _merge_stream_options(stream_options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = dict(stream_options or {})
    merged.setdefault("include_usage", True)
    return merged


def clean_streaming_chunk(chunk: Dict) -> Optional[Dict]:
    """Clean streaming chunk for OpenAI compatibility"""
    choices = chunk.get("choices", [])
    usage = _clean_usage(chunk.get("usage"))
    if not choices and not usage:
        return None

    cleaned = {
        "id": chunk.get("id", ""),
        "object": chunk.get("object", "chat.completion.chunk"),
        "created": chunk.get("created", 0),
        "choices": []
    }
    if "model" in chunk:
        cleaned["model"] = chunk["model"]
    if "system_fingerprint" in chunk:
        cleaned["system_fingerprint"] = chunk["system_fingerprint"]
    if usage:
        cleaned["usage"] = usage

    for choice in choices:
        finish_reason = choice.get("finish_reason")
        cleaned_choice = {"index": choice.get("index", 0), "finish_reason": finish_reason}

        if "delta" in choice:
            delta = choice["delta"]
            if finish_reason == "stop":
                cleaned_choice["delta"] = {}
            else:
                cleaned_delta = {}
                if "role" in delta:
                    cleaned_delta["role"] = delta["role"]
                if "content" in delta:
                    cleaned_delta["content"] = delta["content"]
                if "tool_calls" in delta:
                    cleaned_delta["tool_calls"] = delta["tool_calls"]
                if "function_call" in delta:
                    cleaned_delta["function_call"] = delta["function_call"]
                cleaned_choice["delta"] = cleaned_delta
        else:
            cleaned_choice["delta"] = {}

        cleaned["choices"].append(cleaned_choice)

    return cleaned


LOCAL_PROVIDER_HINTS = {
    "sglang", "vllm", "llama.cpp", "llama_cpp", "lmstudio", "lm_studio", "huggingface_cli",
}


def _is_local_base_url(base_url: str) -> bool:
    if not base_url:
        return False
    lower = base_url.lower()
    return "localhost" in lower or "127.0.0.1" in lower or lower.startswith("http://0.0.0.0")


def _resolve_auth_mode(provider: str, base_url: str, auth_mode: str = "auto", local: Optional[bool] = None) -> str:
    mode = (auth_mode or "auto").strip().lower()
    if mode in ("none", "bearer"):
        return mode
    provider_norm = (provider or "").strip().lower()
    is_local = bool(local) if local is not None else _is_local_base_url(base_url)
    if provider_norm in LOCAL_PROVIDER_HINTS or is_local:
        return "none"
    return "bearer"


def _build_chat_url(base_url: str, chat_path: str) -> str:
    path = (chat_path or "/chat/completions").strip()
    if not path.startswith("/"):
        path = "/" + path
    return f"{(base_url or '').rstrip('/')}{path}"


# ============================================================
# LLM Backend
# ============================================================

class LLMBackend:
    """LLM API caller"""

    def __init__(self, config: XiaooConfig):
        self.config = config

    async def call(self, llm_name: str, messages: List[Dict], max_tokens: int = 4096,
                   temperature: Optional[float] = None, stream: bool = False,
                   tools: Optional[List[Dict[str, Any]]] = None,
                   tool_choice: Optional[Any] = None,
                   stream_options: Optional[Dict[str, Any]] = None):
        if llm_name not in self.config.llms:
            raise HTTPException(status_code=404, detail=f"LLM '{llm_name}' not found")

        llm_config = self.config.llms[llm_name]
        api_key = self.config.get_api_key(llm_config.provider, llm_config)

        if stream:
            return self._call_streaming(llm_config, messages, max_tokens, temperature, api_key, tools, tool_choice, stream_options)
        else:
            return await self._call_sync(llm_config, messages, max_tokens, temperature, api_key, tools, tool_choice)

    async def _call_sync(self, llm: LLMConfig, messages: List[Dict], max_tokens: int,
                         temperature: Optional[float], api_key: Optional[str],
                         tools: Optional[List[Dict[str, Any]]] = None,
                         tool_choice: Optional[Any] = None) -> Dict:
        normalized = normalize_messages(messages, llm.model_id)
        adjusted_max = adjust_max_tokens(normalized, llm.model_id, max_tokens)
        auth_mode = _resolve_auth_mode(llm.provider, llm.base_url, llm.auth_mode, llm.local)
        chat_url = _build_chat_url(llm.base_url, llm.chat_path)

        async with httpx.AsyncClient() as client:
            headers = {"Content-Type": "application/json"}
            if auth_mode == "bearer" and api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            for key, value in llm.extra_headers.items():
                headers[key] = value

            body = {"model": llm.model_id, "messages": normalized, "max_tokens": adjusted_max}
            if temperature is not None:
                body["temperature"] = temperature
            if tools is not None:
                body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

            resp = await client.post(chat_url, headers=headers, json=body, timeout=120.0)

            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])

            result = resp.json()
            return clean_response(result)

    async def _call_streaming(self, llm: LLMConfig, messages: List[Dict], max_tokens: int,
                              temperature: Optional[float], api_key: Optional[str],
                              tools: Optional[List[Dict[str, Any]]] = None,
                              tool_choice: Optional[Any] = None,
                              stream_options: Optional[Dict[str, Any]] = None) -> AsyncGenerator:
        normalized = normalize_messages(messages, llm.model_id)
        adjusted_max = adjust_max_tokens(normalized, llm.model_id, max_tokens)
        auth_mode = _resolve_auth_mode(llm.provider, llm.base_url, llm.auth_mode, llm.local)
        chat_url = _build_chat_url(llm.base_url, llm.chat_path)

        async with httpx.AsyncClient() as client:
            headers = {"Content-Type": "application/json"}
            if auth_mode == "bearer" and api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            for key, value in llm.extra_headers.items():
                headers[key] = value

            body = {
                "model": llm.model_id, "messages": normalized, "max_tokens": adjusted_max,
                "stream": True, "stream_options": _merge_stream_options(stream_options),
            }
            if temperature is not None:
                body["temperature"] = temperature
            if tools is not None:
                body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

            async with client.stream("POST", chat_url, headers=headers, json=body, timeout=120.0) as resp:
                if resp.status_code != 200:
                    error = await resp.aread()
                    print(f"[Backend Streaming] Error {resp.status_code}: {error.decode()[:200]}")
                    yield f'data: {json.dumps({"error": error.decode()[:200]})}\n\n'
                    return

                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        yield line + "\n\n"


# ============================================================
# FastAPI App Factory
# ============================================================

def create_app(config: XiaooConfig = None, config_path: str = None) -> FastAPI:
    if config is None and config_path:
        config = XiaooConfig.from_yaml(config_path)
    elif config is None:
        config = XiaooConfig()

    app = FastAPI(
        title="Xiaoo Router",
        description="OpenAI-compatible API with intelligent LLM routing for XiaoO",
        version="1.0.0"
    )

    router = XiaooRouter(config)
    backend = LLMBackend(config)

    # Register dashboard
    register_dashboard_routes(app, config, router, backend)

    @app.get("/health")
    async def health():
        return {"status": "ok", "strategy": config.router.strategy, "llms": list(config.llms.keys())}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": name, "object": "model", "description": llm.description}
                for name, llm in config.llms.items()
            ] + [{"id": "auto", "object": "model", "description": "Auto router"}]
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest):
        t_start = time.time()
        print("============\n")
        messages = []
        for message in request.messages:
            message_payload = {"role": message.role, "content": message.content}
            if message.tool_calls is not None:
                message_payload["tool_calls"] = message.tool_calls
            if message.tool_call_id is not None:
                message_payload["tool_call_id"] = message.tool_call_id
            if message.function_call is not None:
                message_payload["function_call"] = message.function_call
            messages.append(message_payload)

        user_query = ""
        last_user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "user":
                last_user_idx = i
                break

        if last_user_idx is not None:
            raw_content = messages[last_user_idx]["content"]
            user_query = normalize_content(raw_content)

        if not user_query:
            user_query = "general query"

        available_models = list(config.llms.keys())
        if request.model == "auto" or request.model not in available_models:
            selected_model = await router.select_model(user_query, user=request.user)
            print(f"[Router] Query: '{user_query}' -> {selected_model}")
        else:
            selected_model = request.model
            print(f"[Specified] Query: '{user_query}' -> {selected_model}")

        # Capture LLM reasoning if available
        llm_reasoning = getattr(router, '_last_llm_reasoning', '')

        # Resolve price for cost calculation
        llm_cfg = config.llms.get(selected_model)
        price_input = float(getattr(llm_cfg, "input_price", 0) or 0)
        price_output = float(getattr(llm_cfg, "output_price", 0) or 0)

        if request.stream:
            stream_model = selected_model
            stream_strategy = config.router.strategy
            stream_user = request.user
            stream_session = request.session_id or ""
            stream_price_in = price_input
            stream_price_out = price_output
            stream_t_start = t_start

            async def generate():
                prefix_sent = False
                content_buffer = ""
                buffered_chunks = []

                prompt_tokens = 0
                completion_tokens = 0
                reasoning_tokens = 0
                cache_hit_tokens = 0
                cache_creation_tokens = 0
                response_text = ""
                tool_calls_parts: Dict[int, Dict[str, Any]] = {}
                stream_error = ""

                def flush_buffered_prefix() -> Optional[str]:
                    nonlocal prefix_sent, content_buffer, buffered_chunks
                    if not buffered_chunks or prefix_sent:
                        return None
                    content_buffer = re.sub(r'^\[[\w\-\.]+\]\s*', '', content_buffer)
                    first = buffered_chunks[0]
                    try:
                        first_json = first[6:] if first.startswith("data: ") else first
                        first_data = json.loads(first_json.strip())
                        if first_data.get("choices") and first_data["choices"][0].get("delta"):
                            first_data["choices"][0]["delta"]["content"] = f"[{stream_model}] " + content_buffer
                            prefix_sent = True
                            buffered_chunks = []
                            return f"data: {json.dumps(first_data)}\n\n"
                    except:
                        pass
                    return None

                try:
                    prefix_disabled = False
                    stream_gen = await backend.call(
                        stream_model, messages, request.max_tokens,
                        request.temperature, stream=True,
                        tools=request.tools, tool_choice=request.tool_choice,
                        stream_options=request.stream_options,
                    )
                    async for chunk in stream_gen:
                        # Capture usage tokens and response text
                        try:
                            if chunk.startswith("data: ") and "[DONE]" not in chunk:
                                raw = chunk[6:].strip()
                                if raw:
                                    data = json.loads(raw)
                                    usage = data.get("usage", {}) or {}
                                    if usage.get("prompt_tokens") or usage.get("completion_tokens"):
                                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens) or prompt_tokens
                                        completion_tokens = usage.get("completion_tokens", completion_tokens) or completion_tokens
                                        cd = usage.get("completion_tokens_details", {}) or {}
                                        reasoning_tokens = cd.get("reasoning_tokens", 0) or reasoning_tokens
                                    choices = data.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {}) or {}
                                        c = delta.get("content", "")
                                        if isinstance(c, str) and c:
                                            response_text += c
                                        tc_list = delta.get("tool_calls")
                                        if tc_list and isinstance(tc_list, list):
                                            for tc in tc_list:
                                                _idx = tc.get("index", 0)
                                                part = tool_calls_parts.setdefault(_idx, {})
                                                if "id" in tc:
                                                    part["id"] = tc["id"]
                                                if "type" in tc:
                                                    part["type"] = tc["type"]
                                                if "function" in tc:
                                                    fn = part.setdefault("function", {})
                                                    if "name" in tc["function"]:
                                                        fn["name"] = tc["function"]["name"]
                                                    if "arguments" in tc["function"]:
                                                        fn["arguments"] = fn.get("arguments", "") + tc["function"]["arguments"]
                        except:
                            pass

                        if not config.show_model_prefix:
                            yield chunk
                            continue

                        if prefix_disabled:
                            if "[DONE]" in chunk:
                                yield chunk
                                continue
                            try:
                                json_str = chunk[6:] if chunk.startswith("data: ") else chunk
                                data = json.loads(json_str.strip())
                                cleaned = clean_streaming_chunk(data)
                                if cleaned:
                                    yield f"data: {json.dumps(cleaned)}\n\n"
                                    continue
                            except:
                                pass
                            yield chunk
                            continue

                        if "[DONE]" in chunk:
                            if buffered_chunks and not prefix_sent:
                                flushed_chunk = flush_buffered_prefix()
                                if flushed_chunk:
                                    yield flushed_chunk
                            yield chunk
                        else:
                            try:
                                json_str = chunk[6:] if chunk.startswith("data: ") else chunk
                                data = json.loads(json_str.strip())
                                cleaned = clean_streaming_chunk(data)

                                if cleaned:
                                    if cleaned.get("usage") and not cleaned.get("choices"):
                                        if buffered_chunks and not prefix_sent:
                                            flushed_chunk = flush_buffered_prefix()
                                            if flushed_chunk:
                                                yield flushed_chunk
                                        yield f"data: {json.dumps(cleaned)}\n\n"
                                        continue

                                    choices = cleaned.get("choices", [])
                                    if choices and "delta" in choices[0]:
                                        delta = choices[0]["delta"]

                                        if _delta_has_tool_calls(delta):
                                            if buffered_chunks and not prefix_sent:
                                                for buffered_chunk in buffered_chunks:
                                                    try:
                                                        buffered_json = buffered_chunk[6:] if buffered_chunk.startswith("data: ") else buffered_chunk
                                                        buffered_data = json.loads(buffered_json.strip())
                                                        buffered_cleaned = clean_streaming_chunk(buffered_data)
                                                        if buffered_cleaned:
                                                            yield f"data: {json.dumps(buffered_cleaned)}\n\n"
                                                        else:
                                                            yield buffered_chunk
                                                    except:
                                                        yield buffered_chunk
                                                buffered_chunks = []
                                            prefix_disabled = True
                                            yield f"data: {json.dumps(cleaned)}\n\n"
                                            continue

                                        content = delta.get("content", "")

                                        if not prefix_sent:
                                            content_buffer += content
                                            buffered_chunks.append(chunk)

                                            if len(content_buffer) > 30 or (content_buffer and not content_buffer.startswith("[")):
                                                content_buffer = re.sub(r'^\[[\w\-\.]+\]\s*', '', content_buffer)
                                                first = buffered_chunks[0]
                                                first_data = json.loads(first[6:] if first.startswith("data: ") else first)
                                                if first_data.get("choices") and first_data["choices"][0].get("delta"):
                                                    first_data["choices"][0]["delta"]["content"] = f"[{stream_model}] " + content_buffer
                                                    yield f"data: {json.dumps(first_data)}\n\n"
                                                    prefix_sent = True
                                                    buffered_chunks = []
                                        else:
                                            yield f"data: {json.dumps(cleaned)}\n\n"
                                    else:
                                        if prefix_sent:
                                            yield f"data: {json.dumps(cleaned)}\n\n"
                            except:
                                yield chunk
                except Exception as e:
                    stream_error = str(e)
                    print(f"[Stream Error] {type(e).__name__}: {e}")
                    yield f'data: {json.dumps({"error": str(e)})}\n\n'
                finally:
                    latency = (time.time() - stream_t_start) * 1000
                    cost = (prompt_tokens / 1_000_000 * stream_price_in +
                            completion_tokens / 1_000_000 * stream_price_out)
                    tool_calls_json = ""
                    if tool_calls_parts:
                        tool_calls_json = json.dumps(
                            [tool_calls_parts[i] for i in sorted(tool_calls_parts.keys())],
                            ensure_ascii=False)
                    get_metrics_store().add(CallRecord(
                        query=user_query,
                        model=stream_model,
                        strategy=stream_strategy,
                        response=response_text,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cache_hit_tokens=cache_hit_tokens,
                        cache_creation_tokens=cache_creation_tokens,
                        latency_ms=round(latency, 1),
                        cost_usd=round(cost, 6),
                        error=stream_error,
                        user=stream_user,
                        session_id=stream_session,
                        tool_calls=tool_calls_json,
                        llm_reasoning=llm_reasoning,
                    ))

            return StreamingResponse(generate(), media_type="text/event-stream")

        else:
            result = await backend.call(
                selected_model, messages, request.max_tokens,
                request.temperature, stream=False,
                tools=request.tools, tool_choice=request.tool_choice
            )

            if config.show_model_prefix and result.get("choices"):
                message = result["choices"][0].get("message", {})
                content = message.get("content")
                if content and not _message_has_tool_calls(message):
                    content = re.sub(r'^\[[\w\-\.]+\]\s*', '', content)
                    message["content"] = f"[{selected_model}] {content}"

            result["model"] = selected_model

            # Record call
            latency = (time.time() - t_start) * 1000
            usage = result.get("usage", {}) or {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            cost = (prompt_tokens / 1_000_000 * price_input +
                    completion_tokens / 1_000_000 * price_output)
            response_text = ""
            tool_calls_json = ""
            if result.get("choices"):
                message = result["choices"][0].get("message", {}) or {}
                response_text = message.get("content", "") or ""
                tc = message.get("tool_calls")
                if tc:
                    tool_calls_json = json.dumps(tc, ensure_ascii=False)

            get_metrics_store().add(CallRecord(
                query=user_query,
                model=selected_model,
                strategy=config.router.strategy,
                response=str(response_text),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(latency, 1),
                cost_usd=round(cost, 6),
                user=request.user,
                session_id=request.session_id or "",
                tool_calls=tool_calls_json,
                llm_reasoning=llm_reasoning,
            ))

            return result

    @app.get("/")
    async def root():
        return {
            "name": "Xiaoo Router",
            "version": "1.0.0",
            "strategy": config.router.strategy,
            "llms": list(config.llms.keys()),
            "endpoints": {
                "chat": "POST /v1/chat/completions",
                "models": "GET /v1/models",
                "health": "GET /health",
                "dashboard": "GET /dashboard",
            }
        }

    @app.get("/routers")
    async def list_routers():
        return {"available_routers": router.get_available_routers(), "current": config.router.strategy}

    @app.websocket("/v1/chat/ws")
    async def chat_websocket(websocket: WebSocket):
        await websocket.accept()
        try:
            data = await websocket.receive_json()
            request = ChatRequest(**data)
            messages = [{"role": m.role, "content": m.content} for m in request.messages]

            user_query = ""
            last_user_idx = None
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    last_user_idx = i
                    break

            if last_user_idx is not None:
                raw_content = messages[last_user_idx]["content"]
                user_query = normalize_content(raw_content)

            if not user_query:
                user_query = "general query"

            available_models = list(config.llms.keys())
            if request.model == "auto" or request.model not in available_models:
                selected_model = await router.select_model(user_query, user=request.user)
                _safe_log(f"[WS Router] Query: '{user_query[:50]}...' -> {selected_model}")
            else:
                selected_model = request.model

            prefix_sent = False
            content_buffer = ""
            buffered_chunks = []

            stream_gen = await backend.call(
                selected_model, messages, request.max_tokens,
                request.temperature,
                stream=True,
                stream_options=request.stream_options,
            )

            async for chunk in stream_gen:
                if not config.show_model_prefix:
                    await websocket.send_text(chunk)
                    continue

                if "[DONE]" in chunk:
                    if buffered_chunks and not prefix_sent:
                        content_buffer = re.sub(r'^\[[\w\-\.]+\]\s*', '', content_buffer)
                        first = buffered_chunks[0]
                        try:
                            data_chunk = json.loads(first[6:]) if first.startswith("data: ") else {}
                            if data_chunk.get("choices") and data_chunk["choices"][0].get("delta"):
                                data_chunk["choices"][0]["delta"]["content"] = f"[{selected_model}] " + content_buffer
                                await websocket.send_text(f"data: {json.dumps(data_chunk)}\n\n")
                        except:
                            pass
                    await websocket.send_text(chunk)
                else:
                    try:
                        json_str = chunk[6:] if chunk.startswith("data: ") else chunk
                        data_chunk = json.loads(json_str.strip())
                        cleaned = clean_streaming_chunk(data_chunk)

                        if cleaned:
                            if cleaned.get("usage") and not cleaned.get("choices"):
                                if buffered_chunks and not prefix_sent:
                                    content_buffer = re.sub(r'^\[[\w\-\.]+\]\s*', '', content_buffer)
                                    first = buffered_chunks[0]
                                    try:
                                        first_data = json.loads(first[6:] if first.startswith("data: ") else first)
                                        if first_data.get("choices") and first_data["choices"][0].get("delta"):
                                            first_data["choices"][0]["delta"]["content"] = f"[{selected_model}] " + content_buffer
                                            await websocket.send_text(f"data: {json.dumps(first_data)}\n\n")
                                            prefix_sent = True
                                            buffered_chunks = []
                                    except:
                                        pass
                                await websocket.send_json(cleaned)
                                continue

                            choices = cleaned.get("choices", [])
                            if choices and "delta" in choices[0]:
                                content = choices[0]["delta"].get("content", "")

                                if not prefix_sent:
                                    content_buffer += content
                                    buffered_chunks.append(chunk)
                                    if len(content_buffer) > 30 or (content_buffer and not content_buffer.startswith("[")):
                                        content_buffer = re.sub(r'^\[[\w\-\.]+\]\s*', '', content_buffer)
                                        first = buffered_chunks[0]
                                        first_data = json.loads(first[6:] if first.startswith("data: ") else first)
                                        if first_data.get("choices") and first_data["choices"][0].get("delta"):
                                            first_data["choices"][0]["delta"]["content"] = f"[{selected_model}] " + content_buffer
                                            await websocket.send_text(f"data: {json.dumps(first_data)}\n\n")
                                            prefix_sent = True
                                            buffered_chunks = []
                                else:
                                    await websocket.send_json(cleaned)
                            else:
                                if prefix_sent:
                                    await websocket.send_json(cleaned)
                    except:
                        await websocket.send_text(chunk)

        except WebSocketDisconnect:
            _safe_log("[WS] Client disconnected")
        except Exception as e:
            _safe_log(f"[WS Error] {type(e).__name__}: {e}")
            try:
                await websocket.send_json({"error": str(e)})
            except:
                pass
        finally:
            try:
                await websocket.close()
            except:
                pass

    return app


def run_server(app: FastAPI = None, config_path: str = None, host: str = "0.0.0.0", port: int = 8000):
    if app is None:
        app = create_app(config_path=config_path)

    print(f"""
============================================================
  Xiaoo Router
============================================================
  Server: http://{host}:{port}
  API:    http://{host}:{port}/v1/chat/completions
  Health: http://{host}:{port}/health
============================================================
""")

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Xiaoo Router Server")
    parser.add_argument("--config", "-c", help="Config file path")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", "-p", type=int, default=8000, help="Port to bind")
    args = parser.parse_args()
    run_server(config_path=args.config, host=args.host, port=args.port)
