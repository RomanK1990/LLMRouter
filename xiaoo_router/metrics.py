"""
Metrics Collector
=================
Tracks every LLM call: model used, tokens, latency, cost, cache hits, errors.
Stores records in-memory with optional JSONL persistence.
"""

from __future__ import annotations

import json
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CallRecord:
    __slots__ = (
        "id", "ts", "query", "model", "strategy", "response",
        "prompt_tokens", "completion_tokens", "reasoning_tokens",
        "cache_hit_tokens", "cache_creation_tokens",
        "latency_ms", "cost_usd", "error", "user", "llm_reasoning",
    )

    def __init__(
        self,
        *,
        id: str = "",
        ts: str = "",
        query: str = "",
        model: str = "",
        strategy: str = "",
        response: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        cache_hit_tokens: int = 0,
        cache_creation_tokens: int = 0,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        error: str = "",
        user: Optional[str] = None,
        llm_reasoning: str = "",
    ):
        self.id = id
        self.ts = ts or _utc_now()
        self.query = query
        self.model = model
        self.strategy = strategy
        self.response = response
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.reasoning_tokens = reasoning_tokens
        self.cache_hit_tokens = cache_hit_tokens
        self.cache_creation_tokens = cache_creation_tokens
        self.latency_ms = latency_ms
        self.cost_usd = cost_usd
        self.error = error
        self.user = user
        self.llm_reasoning = llm_reasoning

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "query": self.query[:500],
            "model": self.model,
            "strategy": self.strategy,
            "response": self.response[:500],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "error": self.error,
            "user": self.user or "",
            "llm_reasoning": self.llm_reasoning,
        }

    def to_detail_dict(self) -> Dict[str, Any]:
        d = self.to_dict()
        d["response"] = self.response
        d["query"] = self.query
        return d


class MetricsStore:
    """Thread-safe in-memory store for call records."""

    def __init__(self, persist_path: Optional[str] = None, max_records: int = 10000):
        self._lock = threading.Lock()
        self._records: List[CallRecord] = []
        self._counter: int = 0
        self._max_records = max_records
        self._persist_path = Path(persist_path) if persist_path else None

        if self._persist_path:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._load_existing()

    def _load_existing(self) -> None:
        """Load previous call records from the JSONL persist file on startup."""
        if not self._persist_path or not self._persist_path.exists():
            return

        loaded: List[CallRecord] = []
        try:
            with self._persist_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    loaded.append(CallRecord(
                        id=obj.get("id", ""),
                        ts=obj.get("ts", ""),
                        query=obj.get("query", ""),
                        model=obj.get("model", ""),
                        strategy=obj.get("strategy", ""),
                        response=obj.get("response", ""),
                        prompt_tokens=obj.get("prompt_tokens", 0),
                        completion_tokens=obj.get("completion_tokens", 0),
                        reasoning_tokens=obj.get("reasoning_tokens", 0),
                        cache_hit_tokens=obj.get("cache_hit_tokens", 0),
                        cache_creation_tokens=obj.get("cache_creation_tokens", 0),
                        latency_ms=obj.get("latency_ms", 0.0),
                        cost_usd=obj.get("cost_usd", 0.0),
                        error=obj.get("error", ""),
                        user=obj.get("user"),
                    ))
        except OSError:
            return

        if loaded:
            with self._lock:
                self._records = loaded[-self._max_records:]
                self._counter = len(self._records)
                # Find max existing id number
                for r in self._records:
                    if r.id.startswith("call-"):
                        try:
                            n = int(r.id.split("-")[1])
                            if n > self._counter:
                                self._counter = n
                        except Exception:
                            pass

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self._counter += 1
            record.id = f"call-{self._counter:06d}"
            self._records.append(record)
            if len(self._records) > self._max_records:
                self._records = self._records[-self._max_records:]

        if self._persist_path:
            try:
                with self._persist_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record.to_detail_dict(), ensure_ascii=False) + "\n")
            except OSError:
                pass

    def get_all(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            return [r.to_dict() for r in self._records[-limit:]]

    def get_by_id(self, call_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for r in reversed(self._records):
                if r.id == call_id:
                    return r.to_detail_dict()
        return None

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            if not self._records:
                return _empty_stats()

            total = len(self._records)
            models: Dict[str, Dict[str, Any]] = {}
            strategies: Dict[str, int] = {}
            total_prompt = 0
            total_completion = 0
            total_reasoning = 0
            total_cache_hit = 0
            total_cache_creation = 0
            total_cost = 0.0
            total_latency = 0.0
            errors_total = 0
            last_calls: List[Dict[str, Any]] = []

            for r in self._records[-100:]:
                last_calls.append({
                    "id": r.id,
                    "ts": r.ts,
                    "model": r.model,
                    "query": r.query[:100],
                    "tokens": r.prompt_tokens + r.completion_tokens,
                    "latency_ms": r.latency_ms,
                    "cost_usd": r.cost_usd,
                    "error": bool(r.error),
                })

            for r in self._records:
                if r.model not in models:
                    models[r.model] = {"calls": 0, "tokens": 0, "cost": 0.0}
                models[r.model]["calls"] += 1
                models[r.model]["tokens"] += r.prompt_tokens + r.completion_tokens
                models[r.model]["cost"] += r.cost_usd

                strategies[r.strategy] = strategies.get(r.strategy, 0) + 1

                total_prompt += r.prompt_tokens
                total_completion += r.completion_tokens
                total_reasoning += r.reasoning_tokens
                total_cache_hit += r.cache_hit_tokens
                total_cache_creation += r.cache_creation_tokens
                total_cost += r.cost_usd
                total_latency += r.latency_ms

                if r.error:
                    errors_total += 1

            cache_hit_rate = 0.0
            cache_total = total_cache_hit + total_cache_creation
            if cache_total > 0:
                cache_hit_rate = (total_cache_hit / cache_total) * 100

            return {
                "total_calls": total,
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_completion,
                "total_reasoning_tokens": total_reasoning,
                "total_cache_hit_tokens": total_cache_hit,
                "cache_hit_rate": round(cache_hit_rate, 1),
                "total_cost_usd": round(total_cost, 4),
                "avg_latency_ms": round(total_latency / total, 1) if total else 0,
                "errors_total": errors_total,
                "error_rate": round(errors_total / total * 100, 1) if total else 0,
                "by_model": models,
                "by_strategy": strategies,
                "last_calls": list(reversed(last_calls))[:20],
            }


def _empty_stats() -> Dict[str, Any]:
    return {
        "total_calls": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_cache_hit_tokens": 0,
        "cache_hit_rate": 0.0,
        "total_cost_usd": 0.0,
        "avg_latency_ms": 0.0,
        "errors_total": 0,
        "error_rate": 0.0,
        "by_model": {},
        "by_strategy": {},
        "last_calls": [],
    }


# Global instance
_metrics_store: Optional[MetricsStore] = None


def get_metrics_store() -> MetricsStore:
    global _metrics_store
    if _metrics_store is None:
        _metrics_store = MetricsStore(
            persist_path=str(Path.home() / ".llmrouter" / "xiaoo_calls.jsonl"),
        )
    return _metrics_store
