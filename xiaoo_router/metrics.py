"""
Metrics Collector
=================
Tracks every LLM call: model used, tokens, latency, cost, cache hits, errors.
Stores records in-memory with optional SQLite persistence.
"""

from __future__ import annotations

import sqlite3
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
        "latency_ms", "cost_usd", "error", "user", "session_id",
        "tool_calls", "llm_reasoning",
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
        session_id: str = "",
        tool_calls: str = "",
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
        self.session_id = session_id
        self.tool_calls = tool_calls
        self.llm_reasoning = llm_reasoning

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "query": self.query,
            "model": self.model,
            "strategy": self.strategy,
            "response": self.response,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "error": self.error,
            "user": self.user or "",
            "session_id": self.session_id,
            "tool_calls": self.tool_calls,
            "llm_reasoning": self.llm_reasoning,
        }

    def to_detail_dict(self) -> Dict[str, Any]:
        d = self.to_dict()
        d["response"] = self.response
        d["query"] = self.query
        return d


class MetricsStore:
    """Thread-safe in-memory store for call records, persisted to SQLite."""

    def __init__(self, db_path: Optional[str] = None, max_records: int = 10000):
        self._lock = threading.Lock()
        self._records: List[CallRecord] = []
        self._counter: int = 0
        self._max_records = max_records
        self._db_path = Path(db_path) if db_path else None

        if self._db_path:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
            self._load_existing()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calls (
                    id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    query TEXT NOT NULL,
                    model TEXT NOT NULL,
                    strategy TEXT NOT NULL DEFAULT '',
                    response TEXT NOT NULL DEFAULT '',
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    reasoning_tokens INTEGER DEFAULT 0,
                    cache_hit_tokens INTEGER DEFAULT 0,
                    cache_creation_tokens INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0.0,
                    cost_usd REAL DEFAULT 0.0,
                    error TEXT DEFAULT '',
                    username TEXT DEFAULT '',
                    session_id TEXT DEFAULT '',
                    tool_calls TEXT DEFAULT '',
                    llm_reasoning TEXT DEFAULT ''
                )
            """)
            try:
                conn.execute("ALTER TABLE calls ADD COLUMN session_id TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("ALTER TABLE calls ADD COLUMN tool_calls TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_ts ON calls(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_model ON calls(model)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_session ON calls(session_id)")
            conn.commit()
        finally:
            conn.close()

    def _load_existing(self) -> None:
        """Load previous call records from the SQLite database on startup."""
        if not self._db_path or not self._db_path.exists():
            return

        loaded: List[CallRecord] = []
        try:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "SELECT id, ts, query, model, strategy, response, "
                    "prompt_tokens, completion_tokens, reasoning_tokens, "
                    "cache_hit_tokens, cache_creation_tokens, "
                    "latency_ms, cost_usd, error, username, session_id, "
                    "tool_calls, llm_reasoning "
                    "FROM calls ORDER BY ts ASC"
                )
                for row in cursor:
                    loaded.append(CallRecord(
                        id=row[0] or "", ts=row[1] or "", query=row[2] or "",
                        model=row[3] or "", strategy=row[4] or "",
                        response=row[5] or "",
                        prompt_tokens=row[6] or 0, completion_tokens=row[7] or 0,
                        reasoning_tokens=row[8] or 0,
                        cache_hit_tokens=row[9] or 0, cache_creation_tokens=row[10] or 0,
                        latency_ms=row[11] or 0.0, cost_usd=row[12] or 0.0,
                        error=row[13] or "", user=row[14],
                        session_id=row[15] or "",
                        tool_calls=row[16] or "",
                        llm_reasoning=row[17] or "",
                    ))
            finally:
                conn.close()
        except Exception:
            return

        if loaded:
            with self._lock:
                self._records = loaded[-self._max_records:]
                self._counter = len(self._records)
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

        if self._db_path:
            try:
                conn = self._connect()
                try:
                    d = record.to_detail_dict()
                    conn.execute(
                        "INSERT OR REPLACE INTO calls "
                        "(id, ts, query, model, strategy, response, "
                        "prompt_tokens, completion_tokens, reasoning_tokens, "
                        "cache_hit_tokens, cache_creation_tokens, "
                        "latency_ms, cost_usd, error, username, session_id, "
                        "tool_calls, llm_reasoning) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (d["id"], d["ts"], d["query"], d["model"], d["strategy"],
                         d["response"], d["prompt_tokens"], d["completion_tokens"],
                         d["reasoning_tokens"], d["cache_hit_tokens"], d["cache_creation_tokens"],
                         d["latency_ms"], d["cost_usd"], d["error"], d["user"], d["session_id"],
                         d["tool_calls"], d["llm_reasoning"]),
                    )
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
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

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._records)
            self._records = []
            self._counter = 0

        if self._db_path:
            try:
                conn = self._connect()
                try:
                    conn.execute("DELETE FROM calls")
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
                pass

        return count

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            if not self._records:
                return _empty_stats()

            total = len(self._records)
            models: Dict[str, Dict[str, Any]] = {}
            strategies: Dict[str, int] = {}
            sessions: Dict[str, Dict[str, Any]] = {}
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
                    "query": r.query,
                    "tokens": r.prompt_tokens + r.completion_tokens,
                    "latency_ms": r.latency_ms,
                    "cost_usd": r.cost_usd,
                    "error": bool(r.error),
                    "session_id": r.session_id,
                })

            for r in self._records:
                if r.model not in models:
                    models[r.model] = {"calls": 0, "tokens": 0, "cost": 0.0}
                models[r.model]["calls"] += 1
                models[r.model]["tokens"] += r.prompt_tokens + r.completion_tokens
                models[r.model]["cost"] += r.cost_usd

                strategies[r.strategy] = strategies.get(r.strategy, 0) + 1

                if r.session_id:
                    if r.session_id not in sessions:
                        sessions[r.session_id] = {"calls": 0, "tokens": 0, "cost": 0.0, "first_ts": r.ts, "last_ts": r.ts}
                    s = sessions[r.session_id]
                    s["calls"] += 1
                    s["tokens"] += r.prompt_tokens + r.completion_tokens
                    s["cost"] += r.cost_usd
                    s["last_ts"] = r.ts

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
                "by_session": sessions,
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
        "by_session": {},
        "last_calls": [],
    }


# Global instance
_metrics_store: Optional[MetricsStore] = None


def get_metrics_store(db_path: Optional[str] = None) -> MetricsStore:
    global _metrics_store
    if _metrics_store is None:
        if db_path is None:
            db_path = str(Path.home() / ".llmrouter" / "xiaoo_calls.db")
        _metrics_store = MetricsStore(db_path=db_path)
    return _metrics_store
