"""
Dashboard Routes
================
Web UI routes for the Xiaoo Router dashboard.

Pages:
  /dashboard              — main dashboard with stats
  /dashboard/calls        — call history table
  /dashboard/calls/{id}   — call detail page
  /dashboard/settings     — router strategy & model config

API:
  GET  /dashboard/api/stats       — JSON stats
  GET  /dashboard/api/calls       — JSON call list (paginated)
  GET  /dashboard/api/calls/{id}  — JSON call detail
  POST /dashboard/api/settings    — update router settings (runtime)
"""

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any

from .metrics import get_metrics_store, CallRecord


def register_dashboard_routes(app: FastAPI, config, router, backend):
    """Register all dashboard routes on the FastAPI app."""
    import os
    import json
    import yaml
    from datetime import datetime

    def _utc_now_short():
        return datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    config_path = getattr(config, "config_path", None)

    # ============================================================
    # PAGE ROUTES
    # ============================================================

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_page(request: Request):
        return _render_template("dashboard.html", {
            "title": "Dashboard",
            "config": config,
        })

    @app.get("/dashboard/calls", response_class=HTMLResponse)
    async def calls_page(request: Request, page: int = 1, model: str = ""):
        return _render_template("calls.html", {
            "title": "Call History",
            "config": config,
            "page": page,
            "filter_model": model,
        })

    @app.get("/dashboard/calls/{call_id}", response_class=HTMLResponse)
    async def call_detail_page(request: Request, call_id: str):
        return _render_template("detail.html", {
            "title": f"Call {call_id}",
            "config": config,
            "call_id": call_id,
        })

    @app.get("/dashboard/settings", response_class=HTMLResponse)
    async def settings_page(request: Request):
        return _render_template("settings.html", {
            "title": "Settings",
            "config": config,
        })

    # ============================================================
    # API ROUTES
    # ============================================================

    @app.get("/dashboard/api/stats")
    async def api_stats():
        store = get_metrics_store()
        return store.stats()

    @app.get("/dashboard/api/models_config")
    async def api_models_config():
        return {
            name: {
                "provider": llm.provider,
                "base_url": llm.base_url,
                "model_id": llm.model_id,
            }
            for name, llm in config.llms.items()
        }

    @app.get("/dashboard/api/calls")
    async def api_calls(page: int = 1, limit: int = 50, model: str = "", session_id: str = ""):
        store = get_metrics_store()
        all_records = store.get_all(limit=10000)
        if model:
            all_records = [r for r in all_records if r["model"] == model]
        if session_id:
            all_records = [r for r in all_records if r.get("session_id", "") == session_id]
        total = len(all_records)
        start = (page - 1) * limit
        end = start + limit
        return {
            "calls": all_records[start:end],
            "total": total,
            "page": page,
            "pages": max(1, (total + limit - 1) // limit),
            "models": list(config.llms.keys()),
        }

    @app.get("/dashboard/api/calls/{call_id}")
    async def api_call_detail(call_id: str):
        store = get_metrics_store()
        record = store.get_by_id(call_id)
        if not record:
            raise HTTPException(status_code=404, detail="Call not found")
        return record

    @app.delete("/dashboard/api/calls")
    async def api_clear_calls():
        store = get_metrics_store()
        count = store.clear_all()
        return {"ok": True, "deleted": count}

    @app.post("/dashboard/api/calls/export")
    async def api_export_calls():
        export_dir = config.router.export_dir
        if not export_dir:
            raise HTTPException(status_code=400, detail="Export directory not configured in settings")
        os.makedirs(export_dir, exist_ok=True)
        store = get_metrics_store()
        records = store.get_all(limit=100000)
        filepath = os.path.join(export_dir, f"llmrouter_calls_{_utc_now_short()}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2, default=str)
        return {"ok": True, "count": len(records), "path": filepath}

    @app.get("/dashboard/api/sessions")
    async def api_sessions(page: int = 1, limit: int = 50):
        store = get_metrics_store()
        all_records = store.get_all(limit=10000)
        sessions: Dict[str, Dict[str, Any]] = {}
        for r in all_records:
            sid = r.get("session_id", "")
            if not sid:
                continue
            if sid not in sessions:
                sessions[sid] = {
                    "session_id": sid,
                    "calls": 0,
                    "tokens": 0,
                    "cost": 0.0,
                    "first_ts": r["ts"],
                    "last_ts": r["ts"],
                    "models": set(),
                }
            s = sessions[sid]
            s["calls"] += 1
            s["tokens"] += r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
            s["cost"] += r.get("cost_usd", 0.0)
            s["last_ts"] = r["ts"]
            s["models"].add(r.get("model", ""))
        session_list = sorted(sessions.values(), key=lambda s: s["last_ts"], reverse=True)
        for s in session_list:
            s["models"] = list(s["models"])
        total = len(session_list)
        start = (page - 1) * limit
        end = start + limit
        return {
            "sessions": session_list[start:end],
            "total": total,
            "page": page,
            "pages": max(1, (total + limit - 1) // limit),
        }

    @app.get("/dashboard/api/settings/current")
    async def api_get_current_settings():
        r = config.router
        return {
            "strategy": r.strategy,
            "host": config.host,
            "port": config.port,
            "direct_model": r.direct_model,
            "routed_models": r.routed_models or list(config.llms.keys()),
            "export_dir": r.export_dir or "",
            "rules": [
                {"keywords": rule.get("keywords", []), "model": rule.get("model", "")}
                for rule in r.rules
                if rule.get("keywords") or rule.get("default")
            ],
            "llm_provider": r.provider,
            "llm_model": r.model,
            "llm_base_url": r.base_url,
            "llmrouter_name": r.llmrouter_name,
            "llmrouter_config": r.llmrouter_config,
            "llmrouter_model_path": r.llmrouter_model_path,
        }

    class SettingsUpdate(BaseModel):
        strategy: Optional[str] = None
        model: Optional[str] = None
        direct_model: Optional[str] = None
        routed_models: Optional[list] = None
        export_dir: Optional[str] = None
        rules: Optional[list] = None
        llm_provider: Optional[str] = None
        llm_model: Optional[str] = None
        llm_base_url: Optional[str] = None
        llmrouter_name: Optional[str] = None
        llmrouter_config: Optional[str] = None
        llmrouter_model_path: Optional[str] = None

    @app.post("/dashboard/api/settings")
    async def api_update_settings(settings: SettingsUpdate):
        changed = []
        if settings.strategy:
            config.router.strategy = settings.strategy
            changed.append(f"strategy={settings.strategy}")
        if settings.model:
            changed.append(f"model={settings.model}")
        if settings.rules is not None:
            config.router.rules = settings.rules
            changed.append("rules")
        if settings.llm_provider is not None:
            config.router.provider = settings.llm_provider
            changed.append("llm_provider")
        if settings.llm_model is not None:
            config.router.model = settings.llm_model
            changed.append("llm_model")
        if settings.llm_base_url is not None:
            config.router.base_url = settings.llm_base_url
            changed.append("llm_base_url")
        if settings.llmrouter_name is not None:
            config.router.llmrouter_name = settings.llmrouter_name
            changed.append("llmrouter_name")
        if settings.llmrouter_config is not None:
            config.router.llmrouter_config = settings.llmrouter_config
            changed.append("llmrouter_config")
        if settings.llmrouter_model_path is not None:
            config.router.llmrouter_model_path = settings.llmrouter_model_path
            changed.append("llmrouter_model_path")
        if settings.direct_model is not None:
            config.router.direct_model = settings.direct_model
            changed.append(f"direct_model={settings.direct_model}")
        if settings.routed_models is not None:
            config.router.routed_models = settings.routed_models
            changed.append(f"routed_models={settings.routed_models}")
        if settings.export_dir is not None:
            config.router.export_dir = settings.export_dir
            changed.append(f"export_dir={settings.export_dir}")

        # Persist to YAML config file
        saved = False
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                if "router" not in data:
                    data["router"] = {}
                if settings.strategy:
                    data["router"]["strategy"] = settings.strategy
                if settings.rules is not None:
                    data["router"]["rules"] = settings.rules
                if settings.llm_provider is not None:
                    data["router"]["provider"] = settings.llm_provider
                if settings.llm_model is not None:
                    data["router"]["model"] = settings.llm_model
                if settings.llm_base_url is not None:
                    data["router"]["base_url"] = settings.llm_base_url
                if settings.llmrouter_name is not None:
                    if "llmrouter" not in data["router"]:
                        data["router"]["llmrouter"] = {}
                    data["router"]["llmrouter"]["name"] = settings.llmrouter_name
                if settings.llmrouter_config is not None:
                    if "llmrouter" not in data["router"]:
                        data["router"]["llmrouter"] = {}
                    data["router"]["llmrouter"]["config_path"] = settings.llmrouter_config
                if settings.llmrouter_model_path is not None:
                    if "llmrouter" not in data["router"]:
                        data["router"]["llmrouter"] = {}
                    data["router"]["llmrouter"]["model_path"] = settings.llmrouter_model_path
                if settings.direct_model is not None:
                    data["router"]["direct_model"] = settings.direct_model
                if settings.routed_models is not None:
                    data["router"]["routed_models"] = settings.routed_models
                if settings.export_dir is not None:
                    data["router"]["export_dir"] = settings.export_dir
                with open(config_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True)
                saved = True
            except Exception as e:
                print(f"[Dashboard] Failed to persist config: {e}")

        return {"ok": True, "changed": changed, "saved": saved}


# ============================================================
# Minimal template engine (no Jinja2 dependency)
# ============================================================

import os

def _load_template(name: str) -> str:
    path = os.path.join(os.path.dirname(__file__), "templates", name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _render_template(name: str, context: dict) -> str:
    base = _load_template("base.html")
    content = _load_template(name)
    html = base.replace("{{ CONTENT }}", content)
    for key, value in context.items():
        if isinstance(value, str):
            html = html.replace("{{ " + key + " }}", value)
    return html
