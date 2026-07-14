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
from .config import LLMConfig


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

    class FetchOpenRouterRequest(BaseModel):
        api_key: Optional[str] = None
        save: bool = False
        replace_existing: bool = False
        referer: Optional[str] = None
        title: Optional[str] = None
        models: Optional[list] = None  # Pre-fetched models to save (skip API call)

    @app.post("/dashboard/api/fetch_openrouter_models")
    async def api_fetch_openrouter_models(req: FetchOpenRouterRequest):
        import httpx

        models = []
        saved_count = 0

        # If models are provided by the frontend, skip the API call
        if req.models and req.save:
            models = req.models
        else:
            key = req.api_key or config.api_keys.get("openrouter") or os.getenv("OPENROUTER_API_KEY")
            if not key:
                raise HTTPException(status_code=400, detail="OpenRouter API key not configured. Set OPENROUTER_API_KEY in .env or api_keys.openrouter in config.")

            headers = {"Authorization": f"Bearer {key}"}
            if req.referer:
                headers["HTTP-Referer"] = req.referer
            if req.title:
                headers["X-Title"] = req.title

            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.get(
                        "https://openrouter.ai/api/v1/models",
                        headers=headers,
                        timeout=30.0
                    )
                    if resp.status_code != 200:
                        raise HTTPException(status_code=502, detail=f"OpenRouter API error: {resp.status_code} — {resp.text[:300]}")
                    data = resp.json()
            except httpx.TimeoutException:
                raise HTTPException(status_code=504, detail="Timeout fetching OpenRouter models")
            except httpx.RequestError as e:
                raise HTTPException(status_code=502, detail=f"Failed to reach OpenRouter: {str(e)}")

            for entry in data.get("data", []):
                model_id = entry.get("id", "")
                if not model_id:
                    continue
                pricing = entry.get("pricing", {})
                input_price = float(pricing.get("prompt", "0") or "0") * 1_000_000
                output_price = float(pricing.get("completion", "0") or "0") * 1_000_000
                ctx = entry.get("context_length", 32768)
                description = entry.get("description", "") or entry.get("name", "")
                arch = entry.get("architecture", {})
                arch_type = arch.get("modality", "") if isinstance(arch, dict) else str(arch or "")
                if not arch_type:
                    arch_type = entry.get("type", "") or entry.get("architecture", "")

                models.append({
                    "id": model_id,
                    "name": entry.get("name", model_id),
                    "input_price": round(input_price, 4),
                    "output_price": round(output_price, 4),
                    "context_length": ctx,
                    "description": description,
                    "architecture": arch_type,
                })

        # Save to YAML config if requested
        if req.save and config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                if "llms" not in data:
                    data["llms"] = {}

                extra_h = {}
                if req.referer:
                    extra_h["HTTP-Referer"] = req.referer
                if req.title:
                    extra_h["X-Title"] = req.title
                if not extra_h:
                    extra_h = {"HTTP-Referer": "https://YOUR_SITE", "X-Title": "LLMRouter"}

                if req.replace_existing:
                    existing_keys = list(data["llms"].keys())
                    for k in existing_keys:
                        cfg = data["llms"][k]
                        if isinstance(cfg, dict) and cfg.get("provider") == "openrouter":
                            del data["llms"][k]

                for m in models:
                    short_name = m["id"].replace("/", "-").replace(".", "-")
                    if short_name not in data["llms"]:
                        data["llms"][short_name] = {
                            "provider": "openrouter",
                            "model": m["id"],
                            "base_url": "https://openrouter.ai/api/v1",
                            "description": m["description"],
                            "max_tokens": 4096,
                            "context_limit": m["context_length"],
                            "input_price": m["input_price"],
                            "output_price": m["output_price"],
                            "extra_headers": extra_h,
                        }
                        saved_count += 1

                with open(config_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True)

                # Reload saved models into running config
                for m in models:
                    short_name = m["id"].replace("/", "-").replace(".", "-")
                    if short_name not in config.llms:
                        config.llms[short_name] = LLMConfig(
                            name=short_name,
                            provider="openrouter",
                            model_id=m["id"],
                            base_url="https://openrouter.ai/api/v1",
                            description=m["description"],
                            input_price=m["input_price"],
                            output_price=m["output_price"],
                            context_limit=m["context_length"],
                            max_tokens=4096,
                            extra_headers=extra_h,
                        )
            except Exception as e:
                print(f"[Dashboard] Failed to persist OpenRouter models: {e}")

        return {
            "ok": True,
            "count": len(models),
            "models": models,
            "newly_saved": saved_count,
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
