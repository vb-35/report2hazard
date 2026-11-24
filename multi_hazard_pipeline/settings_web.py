"""Settings > Model providers: view, add and edit provider profiles from the interface.

Edits are written to llm_providers.local.toml (this computer only, ignored by git); the shared llm_providers.toml is
never changed. API keys are never written to a file: a key entered here is kept for this interface session only.
"""
from __future__ import annotations

import os
from typing import Any

from flask import Flask, redirect, render_template, request, url_for

from . import config as cfg

TEXT_FIELDS = ("label", "api", "model", "api_key_env", "base_url", "base_url_env", "endpoint", "vision_base_url",
               "vision_endpoint", "config_dir", "notes")
TEMPLATES = {
    "openai": {"label": "My OpenAI-compatible service", "api": "openai", "model": "", "base_url": "http://127.0.0.1:8000/v1",
               "api_key_env": "", "endpoint": "/chat/completions"},
    "anthropic": {"label": "Claude (Anthropic API)", "api": "anthropic", "model": "claude-opus-5-5",
                  "api_key_env": "ANTHROPIC_API_KEY"},
    "claude_code": {"label": "Claude (Claude Code subscription)", "api": "claude_code", "model": "claude-opus-5-5",
                    "config_dir": "~/.claude"},
    "codex": cfg.BUILTIN_PROVIDERS["providers"]["codex"],
    "antigravity": cfg.BUILTIN_PROVIDERS["providers"]["antigravity"],
}


def profile_from_form(form) -> dict[str, Any]:
    values: dict[str, Any] = {name: form.get(name, "").strip() for name in TEXT_FIELDS}
    for name in ("endpoint", "vision_endpoint"):  # empty: the standard endpoint
        values[name] = values[name] or cfg.PROFILE_DEFAULTS[name]
    raw_models = form.get("models", "").replace(",", "\n")
    values["models"] = list(dict.fromkeys(name.strip() for name in raw_models.splitlines() if name.strip()))
    values["send_temperature"] = form.get("send_temperature") == "on"
    values["strict_schema"] = form.get("strict_schema") == "on"
    values["efforts"] = [level for level in cfg.EFFORT_LEVELS if level in form.getlist("efforts")]
    if values["api"] not in cfg.PROVIDER_APIS:
        raise ValueError(f"Choose one of the APIs: {', '.join(cfg.PROVIDER_APIS)}.")
    if not values["model"]:
        raise ValueError("A default model is required.")
    if not values["efforts"]:
        raise ValueError("Select at least one reasoning effort level.")
    if values["api"] == "openai" and not (values["base_url"] or values["base_url_env"]):
        raise ValueError("An OpenAI-compatible service needs a service URL or a variable that holds it.")
    return values


def register_settings(app: Flask) -> None:
    def back(message: str = "", kind: str = "success", **extra):
        return redirect(url_for("provider_settings", msg=message or None, kind=kind, **extra))

    @app.get("/settings/providers")
    def provider_settings():
        edit_id = request.args.get("edit", "")
        new_api = request.args.get("new", "")
        editing = None
        if edit_id in cfg.PROVIDERS:
            editing = {"id": edit_id, "is_new": False, **cfg.PROVIDERS[edit_id]}
        elif new_api in TEMPLATES:
            editing = {"id": "", "is_new": True, **cfg.PROFILE_DEFAULTS, **TEMPLATES[new_api]}
        return render_page(editing)

    def render_page(editing, error: str = "", status: int = 200):
        sources = cfg.provider_sources()
        return render_template(
            "providers.html", providers=cfg.PROVIDERS, states={key: cfg.provider_status(key) for key in cfg.PROVIDERS},
            sources=sources, default_id=cfg.default_provider(), env_default=cfg.setting_from_env("TW_LLM_PROVIDER"),
            editing=editing, apis=cfg.PROVIDER_APIS, efforts=cfg.EFFORT_LEVELS, error=error,
            message=request.args.get("msg", ""), kind=request.args.get("kind", "success"),
            shared_file=cfg.main_providers_file(), local_file=cfg.LOCAL_PROVIDERS_FILE), status

    @app.post("/settings/providers/save")
    def save_provider():
        key = request.form.get("id", "").strip()
        is_new = request.form.get("is_new") == "1"
        try:
            if is_new and key in cfg.PROVIDERS:
                raise ValueError(f"A provider with the id {key!r} already exists; choose another id.")
            if not is_new and key not in cfg.PROVIDERS:
                raise ValueError(f"Unknown provider {key!r}.")
            cfg.save_provider_profile(key, profile_from_form(request.form))
        except ValueError as exc:
            draft = {**cfg.PROFILE_DEFAULTS, **{name: request.form.get(name, "") for name in TEXT_FIELDS},
                     "id": key, "is_new": is_new, "models": request.form.get("models", "").splitlines(),
                     "efforts": request.form.getlist("efforts"),
                     "send_temperature": request.form.get("send_temperature") == "on",
                     "strict_schema": request.form.get("strict_schema") == "on"}
            return render_page(draft, error=str(exc), status=400)
        return back(f"Saved {cfg.PROVIDERS[key]['label']}. New runs use it now; no restart is needed.")

    @app.post("/settings/providers/<key>/remove")
    def remove_provider(key):
        sources = cfg.provider_sources()
        if sources.get(key) not in ("local", "both"):
            return back("Profiles from the shared file can only be changed, not removed, here.", "error")
        label = cfg.PROVIDERS[key]["label"]
        try:
            cfg.remove_local_profile(key)
        except ValueError as exc:
            return back(str(exc), "error")
        done = "Removed" if sources[key] == "local" else "Restored the shared settings of"
        return back(f"{done} {label}.")

    @app.post("/settings/providers/<key>/default")
    def make_default_provider(key):
        try:
            cfg.set_default_provider(key)
        except ValueError as exc:
            return back(str(exc), "error")
        note = (" TW_LLM_PROVIDER is set on this computer and still takes precedence."
                if cfg.setting_from_env("TW_LLM_PROVIDER") else "")
        return back(f"{cfg.PROVIDERS[key]['label']} is now preselected for new runs.{note}")

    @app.post("/settings/providers/<key>/key")
    def set_session_key(key):
        profile = cfg.PROVIDERS.get(key)
        value = request.form.get("api_key", "").strip()
        if not profile or not profile["api_key_env"]:
            return back("This provider does not use an API key.", "error")
        if not value:
            return back("Paste a key first.", "error")
        os.environ[profile["api_key_env"]] = value
        return back(f"Key set in {profile['api_key_env']} for this session. It is not saved; set the environment "
                    "variable to keep it after a restart.")

    @app.post("/settings/providers/<key>/test")
    def test_provider(key):
        from .llm import check_connection

        if key not in cfg.PROVIDERS:
            return back(f"Unknown provider {key!r}.", "error")
        llm = cfg.llm_from_choices(cfg.DEFAULT_CONFIG.llm, key)
        try:
            answer = check_connection(llm, timeout_seconds=90)
        except Exception as exc:  # the provider's own error message is the useful part
            return back(f"Test of {cfg.PROVIDERS[key]['label']} ({llm.model}) failed: {str(exc)[:400]}", "error")
        return back(f"Test of {cfg.PROVIDERS[key]['label']} ({llm.model}) succeeded: {answer}")
