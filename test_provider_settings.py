"""Settings > Model providers: profiles edited in the interface go to the local file only."""
import tomllib

import pytest

from multi_hazard_pipeline import config as cfg

SHARED = '''default = "router"

[providers.router]
label = "Generic router"
api = "openai"
model = "qwen"
api_key_env = "ROUTER_TEST_KEY"
base_url = "http://router.invalid/v1"

[providers.claude]
label = "Claude"
api = "anthropic"
model = "claude-opus-5-5"
api_key_env = "ANTHROPIC_API_KEY"
'''


@pytest.fixture
def files(tmp_path, monkeypatch):
    shared, local = tmp_path / "shared.toml", tmp_path / "local.toml"
    shared.write_text(SHARED, encoding="utf-8")
    monkeypatch.setenv("TW_LLM_PROVIDERS_FILE", str(shared))
    monkeypatch.setenv("TW_LLM_PROVIDER", "")
    monkeypatch.setattr(cfg, "LOCAL_PROVIDERS_FILE", local)
    cfg.reload_providers(local=local)
    yield shared, local
    monkeypatch.undo()
    cfg.reload_providers()


@pytest.fixture
def client(files, tmp_path):
    from multi_hazard_pipeline.web import create_app

    app = create_app(tmp_path / "results", config=cfg.PipelineConfig(llm=cfg.LLMConfig()))
    app.config.update(TESTING=True)
    return app.test_client()


def form(**values):
    data = {"label": "", "api": "openai", "model": "", "models": "", "api_key_env": "", "base_url": "",
            "base_url_env": "", "endpoint": "/chat/completions", "vision_base_url": "", "vision_endpoint": "/responses",
            "config_dir": "", "notes": "", "send_temperature": "on", "strict_schema": "on",
            "efforts": list(cfg.EFFORT_LEVELS)}
    data.update(values)
    return data


def test_editing_a_shared_profile_writes_only_the_changes_locally(files, client):
    shared, local = files
    profile = cfg.PROVIDERS["router"]
    response = client.post("/settings/providers/save", data=form(
        id="router", is_new="0", label="Our GPU router", model="qwen", api_key_env="ROUTER_TEST_KEY",
        base_url="http://router.invalid/v1", vision_base_url="http://vision.invalid/v1"))
    assert response.status_code == 302
    assert shared.read_text(encoding="utf-8") == SHARED  # the shared file is never changed
    stored = tomllib.loads(local.read_text(encoding="utf-8"))
    assert stored["providers"]["router"] == {"label": "Our GPU router", "vision_base_url": "http://vision.invalid/v1"}
    assert cfg.PROVIDERS["router"]["label"] == "Our GPU router" and profile["model"] == "qwen"
    assert cfg.provider_sources()["router"] == "both"
    # Restoring removes this computer's changes.
    client.post("/settings/providers/router/remove")
    assert "router" not in tomllib.loads(local.read_text(encoding="utf-8")).get("providers", {})
    assert cfg.PROVIDERS["router"]["label"] == "Generic router"


def test_new_profile_default_and_removal(files, client):
    _, local = files
    response = client.post("/settings/providers/save", data=form(
        id="ollama", is_new="1", label="Local Ollama", model="qwen3", base_url="http://127.0.0.1:11434/v1",
        models="qwen3\ngemma"))
    assert response.status_code == 302 and cfg.provider_sources()["ollama"] == "local"
    assert cfg.PROVIDERS["ollama"]["models"] == ["qwen3", "gemma"] and cfg.provider_status("ollama")["ready"]
    client.post("/settings/providers/ollama/default")
    assert cfg.default_provider() == "ollama"
    page = client.get("/").get_data(as_text=True)
    assert '<option value="ollama" selected>' in page  # preselected without a restart
    client.post("/settings/providers/ollama/remove")
    assert "ollama" not in cfg.PROVIDERS and cfg.default_provider() == "router"
    assert "default" not in tomllib.loads(local.read_text(encoding="utf-8"))


def test_invalid_input_is_rejected_without_writing(files, client):
    _, local = files
    for data in (form(id="Bad Id", is_new="1", label="x", model="m", base_url="http://x/v1"),
                 form(id="router", is_new="1", label="x", model="m", base_url="http://x/v1"),
                 form(id="nourl", is_new="1", label="x", model="m"),
                 form(id="nomodel", is_new="1", label="x", base_url="http://x/v1")):
        response = client.post("/settings/providers/save", data=data)
        assert response.status_code == 400
    assert not local.exists()


def test_session_key_is_not_written(files, client, monkeypatch):
    _, local = files
    monkeypatch.delenv("ROUTER_TEST_KEY", raising=False)
    assert not cfg.provider_status("router")["ready"]
    client.post("/settings/providers/router/key", data={"api_key": "secret-value"})
    assert cfg.provider_status("router")["ready"]
    assert not local.exists() or "secret-value" not in local.read_text(encoding="utf-8")


def test_page_lists_providers_and_editor(files, client):
    page = client.get("/settings/providers?edit=router").get_data(as_text=True)
    assert "Generic router" in page and "Claude" in page and 'name="vision_base_url"' in page
    assert client.get("/settings/providers?new=claude_code").status_code == 200


def test_explicit_provider_uses_the_current_profile(files):
    base = cfg.LLMConfig(provider="router")
    cfg.save_provider_profile("router", {**{k: v for k, v in cfg.PROVIDERS["router"].items()
                                             if k in cfg.PROFILE_DEFAULTS}, "model": "qwen-new",
                                          "base_url": "http://new.invalid/v1"})
    llm = cfg.llm_from_choices(base, "router")
    assert (llm.model, llm.api_base_url) == ("qwen-new", "http://new.invalid/v1")
    assert cfg.llm_from_choices(base, "router", "other").model == "other"
