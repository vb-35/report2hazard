import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multi_hazard_pipeline import anthropic_provider as ap
from multi_hazard_pipeline.config import DEFAULT_CONFIG, LLMConfig
from multi_hazard_pipeline.errors import PipelineError
from multi_hazard_pipeline.llm import ChatClient, extract_response_json


SCHEMA = {"name": "answer", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["rows"],
    "properties": {"rows": {"type": "array", "minItems": 1, "maxItems": 5, "items": {
        "type": "object", "required": ["id", "label"],
        "properties": {"id": {"type": "integer", "minimum": 1}, "label": {"type": "string", "minLength": 1},
                       "when": {"type": "string", "format": "date"}, "ref": {"type": "string", "format": "x-custom"}}}}}}}


def test_provider_defaults_and_switch(monkeypatch):
    monkeypatch.delenv("TW_LLM_PROVIDER", raising=False)
    openai = LLMConfig(provider="openai", api_base_url="http://router/v1")
    assert openai.model == "nvidia/Qwen3.8-27B-NVFP4" and openai.api_key_env_var == "TW_LLM_API_KEY"
    claude = openai.with_provider("anthropic")
    assert (claude.provider, claude.model, claude.api_key_env_var) == ("claude", "claude-opus-5-5", "ANTHROPIC_API_KEY")
    assert openai.with_provider("anthropic", "claude-sonnet-5-5").model == "claude-sonnet-5-5"
    assert openai.with_provider(None, "other").model == "other"
    assert claude.with_provider("openai").model == "nvidia/Qwen3.8-27B-NVFP4"
    with pytest.raises(ValueError):
        LLMConfig(provider="gemini")


def test_provider_from_environment(monkeypatch):
    monkeypatch.setenv("TW_LLM_PROVIDER", "Anthropic")
    assert LLMConfig().provider == "claude" and LLMConfig().model == "claude-opus-5-5"


def test_anthropic_key_is_optional_but_openai_key_is_required(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "TW_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("multi_hazard_pipeline.config.setting_from_env", lambda name: "")
    assert LLMConfig(provider="anthropic").api_key_from_env() == ""  # the SDK finds a token or `ant` profile itself
    with pytest.raises(PipelineError):
        LLMConfig(provider="openai").api_key_from_env()


def test_schema_drops_unsupported_constraints_only():
    converted = ap.schema_for_claude(SCHEMA["schema"])
    item = converted["properties"]["rows"]["items"]
    assert "minItems" not in converted["properties"]["rows"] and "maxItems" not in converted["properties"]["rows"]
    assert item["additionalProperties"] is False
    assert item["properties"]["id"] == {"type": "integer"}
    assert item["properties"]["label"] == {"type": "string"}
    assert item["properties"]["when"] == {"type": "string", "format": "date"}
    assert item["properties"]["ref"] == {"type": "string"}
    assert SCHEMA["schema"]["properties"]["rows"]["minItems"] == 1  # the original stays intact for validation


def test_pipeline_schemas_convert_cleanly():
    from multi_hazard_pipeline import schemas
    from multi_hazard_pipeline.vision import VISION_SCHEMA

    found = [schemas.segment_response_schema(), schemas.consolidation_response_schema(),
             schemas.citation_verification_response_schema(), schemas.translation_response_schema(),
             schemas.event_separation_response_schema(), schemas.classification_response_schema(DEFAULT_CONFIG),
             schemas.review_response_schema(DEFAULT_CONFIG), VISION_SCHEMA]

    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keys(value)
        elif isinstance(node, list):
            for value in node:
                yield from keys(value)

    for schema in found:
        converted = ap.schema_for_claude(schema["schema"])
        assert not set(keys(converted)) & ap.UNSUPPORTED_KEYWORDS, schema["name"]


def _client(**changes):
    config = replace(LLMConfig(provider="anthropic"), **changes)
    return ChatClient(api_key="", config=config)


def test_request_params_translate_chat_payload():
    client = _client(max_output_tokens=24000, reasoning_effort="minimal")
    chat = json.loads(client._request_body(system_prompt="Task", user_payload={"a": 1}, response_schema=SCHEMA,
                                           repair={"answer": "{bad", "error": "JSONDecodeError", "kind": "parsing_error"},
                                           images=["data:image/png;base64,AAAA"]))
    params = ap.request_params(chat, model="claude-opus-5-5", effort="minimal",
                               images=["data:image/png;base64,AAAA"])
    assert params["system"][0]["text"].startswith("Task") and params["max_tokens"] == 24000
    assert params["system"][0]["cache_control"] == ap.LONG_CACHE
    assert "temperature" not in params
    assert [m["role"] for m in params["messages"]] == ["user", "assistant", "user"]
    first = params["messages"][0]["content"]
    assert first[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert first[1]["type"] == "text" and first[1]["text"] == '{"a":1}'  # no shared keys: sent unchanged
    assert first[1]["cache_control"] == ap.SHORT_CACHE
    assert params["output_config"]["effort"] == "low"
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert params["fallbacks"] == "default" and params["betas"] == [ap.FALLBACK_BETA]
    no_fallback = ap.request_params(chat, model="claude-haiku-5-5", effort=None)
    assert "fallbacks" not in no_fallback and "effort" not in no_fallback["output_config"]


def test_anthropic_rejects_non_data_images():
    with pytest.raises(PipelineError):
        _client()._request_body(system_prompt="T", user_payload={}, response_schema=None, images=["http://x/y.png"])


def _message(text, stop_reason="end_turn", details=None):
    return SimpleNamespace(id="msg_1", model="claude-opus-5-5", stop_reason=stop_reason, stop_details=details,
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(to_dict=lambda: {"input_tokens": 10, "output_tokens": 5}))


def test_answers_map_to_chat_completion_shape():
    assert extract_response_json(ap.as_chat_completion(_message('{"ok": true}'))) == {"ok": True}
    with pytest.raises(ValueError, match="length"):
        extract_response_json(ap.as_chat_completion(_message('{"ok"', "max_tokens")))
    refused = ap.as_chat_completion(_message("", "refusal", SimpleNamespace(explanation="declined", category="cyber")))
    with pytest.raises(ValueError, match="declined"):
        extract_response_json(refused)


def test_chat_client_uses_anthropic_transport_with_repairs(monkeypatch, tmp_path):
    sent = []

    class FakeTransport:
        def __init__(self, api_key):
            self.api_key = api_key

        def send(self, params, *, timeout_seconds, request_error, schema=None):
            sent.append(params)
            text = '{"rows": []}' if len(sent) == 1 else '{"rows": [{"id": 1, "label": "x"}]}'
            return ap.as_chat_completion(_message(text))

    monkeypatch.setattr(ap, "AnthropicTransport", FakeTransport)
    client = _client()
    client.timing_path = tmp_path / "timings.jsonl"

    def validate(answer):
        if not answer["rows"]:
            raise ValueError("at least one row")

    result = client.complete_json(system_prompt="Task", user_payload={"x": 1}, validate=validate, response_schema=SCHEMA)
    assert result == {"rows": [{"id": 1, "label": "x"}]}
    assert len(sent) == 2 and sent[1]["messages"][-1]["role"] == "user"  # second call carried the repair turn
    timings = [json.loads(line) for line in client.timing_path.read_text(encoding="utf-8").splitlines()]
    assert [t["outcome"] for t in timings] == ["validation_error", "pass"]
    assert timings[0]["provider"] == "claude" and timings[1]["usage"] == {"input_tokens": 10, "output_tokens": 5}


def test_from_config_needs_base_url_only_for_openai(monkeypatch):
    monkeypatch.setenv("TW_LLM_API_KEY", "k")
    with pytest.raises(PipelineError):
        ChatClient.from_config(LLMConfig(provider="openai", api_base_url=""))
    assert ChatClient.from_config(LLMConfig(provider="anthropic", api_base_url="")).config.provider == "claude"


def test_default_config_keeps_self_hosted_provider(monkeypatch):
    # The repository default is unchanged unless TW_LLM_PROVIDER says otherwise.
    if DEFAULT_CONFIG.llm.provider == "openai":
        assert DEFAULT_CONFIG.llm.model == "nvidia/Qwen3.8-27B-NVFP4"


@pytest.mark.parametrize("runner", ["claude", "codex", "agy"])
@pytest.mark.parametrize("full_access", [False, True])
def test_agent_commands(monkeypatch, tmp_path, runner, full_access):
    from segment_mapping import agent_launch

    monkeypatch.setattr(agent_launch.shutil, "which", lambda name: f"/bin/{name}")
    a = argparse.Namespace(runner=runner, model="m1", effort="high", full_access=full_access)
    run_dir = tmp_path / "runs" / "event_m1"
    command, env = agent_launch.build_command(a, run_dir, tmp_path / "reports" / "r.pdf", run_dir / "agent" / "f.txt")
    assert command[0] == f"/bin/{runner}"
    if runner == "claude":
        assert command[1] == "-p" and "--model" in command and "--effort" in command
        mode = command[command.index("--permission-mode") + 1]
        assert mode == ("bypassPermissions" if full_access else "auto")
        assert str(run_dir) in command and str(tmp_path / "reports") in command
        assert str(tmp_path / "runs") not in command  # never the parent, which may hold other runs
        assert env == {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}
    elif runner == "agy":
        assert "-p=" in command and command[command.index("--input-format") + 1] == "stream-json"
        assert command[command.index("--model") + 1] == "m1" and command[command.index("--effort") + 1] == "high"
        assert ("--dangerously-skip-permissions" in command) == full_access
        assert "--sandbox" not in command  # localization downloads data, so it keeps network access
        assert str(run_dir) in command and str(tmp_path / "runs") not in command
        assert env == {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
    else:
        assert command[1] == "exec" and command[-1] == "-" and "--ephemeral" in command
        assert ("--dangerously-bypass-approvals-and-sandbox" in command) == full_access
        assert ("sandbox_workspace_write.network_access=true" in command) == (not full_access)
        assert "model_reasoning_effort=high" in command


def test_agent_dry_run_writes_prompt(monkeypatch, tmp_path):
    from segment_mapping import agent_launch

    monkeypatch.setattr(agent_launch.shutil, "which", lambda name: f"/bin/{name}")
    a = argparse.Namespace(runner="codex", model=None, effort=None, full_access=False, dry_run=True,
                           run=str(tmp_path / "run"), report=str(tmp_path / "r.pdf"))
    assert agent_launch.launch(a, "PROMPT")["exit_code"] == 0
    assert (tmp_path / "run" / "agent" / "prompt.txt").read_text(encoding="utf-8") == "PROMPT"
    (tmp_path / "run" / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        agent_launch.launch(a, "PROMPT")


@pytest.mark.parametrize("status,body,retryable", [
    (200, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, True),  # mid-stream
    (200, {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}, False),
    (529, {"type": "error", "error": {"type": "overloaded_error"}}, True),
    (400, {"type": "error", "error": {"type": "invalid_request_error"}}, False),
    (429, None, True),
])
def test_stream_and_http_errors_are_classified(monkeypatch, status, body, retryable):
    from contextlib import closing
    from io import BytesIO
    from urllib.error import HTTPError

    from multi_hazard_pipeline.llm import _RequestError

    def fail(req, *, timeout):
        payload = json.dumps(body).encode("utf-8")
        if status == 200:
            return closing(BytesIO(b"data: " + payload + b"\n\n"))
        raise HTTPError(req.full_url, status, "failed", {}, BytesIO(payload))

    monkeypatch.setattr(ap.request, "urlopen", fail)
    transport = ap.AnthropicTransport("test-key")
    with pytest.raises(_RequestError) as caught:
        transport.send({"model": "claude-opus-5-5"}, timeout_seconds=5, request_error=_RequestError)
    assert caught.value.retryable is retryable


def test_launcher_stops_the_agent_when_recording_fails(monkeypatch, tmp_path):
    import sys
    from segment_mapping import agent_launch

    monkeypatch.setattr(agent_launch, "build_command",
                        lambda *args: ([sys.executable, "-c", "import time; time.sleep(60)"], {}))
    started = []

    def on_start(process):
        started.append(process)
        raise OSError("manifest could not be written")

    a = argparse.Namespace(runner="claude", model=None, effort=None, full_access=False, dry_run=False,
                           run=str(tmp_path / "run"), report=str(tmp_path / "r.pdf"))
    with pytest.raises(OSError):
        agent_launch.launch(a, "PROMPT", log=lambda m: None, on_start=on_start)
    assert started and started[0].poll() is not None  # stopped and reaped, not left running


def test_workspace_header_is_sent_when_configured(monkeypatch):
    monkeypatch.setattr("multi_hazard_pipeline.config.setting_from_env",
                        lambda name: "wrkspc_123" if name == "ANTHROPIC_WORKSPACE_ID" else "")
    transport = ap.AnthropicTransport("sk-test")
    assert transport._headers["anthropic-workspace-id"] == "wrkspc_123"
    monkeypatch.setattr("multi_hazard_pipeline.config.setting_from_env", lambda name: "")
    assert "anthropic-workspace-id" not in ap.AnthropicTransport("sk-test")._headers


def test_claude_agent_uses_its_own_sign_in_not_an_api_key(monkeypatch, tmp_path):
    import subprocess
    from segment_mapping import agent_launch

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setattr(agent_launch, "build_command", lambda *args: (["agent"], {}))
    seen = {}

    class Fake:
        pid, stdin, stdout = 1, None, iter(())

        def __init__(self, command, **kwargs):
            seen.update(kwargs["env"])
            self.stdin = type("In", (), {"write": lambda s, t: None, "close": lambda s: None})()

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Fake)
    a = argparse.Namespace(runner="claude", model=None, effort=None, full_access=False, dry_run=False,
                           run=str(tmp_path / "run"), report=str(tmp_path / "r.pdf"))
    agent_launch.launch(a, "PROMPT", log=lambda m: None)
    assert "ANTHROPIC_API_KEY" not in seen


def test_nullable_enums_become_any_of():
    converted = ap.schema_for_claude({"type": "object", "properties": {
        "candidate": {"type": ["string", "null"], "enum": ["S1", "S2", None], "description": "pick one"},
        "side": {"type": ["string", "null"], "enum": ["left", None]},
        "count": {"type": ["integer", "null"], "minimum": 0},
        "only_null": {"type": ["string", "null"], "enum": [None]}}, "required": ["candidate"]})
    props = converted["properties"]
    # Nullable fields are sent as their plain type and become optional (unions are capped at 16 per schema).
    assert props["candidate"] == {"description": "pick one", "type": "string", "enum": ["S1", "S2"]}
    assert props["count"] == {"type": "integer"}
    assert converted["required"] == []
    mixed = ap.schema_for_claude({"type": ["string", "integer", "null"], "enum": ["a", 1, None]})
    assert mixed == {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "integer", "enum": [1]}, {"type": "null"}]}
    original = {"type": "object", "properties": {"a": {"type": ["string", "null"]}, "rows": {"type": "array", "items": {
        "type": "object", "properties": {"b": {"type": ["integer", "null"]}, "c": {"type": "string"}}}}}}
    assert ap.restore_nulls({"rows": [{"c": "x"}, {"b": 2, "c": "y"}]}, original) ==         {"a": None, "rows": [{"b": None, "c": "x"}, {"b": 2, "c": "y"}]}

    def type_lists(node):
        if isinstance(node, dict):
            return isinstance(node.get("type"), list) or any(type_lists(v) for v in node.values())
        if isinstance(node, list):
            return any(type_lists(v) for v in node)
        return False

    assert not type_lists(converted)


def test_too_complex_schema_is_described_in_the_prompt_instead(monkeypatch):
    from multi_hazard_pipeline.llm import _RequestError

    monkeypatch.setattr(ap, "_PROMPT_ONLY_SCHEMAS", set())
    transport = ap.AnthropicTransport.__new__(ap.AnthropicTransport)
    sent = []

    def fake_send(params, *, timeout_seconds, request_error):
        sent.append(params)
        if "format" in (params.get("output_config") or {}):
            raise request_error("Anthropic API HTTP 400 (invalid_request_error): Schema is too complex.")
        return ap.as_chat_completion(_message('{"rows": []}'))

    transport._send = fake_send
    params = {"model": "m", "system": [{"type": "text", "text": "Task"}],
              "messages": [{"role": "user", "content": [{"type": "text", "text": "This call: {}"}]}], "max_tokens": 10,
              "output_config": {"format": {"type": "json_schema", "schema": {}}, "effort": "low"}}
    transport.send(params, timeout_seconds=5, request_error=_RequestError, schema=SCHEMA)
    assert len(sent) == 2
    assert sent[1]["output_config"] == {"effort": "low"}
    schema_text = sent[1]["messages"][0]["content"][-1]["text"]  # after the call text: the system prompt stays cached
    assert '"minItems": 1' in schema_text  # the full original schema, constraints included
    transport.send(params, timeout_seconds=5, request_error=_RequestError, schema=SCHEMA)
    assert len(sent) == 3 and "format" not in sent[2]["output_config"]  # remembered: no second failed attempt
    other = dict(SCHEMA, name="other")

    def bad_request(params, **kwargs):
        raise _RequestError("Anthropic API HTTP 400 (invalid_request_error): messages: field required")

    transport._send = bad_request
    with pytest.raises(_RequestError):  # other 400s are not mistaken for schema limits
        transport.send(params, timeout_seconds=5, request_error=_RequestError, schema=other)


# ------------------------------------------------------------------------------------- provider profiles (TOML)

def test_repository_profiles_and_aliases():
    from multi_hazard_pipeline.config import PROVIDERS, resolve_provider

    assert {"self_hosted", "claude", "gpt"} <= set(PROVIDERS)
    assert resolve_provider("openai") == "self_hosted" and resolve_provider("Anthropic") == "claude"
    gpt = LLMConfig(provider="gpt", model="gpt-test")
    assert (gpt.api, gpt.api_base_url, gpt.text_endpoint, gpt.api_key_env_var) == (
        "openai", "https://api.openai.com/v1", "/responses", "OPENAI_API_KEY")
    # Switching provider resets the service URL and endpoint to the new profile.
    switched = LLMConfig(provider="self_hosted", api_base_url="http://router/v1").with_provider("gpt")
    assert (switched.api_base_url, switched.text_endpoint) == ("https://api.openai.com/v1", "/responses")


def test_local_file_adds_and_overrides_profiles(tmp_path):
    from multi_hazard_pipeline.config import load_providers

    main = tmp_path / "llm_providers.toml"
    main.write_text('default = "a"\n[providers.a]\napi = "openai"\nmodel = "m"\nbase_url = "http://a/v1"\n', encoding="utf-8")
    local = tmp_path / "llm_providers.local.toml"
    local.write_text('default = "b"\n[providers.a]\nbase_url = "http://other/v1"\n'
                     '[providers.b]\napi = "anthropic"\nmodel = "claude-x"\n', encoding="utf-8")
    registry = load_providers(main, local)
    assert registry["default"] == "b"
    assert registry["providers"]["a"]["base_url"] == "http://other/v1" and registry["providers"]["a"]["model"] == "m"
    assert registry["providers"]["b"]["label"] == "b"
    for bad in ('[providers.a]\napi = "gemini"\nmodel = "m"\n', '[providers.a]\napi = "openai"\n',
                '[providers.a]\napi = "openai"\nmodel = "m"\nbase_ulr = "typo"\n',
                '[aliases]\nx = "missing"\n[providers.a]\nmodel = "m"\n'):
        main.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            load_providers(main, None)


def test_gpt_request_omits_temperature_relaxes_strict_schema_and_caps_effort():
    config = LLMConfig(provider="gpt", model="gpt-test", reasoning_effort="max", max_output_tokens=500)
    body = json.loads(ChatClient("k", config)._request_body(system_prompt="S", user_payload={"x": 1}, response_schema=SCHEMA))
    assert "temperature" not in body and body["reasoning"] == {"effort": "xhigh"}
    assert body["text"]["format"]["strict"] is False and body["max_output_tokens"] == 500
    assert SCHEMA["strict"] is True  # the caller's schema is not modified
    self_hosted = LLMConfig(provider="self_hosted", api_base_url="http://router/v1", reasoning_effort="max")
    body = json.loads(ChatClient("k", self_hosted)._request_body(system_prompt="S", user_payload={}, response_schema=SCHEMA))
    assert body["temperature"] == 0.0 and body["reasoning_effort"] == "max"
    assert body["response_format"]["json_schema"]["strict"] is True


def test_images_use_the_profile_vision_service(monkeypatch):
    from multi_hazard_pipeline.config import PROVIDERS

    monkeypatch.setitem(PROVIDERS["self_hosted"], "vision_base_url", "")
    assert LLMConfig(provider="self_hosted", api_base_url="http://text/v1").for_images().api_base_url == "http://text/v1"
    monkeypatch.setitem(PROVIDERS["self_hosted"], "vision_base_url", "http://vision.invalid/v1")
    self_hosted = LLMConfig(provider="self_hosted", api_base_url="http://text/v1").for_images()
    assert (self_hosted.api_base_url, self_hosted.text_endpoint) == ("http://vision.invalid/v1", "/responses")
    assert LLMConfig(provider="gpt").for_images().api_base_url == "https://api.openai.com/v1"
    assert LLMConfig(provider="self_hosted").for_images("http://custom/v1").api_base_url == "http://custom/v1"
    claude = LLMConfig(provider="claude")
    assert claude.for_images() is claude


def test_provider_status_and_listing(monkeypatch, capsys):
    from multi_hazard_pipeline import cli
    from multi_hazard_pipeline.config import provider_status

    values = {"TW_LLM_API_KEY": "k", "TW_LLM_API_BASE_URL": "http://router/v1"}
    monkeypatch.setattr("multi_hazard_pipeline.config.setting_from_env", lambda name: values.get(name, ""))
    assert provider_status("openai")["ready"] and provider_status("self_hosted")["base_url"] == "http://router/v1"
    gpt = provider_status("gpt")
    assert not gpt["ready"] and gpt["problems"] == ["OPENAI_API_KEY is not set"]
    assert provider_status("claude")["ready"]  # an `ant` sign-in can replace the key
    assert cli.main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "* self_hosted" in out and "not set up: OPENAI_API_KEY is not set" in out


def test_run_command_takes_the_provider(monkeypatch, tmp_path):
    from multi_hazard_pipeline import cli

    seen = {}
    monkeypatch.setattr(cli, "run_pipeline", lambda i, o, config: seen.update(llm=config.llm) or {"status": "failed"})
    assert cli.main(["run", str(tmp_path), str(tmp_path / "out"), "--provider", "gpt", "--model", "gpt-x",
                     "--effort", "high"]) == 1
    assert (seen["llm"].provider, seen["llm"].model, seen["llm"].reasoning_effort) == ("gpt", "gpt-x", "high")


def test_claude_code_transport_uses_the_sign_in_never_an_api_key(monkeypatch, tmp_path):
    import subprocess as sp
    from multi_hazard_pipeline import claude_code_provider as cc
    from multi_hazard_pipeline.config import reload_providers

    local = tmp_path / "local.toml"
    local.write_text('[providers.cc]\napi = "claude_code"\nmodel = "claude-test"\nconfig_dir = "' +
                     str(tmp_path).replace("\\", "/") + '"\n', encoding="utf-8")
    reload_providers(local=local)
    try:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
        monkeypatch.setattr(cc, "executable", lambda: "claude")
        calls = []

        def fake_run(command, *, input, env, **kw):
            calls.append((command, json.loads(input), env))
            init = {"type": "system", "subtype": "init", "apiKeySource": "none", "model": "claude-test"}
            result = {"type": "result", "subtype": "success", "is_error": False, "result": "",
                      "structured_output": {"rows": [{"id": 1, "label": "x"}]}, "usage": {"output_tokens": 3}}
            return sp.CompletedProcess(command, 0, json.dumps(init) + "\n" + json.dumps(result) + "\n", "")

        monkeypatch.setattr(cc.subprocess, "run", fake_run)
        config = LLMConfig(provider="cc", reasoning_effort="high")
        client = ChatClient.from_config(config)
        assert client.api_key == ""
        image = "data:image/png;base64,AAAA"
        answer = client.complete_json(system_prompt="Task", user_payload={"x": 1}, validate=lambda a: None,
                                      response_schema=SCHEMA, images=[image])
        assert answer == {"rows": [{"id": 1, "label": "x"}]}
        command, message, env = calls[0]
        assert "ANTHROPIC_API_KEY" not in env and env["CLAUDE_CONFIG_DIR"] == str(tmp_path)
        assert json.loads(command[command.index("--json-schema") + 1]) == ap.schema_for_claude(SCHEMA["schema"])
        assert command[command.index("--tools") + 1] == "" and command[command.index("--effort") + 1] == "high"
        assert message["message"]["content"][0]["type"] == "image"
        # A session that would bill an API key is refused.
        monkeypatch.setattr(cc.subprocess, "run", lambda command, **kw: sp.CompletedProcess(
            command, 0, json.dumps({"type": "system", "subtype": "init", "apiKeySource": "ANTHROPIC_API_KEY"}) + "\n", ""))
        with pytest.raises(PipelineError, match="API key"):
            client.complete_json(system_prompt="Task", user_payload={}, validate=lambda a: None, response_schema=SCHEMA)
    finally:
        reload_providers()


def test_schema_key_caches_across_different_segment_and_page_enums(monkeypatch):
    from multi_hazard_pipeline.agents.localization_agent import evidence_schema, segment_schema
    from multi_hazard_pipeline.llm import _RequestError

    monkeypatch.setattr(ap, "_PROMPT_ONLY_SCHEMAS", set())
    seg1 = segment_schema(1, ["S1", "S2"], ["reach_corridor", "point_buffer"], visual=False)
    seg2 = segment_schema(2, ["S1", "S3", "S4"], ["reach_corridor", "point_buffer"], visual=False)
    seg_vis = segment_schema(2, ["S1", "S3", "S4"], ["reach_corridor", "point_buffer"], visual=True)
    assert ap._schema_key(seg1) == ap._schema_key(seg2)
    assert ap._schema_key(seg1) != ap._schema_key(seg_vis)

    ev1 = evidence_schema([1, 2], [1, 2])
    ev2 = evidence_schema([1, 2, 3], [3, 4, 5])
    assert ap._schema_key(ev1) == ap._schema_key(ev2)

    transport = ap.AnthropicTransport.__new__(ap.AnthropicTransport)
    sent = []

    def fake_send(params, *, timeout_seconds, request_error):
        sent.append(params)
        if "format" in (params.get("output_config") or {}):
            raise request_error("Anthropic API HTTP 400 (invalid_request_error): Schema is too complex.")
        return ap.as_chat_completion(_message('{"segment": 1}'))

    transport._send = fake_send
    base_params = {
        "model": "m",
        "system": [{"type": "text", "text": "Task"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "This call: {}"}]}],
        "max_tokens": 10,
        "output_config": {"format": {"type": "json_schema", "schema": {}}, "effort": "medium"},
    }
    transport.send(base_params, timeout_seconds=5, request_error=_RequestError, schema=seg1)
    assert len(sent) == 2 and "format" not in sent[1]["output_config"]
    # Second segment has a different candidate list (["S1", "S3", "S4"]), yet reuses the cached fallback immediately.
    transport.send(base_params, timeout_seconds=5, request_error=_RequestError, schema=seg2)
    assert len(sent) == 3 and "format" not in sent[2]["output_config"]
    assert '"S3"' in sent[2]["messages"][0]["content"][-1]["text"]
    assert '"S4"' in sent[2]["messages"][0]["content"][-1]["text"]


def test_shared_payload_keys_synced_between_providers():
    from multi_hazard_pipeline import llm

    assert ap.SHARED_PAYLOAD_KEYS == llm.SHARED_PAYLOAD_KEYS
    assert {"terminology_mappings", "controlled_labels"} <= set(ap.SHARED_PAYLOAD_KEYS)
    shared, rest = ap._split_payload(json.dumps({
        "chunks": [{"id": "c1"}],
        "controlled_labels": {"x": ["a"]},
        "terminology_mappings": {"de": "en"},
    }))
    assert shared.startswith("Shared context")
    assert list(json.loads(shared.split(": ", 1)[1]).keys()) == ["terminology_mappings", "controlled_labels"]
    assert json.loads(rest.split(": ", 1)[1]) == {"chunks": [{"id": "c1"}]}


def test_anthropic_respects_per_task_repair_and_override_efforts(monkeypatch, tmp_path):
    sent = []

    class FakeTransport:
        def __init__(self, api_key):
            self.api_key = api_key

        def send(self, params, *, timeout_seconds, request_error, schema=None):
            sent.append(params)
            text = '{"rows": []}' if len(sent) in (1, 3) else '{"rows": [{"id": 1, "label": "x"}]}'
            return ap.as_chat_completion(_message(text))

    monkeypatch.setattr(ap, "AnthropicTransport", FakeTransport)
    client = _client(
        reasoning_effort="medium",
        task_reasoning_efforts=(("answer", "high"),),
        repair_reasoning_effort="low",
    )
    client.timing_path = tmp_path / "anthropic_efforts.jsonl"

    def validate(ans):
        if not ans["rows"]:
            raise ValueError("need rows")

    assert client.complete_json(system_prompt="Task", user_payload={"x": 1}, validate=validate, response_schema=SCHEMA) == {
        "rows": [{"id": 1, "label": "x"}]
    }
    assert [p["output_config"]["effort"] for p in sent] == ["high", "low"]

    assert client.complete_json(
        system_prompt="Task", user_payload={"x": 1}, validate=validate, response_schema=SCHEMA, reasoning_effort="xhigh"
    ) == {"rows": [{"id": 1, "label": "x"}]}
    assert [p["output_config"]["effort"] for p in sent[2:]] == ["xhigh", "xhigh"]
    rows = [json.loads(line) for line in client.timing_path.read_text(encoding="utf-8").splitlines()]
    assert [r["reasoning_effort"] for r in rows] == ["high", "low", "xhigh", "xhigh"]
