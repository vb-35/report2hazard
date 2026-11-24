"""Claude Code CLI transport for ChatClient: model calls billed to a Claude subscription, not an API key.

Each call runs `claude -p` once, with no tools, no project files, no memory and no saved session. The sign-in is the
one stored in the profile's Claude Code configuration folder (`config_dir`, i.e. CLAUDE_CONFIG_DIR). API keys are
removed from the environment, so they can never take precedence over that sign-in. The answer comes back in the
chat-completions shape that `extract_response_json` reads, so retries, repairs, validation and timing logs are shared
with the other providers.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .anthropic_provider import SCHEMA_LIMIT_MARKERS, restore_nulls, schema_for_claude
from .errors import PipelineError

# Environment variables that would make the CLI use an API key or attach this run to a parent Claude Code session.
REMOVED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
               "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_MESSAGING_SOCKET",
               "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_PID", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
               "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_SIMPLE")
MAX_COMMAND_CHARS = 28000  # Windows limits a command line to 32,767 characters
TRANSIENT_MARKERS = ("rate limit", "overloaded", "529", "500", "502", "503", "timeout", "timed out", "connection",
                     "network", "usage limit", "try again")


def config_dir(profile: dict[str, Any]) -> Path | None:
    folder = profile.get("config_dir") or ""
    return Path(os.path.expandvars(os.path.expanduser(folder))) if folder else None


def executable() -> str | None:
    return shutil.which("claude")


def status_problems(profile: dict[str, Any]) -> list[str]:
    problems = []
    if not executable():
        problems.append("the `claude` command (Claude Code) is not on PATH")
    folder = config_dir(profile)
    if folder is not None and not (folder / ".credentials.json").is_file() and not (folder / ".claude.json").is_file():
        problems.append(f"no Claude Code sign-in in {folder} (run: set CLAUDE_CONFIG_DIR={folder} and `claude` /login)")
    return problems


def _image_block(url: str) -> dict[str, Any]:
    header, _, data = url.partition(",")
    return {"type": "image", "source": {"type": "base64", "media_type": header.removeprefix("data:").removesuffix(";base64"),
                                        "data": data}}


def user_message(chat: dict[str, Any], images: list[str] | None, schema_text: str | None) -> dict[str, Any]:
    """One user turn: images, the task payload, and for a repair the failed answer with its error (the CLI takes no
    assistant turns on input, so the repair is described in the user turn)."""
    turns = chat["messages"][1:]
    content: list[dict[str, Any]] = [_image_block(url) for url in images or ()]
    content.append({"type": "text", "text": turns[0]["content"]})
    if len(turns) == 3:
        content.append({"type": "text", "text": "Your previous answer was:\n" + turns[1]["content"]})
        content.append({"type": "text", "text": turns[2]["content"]})
    if schema_text:
        content.append({"type": "text", "text": "Return only one JSON object, with no other text, that is valid against "
                                                "this JSON Schema:\n" + schema_text})
    return {"type": "user", "message": {"role": "user", "content": content}}


def _command(*, model: str, effort: str | None, system_file: Path, schema_text: str | None) -> list[str]:
    command = [executable() or "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json",
               "--verbose", "--no-session-persistence", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--disable-slash-commands",
               "--system-prompt-file", str(system_file), "--model", model]
    if effort:
        command += ["--effort", effort]
    if schema_text:
        command += ["--json-schema", schema_text]
    return command


def send(chat: dict[str, Any], *, profile: dict[str, Any], model: str, effort: str | None, timeout_seconds: float,
         max_output_tokens: int | None, images: list[str] | None, schema: dict[str, Any] | None,
         request_error: type) -> dict[str, Any]:
    if not executable():
        raise request_error("the `claude` command (Claude Code) is not on PATH")
    turns = chat["messages"]
    if not turns or turns[0]["role"] != "system":
        raise PipelineError("chat payload must start with the system prompt")
    env = {k: v for k, v in os.environ.items() if k not in REMOVED_ENV}
    folder = config_dir(profile)
    if folder is not None:
        env["CLAUDE_CONFIG_DIR"] = str(folder.resolve())
    env.update(CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_CLAUDE_MDS="1")
    if max_output_tokens:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_output_tokens)
    schema = schema["schema"] if schema else None
    prompt_schema = json.dumps(schema, ensure_ascii=False, separators=(",", ":")) if schema else None
    cli_schema = (json.dumps(schema_for_claude(schema), ensure_ascii=False, separators=(",", ":"))
                  if schema and profile["strict_schema"] else None)
    with tempfile.TemporaryDirectory(prefix="claude_call_") as work:
        # An empty working folder: the call sees no project files, CLAUDE.md or earlier results.
        system_file = Path(work) / "system.txt"
        system_file.write_text(turns[0]["content"], encoding="utf-8")
        command = _command(model=model, effort=effort, system_file=system_file, schema_text=cli_schema)
        if cli_schema and len(subprocess.list2cmdline(command)) <= MAX_COMMAND_CHARS:
            try:
                return _run(command, chat, images, None, work, env, timeout_seconds, request_error, schema, model)
            except request_error as exc:
                if not any(marker in str(exc).lower() for marker in SCHEMA_LIMIT_MARKERS):
                    raise
        command = _command(model=model, effort=effort, system_file=system_file, schema_text=None)
        return _run(command, chat, images, prompt_schema, work, env, timeout_seconds, request_error, schema, model)


def _run(command, chat, images, in_prompt, work, env, timeout_seconds, request_error, schema, model):
    message = json.dumps(user_message(chat, images, in_prompt), ensure_ascii=False)
    try:
        done = subprocess.run(command, input=message + "\n", capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=work, env=env, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise request_error(f"Claude Code call exceeded {timeout_seconds:g} s", retryable=True) from exc
    except OSError as exc:
        raise request_error(f"Could not start Claude Code: {exc}") from exc
    result, model_used = None, None
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "system" and event.get("subtype") == "init":
            if event.get("apiKeySource") not in (None, "none"):
                raise request_error(f"Claude Code would use an API key ({event['apiKeySource']}), not the subscription "
                                    "sign-in; refusing the call", retryable=False)
            model_used = event.get("model")
        if event.get("type") == "result":
            result = event
    if result is None:
        detail = (done.stderr or done.stdout or "").strip()[-600:]
        raise request_error(f"Claude Code returned no result (exit {done.returncode}): {detail}",
                            retryable=any(m in detail.lower() for m in TRANSIENT_MARKERS))
    if done.returncode or result.get("is_error") or result.get("subtype") != "success":
        detail = str(result.get("result") or result.get("errors") or done.stderr or result.get("subtype"))[:600]
        raise request_error(f"Claude Code call failed ({result.get('subtype')}): {detail}",
                            retryable=any(m in detail.lower() for m in TRANSIENT_MARKERS) or result.get("subtype") == "error_during_execution")
    structured = result.get("structured_output")
    if structured is not None and schema:
        structured = restore_nulls(structured, schema)
    content = json.dumps(structured, ensure_ascii=False) if structured is not None else (result.get("result") or "")
    usage = dict(result.get("usage") or {})
    usage["total_cost_usd_equivalent"] = result.get("total_cost_usd")
    return {"id": result.get("session_id"), "model": model_used or model, "provider": "claude_code",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content, "refusal": None}}],
            "usage": usage}
