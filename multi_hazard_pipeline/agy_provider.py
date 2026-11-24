"""Antigravity CLI (`agy`) transport. Run one headless turn in an empty, sandboxed directory.

agy signs in with a Google account (credentials in the OS keyring, after one interactive `agy` run) or, with
"modelProvider": "gemini" in ~/.gemini/antigravity-cli/settings.json, with GEMINI_API_KEY. It has no documented
setting for another sign-in folder, so `config_dir` is not supported. The prompt is sent on stdin as one
stream-json user event, so large payloads never reach the command line.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .claude_code_provider import TRANSIENT_MARKERS

EXECUTABLE = "agy"
DEFAULT_MODEL = "default"  # the profile model that lets agy choose (no --model flag)
# Usage-limit wording is not documented for agy; Google APIs report exhausted quota this way.
QUOTA_MARKERS = ("quota", "resource_exhausted", "resource exhausted", "429", "exhausted")
# Several parallel calls must not race the background self-updater (it warns about update.lock).
ENV_CHANGES = {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}


def status_problems(profile: dict[str, Any]) -> list[str]:
    problems = []
    if not shutil.which(EXECUTABLE):
        problems.append("the `agy` command (Antigravity CLI) is not on PATH; install it and run `agy` once to sign in")
    if profile.get("config_dir"):
        problems.append("the Antigravity CLI has no setting for another sign-in folder; remove config_dir")
    return problems


def config_dir(profile: dict[str, Any]) -> None:
    return None


def user_event(prompt: str) -> str:
    """One stream-json input line (`--input-format stream-json`)."""
    return json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"


def events(stdout: str) -> list[dict[str, Any]]:
    parsed = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            parsed.append(event)
    return parsed


def retryable(detail: str) -> bool:
    text = detail.lower()
    return any(marker in text for marker in TRANSIENT_MARKERS + QUOTA_MARKERS)


def send(chat: dict[str, Any], *, profile: dict[str, Any], model: str, effort: str | None, timeout_seconds: float,
         max_output_tokens: int | None, images: list[str] | None, schema: dict[str, Any] | None,
         request_error: type) -> dict[str, Any]:
    executable = shutil.which(EXECUTABLE)
    if not executable:
        raise request_error("the `agy` command (Antigravity CLI) is not on PATH")
    turns = chat["messages"]
    rules = ("Answer directly using only the supplied context. Do not use tools, read files or run commands. "
             "Return only one complete JSON object without Markdown.")
    if max_output_tokens:
        rules += f" Keep your entire output within {max_output_tokens} tokens."
    prompt = ["Instructions:\n" + turns[0]["content"], rules, "Task:\n" + turns[1]["content"]]
    if len(turns) == 4:
        prompt.extend(("Your previous answer:\n" + turns[2]["content"], turns[3]["content"]))
    env = os.environ | ENV_CHANGES
    with tempfile.TemporaryDirectory(prefix="agy_call_") as work:
        if images:
            paths = []
            for index, data_url in enumerate(images, 1):
                header, encoded = data_url.split(",", 1)
                suffix = {"data:image/png;base64": ".png", "data:image/jpeg;base64": ".jpg",
                          "data:image/webp;base64": ".webp"}.get(header)
                if suffix is None:
                    raise request_error("Unsupported Antigravity image data URL")
                path = Path(work) / f"image_{index:03d}{suffix}"
                path.write_bytes(base64.b64decode(encoded, validate=True))
                paths.append(str(path))
            prompt[1] = ("Answer using the supplied context and images. Use your native view_file/read_file tool "
                         "to visually inspect every listed image in order. Do not run commands or read other files. "
                         "If an image cannot be viewed, report that limitation; do not invent observations. "
                         "Return only one complete JSON object without Markdown.")
            if max_output_tokens:
                prompt[1] += f" Keep your entire output within {max_output_tokens} tokens."
            prompt.append("Supplied images in attachment order:\n" + "\n".join(paths))
        command = [executable, "--input-format", "stream-json", "--output-format", "stream-json",
                   "--sandbox", "--disable-slash-commands"]
        if schema:
            schema_file = Path(work) / "schema.json"
            schema_file.write_text(json.dumps(schema["schema"], ensure_ascii=False), encoding="utf-8")
            command += ["--json-schema", str(schema_file)]
        if model and model != DEFAULT_MODEL:
            command += ["--model", model]
        if effort:
            command += ["--effort", effort]
        command.append("-p=")
        try:
            done = subprocess.run(command, input=user_event("\n\n".join(prompt)), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", cwd=work, env=env, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise request_error(f"Antigravity CLI call exceeded {timeout_seconds:g} s", retryable=True) from exc
        except OSError as exc:
            raise request_error(f"Could not start the Antigravity CLI: {exc}") from exc
    parsed = events(done.stdout)
    result = next((event.get("result") for event in reversed(parsed) if event.get("event") == "result"), None)
    tools = [event["step_update"].get("tool_name") for event in parsed
             if event.get("event") == "step_update" and (event.get("step_update") or {}).get("step_type") == "tool"]
    if done.returncode or not isinstance(result, dict) or result.get("status") != "SUCCESS":
        detail = str((result or {}).get("error") or done.stderr or done.stdout or "no result event").strip()[-600:]
        status = (result or {}).get("status", "no result")
        raise request_error(f"Antigravity CLI call failed (exit {done.returncode}, {status}): {detail}",
                            retryable=retryable(detail))
    answer = result.get("structured_output")
    content = json.dumps(answer, ensure_ascii=False) if answer is not None else str(result.get("response") or "")
    usage = result.get("usage") or {}
    if tools:
        usage = usage | {"tool_calls": tools}
    reason = "length" if max_output_tokens and usage.get("output_tokens", 0) > max_output_tokens else "stop"
    return {"id": result.get("conversation_id"), "model": model, "provider": "antigravity", "usage": usage,
            "choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": content, "refusal": None}}]}
