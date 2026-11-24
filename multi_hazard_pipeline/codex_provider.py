"""Codex CLI transport. Run one ephemeral ChatGPT-authenticated turn in an empty directory."""
from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .claude_code_provider import TRANSIENT_MARKERS, config_dir

REMOVED_ENV = {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_BASE_URL",
               "CODEX_THREAD_ID", "CODEX_MANAGED_BY_T3"}
DISABLED_FEATURES = ("shell_tool", "unified_exec", "view_image", "multi_agent", "multi_agent_v2", "apps",
                     "plugins", "hooks", "browser_use", "computer_use", "request_permissions_tool")


def status_problems(profile: dict[str, Any]) -> list[str]:
    if not shutil.which("codex"):
        return ["the `codex` command is not on PATH"]
    folder = config_dir(profile)
    if folder is not None and not folder.is_dir():
        return [f"Codex configuration folder {folder} does not exist (sign in with `codex login`)"]
    return []


def send(chat: dict[str, Any], *, profile: dict[str, Any], model: str, effort: str | None, timeout_seconds: float,
         max_output_tokens: int | None, images: list[str] | None, schema: dict[str, Any] | None,
         request_error: type) -> dict[str, Any]:
    executable = shutil.which("codex")
    if not executable:
        raise request_error("the `codex` command is not on PATH")
    env = {key: value for key, value in os.environ.items() if key not in REMOVED_ENV}
    folder = config_dir(profile)
    if folder is not None:
        env["CODEX_HOME"] = str(folder.resolve())
    turns = chat["messages"]
    rules = ("Answer directly using only the supplied context. Never call tools. "
             "Return only one complete JSON object without Markdown.")
    if max_output_tokens:
        # exec does not expose a server-side output-token cap. Request brevity and check reported usage below.
        rules += f" Keep your entire output within {max_output_tokens} tokens."
    prompt = [rules, "Task:\n" + turns[1]["content"]]
    if schema:
        prompt.append("Required JSON Schema:\n" + json.dumps(schema["schema"], ensure_ascii=False))
    if len(turns) == 4:
        prompt.extend(("Your previous answer:\n" + turns[2]["content"], turns[3]["content"]))
    with tempfile.TemporaryDirectory(prefix="codex_call_") as work:
        work_dir = Path(work)
        instructions = work_dir / "instructions.txt"
        instructions.write_text(turns[0]["content"] + "\n\n" + rules, encoding="utf-8")
        final = work_dir / "answer.txt"
        command = [executable, "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--json",
                   "--skip-git-repo-check", "--sandbox", "read-only", "--output-last-message", str(final),
                   "-m", model, "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
                   "-c", "project_doc_max_bytes=0", "-c", "model_instructions_file=" + json.dumps(str(instructions))]
        for feature in DISABLED_FEATURES:
            command += ["--disable", feature]
        if effort:
            command += ["-c", f"model_reasoning_effort={effort}"]
        for index, url in enumerate(images or (), 1):
            header, data = url.split(",", 1)
            suffix = header.split("/")[1].split(";")[0]
            path = work_dir / f"image-{index}.{suffix}"
            try:
                path.write_bytes(base64.b64decode(data, validate=True))
            except (ValueError, binascii.Error) as exc:
                raise request_error(f"invalid base64 data for image {index}") from exc
            # A config argument terminates --image's variadic file list before the stdin prompt marker.
            command += ["--image", str(path)]
        command += ["-c", "approval_policy=\"never\"", "-"]
        try:
            # Prompt and schema stay on stdin, including large repair payloads.
            done = subprocess.run(command, input="\n\n".join(prompt), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", cwd=work, env=env, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise request_error(f"Codex call exceeded {timeout_seconds:g} s", retryable=True) from exc
        except OSError as exc:
            raise request_error(f"Could not start Codex: {exc}") from exc
        usage, thread_id, failure = None, None, ""
        for line in done.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "thread.started":
                thread_id = event.get("thread_id")
            elif kind == "turn.completed":
                usage = event.get("usage") or {}
            elif kind == "turn.failed":
                failure = str(event.get("error") or "")
            elif kind == "item.completed" and (event.get("item") or {}).get("type") not in {
                "agent_message", "reasoning", "error",
            }:
                raise request_error("Codex attempted a tool call during a model-only request")
        if done.returncode or failure or usage is None or not final.is_file():
            detail = (failure or done.stderr or done.stdout or "missing final message").strip()[-600:]
            raise request_error(f"Codex call failed (exit {done.returncode}): {detail}",
                                retryable=any(marker in detail.lower() for marker in TRANSIENT_MARKERS))
        content = final.read_text(encoding="utf-8")
    reason = "length" if max_output_tokens and usage.get("output_tokens", 0) > max_output_tokens else "stop"
    return {"id": thread_id, "model": model, "provider": "codex", "usage": usage,
            "choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": content, "refusal": None}}]}
