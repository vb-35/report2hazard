from __future__ import annotations

import json
import math
import re
import socket
import ssl
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, Thread, local
from time import perf_counter, sleep
from typing import Any
from urllib import error, request
from urllib.parse import urlsplit

from .config import CLI_APIS, SHARED_PAYLOAD_KEYS, LLMConfig, effective_effort
from .errors import PipelineError
from .payloads import compact_json, model_payload


JSON_ESCAPING_RULE = r'''Inside JSON strings, escape double quotes as \", backslashes as \\, and line breaks as \n. Never emit literal control characters. Use plain punctuation in generated descriptions where possible; preserve required labels and evidence content.'''

_TIMING_LOCK = Lock()
_UNSET = object()
WHITESPACE_LOOP_LIMIT = 200
MIN_RUNAWAY_REASONING_CHARS = 24000
RUNAWAY_REASONING_CHARS_PER_TOKEN = 2.5
FAILED_RESPONSE_EDGE_CHARS = 2000
_RETRYABLE_STREAM_ERROR_TYPES = {"server_error", "overloaded_error", "rate_limit_error", "timeout_error", "api_error"}
_PERMANENT_ERROR_CODES = {
    "insufficient_quota", "billing_hard_limit_reached", "invalid_api_key",
    "model_not_found", "unsupported_model", "unsupported_parameter",
}


def append_timing(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps({"timestamp": datetime.now(UTC).isoformat(), **record}, ensure_ascii=False) + "\n"
    with _TIMING_LOCK:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)


def extract_response_json(payload: dict[str, Any]) -> Any:
    if not isinstance(payload, dict):
        raise ValueError("completion payload must be an object")
    if payload.get("error") or payload.get("status") in {"failed", "incomplete", "cancelled", "queued", "in_progress"}:
        raise ValueError(f"completion failed or is incomplete (status={payload.get('status')!r})")
    for choice in payload.get("choices", []):
        if choice.get("finish_reason") not in {None, "stop"} or choice.get("message", {}).get("refusal"):
            raise ValueError(f"completion did not finish successfully (finish_reason={choice.get('finish_reason')!r}, "
                             f"refusal={choice.get('message', {}).get('refusal')!r})")
    for item in payload.get("output", []):
        if item.get("status") in {"failed", "incomplete", "cancelled", "queued", "in_progress"}:
            raise ValueError(f"completion output is incomplete (status={item['status']!r})")
        if any(isinstance(part, dict) and part.get("type") == "refusal" for part in item.get("content", [])):
            raise ValueError("completion output contains a refusal")
    for candidate in (payload.get("result"), payload):
        if isinstance(candidate, dict) and candidate:
            if "choices" not in candidate and "output" not in candidate:
                return candidate
    for choice in payload.get("choices", []):
        message = choice.get("message", {})
        parsed = message.get("parsed")
        if isinstance(parsed, dict):
            return parsed
    for item in payload.get("output", []):
        if item.get("type") not in {None, "message"} or item.get("role") not in {None, "assistant"}:
            continue
        for part in item.get("content", []):
            parsed = part.get("parsed") if isinstance(part, dict) else None
            if isinstance(parsed, dict):
                return parsed
    try:
        if "output" in payload:
            raw = _response_text(payload)
            if not raw:
                raise PipelineError("unexpected response payload: missing assistant JSON answer")
        else:
            raw = payload["choices"][0]["message"]["content"]
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
        # Require the entire answer to be JSON; never salvage a valid prefix of partial output.
        return json.loads(raw)
    except (KeyError, IndexError, TypeError) as exc:
        raise PipelineError("unexpected chat completion payload: missing JSON answer") from exc


def _check_images(images: list[str]) -> None:
    if any(not isinstance(url, str) or not url.startswith(
        ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")
    ) for url in images):
        raise _RequestError("images must be PNG, JPEG or WebP base64 data URLs")


def cli_transport(api: str) -> tuple[Any, str]:
    """The module that sends one request through a subscription CLI, and the CLI's name."""
    from . import agy_provider, claude_code_provider, codex_provider

    return {"claude_code": (claude_code_provider, "Claude Code"), "codex": (codex_provider, "Codex"),
            "antigravity": (agy_provider, "Antigravity CLI")}[api]


class _RequestError(PipelineError):
    def __init__(self, message: str, *, retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class _StreamStallError(ValueError):
    """Raised when a streamed generation enters a whitespace loop or runaway reasoning."""

    def __init__(self, message: str, *, partial_content: str = "", partial_reasoning: str = ""):
        super().__init__(message)
        self.partial_content = partial_content
        self.partial_reasoning = partial_reasoning


def _split_shared_payload(payload: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return (shared, rest) with deterministic shared key order when a dict has both shared and call-specific keys."""
    if not isinstance(payload, dict):
        return None
    shared = {key: payload[key] for key in SHARED_PAYLOAD_KEYS if key in payload}
    if not shared or len(shared) == len(payload):
        return None
    rest = {key: value for key, value in payload.items() if key not in shared}
    return shared, rest


def _extract_reasoning_text(payload: Any) -> str:
    """Extract reasoning/thinking text returned alongside a response, for failure diagnostics only."""
    if not isinstance(payload, dict):
        return ""
    parts: list[str] = []
    if "output" in payload:
        for item in payload.get("output") or ():
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            for key in ("content", "summary"):
                for part in item.get(key) or ():
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        parts.append(part["text"])
    for choice in payload.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict):
            text = message.get("reasoning_content")
            if not isinstance(text, str):
                text = message.get("reasoning")
            if isinstance(text, str) and text:
                parts.append(text)
    return "".join(parts)


def _close_response(response: Any) -> None:
    """Close an HTTP response and its underlying socket so a server stops generating immediately."""
    try:
        fp = getattr(response, "fp", None)
        raw = getattr(fp, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
    except Exception:
        pass
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _set_response_socket_timeout(response: Any, remaining: float) -> None:
    try:
        fp = getattr(response, "fp", None)
        raw = getattr(fp, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None and hasattr(sock, "settimeout"):
            sock.settimeout(max(0.001, remaining))
    except Exception:
        pass


def _check_whitespace_run(prev: int, chunk: str, limit: int = WHITESPACE_LOOP_LIMIT) -> tuple[int, bool]:
    """Track consecutive whitespace characters across streamed deltas; return (trailing_ws, exceeded)."""
    if not chunk:
        return prev, False
    if chunk.isspace():
        total = prev + len(chunk)
        return total, total >= limit
    stripped_left = chunk.lstrip()
    leading = len(chunk) - len(stripped_left)
    if prev + leading >= limit:
        return prev + leading, True
    if len(stripped_left) >= limit and re.search(rf"\s{{{limit},}}", stripped_left):
        return limit, True
    trailing = len(chunk) - len(chunk.rstrip())
    return trailing, trailing >= limit


def _is_retryable_stream_error(err: Any) -> bool:
    if isinstance(err, dict):
        if err.get("code") in _PERMANENT_ERROR_CODES:
            return False
        if err.get("type") in _RETRYABLE_STREAM_ERROR_TYPES or err.get("code") in {
            "server_error", "rate_limit_exceeded", "timeout",
        }:
            return True
    return False


def _sse_delta_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
    return ""


def _read_openai_stream(
    response: Any,
    *,
    is_responses: bool,
    max_output_tokens: int | None = None,
    deadline: float | None = None,
    first_line: bytes | None = None,
) -> dict[str, Any]:
    """Parse an OpenAI-compatible SSE stream (/chat/completions or /responses) with deadline and stall guards."""
    runaway_limit = (
        max(MIN_RUNAWAY_REASONING_CHARS, int(max_output_tokens * RUNAWAY_REASONING_CHARS_PER_TOKEN))
        if max_output_tokens
        else None
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    refusal_parts: list[str] = []
    content_chars = 0
    reasoning_chars = 0
    consecutive_ws = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    chunk_id: Any = None
    model: Any = None
    final_response: dict[str, Any] | None = None
    saw_events = False
    saw_done = False
    event_name: str | None = None
    data_buffer: list[str] = []

    def check_deadline() -> None:
        if deadline is None:
            return
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise _RequestError("chat completion stream exceeded time limit", retryable=True)
        _set_response_socket_timeout(response, remaining)

    def add_content(delta: str) -> None:
        nonlocal content_chars, consecutive_ws
        if not delta:
            return
        content_parts.append(delta)
        content_chars += len(delta)
        consecutive_ws, stalled = _check_whitespace_run(consecutive_ws, delta, WHITESPACE_LOOP_LIMIT)
        if stalled:
            raise _StreamStallError(
                f"completion stalled in whitespace loop (incomplete; {consecutive_ws} consecutive whitespace chars)",
                partial_content="".join(content_parts),
                partial_reasoning="".join(reasoning_parts),
            )

    def add_reasoning(delta: str) -> None:
        nonlocal reasoning_chars
        if not delta:
            return
        reasoning_parts.append(delta)
        reasoning_chars += len(delta)
        if runaway_limit is not None and content_chars == 0 and reasoning_chars > runaway_limit:
            raise _StreamStallError(
                f"completion stalled in runaway reasoning (incomplete; {reasoning_chars} reasoning chars with no answer)",
                partial_content="".join(content_parts),
                partial_reasoning="".join(reasoning_parts),
            )

    def handle_event(event: Any, current_event_name: str | None) -> None:
        nonlocal finish_reason, usage, chunk_id, model, final_response, saw_events
        if not isinstance(event, dict):
            return
        saw_events = True
        if not is_responses:
            if event.get("error"):
                raise _RequestError(
                    f"chat completion stream error: {compact_json(event['error'])}",
                    retryable=_is_retryable_stream_error(event["error"]),
                )
            chunk_id = event.get("id") or chunk_id
            model = event.get("model") or model
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or ():
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if isinstance(delta, dict):
                    reasoning_delta = delta.get("reasoning_content")
                    if not isinstance(reasoning_delta, str):
                        reasoning_delta = delta.get("reasoning")
                    if isinstance(reasoning_delta, str):
                        add_reasoning(reasoning_delta)
                    refusal_delta = delta.get("refusal")
                    if isinstance(refusal_delta, str) and refusal_delta:
                        refusal_parts.append(refusal_delta)
                    content_delta = delta.get("content")
                    if isinstance(content_delta, str):
                        add_content(content_delta)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
            return

        kind = event.get("type") or current_event_name
        if kind == "error" or (event.get("error") and kind not in {"response.failed", "response.incomplete"}):
            err = event.get("error") or event
            raise _RequestError(
                f"chat completion stream error: {compact_json(err)}",
                retryable=_is_retryable_stream_error(err),
            )
        if kind in {"response.created", "response.in_progress"}:
            resp = event.get("response")
            if isinstance(resp, dict):
                chunk_id = resp.get("id") or chunk_id
                model = resp.get("model") or model
        elif kind == "response.output_text.delta":
            add_content(_sse_delta_text(event.get("delta")))
        elif kind == "response.output_text.done":
            if content_chars == 0 and isinstance(event.get("text"), str):
                add_content(event["text"])
        elif kind == "response.refusal.delta":
            refusal_delta = _sse_delta_text(event.get("delta"))
            if refusal_delta:
                refusal_parts.append(refusal_delta)
        elif kind == "response.refusal.done":
            if not refusal_parts and isinstance(event.get("refusal"), str) and event["refusal"]:
                refusal_parts.append(event["refusal"])
        elif kind in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta", "response.reasoning.delta"}:
            add_reasoning(_sse_delta_text(event.get("delta")))
        elif kind in {"response.completed", "response.incomplete", "response.failed", "response.cancelled"}:
            resp = event.get("response")
            if isinstance(resp, dict):
                final_response = resp
                if isinstance(resp.get("usage"), dict):
                    usage = resp["usage"]

    def flush_buffer() -> None:
        nonlocal data_buffer
        if not data_buffer:
            return
        raw_data = "\n".join(data_buffer)
        data_buffer = []
        try:
            parsed = json.loads(raw_data)
        except ValueError as exc:
            raise _RequestError("chat completion stream returned invalid SSE data", retryable=True) from exc
        handle_event(parsed, event_name)

    def read_lines():
        if first_line is not None:
            check_deadline()
            yield first_line
        readline = getattr(response, "readline", None)
        if callable(readline):
            while True:
                check_deadline()
                line = readline()
                if not line:
                    break
                if deadline is not None and perf_counter() >= deadline:
                    raise _RequestError("chat completion stream exceeded time limit", retryable=True)
                yield line
        else:
            check_deadline()
            for line in response:
                check_deadline()
                yield line

    try:
        for raw_line in read_lines():
            line = raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
            stripped = line.strip()
            if not stripped:
                flush_buffer()
                event_name = None
                continue
            if stripped.startswith(":"):
                continue
            if stripped.startswith("event:"):
                flush_buffer()
                event_name = stripped[6:].strip()
                continue
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if data_str == "[DONE]":
                flush_buffer()
                saw_done = True
                break
            if not data_buffer:
                try:
                    parsed = json.loads(data_str)
                except ValueError:
                    data_buffer.append(data_str)
                else:
                    handle_event(parsed, event_name)
            else:
                data_buffer.append(data_str)
                try:
                    parsed = json.loads("\n".join(data_buffer))
                except ValueError:
                    pass
                else:
                    data_buffer = []
                    handle_event(parsed, event_name)
        flush_buffer()
    except Exception:
        _close_response(response)
        raise

    if not saw_events:
        raise _RequestError("chat completion stream ended with no events", retryable=True)

    if is_responses:
        if final_response is not None:
            result = dict(final_response)
            output = list(result.get("output") or [])
            if reasoning_parts and not _extract_reasoning_text(result):
                output.insert(0, {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "".join(reasoning_parts)}]})
            if content_parts and not _response_text(result):
                output.append({
                    "type": "message", "role": "assistant", "status": result.get("status", "completed"),
                    "content": [{"type": "output_text", "text": "".join(content_parts)}],
                })
            result["output"] = output
            return result
        if not saw_done and not refusal_parts:
            raise _RequestError("chat completion stream ended before completion", retryable=True)
        output: list[dict[str, Any]] = []
        if reasoning_parts:
            output.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "".join(reasoning_parts)}]})
        msg_content: list[dict[str, Any]] = []
        if refusal_parts:
            msg_content.append({"type": "refusal", "refusal": "".join(refusal_parts)})
        if content_parts:
            msg_content.append({"type": "output_text", "text": "".join(content_parts)})
        if msg_content:
            output.append({"type": "message", "role": "assistant", "status": "completed", "content": msg_content})
        result = {"id": chunk_id, "model": model, "status": "completed", "output": output}
        if usage is not None:
            result["usage"] = usage
        return result

    if not saw_done and finish_reason is None:
        raise _RequestError("chat completion stream ended before completion", retryable=True)
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if refusal_parts:
        message["refusal"] = "".join(refusal_parts)
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    result = {"id": chunk_id, "model": model, "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}]}
    if usage is not None:
        result["usage"] = usage
    return result


def _is_sse_prefix(line: bytes) -> bool:
    stripped = line.lstrip()
    return stripped.startswith((b"data:", b"event:", b":"))


def _read_http_response(
    response: Any,
    *,
    is_responses: bool,
    stream: bool,
    max_output_tokens: int | None,
    deadline: float | None,
) -> dict[str, Any]:
    if not stream:
        return json.loads(response.read().decode("utf-8"))
    headers = getattr(response, "headers", None)
    content_type = (headers.get("Content-Type", "") if headers else "").lower()
    if "text/event-stream" in content_type:
        return _read_openai_stream(
            response, is_responses=is_responses, max_output_tokens=max_output_tokens, deadline=deadline
        )
    if "json" in content_type:
        return json.loads(response.read().decode("utf-8"))
    if hasattr(response, "readline"):
        prefix_lines: list[bytes] = []
        while True:
            line = response.readline()
            if not line:
                break
            if line.strip():
                if _is_sse_prefix(line):
                    return _read_openai_stream(
                        response, is_responses=is_responses, max_output_tokens=max_output_tokens,
                        deadline=deadline, first_line=line,
                    )
                prefix_lines.append(line)
                break
            prefix_lines.append(line)
        rest = response.read()
        raw = b"".join(prefix_lines) + (rest if isinstance(rest, bytes) else b"")
        return json.loads(raw.decode("utf-8"))
    raw = response.read()
    if isinstance(raw, bytes) and _is_sse_prefix(raw):
        return _read_openai_stream(
            BytesIO(raw), is_responses=is_responses, max_output_tokens=max_output_tokens, deadline=deadline
        )
    return json.loads(raw.decode("utf-8"))


def _response_text(payload: dict[str, Any]) -> str:
    """Read only the assistant's answer, never reasoning or tool output."""
    return "".join(
        part["text"]
        for item in payload.get("output", [])
        if item.get("type") == "message" and item.get("role") == "assistant"
        for part in item.get("content", [])
        if part.get("type") == "output_text" and isinstance(part.get("text"), str)
    )


def _retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("Retry-After", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                seconds = (date.replace(tzinfo=date.tzinfo or UTC) - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(seconds):
            return max(0.0, seconds)
    return None


def _failed_answer(payload: Any) -> str:
    if isinstance(payload, dict):
        if "output" in payload:
            return _response_text(payload) or "[No assistant answer returned]"
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                if isinstance(message.get("content"), str):
                    return message["content"]
                if "parsed" in message:
                    return compact_json(message["parsed"])
    return compact_json(payload)


@dataclass
class ChatClient:
    api_key: str
    config: LLMConfig
    timing_path: Path | None = None

    def __post_init__(self) -> None:
        self._local = local()
        self._lock = Lock()

    def _thread_state(self) -> Any:
        state = getattr(self, "_local", None)
        if state is None:
            state = local()
            self._local = state
        return state

    @property
    def attempt(self) -> int | None:
        return getattr(self._thread_state(), "attempt", None)

    @attempt.setter
    def attempt(self, value: int | None) -> None:
        self._thread_state().attempt = value

    @property
    def max_attempts(self) -> int | None:
        return getattr(self._thread_state(), "max_attempts", None)

    @max_attempts.setter
    def max_attempts(self, value: int | None) -> None:
        self._thread_state().max_attempts = value

    @classmethod
    def from_config(cls, config: LLMConfig) -> "ChatClient":
        if config.api == "openai" and not config.api_base_url:
            env = config.profile["base_url_env"]
            raise PipelineError(f"provider {config.provider!r} has no service URL: "
                                + (f"set the environment variable {env} or " if env else "set ")
                                + "base_url in llm_providers.toml")
        return cls(api_key=config.api_key_from_env(), config=config)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: Any,
        validate: Any,
        response_schema: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
        request_attempts: int | None = None,
        request_retry_delay_seconds: float = 1.0,
        images: list[str] | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:
        last_error: Exception | None = None
        if self.config.retries < 1:
            raise PipelineError("chat request configuration requires at least one attempt")
        if request_attempts is not None and request_attempts < 1:
            raise PipelineError("chat request configuration requires at least one transport attempt")
        if not math.isfinite(request_retry_delay_seconds) or request_retry_delay_seconds < 0:
            raise PipelineError("chat request retry delay must be finite and non-negative")
        max_attempts = max(self.config.retries, request_attempts or self.config.retries)
        output_failures = 0
        request_failures = 0
        for limit in (timeout_seconds, total_timeout_seconds):
            if limit is not None and (not math.isfinite(limit) or limit <= 0):
                raise PipelineError("chat time limits must be finite and positive")
        deadline = perf_counter() + total_timeout_seconds if total_timeout_seconds is not None else None
        user_payload = model_payload(user_payload)
        repair = None
        task = response_schema["name"] if response_schema else "unstructured_json"
        input_chars = len(compact_json(user_payload))
        chunks = user_payload.get("chunks", user_payload.get("source_chunks", user_payload.get("fragments", []))) if isinstance(user_payload, dict) else []
        segment_rows = user_payload.get("segments", user_payload.get("batch_segments", [])) if isinstance(user_payload, dict) else []
        if isinstance(user_payload, dict) and "candidate_report" in user_payload:
            segment_rows = user_payload["candidate_report"].get("rows", [])
        chunk_sizes = [len(chunk.get("text", "")) for chunk in chunks]
        prev_attempt, prev_max_attempts = self.attempt, self.max_attempts
        attempt = 0
        outcome = "pass"
        try:
            for attempt in range(1, max_attempts + 1):
                # Lets a validator relax an optional check on the final attempt instead of failing the whole call.
                self.attempt, self.max_attempts = attempt, max_attempts
                started = perf_counter()
                # What this attempt sends: a repair carries the previous failed answer and its error.
                sent_repair = repair["kind"] if repair else None
                attempt_effort = self.config.effort_for(task, is_repair=bool(repair), override=reasoning_effort)
                request_timeout = self.config.timeout_seconds
                if timeout_seconds is not None:
                    request_timeout = min(request_timeout, timeout_seconds)
                if deadline is not None:
                    request_timeout = min(request_timeout, deadline - started)
                prompt_chars = len(system_prompt)
                network_seconds = 0.0
                response_chars = 0
                payload = None
                failed_answer = ""
                outcome = "pass"
                failure: Exception | None = None
                retryable = False
                retry_delay = 0.0
                network_started = perf_counter()
                try:
                    if deadline is not None and request_timeout <= 0:
                        raise _RequestError(f"{task} exceeded its {total_timeout_seconds:g}-second total time limit")
                    post = self._post_with_timeout if timeout_seconds is not None or deadline is not None else self._post
                    payload = post(
                        system_prompt=system_prompt,
                        user_payload=user_payload,
                        response_schema=response_schema,
                        repair=repair,
                        timeout_seconds=request_timeout,
                        images=images,
                        reasoning_effort=attempt_effort,
                    )
                    network_seconds = perf_counter() - network_started
                    response_chars = len(json.dumps(payload, ensure_ascii=False))
                    failed_answer = _failed_answer(payload)
                    if isinstance(payload, dict) and payload.get("error"):
                        raise _RequestError(
                            f"chat completion endpoint error: {compact_json(payload['error'])}",
                            retryable=_is_retryable_stream_error(payload["error"]),
                        )
                    outcome = "parsing_error"
                    parsed = extract_response_json(payload)
                    outcome = "validation_error"
                    validate(parsed)
                    if deadline is not None and perf_counter() >= deadline:
                        raise _RequestError(f"{task} exceeded its {total_timeout_seconds:g}-second total time limit")
                except Exception as exc:
                    network_seconds = network_seconds or perf_counter() - network_started
                    last_error = exc
                    failure = exc
                    if isinstance(exc, _RequestError):
                        # Validators can make nested model calls (citation verification).
                        outcome = "request_error"
                        retryable = exc.retryable
                        retry_delay = exc.retry_after if exc.retry_after is not None else min(
                            request_retry_delay_seconds * 2 ** request_failures,
                            max(8, request_retry_delay_seconds * 6),
                        )
                    elif isinstance(exc, _StreamStallError):
                        outcome = "parsing_error"
                        failed_answer = exc.partial_content.rstrip() or "[No assistant answer returned]"
                        response_chars = len(exc.partial_content) + len(exc.partial_reasoning)
                    elif outcome == "pass":
                        outcome = "parsing_error" if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)) else "request_error"
                        if isinstance(exc, json.JSONDecodeError):
                            failed_answer = exc.doc
                            response_chars = len(exc.doc)
                        elif isinstance(exc, UnicodeDecodeError):
                            failed_answer = exc.object.decode("utf-8", errors="replace")
                            response_chars = len(failed_answer)
                    if outcome in {"parsing_error", "validation_error"}:
                        output_failures += 1
                        retryable = True
                        repair = {"answer": failed_answer, "error": f"{type(exc).__name__}: {exc}", "kind": outcome}
                    else:
                        request_failures += 1
                else:
                    outcome = "pass"
                if failure is not None and retryable and deadline is not None:
                    remaining = deadline - perf_counter()
                    if remaining <= retry_delay:
                        last_error = failure = _RequestError(
                            f"{task} exhausted its {total_timeout_seconds:g}-second total time budget "
                            f"(including retry delays): {failure}"
                        )
                        outcome = "request_error"
                        retryable = False
                if output_failures >= self.config.retries or request_failures >= (request_attempts or self.config.retries):
                    retryable = False
                if self.timing_path is not None:
                    append_timing(self.timing_path, {
                        "type": "llm_call", "task": task, "attempt": attempt, "outcome": outcome,
                        "provider": self.config.provider, "model": self.config.model, "reasoning_effort": attempt_effort,
                        "repair_of": sent_repair, "max_output_tokens": self.config.max_output_tokens,
                        "elapsed_seconds": round(perf_counter() - started, 3),
                        "network_seconds": round(network_seconds, 3),
                        "timeout_seconds": max(0.0, request_timeout),
                        "total_timeout_seconds": total_timeout_seconds,
                        "prompt_chars": prompt_chars, "input_chars": input_chars,
                        "response_chars": response_chars, "chunk_count": len(chunks),
                        "image_count": len(images or []),
                        "chunk_text_chars": sum(chunk_sizes), "max_chunk_text_chars": max(chunk_sizes, default=0),
                        "segment_count": len(segment_rows),
                        "error_type": type(failure).__name__ if failure else None,
                        "error": str(failure) if failure else None,
                        "usage": payload.get("usage") if isinstance(payload, dict) else None,
                        "retry_delay_seconds": retry_delay if retryable and attempt < max_attempts else None,
                    })
                    if failure is not None and (
                        outcome == "parsing_error"
                        or "incomplete" in str(failure).lower()
                        or isinstance(failure, _StreamStallError)
                    ):
                        raw_content = failure.partial_content if isinstance(failure, _StreamStallError) else failed_answer
                        raw_reasoning = (
                            failure.partial_reasoning
                            if isinstance(failure, _StreamStallError)
                            else _extract_reasoning_text(payload)
                        )
                        edge = FAILED_RESPONSE_EDGE_CHARS
                        append_timing(self.timing_path.with_name("failed_responses.jsonl"), {
                            "task": task, "attempt": attempt, "outcome": outcome,
                            "provider": self.config.provider, "model": self.config.model,
                            "reasoning_effort": attempt_effort, "repair_of": sent_repair,
                            "error_type": type(failure).__name__, "error": str(failure),
                            "content_chars": len(raw_content),
                            "content_head": raw_content[:edge],
                            "content_tail": raw_content[-edge:] if len(raw_content) > edge else "",
                            "reasoning_chars": len(raw_reasoning),
                            "reasoning_head": raw_reasoning[:edge],
                            "reasoning_tail": raw_reasoning[-edge:] if len(raw_reasoning) > edge else "",
                        })
                if failure is None:
                    return parsed
                if not retryable or attempt == max_attempts:
                    break
                if retry_delay:
                    sleep(retry_delay)
        finally:
            if prev_attempt is not None:
                self.attempt, self.max_attempts = prev_attempt, prev_max_attempts
        exception_type = _RequestError if outcome == "request_error" else PipelineError
        raise exception_type(f"model {outcome} failed after {attempt} attempt(s): {last_error}") from last_error

    def _post_with_timeout(self, *, timeout_seconds: float, **kwargs: Any) -> dict[str, Any]:
        # A socket timeout alone does not bound DNS, connection setup and a slowly arriving body together.
        result: Future = Future()
        active_response: list[Any] = []
        cancelled = Event()

        def send() -> None:
            try:
                result.set_result(
                    self._post(
                        timeout_seconds=timeout_seconds,
                        _active_response=active_response,
                        _cancelled=cancelled,
                        **kwargs,
                    )
                )
            except Exception as exc:
                result.set_exception(exc)

        Thread(target=send, daemon=True).start()
        try:
            return result.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            cancelled.set()
            for resp in list(active_response):
                _close_response(resp)
            raise _RequestError(f"chat completion exceeded its {timeout_seconds:g}-second attempt time limit",
                                retryable=True) from exc

    def _resolve_effort(self, *, response_schema: dict[str, Any] | None, repair: dict[str, str] | None,
                        reasoning_effort: Any) -> str | None:
        if reasoning_effort is _UNSET:
            task = response_schema["name"] if response_schema else "unstructured_json"
            return self.config.effort_for(task, is_repair=bool(repair))
        return effective_effort(reasoning_effort, self.config.profile)

    def _request_body(
        self, *, system_prompt: str, user_payload: Any, response_schema: dict[str, Any] | None,
        repair: dict[str, str] | None = None,
        images: list[str] | None = None,
        reasoning_effort: Any = _UNSET,
    ) -> str:
        # Other transports adapt the chat payload and attach images themselves.
        openai = self.config.api == "openai"
        responses = openai and self.config.text_endpoint.rstrip("/") == "/responses"
        if images and openai and not responses:
            raise _RequestError("image attachments require the /responses endpoint")
        cleaned_payload = model_payload(user_payload)
        split = _split_shared_payload(cleaned_payload)
        ordered_payload = {**split[0], **split[1]} if split is not None else cleaned_payload
        payload: dict[str, Any] = {
            "model": self.config.model,
            **({"temperature": self.config.temperature} if self.config.profile["send_temperature"] else {}),
            "messages": [
                {"role": "system", "content": system_prompt + "\n\n" + JSON_ESCAPING_RULE},
                {"role": "user", "content": compact_json(ordered_payload)},
            ],
        }
        if response_schema:
            if not self.config.profile["strict_schema"] and openai:
                # Services whose strict mode rejects the pipeline's schemas get them as guidance; answers are still
                # validated against the full schema and repaired.
                response_schema = {**response_schema, "strict": False}
            payload["response_format"] = {"type": "json_schema", "json_schema": response_schema}
        if self.config.max_output_tokens:
            payload["max_tokens"] = self.config.max_output_tokens
        effort = self._resolve_effort(response_schema=response_schema, repair=repair, reasoning_effort=reasoning_effort)
        if effort is not None:
            payload["reasoning_effort"] = effort
        if openai and self.config.stream:
            payload["stream"] = True
            if not responses and not getattr(self, "_disable_stream_options", False):
                payload["stream_options"] = {"include_usage": True}
        messages = payload["messages"]
        if images:
            _check_images(images)
        if responses:
            payload["input"] = payload.pop("messages")
            payload["store"] = False
            if response_schema:
                payload.pop("response_format")
                payload["text"] = {"format": {"type": "json_schema", **response_schema}}
            if "max_tokens" in payload:
                payload["max_output_tokens"] = payload.pop("max_tokens")
            if "reasoning_effort" in payload:
                payload["reasoning"] = {"effort": payload.pop("reasoning_effort")}
            if images:
                if split is not None:
                    shared, rest = split
                    messages[1]["content"] = [
                        {"type": "input_text",
                         "text": "Shared context (the same for every call of this task): " + compact_json(shared)},
                        *({"type": "input_image", "image_url": url, "detail": "auto"} for url in images),
                        {"type": "input_text", "text": "This call: " + compact_json(rest)},
                    ]
                else:
                    messages[1]["content"] = [
                        {"type": "input_text", "text": messages[1]["content"]},
                        *({"type": "input_image", "image_url": url, "detail": "auto"} for url in images),
                    ]
        body = compact_json(payload)
        if len(body) > self.config.max_request_chars:
            raise _RequestError(
                f"chat request contains {len(body)} characters, exceeding max_request_chars="
                f"{self.config.max_request_chars}; use a smaller report or adjust the configured limit"
            )
        if repair:
            feedback = (
                f"The previous answer failed {repair['kind']}: {repair['error']}\n"
                "Correct the failed answer using the original task and evidence above. "
                "Return only a complete JSON object matching the required schema."
            )
            answer = {"role": "assistant", "content": repair["answer"]}
            messages.extend([answer, {"role": "user", "content": feedback}])
            body = compact_json(payload)
            if len(body) > self.config.max_request_chars:
                # Only the faulty answer may be shortened; task, evidence, schema and error remain intact.
                low, high = 0, len(repair["answer"])
                answer["content"] = "[failed answer truncated]"
                if len(compact_json(payload)) > self.config.max_request_chars:
                    raise _RequestError("chat repair request exceeds max_request_chars="
                                        f"{self.config.max_request_chars}; original context and error cannot fit")
                while low < high:
                    middle = (low + high + 1) // 2
                    answer["content"] = repair["answer"][:middle] + "\n[failed answer truncated]"
                    if len(compact_json(payload)) <= self.config.max_request_chars:
                        low = middle
                    else:
                        high = middle - 1
                if low == 0:
                    raise _RequestError("chat repair request exceeds max_request_chars="
                                        f"{self.config.max_request_chars}; no faulty-answer context fits")
                answer["content"] = repair["answer"][:low] + "\n[failed answer truncated]"
                body = compact_json(payload)
        return body

    def _post_anthropic(self, *, timeout_seconds: float | None, images: list[str] | None,
                        reasoning_effort: Any = _UNSET, **kwargs: Any) -> dict[str, Any]:
        from .anthropic_provider import AnthropicTransport, request_params

        if self.config.timeout_seconds <= 0 or self.config.max_request_chars < 1:
            raise _RequestError("chat request configuration error: timeout and request-size limit must be positive")
        if not self.config.model.strip():
            raise _RequestError("chat request configuration error: model must be non-empty")
        effort = self._resolve_effort(
            response_schema=kwargs.get("response_schema"), repair=kwargs.get("repair"), reasoning_effort=reasoning_effort
        )
        chat = json.loads(self._request_body(images=images, reasoning_effort=effort, **kwargs))
        params = request_params(chat, model=self.config.model, images=images, effort=effort)
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_anthropic", None) is None:
                    self._anthropic = AnthropicTransport(self.api_key)
                transport = self._anthropic
        else:
            if getattr(self, "_anthropic", None) is None:
                self._anthropic = AnthropicTransport(self.api_key)
            transport = self._anthropic
        schema = kwargs.get("response_schema")
        payload = transport.send(params, request_error=_RequestError, schema=schema,
                                 timeout_seconds=self.config.timeout_seconds if timeout_seconds is None else timeout_seconds)
        message = payload["choices"][0]["message"]
        if schema and message.get("content"):
            from .anthropic_provider import restore_nulls

            try:
                answer = json.loads(message["content"])
            except ValueError:
                return payload  # the repair loop reports the unparsable answer
            message["content"] = json.dumps(restore_nulls(answer, schema["schema"]), ensure_ascii=False)
        return payload

    def _post_cli(self, *, timeout_seconds: float | None, images: list[str] | None,
                  reasoning_effort: Any = _UNSET, **kwargs: Any) -> dict[str, Any]:
        transport, _ = cli_transport(self.config.api)
        effort = self._resolve_effort(
            response_schema=kwargs.get("response_schema"), repair=kwargs.get("repair"), reasoning_effort=reasoning_effort
        )
        chat = json.loads(self._request_body(images=images, reasoning_effort=effort, **kwargs))
        return transport.send(chat, profile=self.config.profile, model=self.config.model,
                    effort=effort,
                    timeout_seconds=self.config.timeout_seconds if timeout_seconds is None else timeout_seconds,
                    max_output_tokens=self.config.max_output_tokens, images=images,
                    schema=kwargs.get("response_schema"), request_error=_RequestError)

    def _post(
        self, *, system_prompt: str, user_payload: Any, response_schema: dict[str, Any] | None,
        repair: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        images: list[str] | None = None,
        reasoning_effort: Any = _UNSET,
        _active_response: list[Any] | None = None,
        _cancelled: Event | None = None,
    ) -> dict[str, Any]:
        if self.config.api in CLI_APIS:
            return self._post_cli(system_prompt=system_prompt, user_payload=user_payload,
                                  response_schema=response_schema, repair=repair,
                                  timeout_seconds=timeout_seconds, images=images,
                                  reasoning_effort=reasoning_effort)
        if self.config.api == "anthropic":
            return self._post_anthropic(system_prompt=system_prompt, user_payload=user_payload,
                                        response_schema=response_schema, repair=repair,
                                        timeout_seconds=timeout_seconds, images=images,
                                        reasoning_effort=reasoning_effort)
        url = f"{self.config.api_base_url.rstrip('/')}{self.config.text_endpoint}"
        try:
            address = urlsplit(url)
            if address.scheme not in {"http", "https"} or not address.hostname:
                raise ValueError("API URL must use HTTP(S) and include a host")
            address.port  # Validate malformed ports before entering the retry loop.
            if (self.config.api_key_env_var and not self.api_key.strip()) or not self.config.model.strip():
                raise ValueError("API key and model must be non-empty")
            if self.config.timeout_seconds <= 0 or self.config.max_request_chars < 1:
                raise ValueError("timeout and request-size limit must be positive")
        except ValueError as exc:
            raise _RequestError(f"chat request configuration error: {exc}") from exc
        responses = self.config.text_endpoint.rstrip("/") == "/responses"
        effective_timeout = self.config.timeout_seconds if timeout_seconds is None else timeout_seconds
        headers = {
            **({"Authorization": f"Bearer {self.api_key}"} if self.api_key.strip() else {}),
            "Content-Type": "application/json",
            **({"Accept": "text/event-stream, application/json"} if self.config.stream else {}),
        }
        for _ in range(2):
            body = self._request_body(system_prompt=system_prompt, user_payload=user_payload,
                                      response_schema=response_schema, repair=repair, images=images,
                                      reasoning_effort=reasoning_effort)
            req = request.Request(url, data=body.encode("utf-8"), method="POST", headers=headers)
            stream_deadline = perf_counter() + effective_timeout
            try:
                with request.urlopen(req, timeout=effective_timeout) as response:
                    if _active_response is not None:
                        _active_response.append(response)
                    if _cancelled is not None and _cancelled.is_set():
                        _close_response(response)
                        raise _RequestError("chat completion cancelled after timeout", retryable=True)
                    return _read_http_response(
                        response,
                        is_responses=responses,
                        stream=self.config.stream,
                        max_output_tokens=self.config.max_output_tokens,
                        deadline=stream_deadline,
                    )
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if (
                    exc.code in {400, 422}
                    and self.config.stream
                    and not responses
                    and not getattr(self, "_disable_stream_options", False)
                    and "stream_options" in detail
                ):
                    self._disable_stream_options = True
                    continue
                retryable = exc.code in {408, 409, 425, 429} or (500 <= exc.code < 600 and exc.code not in {501, 505})
                try:
                    problem = json.loads(detail).get("error", {})
                    if isinstance(problem, dict) and problem.get("code") in _PERMANENT_ERROR_CODES:
                        retryable = False
                except (ValueError, AttributeError):
                    pass
                raise _RequestError(f"chat completion HTTP {exc.code}: {detail}", retryable=retryable,
                                    retry_after=_retry_after(exc.headers)) from exc
            except error.URLError as exc:
                retryable = not isinstance(exc.reason, (ValueError, ssl.SSLError))
                raise _RequestError(f"chat completion request failed: {exc.reason}", retryable=retryable) from exc
            except (TimeoutError, ConnectionError, IncompleteRead) as exc:
                raise _RequestError(f"chat completion request failed: {exc}", retryable=True) from exc
        raise _RequestError("chat completion request failed")


def check_connection(llm: LLMConfig, timeout_seconds: int = 120) -> Any:
    """Send one small structured request; returns the parsed answer or raises the provider's error."""
    from dataclasses import replace

    schema = {"name": "connection_test", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}}
    return ChatClient.from_config(replace(llm, retries=1, timeout_seconds=timeout_seconds)).complete_json(
        system_prompt='Connection test. Return the JSON object {"ok": true}.', user_payload={"test": True},
        validate=lambda answer: None, response_schema=schema)
