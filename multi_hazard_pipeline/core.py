from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from json import JSONDecodeError
from pathlib import Path
from typing import Any


_RUN_LOCKS: dict[str, threading.RLock] = {}
_RUN_LOCKS_GUARD = threading.Lock()


def resolve_path(path: str | Path) -> Path:
    """Resolve filesystem paths, bypassing Windows MAX_PATH without registry changes."""
    resolved = Path(path).resolve()
    if os.name != "nt":
        return resolved
    value = str(resolved)
    if value.startswith("\\\\?\\"):
        return resolved
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def display_path(path: str | Path) -> str:
    """Show a path without the Windows long-path prefix added by resolve_path."""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    return text.removeprefix("\\\\?\\")


def bounded_filename(filename: str, max_length: int = 180) -> str:
    """Bound an ASCII filename component, retaining its suffix and a stable identity."""
    if len(filename) <= max_length:
        return filename
    suffix = Path(filename).suffix
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
    stem = filename[:max_length - len(suffix) - len(digest) - 1].rstrip(" .-_")
    return f"{stem}-{digest}{suffix}"


@contextmanager
def run_lock(path: Path):
    """Serialize state transitions for one run within the local process."""
    key = str(resolve_path(path))
    with _RUN_LOCKS_GUARD:
        lock = _RUN_LOCKS.setdefault(key, threading.RLock())
    with lock:
        yield


def worker_marker() -> dict[str, Any]:
    """Identify the process that runs or queued a run, so a later server start can tell stale work from live work."""
    import socket

    return {"pid": os.getpid(), "host": socket.gethostname()}


def worker_alive(marker: Any) -> bool | None:
    """True/False for a worker process on this machine; None when unknown (no marker, or another machine)."""
    import socket

    if not isinstance(marker, dict) or not isinstance(marker.get("pid"), int) or marker.get("host") != socket.gethostname():
        return None
    pid = marker["pid"]
    if pid == os.getpid():
        return True
    if os.name == "nt":  # os.kill(pid, 0) would send CTRL_C_EVENT on Windows
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\x00", " ")).strip()


DOUBLE_QUOTE_MARKS = '"\u00ab\u00bb\u201c\u201d\u201e\u201f\u275d\u275e\u276e\u276f\u301d\u301e\u301f\uff02'
_REMOVE_DOUBLE_QUOTES = str.maketrans("", "", DOUBLE_QUOTE_MARKS)
_INCH_MARK = re.compile(r'(?<![\w.,' + re.escape(DOUBLE_QUOTE_MARKS) + r'])(\d+(?:[.,]\d+)?)"(?!\w)')
_TOLERANT_QUOTE_FOLDS = str.maketrans({
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u00ad": "-",  # soft hyphen
    "\u201a": "'",  # single low-9 quotation mark
    "\u2018": "'",  # left single quotation mark
    "\u2019": "'",  # right single quotation mark
})
_SOFT_LINE_HYPHEN = re.compile(r"(?<=[^\W\d_])-\s+(?=[a-zäöüßàâçéèêëîïôûù])")


def _preserve_inch_marks(value: str) -> str:
    # A numeric measurement delimiter must retain its unit in the model's view.
    return _INCH_MARK.sub(r'\1' + '\u2033', value)


def model_text(value: str) -> str:
    """Remove quotation delimiters that can derail structured decoding; keep apostrophes and primes."""
    return _preserve_inch_marks(value).translate(_REMOVE_DOUBLE_QUOTES)


def _build_cleaned_view(
    folded_text: str, skip_indices: set[int] | frozenset[int] = frozenset(),
) -> tuple[str, list[int]]:
    characters: list[str] = []
    offsets: list[int] = []
    for index, character in enumerate(folded_text):
        if index in skip_indices or character in DOUBLE_QUOTE_MARKS:
            continue
        if character == " " and (not characters or characters[-1] == " "):
            continue
        for folded in character.casefold():
            characters.append(folded)
            offsets.append(index)
    return "".join(characters), offsets


def _find_unique_restoration(
    text: str, cleaned: str, offsets: list[int], needle: str,
) -> tuple[str | None, bool]:
    if not needle:
        return None, False
    matches: set[str] = set()
    start = cleaned.find(needle)
    while start >= 0:
        left, right = offsets[start], offsets[start + len(needle) - 1] + 1
        while left > 0 and text[left - 1] in DOUBLE_QUOTE_MARKS:
            left -= 1
        while right < len(text) and text[right] in DOUBLE_QUOTE_MARKS:
            right += 1
        matches.add(text[left:right])
        if len(matches) > 1:
            return None, True
        start = cleaned.find(needle, start + 1)
    return next(iter(matches), None), False


def restore_source_quote(text: str, quote: str) -> str | None:
    """Resolve a model-facing quote to an original substring, rejecting ambiguous restorations."""
    text, quote = normalize_text(text), normalize_text(quote)
    if quote and quote.casefold() in text.casefold():
        return quote
    needle = normalize_text(model_text(quote)).casefold()
    if not needle:
        return None
    preserved = _preserve_inch_marks(text)
    cleaned, offsets = _build_cleaned_view(preserved)
    restored, ambiguous = _find_unique_restoration(text, cleaned, offsets, needle)
    if restored is not None or ambiguous:
        return restored

    # Safe fallback for typographic dashes/apostrophes and PDF soft line-break hyphens.
    folded_source = preserved.translate(_TOLERANT_QUOTE_FOLDS)
    hyphen_skips = {
        index
        for match in _SOFT_LINE_HYPHEN.finditer(folded_source)
        for index in range(match.start(), match.end())
    }
    tolerant_cleaned, tolerant_offsets = _build_cleaned_view(folded_source, hyphen_skips)
    tolerant_needle = normalize_text(
        _SOFT_LINE_HYPHEN.sub("", model_text(quote).translate(_TOLERANT_QUOTE_FOLDS))
    ).casefold()
    restored, ambiguous = _find_unique_restoration(text, tolerant_cleaned, tolerant_offsets, tolerant_needle)
    if restored is not None or ambiguous:
        return restored

    trimmed_needle = tolerant_needle.rstrip(".,;: ")
    if trimmed_needle and trimmed_needle != tolerant_needle and len(trimmed_needle) >= 8:
        restored, ambiguous = _find_unique_restoration(text, tolerant_cleaned, tolerant_offsets, trimmed_needle)
        if restored is not None or ambiguous:
            return restored

    if "\u00ad" in text or "\u00ad" in quote:
        soft_skips = hyphen_skips | {index for index, ch in enumerate(text) if ch == "\u00ad"}
        soft_cleaned, soft_offsets = _build_cleaned_view(folded_source, soft_skips)
        soft_needle = normalize_text(
            _SOFT_LINE_HYPHEN.sub("", model_text(quote.replace("\u00ad", "")).translate(_TOLERANT_QUOTE_FOLDS))
        ).casefold()
        restored, ambiguous = _find_unique_restoration(text, soft_cleaned, soft_offsets, soft_needle)
        if restored is not None or ambiguous:
            return restored
        trimmed_soft = soft_needle.rstrip(".,;: ")
        if trimmed_soft and trimmed_soft != soft_needle and len(trimmed_soft) >= 8:
            restored, ambiguous = _find_unique_restoration(text, soft_cleaned, soft_offsets, trimmed_soft)
            if restored is not None or ambiguous:
                return restored
    return None


def canonicalize_controlled_value(value: Any, allowed: tuple[str, ...], aliases: dict[str, str]) -> Any:
    if not isinstance(value, str):
        return value
    text = normalize_text(value)
    if text in allowed:
        return text
    return aliases.get(text.casefold(), text)


def parse_json_object(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
    try:
        return json.loads(raw)
    except JSONDecodeError:
        sanitized = re.sub(r'\\u(?![0-9a-fA-F]{4})', r"\\\\u", raw)
        sanitized = re.sub(r'\\(?![\"\\/bfnrtu])', r"\\\\", sanitized)
        try:
            return json.loads(sanitized)
        except JSONDecodeError as exc:
            if exc.msg == "Invalid control character at":
                return json.JSONDecoder(strict=False).raw_decode(sanitized)[0]
            if exc.msg != "Extra data":
                raise
            return json.JSONDecoder().raw_decode(sanitized)[0]


def replace_file(source: str | Path, destination: str | Path) -> None:
    """Atomically replace a file, allowing short-lived Windows reader/sync locks."""
    source, destination = resolve_path(source), resolve_path(destination)
    for attempt in range(12):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            # OneDrive, antivirus scanners and open readers can briefly deny a
            # rename even when both paths are valid and writable. Never fall
            # back to truncating the destination: readers need a complete file.
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 11:
                raise
            time.sleep(min(0.05 * 2 ** attempt, 0.5))


def write_json(path: Path, payload: Any) -> None:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as temporary:
            json.dump(payload, temporary, indent=2, ensure_ascii=True)
        replace_file(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path) -> Any:
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", newline="", encoding="utf-8") as temporary:
            writer = csv.DictWriter(temporary, fieldnames=list(columns))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in columns})
        replace_file(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
