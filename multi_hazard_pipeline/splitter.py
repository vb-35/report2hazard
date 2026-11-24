from __future__ import annotations

import json
import re
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pypdf import PdfReader, PdfWriter

from .config import DEFAULT_CONFIG, PipelineConfig
from .core import bounded_filename, normalize_text, replace_file, resolve_path, restore_source_quote
from .errors import PipelineError
from .llm import ChatClient
from .schemas import event_separation_response_schema


EVENT_SEPARATION_PROMPT = """Identify starts of independent event reports in a PDF collection.
An event report is a self-contained report about one occurrence or one connected multi-hazard occurrence.
Multiple hazards do not automatically mean multiple events. Flooding, erosion, sediment transport,
debris flow, landslide, and damage may belong to one causal event. Geographic headings such as Tirol,
Steiermark, or Kärnten are containers, not event reports. Internal subsections such as Beschreibung des
Einzugsgebietes, Ereignisbeschreibung, Schäden, Sofortmaßnahmen, Fotodokumentation, and
Niederschlagsanalyse belong to the surrounding event report. TOC occurrences are never sufficient
evidence of an actual start: every valid start needs a heading_quote from the actual content page.
An individual report's title or cover page is its start even when the narrative begins later.
References to other events, running headers, and figure captions are not starts. The first page of an
excerpt or batch is not necessarily a start. Return review_required for ambiguous boundaries, including
two reports sharing a boundary page. Page numbers are physical 1-based PDF pages.

Return verified starts, not page ranges. Set collection_end only for material that follows all event
reports and belongs to the collection as a whole, beginning on its own page. Include conclusions,
references, images, and appendices that belong to an individual report in that report. If there is no
verified collection-wide ending heading on the supplied pages, use null. Never invent boundaries.

The input encodes outline rows as [hierarchy_level, physical_page, bookmark_title] and page_context rows
as [physical_page, extracted_text]. Without structure, pages contains physical page numbers and text.
toc_candidates rows are [title, printed_page, physical_page];
null physical pages are unresolved. The outline and TOC describe the whole document. Page context may
be one batch of heading-centered excerpts. Verify starts and collection_end only on supplied context
pages. Missing context for other pages is not ambiguity: those pages are checked in other batches.
An excerpt separator [...] marks omitted text, not source evidence. Return pass with an empty events
list for batches that only contain material continuing an earlier report. Keep geographic containers
separate from their dated events. Use the complete visible heading as evidence for each boundary.
Return exactly one JSON object with these keys and no others:
{"status":"pass","events":[{"title":"visible heading title","start_page":1,
"heading_quote":"exact visible heading","confidence":0.99}],"collection_end":{"page":10,
"heading_quote":"exact first post-collection heading"},"warnings":[]}. collection_end may be null.
Do not return a bare array. Do not put the collection-end heading in events."""

TOC_HEADING = re.compile(
    r"^(?:inhalt|inhaltsverzeichnis|table\s+of\s+contents|contents|sommaire|indice)$",
    re.IGNORECASE,
)
TOC_ENTRY = re.compile(r"^\s*(.+?)\s*(?:\.{2,}|\s{2,})\s*(\d+)\s*$")
NUMBERING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.?)\s+", re.IGNORECASE)
MIN_CONFIDENCE = 0.8


@dataclass(frozen=True)
class EventRange:
    sequence: int
    title: str
    start_page: int
    end_page: int


class SeparationReviewRequired(PipelineError):
    """The document needs human review before it can safely be split."""

    def __init__(self, warnings: list[str]):
        self.warnings = warnings or ["Ambiguous event-report boundaries."]
        super().__init__("event separation requires review: " + "; ".join(self.warnings))


def extract_outline(reader: PdfReader) -> list[dict[str, Any]]:
    """Return the PDF outline as nested nodes with physical 1-based destinations."""

    def walk(items: list[Any]) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, list):
                if nodes:
                    nodes[-1]["children"] = walk(item)
                continue
            try:
                index = reader.get_destination_page_number(item)
                page = index + 1 if index is not None and index >= 0 else None
            except Exception:
                page = None
            nodes.append(
                {
                    "title": str(getattr(item, "title", item)),
                    "page": page,
                    "children": [],
                }
            )
        return nodes

    return walk(list(reader.outline))


def flatten_outline(nodes: list[dict[str, Any]], level: int = 0) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for node in nodes:
        flattened.append({"level": level, "title": node["title"], "page": node["page"]})
        flattened.extend(flatten_outline(node["children"], level + 1))
    return flattened


def parse_toc(page_texts: list[str]) -> tuple[set[int], list[dict[str, Any]]]:
    toc_pages: set[int] = set()
    candidates: list[dict[str, Any]] = []
    active = False
    for page, text in enumerate(page_texts, start=1):
        lines = [line for line in text.splitlines() if normalize_text(line)]
        has_heading = any(TOC_HEADING.fullmatch(normalize_text(line)) for line in lines)
        if has_heading:
            active = True
        entries = []
        if active:
            for line in lines:
                match = TOC_ENTRY.match(line)
                if match:
                    entries.append(
                        {
                            "title": normalize_text(re.sub(r"\.{2,}", " ", match.group(1))),
                            "printed_page": int(match.group(2)),
                            "toc_page": page,
                        }
                    )
        dotted_lines = sum("..." in line for line in lines)
        if active and (has_heading or entries or dotted_lines >= 2):
            toc_pages.add(page)
            candidates.extend(entries)
        elif active:
            active = False
    return toc_pages, candidates


def _heading_key(text: str) -> str:
    return normalize_text(NUMBERING.sub("", text)).casefold().strip(" .:-")


def _heading_matches(title: str, line: str) -> bool:
    title = normalize_text(title).casefold()
    line = normalize_text(line).casefold()
    # Preserve section numbers when both sides have them, so repeated subsection
    # names cannot resolve to a different report. Allow appended author credits.
    if not (NUMBERING.match(title) and NUMBERING.match(line)):
        title, line = _heading_key(title), _heading_key(line)
    return bool(title) and (line == title or line.startswith(title + " ")
                            or line.startswith(title + "("))


def resolve_toc_candidates(
    candidates: list[dict[str, Any]], page_texts: list[str], toc_pages: set[int]
) -> list[dict[str, Any]]:
    resolved = []
    page_lines = {
        page: [line for line in text.splitlines() if normalize_text(line)]
        for page, text in enumerate(page_texts, start=1)
        if page not in toc_pages
    }
    for candidate in candidates:
        matches = [page for page, lines in page_lines.items()
                   if any(_heading_matches(candidate["title"], line) for line in lines)]
        resolved.append(candidate | {"physical_page": matches[0] if len(matches) == 1 else None})
    return resolved


def _quote_on_page(quote: str, text: str) -> bool:
    return restore_source_quote(text, quote) is not None


def validate_separation(
    payload: Any,
    page_texts: list[str],
    toc_pages: set[int] | None = None,
    *,
    allow_empty: bool = False,
) -> None:
    required = {"status", "events", "collection_end", "warnings"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("separation response fields are invalid")
    if payload.get("status") not in {"pass", "review_required"}:
        raise ValueError("separation status must be pass or review_required")
    if not isinstance(payload.get("events"), list) or not isinstance(payload.get("warnings"), list):
        raise ValueError("separation response must include events and warnings lists")
    if any(not isinstance(warning, str) for warning in payload["warnings"]):
        raise ValueError("separation warnings must be strings")
    if payload["status"] == "review_required":
        return
    if not payload["events"] and not allow_empty:
        raise ValueError("no event-report starts were verified")
    seen: set[int] = set()
    ambiguities = []
    for event in payload["events"]:
        if not isinstance(event, dict) or set(event) != {
            "title", "start_page", "heading_quote", "confidence"
        }:
            raise ValueError("event must be an object")
        page = event.get("start_page")
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= len(page_texts):
            raise ValueError(f"event start page is outside the PDF: {page!r}")
        if page in seen:
            ambiguities.append(f"Multiple event reports start on physical page {page}.")
        if toc_pages and page in toc_pages:
            raise ValueError(f"TOC page {page} cannot be an event-report start")
        seen.add(page)
        title = event.get("title", "")
        if not isinstance(title, str) or not normalize_text(title):
            raise ValueError("event title is required")
        if not _quote_on_page(title, page_texts[page - 1]):
            raise ValueError(f"event title does not occur on physical page {page}")
        confidence = event.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("event confidence must be between 0 and 1")
        if confidence < MIN_CONFIDENCE:
            ambiguities.append(f"The report start on physical page {page} is uncertain.")
        quote = event.get("heading_quote", "")
        if not isinstance(quote, str) or not _quote_on_page(quote, page_texts[page - 1]):
            raise ValueError(f"heading quote does not occur on physical page {page}")
        if not _quote_on_page(title, quote):
            raise ValueError(f"event title does not occur in the heading quote on physical page {page}")
        event["heading_quote"] = restore_source_quote(page_texts[page - 1], quote)
    boundary = payload.get("collection_end")
    if boundary is not None:
        if (
            not isinstance(boundary, dict)
            or set(boundary) != {"page", "heading_quote"}
            or isinstance(boundary.get("page"), bool)
            or not isinstance(boundary.get("page"), int)
        ):
            raise ValueError("collection_end must contain a physical page")
        page = boundary["page"]
        if not 1 <= page <= len(page_texts):
            raise ValueError("collection_end page is outside the PDF")
        quote = boundary.get("heading_quote", "")
        if not isinstance(quote, str) or not _quote_on_page(quote, page_texts[page - 1]):
            raise ValueError(f"collection-end quote does not occur on physical page {page}")
        boundary["heading_quote"] = restore_source_quote(page_texts[page - 1], quote)
    if ambiguities:
        raise SeparationReviewRequired(ambiguities)


def construct_ranges(
    events: list[dict[str, Any]], collection_end: dict[str, Any] | None, page_count: int
) -> list[EventRange]:
    starts = sorted(events, key=lambda event: event["start_page"])
    if not starts:
        raise SeparationReviewRequired(["No event-report starts were verified."])
    if len({event["start_page"] for event in starts}) != len(starts):
        raise SeparationReviewRequired(["Multiple event reports start on the same physical page."])
    final_end = collection_end["page"] - 1 if collection_end else page_count
    if starts[-1]["start_page"] > final_end:
        raise SeparationReviewRequired(["The collection ends on or before its last event start."])
    ranges = [
        EventRange(
            sequence=index,
            title=event["title"],
            start_page=event["start_page"],
            end_page=(starts[index]["start_page"] - 1 if index < len(starts) else final_end),
        )
        for index, event in enumerate(starts, start=1)
    ]
    validate_ranges(ranges, page_count)
    return ranges


def validate_ranges(ranges: Iterable[EventRange], page_count: int) -> None:
    previous_end = 0
    seen: set[tuple[int, int]] = set()
    for event in ranges:
        if not 1 <= event.start_page <= event.end_page <= page_count:
            raise PipelineError(
                f"invalid event range {event.start_page}-{event.end_page} for {page_count}-page PDF"
            )
        if event.start_page <= previous_end:
            raise PipelineError("event ranges must be ordered and non-overlapping")
        key = (event.start_page, event.end_page)
        if key in seen:
            raise PipelineError("duplicate event range")
        seen.add(key)
        previous_end = event.end_page


def safe_event_filename(event: EventRange, page_count: int) -> str:
    ascii_title = unicodedata.normalize("NFKD", event.title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.casefold()).strip("-") or "event"
    slug = bounded_filename(slug, 100)
    width = max(3, len(str(page_count)))
    return (
        f"{event.sequence:02d}-{slug}_pages-"
        f"{event.start_page:0{width}d}-{event.end_page:0{width}d}.pdf"
    )


def _candidate_payload(
    outline: list[dict[str, Any]],
    toc: list[dict[str, Any]],
    page_texts: list[str],
) -> dict[str, Any]:
    flat = flatten_outline(outline)
    structural = {node["page"] for node in flat
                  if isinstance(node["page"], int) and 1 <= node["page"] <= len(page_texts)}
    structural.update(item["physical_page"] for item in toc if item.get("physical_page"))
    unresolved = [item["title"] for item in toc if not item.get("physical_page")]
    structural.update(page for page, text in enumerate(page_texts, start=1)
                      if any(_heading_matches(title, line)
                             for line in text.splitlines() for title in unresolved))
    pages = sorted(structural)
    compact_outline = [
        [item["level"], item["page"], item["title"][:120]] for item in flat
    ]
    titles = [node["title"] for node in flat] + [item["title"] for item in toc]
    context = []
    for page, text in enumerate(page_texts, 1):
        # A partial outline or TOC must not hide an unlisted report's first page.
        if page not in structural:
            context.append([page, text])
            continue
        windows = [(0, min(len(text), 800))]
        offset = 0
        for line in text.splitlines(keepends=True):
            if any(_heading_matches(title, line) for title in titles):
                windows.append((max(0, offset - 160), min(len(text), offset + len(line) + 700)))
            offset += len(line)
        merged: list[tuple[int, int]] = []
        for start, end in sorted(windows):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        context.append([page, "\n[...]\n".join(text[start:end] for start, end in merged)])
    return {
        "outline": compact_outline,
        "toc_candidates": [[item["title"], item["printed_page"], item.get("physical_page")]
                           for item in toc],
        "candidate_pages": pages,
        "page_context": context,
        "instruction": "Verify actual event starts and the first post-collection section.",
    }


def _candidate_batches(payload: dict[str, Any], max_chars: int) -> Iterable[dict[str, Any]]:
    """Retain global structure and complete excerpts; never shrink away headings."""
    base = payload | {"page_context": []}
    batch: list[list[Any]] = []
    for row in payload["page_context"]:
        proposed = base | {"page_context": batch + [row]}
        if len(json.dumps(proposed, ensure_ascii=False)) > max_chars:
            if not batch:
                raise PipelineError("PDF structure and page context exceed batch_max_chars; increase it")
            yield base | {"page_context": batch}
            batch = []
            if len(json.dumps(base | {"page_context": [row]}, ensure_ascii=False)) > max_chars:
                raise PipelineError("PDF structure and page context exceed batch_max_chars; increase it")
        batch.append(row)
    if batch:
        yield base | {"page_context": batch}


def _page_batches(page_texts: list[str], max_chars: int) -> Iterable[list[dict[str, Any]]]:
    if max_chars < 1:
        raise PipelineError("batch_max_chars must be positive")
    start = 0
    while start < len(page_texts):
        if len(page_texts[start]) > max_chars:
            # A dense page can contain a boundary below the first excerpt.
            overlap = min(max_chars // 4, 256)
            for offset in range(0, len(page_texts[start]), max_chars - overlap):
                end = offset + max_chars
                yield [{"page": start + 1, "text": page_texts[start][offset:end]}]
                if end >= len(page_texts[start]):
                    break
            start += 1
            continue
        batch: list[dict[str, Any]] = []
        used = 0
        index = start
        while index < len(page_texts):
            text = page_texts[index]
            remaining = max_chars - used
            if len(text) > remaining:
                break
            batch.append({"page": index + 1, "text": text})
            used += len(text)
            index += 1
            if used >= max_chars:
                break
        yield batch
        if index >= len(page_texts):
            break
        start = max(start + 1, index - 1)


def _ask(client: ChatClient, payload: dict[str, Any], page_texts: list[str], toc_pages: set[int], *, allow_empty: bool) -> dict[str, Any]:
    excerpts = (dict(payload["page_context"]) if "page_context" in payload else
                {row["page"]: row["text"] for row in payload["pages"]})

    def validate(response: Any) -> None:
        try:
            validate_separation(response, page_texts, toc_pages, allow_empty=allow_empty)
        except SeparationReviewRequired as exc:
            response.update(status="review_required", events=[], collection_end=None,
                            warnings=response["warnings"] + exc.warnings)
        if response["status"] != "pass":
            return
        reported = [(event["start_page"], event["heading_quote"]) for event in response["events"]]
        if response["collection_end"]:
            boundary = response["collection_end"]
            reported.append((boundary["page"], boundary["heading_quote"]))
        for page, quote in reported:
            if page not in excerpts:
                raise ValueError("boundaries must be verified on supplied context pages")
            if not any(_quote_on_page(quote, excerpt) for excerpt in excerpts[page].split("\n[...]\n")):
                raise ValueError(f"heading quote does not occur in supplied context on physical page {page}")

    return client.complete_json(
        system_prompt=EVENT_SEPARATION_PROMPT,
        user_payload=payload,
        response_schema=event_separation_response_schema(),
        request_attempts=max(5, client.config.retries) if isinstance(client, ChatClient) else 5,
        request_retry_delay_seconds=5,
        validate=validate,
    )


def _detect_boundaries(
    client: ChatClient,
    config: PipelineConfig,
    outline: list[dict[str, Any]],
    toc: list[dict[str, Any]],
    toc_pages: set[int],
    page_texts: list[str],
) -> dict[str, Any]:
    candidate = _candidate_payload(outline, toc, page_texts) if outline or toc else None
    payloads = None
    if candidate and candidate["candidate_pages"]:
        try:
            payloads = list(_candidate_batches(candidate, config.batch_max_chars))
        except PipelineError:
            # An oversized outline shouldn't prevent a scan of the source pages.
            pass
    if payloads is None:
        payloads = ({"pages": batch} for batch in _page_batches(page_texts, config.batch_max_chars))
    responses = [_ask(client, payload, page_texts, toc_pages, allow_empty=True)
                 for payload in payloads]
    warnings = [warning for response in responses for warning in response["warnings"]]
    if any(response["status"] == "review_required" for response in responses):
        return {"status": "review_required", "events": [], "collection_end": None, "warnings": warnings}
    by_page: dict[int, dict[str, Any]] = {}
    for response in responses:
        for event in response["events"]:
            current = by_page.get(event["start_page"])
            if current is not None and not (
                    _heading_matches(current["heading_quote"], event["heading_quote"])
                    or _heading_matches(event["heading_quote"], current["heading_quote"])):
                return {"status": "review_required", "events": [], "collection_end": None,
                        "warnings": [f"conflicting event starts on physical page {event['start_page']}"]}
            if current is None or event["confidence"] > current["confidence"]:
                by_page[event["start_page"]] = event
    if not by_page:
        return {"status": "review_required", "events": [], "collection_end": None,
                "warnings": warnings + ["No event-report starts were verified."]}
    boundaries = [response["collection_end"] for response in responses if response["collection_end"]]
    if any(boundary["page"] in by_page for boundary in boundaries):
        return {"status": "review_required", "events": [], "collection_end": None,
                "warnings": ["A page was reported as both an event start and the end of the collection."]}
    # A later verified start disproves an earlier batch's proposed collection end.
    last_start = max(by_page)
    boundaries = [boundary for boundary in boundaries if boundary["page"] > last_start]
    result = {
        "status": "pass",
        "events": [by_page[page] for page in sorted(by_page)],
        "collection_end": min(boundaries, key=lambda item: item["page"]) if boundaries else None,
        "warnings": warnings,
    }
    validate_separation(result, page_texts, toc_pages)
    return result


def _write_ranges(input_pdf: Path, output_dir: Path, ranges: list[EventRange]) -> list[Path]:
    input_pdf = resolve_path(input_pdf)
    output_dir = resolve_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(input_pdf))
    outputs = [output_dir / safe_event_filename(event, len(reader.pages)) for event in ranges]
    if any(output.is_symlink() for output in outputs):
        raise PipelineError("a split PDF destination is a symbolic link")
    temporary: list[Path] = []
    backups: dict[Path, Path] = {}
    committed: list[Path] = []
    try:
        for output, event in zip(outputs, ranges, strict=True):
            writer = PdfWriter()
            for page_index in range(event.start_page - 1, event.end_page):
                writer.add_page(reader.pages[page_index])
            handle = tempfile.NamedTemporaryFile(
                mode="wb", prefix=".split-", suffix=".tmp", dir=output_dir, delete=False
            )
            temp_path = Path(handle.name)
            temporary.append(temp_path)
            with handle:
                writer.write(handle)
        for temp_path, output in zip(temporary, outputs, strict=True):
            if output.exists():
                backup = temp_path.with_suffix(".bak")
                backups[output] = backup
                shutil.copy2(output, backup)
            replace_file(temp_path, output)
            committed.append(output)
        return outputs
    except Exception as exc:
        rollback_errors = []
        for path in reversed(committed):
            # Keep the backup on disk if a persistent filesystem error prevents restoration.
            backup = backups.pop(path, None)
            try:
                if backup:
                    replace_file(backup, path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as error:
                rollback_errors.append(str(error))
        details = f"; rollback incomplete: {', '.join(rollback_errors)}" if rollback_errors else ""
        raise PipelineError(f"could not write split event PDFs: {exc}{details}") from exc
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def split_event_reports(
    input_pdf: Path,
    output_dir: Path,
    client: ChatClient,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> list[Path]:
    input_pdf = resolve_path(input_pdf)
    output_dir = resolve_path(output_dir)
    if not input_pdf.is_file() or input_pdf.suffix.lower() != ".pdf":
        raise PipelineError(f"input is not a PDF file: {input_pdf}")
    try:
        reader = PdfReader(str(input_pdf))
        if not reader.pages:
            raise PipelineError("input PDF has no pages")
        page_texts = [page.extract_text() or "" for page in reader.pages]
        outline = extract_outline(reader)
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(f"could not inspect input PDF: {exc}") from exc
    if not any(text.strip() for text in page_texts):
        raise SeparationReviewRequired([
            "No searchable text was found. Use a PDF with searchable text or upload the reports separately."
        ])
    toc_pages, toc_candidates = parse_toc(page_texts)
    toc = resolve_toc_candidates(toc_candidates, page_texts, toc_pages)
    result = _detect_boundaries(client, config, outline, toc, toc_pages, page_texts)
    if result["status"] != "pass":
        raise SeparationReviewRequired(result["warnings"])
    try:
        validate_separation(result, page_texts, toc_pages)
    except ValueError as exc:
        raise PipelineError(f"invalid event separation: {exc}") from exc
    ranges = construct_ranges(result["events"], result["collection_end"], len(reader.pages))
    if len(ranges) == 1 and ranges[0].start_page == 1 and ranges[0].end_page == len(reader.pages):
        return [input_pdf]
    return _write_ranges(input_pdf, output_dir, ranges)
