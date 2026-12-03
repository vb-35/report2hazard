from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from ..core import normalize_text, resolve_path
from ..errors import PipelineError


def stable_document_id(report_id: str, path: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.casefold()).strip("-") or "document"
    digest = hashlib.sha256(path.name.casefold().encode("utf-8")).hexdigest()[:8]
    return f"{report_id}-document-{slug}-{digest}"


def discover_inputs(input_dir: Path) -> list[Path]:
    input_dir = resolve_path(input_dir)
    if not input_dir.exists():
        raise PipelineError(f"input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise PipelineError(f"input path is not a directory: {input_dir}")
    files = [
        path
        for path in sorted(input_dir.iterdir())
        if path.is_file() and path.suffix.lower() in {".docx", ".pdf", ".txt"}
    ]
    if not files:
        raise PipelineError(f"no supported inputs found in {input_dir}")
    return files


def extract_docx(path: Path, doc_id: str, next_id: int) -> tuple[list[dict[str, Any]], int]:
    document = Document(path)
    chunks: list[dict[str, Any]] = []

    def walk(container, prefix: str, provenance: dict[str, Any]) -> None:
        paragraph_index = table_index = 0
        for block in container.iter_inner_content():
            if isinstance(block, Paragraph):
                paragraph_index += 1
                text = normalize_text(block.text)
                if text:
                    chunks.append({
                        "chunk_id": f"{prefix}-paragraph-{paragraph_index:04d}",
                        "doc_id": doc_id, "document_id": doc_id,
                        "file": path.name, "filename": path.name,
                        "source_kind": "docx", "source_type": "docx",
                        **provenance, "paragraph": paragraph_index, "text": text,
                    })
            else:
                table_index += 1
                table_path = f"{prefix}-table-{table_index:04d}"
                seen = set()
                for row_index, row in enumerate(block.rows, start=1):
                    for cell_index, cell in enumerate(row.cells, start=1):
                        if cell._tc in seen:
                            continue  # A merged cell appears at multiple grid positions.
                        seen.add(cell._tc)
                        walk(cell, f"{table_path}-row-{row_index}-cell-{cell_index}", {
                            "table": table_index, "table_path": table_path,
                            "row": row_index, "cell": cell_index,
                        })

    walk(document, doc_id, {})
    return chunks, next_id + len(chunks)


def split_source_chunks(chunks: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    """Bound original chunks before translation, retaining exact source offsets."""
    if max_chars < 1:
        raise PipelineError("source chunk limit must be positive")
    result = []
    for chunk in chunks:
        text = chunk["text"]
        if len(text) <= max_chars:
            result.append(chunk)
            continue
        start = 0
        part = 1
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                floor = start + max_chars // 2
                sentence_end = max(
                    (
                        pos + len(sep)
                        for sep in (". ", "! ", "? ", "; ")
                        if (pos := text.rfind(sep, floor, end)) >= floor
                    ),
                    default=-1,
                )
                if sentence_end > start:
                    end = sentence_end
                else:
                    boundary = text.rfind(" ", floor, end)
                    if boundary >= start:
                        end = boundary + 1
            result.append(chunk | {
                "chunk_id": f"{chunk['chunk_id']}-part-{part:04d}",
                "parent_chunk_id": chunk["chunk_id"],
                "char_start": start, "char_end": end, "text": text[start:end],
            })
            start = end
            part += 1
    return result


def _group_pdf_words_into_lines(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group pdfplumber word boxes into visual horizontal lines ordered top-to-bottom."""
    ordered = sorted(words, key=lambda word: (float(word["top"]), float(word["x0"])))
    lines: list[list[dict[str, Any]]] = []
    line_bounds: list[tuple[float, float]] = []
    for word in ordered:
        top, bottom = float(word["top"]), float(word["bottom"])
        if lines:
            prev_top, prev_bottom = line_bounds[-1]
            overlap = min(bottom, prev_bottom) - max(top, prev_top)
            min_height = max(1.0, min(bottom - top, prev_bottom - prev_top))
            if abs(top - prev_top) <= 3.5 or overlap >= 0.4 * min_height:
                lines[-1].append(word)
                line_bounds[-1] = (min(prev_top, top), max(prev_bottom, bottom))
                continue
        lines.append([word])
        line_bounds.append((top, bottom))
    for line in lines:
        line.sort(key=lambda word: float(word["x0"]))
    return lines


_CAPTION_START_RE = re.compile(
    r"^(?:Abb(?:ildung)?\.?|Fig(?:ure|\.)?|Foto|Photo|Bild|Karte|Map|Tab(?:elle|le|\.)?)\s*\d+",
    re.I,
)


def _median_intra_side_gap(band_lines: list[list[dict[str, Any]]], split_x: float) -> float:
    """Return the median inter-word gap within the left/right halves of `band_lines`."""
    gaps: list[float] = []
    for line in band_lines:
        for side in (
            [w for w in line if float(w["x1"]) <= split_x],
            [w for w in line if float(w["x0"]) >= split_x],
        ):
            for a, b in zip(side, side[1:]):
                gap = float(b["x0"]) - float(a["x1"])
                if gap > 0:
                    gaps.append(gap)
    if not gaps:
        return 3.5
    gaps.sort()
    mid = len(gaps) // 2
    return gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2.0


def _mean_split_gap(band_lines: list[list[dict[str, Any]]], split_x: float) -> float:
    """Average horizontal gap across `split_x` on lines that have words on both sides."""
    gaps: list[float] = []
    for line in band_lines:
        left = [w for w in line if float(w["x1"]) <= split_x]
        right = [w for w in line if float(w["x0"]) >= split_x]
        if left and right:
            gaps.append(float(right[0]["x0"]) - float(left[-1]["x1"]))
    return sum(gaps) / len(gaps) if gaps else 0.0


def _is_caption_pair(
    left_lines: list[list[dict[str, Any]]],
    right_lines: list[list[dict[str, Any]]],
) -> bool:
    """True when both sides begin with a figure/photo/table caption prefix (e.g. 'Abbildung 14:' / 'Abbildung 15:')."""
    if not left_lines or not right_lines:
        return False
    left_head = " ".join(w["text"] for w in left_lines[0][:3])
    right_head = " ".join(w["text"] for w in right_lines[0][:3])
    return bool(_CAPTION_START_RE.match(left_head) and _CAPTION_START_RE.match(right_head))


def _find_band_gutter(
    band_lines: list[list[dict[str, Any]]],
    page_width: float,
    *,
    allow_narrow: bool = True,
) -> tuple[float, float] | None:
    """Return the widest vertical empty gutter (x0, x1) near the middle of the page, if any."""
    min_gutter = max(14.0, 0.025 * page_width)
    narrow_gutter = max(8.0, 0.014 * page_width)
    intervals = sorted((float(word["x0"]), float(word["x1"])) for line in band_lines for word in line)
    if len(intervals) < 2:
        return None
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    best: tuple[float, float] | None = None
    best_width = 0.0
    for left, right in zip(merged, merged[1:]):
        gx0, gx1 = left[1], right[0]
        width = gx1 - gx0
        center = (gx0 + gx1) / 2.0
        if not (0.30 * page_width <= center <= 0.70 * page_width) or width <= best_width:
            continue
        if width >= min_gutter:
            best = (gx0, gx1)
            best_width = width
        elif allow_narrow and width >= narrow_gutter:
            median_gap = _median_intra_side_gap(band_lines, center)
            if width >= 2.2 * median_gap:
                best = (gx0, gx1)
                best_width = width
    return best


def _has_tabular_subcolumns(side_lines: list[list[dict[str, Any]]], min_gutter: float) -> bool:
    """Reject a side that itself splits into aligned sub-columns (multi-column borderless table)."""
    if len(side_lines) < 2:
        return False
    intervals = sorted((float(word["x0"]), float(word["x1"])) for line in side_lines for word in line)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    for left, right in zip(merged, merged[1:]):
        if right[0] - left[1] >= min_gutter:
            split_x = (left[1] + right[0]) / 2.0
            sub_left = [words for line in side_lines if (words := [w for w in line if float(w["x1"]) <= split_x])]
            sub_right = [words for line in side_lines if (words := [w for w in line if float(w["x0"]) >= split_x])]
            if len(sub_left) >= 2 and len(sub_right) >= 2:
                return True
    return False


def _line_span(line: list[dict[str, Any]]) -> tuple[float, float, float]:
    top = min(float(word["top"]) for word in line)
    bottom = max(float(word["bottom"]) for word in line)
    return top, bottom, max(1.0, bottom - top)


def _extract_pdf_page_text(page: Any) -> str:
    """Extract PDF page text, de-interleaving side-by-side multi-line blocks (e.g. captions/columns)."""
    page_width = float(getattr(page, "width", 0) or 0)
    if page_width <= 0 or not hasattr(page, "extract_words"):
        return page.extract_text() or ""
    try:
        words = page.extract_words()
    except Exception:
        return page.extract_text() or ""
    if not words:
        return page.extract_text() or ""
    lines = _group_pdf_words_into_lines(words)
    if len(lines) < 2:
        return page.extract_text() or ""

    min_gutter = max(14.0, 0.025 * page_width)
    table_bboxes: list[tuple[float, float, float, float]] | None = None

    def overlaps_table(band_lines: list[list[dict[str, Any]]]) -> bool:
        nonlocal table_bboxes
        if table_bboxes is None:
            table_bboxes = []
            if hasattr(page, "find_tables"):
                try:
                    for table in page.find_tables() or []:
                        rows = table.extract() or []
                        if len(rows) >= 2 and max((len(r) for r in rows), default=0) >= 2:
                            table_bboxes.append(tuple(float(v) for v in table.bbox))
                except Exception:
                    table_bboxes = []
        if not table_bboxes:
            return False
        band_top = min(float(w["top"]) for line in band_lines for w in line)
        band_bottom = max(float(w["bottom"]) for line in band_lines for w in line)
        band_x0 = min(float(w["x0"]) for line in band_lines for w in line)
        band_x1 = max(float(w["x1"]) for line in band_lines for w in line)
        for tx0, ttop, tx1, tbottom in table_bboxes:
            v_overlap = min(band_bottom, tbottom) - max(band_top, ttop)
            h_overlap = min(band_x1, tx1) - max(band_x0, tx0)
            if v_overlap > 0 and h_overlap > 0:
                return True
        return False

    emitted: list[str] = []
    had_multicolumn = False
    index = 0
    while index < len(lines):
        gutter = _find_band_gutter([lines[index]], page_width)
        if gutter is None:
            emitted.append(" ".join(word["text"] for word in lines[index]))
            index += 1
            continue

        band = [lines[index]]
        init_split_x = (gutter[0] + gutter[1]) / 2.0
        last_left = [word for word in lines[index] if float(word["x1"]) <= init_split_x]
        last_right = [word for word in lines[index] if float(word["x0"]) >= init_split_x]
        end_index = index + 1
        while end_index < len(lines):
            candidate = lines[end_index]
            next_gutter = _find_band_gutter(band + [candidate], page_width)
            if next_gutter is None:
                break
            split_x = (next_gutter[0] + next_gutter[1]) / 2.0
            c_left = [word for word in candidate if float(word["x1"]) <= split_x]
            c_right = [word for word in candidate if float(word["x0"]) >= split_x]
            c_top, _, _ = _line_span(candidate)
            if c_left and c_right:
                _, prev_bottom, prev_height = _line_span(band[-1])
                if c_top - prev_bottom > max(24.0, 2.5 * prev_height):
                    break
                last_left = c_left
                last_right = c_right
            else:
                ref_line = last_left if c_left else last_right
                _, ref_bottom, ref_height = _line_span(ref_line)
                if c_top - ref_bottom > max(8.0, 1.0 * ref_height):
                    break
                if c_left:
                    last_left = c_left
                else:
                    last_right = c_right
            band.append(candidate)
            gutter = next_gutter
            end_index += 1

        split_x = (gutter[0] + gutter[1]) / 2.0
        gutter_width = gutter[1] - gutter[0]
        left_lines = [words for line in band if (words := [w for w in line if float(w["x1"]) <= split_x])]
        right_lines = [words for line in band if (words := [w for w in line if float(w["x0"]) >= split_x])]
        caption_pair = _is_caption_pair(left_lines, right_lines)
        gutter_ok = gutter_width >= min_gutter or (
            gutter_width >= 2.2 * _median_intra_side_gap(band, split_x)
            and (caption_pair or _mean_split_gap(band, split_x) >= max(24.0, 0.04 * page_width))
        )
        is_prose_columns = (
            gutter_ok
            and (
                (
                    len(left_lines) >= 2
                    and len(right_lines) >= 2
                    and sum(len(line) for line in left_lines) >= 4
                    and sum(len(line) for line in right_lines) >= 4
                    and max(len(line) for line in left_lines) >= 3
                    and max(len(line) for line in right_lines) >= 3
                )
                or (
                    caption_pair
                    and len(left_lines) >= 1
                    and len(right_lines) >= 1
                    and sum(len(line) for line in left_lines) >= 2
                    and sum(len(line) for line in right_lines) >= 2
                )
            )
            and not _has_tabular_subcolumns(left_lines, min_gutter)
            and not _has_tabular_subcolumns(right_lines, min_gutter)
            and not overlaps_table(band)
        )
        if is_prose_columns:
            had_multicolumn = True
            for side in (left_lines, right_lines):
                for line in side:
                    emitted.append(" ".join(word["text"] for word in line))
            index = end_index
        else:
            emitted.append(" ".join(word["text"] for word in lines[index]))
            index += 1

    if not had_multicolumn:
        return page.extract_text() or ""
    return "\n".join(emitted)


def extract_pdf(path: Path, doc_id: str, next_id: int) -> tuple[list[dict[str, Any]], int]:
    chunks: list[dict[str, Any]] = []
    fallback_reader: PdfReader | None = None
    with pdfplumber.open(path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            text = normalize_text(_extract_pdf_page_text(page))
            if not text:
                if fallback_reader is None:
                    fallback_reader = PdfReader(str(path))
                text = normalize_text(fallback_reader.pages[page_index - 1].extract_text() or "")
            if not text:
                continue
            chunks.append(
                {
                    "chunk_id": f"{doc_id}-page-{page_index:04d}",
                    "doc_id": doc_id,
                    "document_id": doc_id,
                    "file": path.name,
                    "filename": path.name,
                    "source_kind": "pdf",
                    "source_type": "pdf",
                    "page": page_index,
                    "text": text,
                }
            )
            next_id += 1
    return chunks, next_id


def extract_txt(path: Path, doc_id: str, next_id: int) -> tuple[list[dict[str, Any]], int]:
    text = normalize_text(path.read_text(encoding="utf-8"))
    if not text:
        return [], next_id
    return (
        [
            {
                "chunk_id": f"{doc_id}-text-0001",
                "doc_id": doc_id,
                "document_id": doc_id,
                "file": path.name,
                "filename": path.name,
                "source_kind": "txt",
                "source_type": "txt",
                "text": text,
            }
        ],
        next_id + 1,
    )


def source_agent(input_paths: list[Path], doc_id: str, *, max_chunk_chars: int = 2000) -> dict[str, Any]:
    if not input_paths:
        raise PipelineError("source extraction requires at least one report file")
    paths = [resolve_path(path) for path in input_paths]
    parents = {path.parent for path in paths}
    if len(parents) != 1:
        raise PipelineError("files for one report must be selected from one input directory")
    for path in paths:
        if not path.is_file():
            raise PipelineError(f"report file does not exist: {path}")
        if path.suffix.lower() not in {".docx", ".pdf", ".txt"}:
            raise PipelineError(f"unsupported report file: {path.name}")
    chunks: list[dict[str, Any]] = []
    next_id = 1
    documents: list[dict[str, str]] = []
    for path in sorted(paths):
        document_id = stable_document_id(doc_id, path)
        documents.append({"document_id": document_id, "filename": path.name, "source_type": path.suffix.lower()[1:]})
        suffix = path.suffix.lower()
        if suffix == ".docx":
            new_chunks, next_id = extract_docx(path, document_id, next_id)
        elif suffix == ".pdf":
            new_chunks, next_id = extract_pdf(path, document_id, next_id)
        elif suffix == ".txt":
            new_chunks, next_id = extract_txt(path, document_id, next_id)
        else:
            continue
        chunks.extend(new_chunks)
    if not chunks:
        raise PipelineError("source extraction produced no usable chunks")
    chunks = split_source_chunks(chunks, max_chunk_chars)
    return {
        "doc_id": doc_id,
        "report_id": doc_id,
        "status": "pass",
        "files": [path.name for path in sorted(paths)],
        "documents": documents,
        "file_association": (
            "The selected input directory is one report boundary; each supported file directly in it is an explicitly "
            "selected part of that report and receives its own document_id. Directories are not recursively combined."
        ),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
