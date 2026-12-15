from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any

from ..config import PipelineConfig, effective_concurrency
from ..core import normalize_text
from ..errors import PipelineError
from ..language import language_prompt_context
from ..llm import ChatClient
from ..payloads import affected_segment_ids, correction_payload, resolve_chunk_ids, segment_payload, source_payload, text_payload
from ..schemas import (
    CitationQuoteMismatch,
    citation_verification_response_schema,
    consolidation_response_schema,
    segment_response_schema,
    validate_segment_chain,
)


EVENT_STAGE_RULES = """
Produce a concise causal account of the main hazard event. A segment represents a major physical process or functional
stage at the level an expert would use in an event-summary table, not an individual observation.
Include event-specific preconditions, triggers, material mobilization, movement, deposition, channel changes,
infrastructure impacts, and post-event redistribution when supported. Exclude historical events, general background,
emergency notifications, evacuation accounts, and unrelated neighboring events. Include background only when the
source explicitly connects it to the main event's development. Preserve relevant independent branches.
Merge observations describing the same process and causal role across the report, including summaries and captions.
Keep measurements, named locations, and individual damaged objects within the relevant stage with supporting citations;
they do not independently justify more segments. Separate stages when merging would hide a meaningful difference in
mechanism, causal role, or outcome: for example erosion versus deposition, or a small precursor flow versus the main flow.
Multiple discharge waves may share a stage unless different causes or consequences matter to understanding the event.
For a single event of moderate complexity, approximately 8-12 segments is guidance for the complete report, not a quota
for each batch or a hard limit. Do not invent stages or merge distinct mechanisms to reach a target count.
Order by supported chronology and causal relationships, not first appearance in the report. Do not invent causal links.
Before returning, remove repeated stages and check that every segment adds a distinct part of the event's explanation.
""".strip()


SEGMENTATION_PROMPT = """
Extract evidence for major stages of the main hazard event from the supplied source, allowing relevant independent branches.
Final grouping occurs across the whole document; within this batch, merge repeated observations of the same stage. Return JSON only as
{"segments":[{"segment":1,"causal_order":1,"predecessor_segment_ids":[],"event":"...","process":"...","evidence":[{"chunk_id":"...","quote":"..."}]}]}.

Rules:
- A segment is one distinct causal-process step: what happened, why it happened, or what it caused. It is not every sentence, number, observation, or location.
- Order causes before their evidenced effects. Use contiguous causal_order values beginning at 1; this is a list order, not proof of causation. segment is a positive integer ID; Python preserves IDs for unchanged steps across revisions.
- predecessor_segment_ids may be empty, including for later steps; otherwise cite only real, earlier segment numbers whose direct causal relationship is supported by source evidence. Chronological order, adjacent sentences, or a shared location alone do not prove causation. Preserve uncertain causal claims as uncertain rather than adding established links. Independent branches and multiple roots are valid.
- Every segment needs at least one evidence citation. Use only supplied chunk IDs and copy an exact quote or a whitespace-normalized substring from that chunk.
- Use translated_text for semantic interpretation. When translation_applied is false, this is original-language passthrough: interpret all minority-language passages directly, including German, French, Italian, and mixed text. Do not omit them. event and process must always be written in English.
- When no separate translated_text is supplied, interpret text directly in its original language; identical translations are omitted. Chunk and document IDs are request-local. Respect document boundaries, filenames, and source locations.
- Evidence quote must remain in the original source language: copy it only from the chunk's text field, never from translated_text.
- PDF extraction may contain replacement characters (�) or broken words. Quote a short contiguous fragment exactly as supplied in text; do not repair its spelling or accents in the quote.
- Merge repeated descriptions and quantities for the same causal step and retain every useful citation. Merge a cause with its immediate consequence only when the reference abstraction treats them as one statement.
- Separate materially different causal steps, especially when causal role, structure interaction, or erosion/transport/deposition/connectivity changes.
- Reconcile facts across the whole input. Do not invent a step or evidence to reach a desired count. An empty batch may return an empty segments list.
- Keep event and process concise. Preserve named torrents, rivers, structures, and causal meaning.
- For full rerun corrections, start with review_issues and previous_answer; reuse supported previous work while
  re-extracting all supplied source. Return only steps evidenced by this batch, using its supplied chunk IDs.
  Correction chunk IDs are permanent source IDs; review_chunk_references resolves local IDs in reviewer feedback.

Representative Schnannerbach example:
Input chunks: c1="Previous landslide deposits were remobilized into the main channel. Feeder channels delivered large sediment volumes into Schnannerbach.";
c2="The sediment retention basin filled and was overtopped by debris flow.";
c3="The bridge near the Rosanna River became blocked by debris. Backflow from the Rosanna River caused upstream flooding."
Output: {"segments":[
 {"segment":1,"causal_order":1,"predecessor_segment_ids":[],"event":"Schnannerbach","process":"Previous landslide deposits remobilized into the main channel","evidence":[{"chunk_id":"c1","quote":"Previous landslide deposits were remobilized into the main channel"}]},
 {"segment":2,"causal_order":2,"predecessor_segment_ids":[],"event":"Schnannerbach","process":"Feeder channels delivered large sediment volumes into Schnannerbach","evidence":[{"chunk_id":"c1","quote":"Feeder channels delivered large sediment volumes into Schnannerbach"}]},
 {"segment":3,"causal_order":3,"predecessor_segment_ids":[],"event":"Schnannerbach","process":"Sediment retention basin filled and was overtopped by debris flow","evidence":[{"chunk_id":"c2","quote":"The sediment retention basin filled and was overtopped by debris flow"}]},
 {"segment":4,"causal_order":4,"predecessor_segment_ids":[],"event":"Schnannerbach","process":"Bridge near Rosanna River became blocked by debris","evidence":[{"chunk_id":"c3","quote":"The bridge near the Rosanna River became blocked by debris"}]},
 {"segment":5,"causal_order":5,"predecessor_segment_ids":[],"event":"Schnannerbach","process":"Backflow from Rosanna River caused upstream flooding","evidence":[{"chunk_id":"c3","quote":"Backflow from the Rosanna River caused upstream flooding"}]}
]}
These observations do not establish links between segments. Segment 5 preserves the stated backflow-to-flooding cause
within one step; the input does not say that the bridge blockage caused the backflow.

Chronology/branch example:
Input: c1="At noon, a rockfall damaged a road. Later, heavy rain mobilized sediment in an unrelated tributary.
That mobilized sediment filled the tributary's retention basin. Separately, coastal waves eroded a bank."
Steps in list order (each with a quote of its corresponding input sentence):
1 road damage, predecessors=[]; 2 tributary sediment mobilization, predecessors=[];
3 tributary basin filling, predecessors=[2]; 4 coastal bank erosion, predecessors=[].
"Later" establishes timing, not a 1->2 cause. Only the explicit "That mobilized sediment" supports 2->3.
This example illustrates link validity only; unrelated events are excluded from a main-event summary.
""".strip() + "\n\n" + EVENT_STAGE_RULES


CONSOLIDATION_PROMPT = """
Consolidate the supplied batch-level causal steps into one coherent report-level chain. Return JSON only with segments and excluded_observations.
For each output segment, provide segment, causal_order, predecessor_segment_ids, event, process, and source_segment_ids.
Use contiguous segment and causal_order values beginning at 1. Account for every input source segment exactly once:
assign its ID to one output segment's source_segment_ids, or to excluded_observations as
{"source_segment_id":1,"reason":"Specific reason this observation is outside the main event summary"}.
Return excluded_observations=[] when nothing is excluded. Merge repeated observations of the same major stage;
do not exclude useful evidence merely to reach a target count. Preserve distinct major stages,
order evidenced causes before effects, and use only earlier output segment numbers as predecessors when the supplied
evidence supports a direct causal link. Chronology, adjacency, or shared location alone does not establish causation;
preserve uncertainty, independent branches, and empty predecessor lists, including for later steps. Write event and process in English.
Do not return evidence quotes: Python attaches every original citation from the listed source_segment_ids.
Do not invent facts or source IDs.
When review_issues and previous_answer are supplied, preserve all feedback while reassessing the complete chain's
consequences and predecessor links. Current batch_segments are the source steps to consolidate; their IDs may differ
from previous_answer. Categorization feedback informs causal meaning; Python reassesses labels afterward.
""".strip() + "\n\n" + EVENT_STAGE_RULES


CITATION_VERIFICATION_PROMPT = """
Check one nonliteral evidence citation against short fragments of the original extracted source text. The cited wording
may join text from two adjacent pages or from noncontinuous table cells. Decide whether the selected fragments together
actually support the segment's process in meaning, not merely share keywords. Do not infer facts absent from the source.
If supported, return supported=true and the smallest set of 1-3 fragment_ids that substantiate it. Fragments may come
from the cited page and its immediate neighbors. If not clearly supported, return supported=false and fragment_ids=[].
Return only JSON with supported, fragment_ids, and a concise reason. Python will cite the exact selected source fragments.
""".strip()


SEGMENT_CORRECTION_PROMPT = """
Start with the defects in review_issues and revise previous_answer's existing report chain. Return the COMPLETE revised
chain, retaining valid steps and citations. Follow each affected step's consequences across the whole chain, including
other affected segments and their predecessor links. You may add, remove, merge, reorder, or change steps anywhere
when the supplied source supports it. Keep unchanged step IDs; use new unique positive IDs for added steps.
Segmentation and categorization feedback may coexist: preserve the meaning needed to reassess labels, but return
only segments; Python categorizes the result separately. Copy evidence from original text, preserving source provenance.
Correction chunk IDs are permanent source IDs shared with previous_answer. Do not treat feedback as authority over evidence.
""".strip()


def batch_chunks(chunks: list[dict[str, Any]], max_chars: int) -> list[list[dict[str, Any]]]:
    """Budget the text fields actually sent; the client caps the full JSON request."""
    if max_chars < 1:
        raise PipelineError("batch character limit must be positive")
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_size = 0
    for chunk in chunks:
        size = sum(len(text) for text in text_payload(chunk).values())
        if size > max_chars:
            raise PipelineError(
                f"chunk {chunk['chunk_id']} contains {size} text characters, exceeding the "
                f"{max_chars} batch limit; re-extract with smaller source chunks or increase the limit"
            )
        if current and current_size + size > max_chars:
            batches.append(current)
            current, current_size = [], 0
        current.append(chunk)
        current_size += size
    if current:
        batches.append(current)
    return batches


def select_semantic_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compatibility hook: every source chunk is now semantically eligible."""
    return chunks


def _normalized_citation(citation: dict[str, Any]) -> dict[str, str]:
    return {"chunk_id": normalize_text(citation["chunk_id"]), "quote": normalize_text(citation["quote"])}


def _reindex_chain(items: list[dict[str, Any]], start: int = 1) -> list[dict[str, Any]]:
    ordered = sorted(items, key=lambda item: item["causal_order"])
    mapping = {item["segment"]: start + index for index, item in enumerate(ordered)}
    result: list[dict[str, Any]] = []
    for index, item in enumerate(ordered):
        result.append(
            {
                "segment": start + index,
                "causal_order": start + index,
                "predecessor_segment_ids": [mapping[value] for value in item["predecessor_segment_ids"]],
                "event": normalize_text(item["event"]),
                "process": normalize_text(item["process"]),
                "evidence": [_normalized_citation(citation) for citation in item["evidence"]],
            }
        )
    return result


def consolidate_exact_duplicates(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge exact normalized event/process duplicates without losing citations."""
    if not items:
        return []
    kept: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    old_to_kept: dict[int, int] = {}
    for item in sorted(deepcopy(items), key=lambda value: value["causal_order"]):
        key = (normalize_text(item["event"]).casefold(), normalize_text(item["process"]).casefold())
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = item
            kept.append(item)
            old_to_kept[item["segment"]] = item["segment"]
            continue
        old_to_kept[item["segment"]] = existing["segment"]
        citations = {(value["chunk_id"], value["quote"]) for value in existing["evidence"]}
        for citation in item["evidence"]:
            normalized = _normalized_citation(citation)
            key_citation = (normalized["chunk_id"], normalized["quote"])
            if key_citation not in citations:
                existing["evidence"].append(normalized)
                citations.add(key_citation)
    for item in kept:
        item["predecessor_segment_ids"] = list(
            dict.fromkeys(
                old_to_kept.get(value, value)
                for value in item["predecessor_segment_ids"]
                if old_to_kept.get(value, value) != item["segment"]
            )
        )
    return _reindex_chain(kept)


def _restore_consolidated_evidence(
    payload: Any, preliminary: list[dict[str, Any]], source: dict[str, Any]
) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError("consolidation must return a segments list")
    by_id = {item["segment"]: item for item in preliminary}
    used: list[int] = []
    result: list[dict[str, Any]] = []
    for row in payload["segments"]:
        if not isinstance(row, dict) or not isinstance(row.get("source_segment_ids"), list) or not row["source_segment_ids"]:
            raise ValueError("each consolidated segment needs source_segment_ids")
        citations: list[dict[str, str]] = []
        for source_id in row["source_segment_ids"]:
            if type(source_id) is not int or source_id not in by_id:
                raise ValueError(f"consolidation cites unknown source segment {source_id}")
            used.append(source_id)
            for citation in by_id[source_id]["evidence"]:
                if citation not in citations:
                    citations.append(deepcopy(citation))
        result.append({key: row[key] for key in ("segment", "causal_order", "predecessor_segment_ids", "event", "process")} | {"evidence": citations})
    excluded = payload.get("excluded_observations")
    if not isinstance(excluded, list):
        raise ValueError("consolidation needs an excluded_observations list")
    for observation in excluded:
        if not isinstance(observation, dict):
            raise ValueError("excluded observation must be an object")
        source_id = observation.get("source_segment_id")
        if type(source_id) is not int or source_id not in by_id:
            raise ValueError(f"exclusion cites unknown source segment {source_id}")
        reason = observation.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("excluded observation needs a nonempty reason")
        used.append(source_id)
    missing = set(by_id) - set(used)
    if missing:
        detail = "; ".join(f"{source_id}: {by_id[source_id]['evidence'][0]['quote']!r}" for source_id in sorted(missing))
        raise ValueError(f"consolidation dropped source segment(s) and evidence citation(s): {detail}")
    if len(used) != len(set(used)):
        raise ValueError("consolidation used a source segment more than once")
    validate_segment_chain({"segments": result}, source)
    return result


def _verify_nonliteral_citation(
    client: ChatClient,
    item: dict[str, Any],
    mismatch: CitationQuoteMismatch,
    chunks: list[dict[str, Any]],
) -> list[dict[str, str]]:
    source_index = next(index for index, chunk in enumerate(chunks) if normalize_text(chunk["chunk_id"]) == mismatch.chunk_id)
    cited = chunks[source_index]
    source_document = (cited.get("document_id", cited.get("doc_id")), cited.get("filename", cited.get("file")))
    fragments: list[dict[str, Any]] = []
    for index in range(max(0, source_index - 1), min(len(chunks), source_index + 2)):
        chunk = chunks[index]
        if (chunk.get("document_id", chunk.get("doc_id")), chunk.get("filename", chunk.get("file"))) != source_document:
            continue
        content = normalize_text(chunk["text"])
        for start in range(0, len(content), 250):
            fragment = content[start:start + 350]
            if fragment and (len(fragment) >= 40 or start == 0):
                fragments.append({
                    "fragment_id": f"f{len(fragments) + 1}",
                    "chunk_id": chunk["chunk_id"],
                    "text": fragment,
                    "cited_chunk": chunk["chunk_id"] == mismatch.chunk_id,
                    **{key: chunk[key] for key in ("page", "paragraph", "table", "table_path", "row", "cell", "char_start", "char_end")
                       if key in chunk},
                })
    by_id = {fragment["fragment_id"]: fragment for fragment in fragments}

    def validate(response: Any) -> None:
        if not isinstance(response, dict) or type(response.get("supported")) is not bool:
            raise ValueError("citation verification needs a supported boolean")
        if not isinstance(response.get("reason"), str):
            raise ValueError("citation verification needs a reason")
        ids = response.get("fragment_ids")
        if not isinstance(ids, list) or any(not isinstance(value, str) or value not in by_id for value in ids):
            raise ValueError("citation verification returned unknown fragment IDs")
        if len(ids) != len(set(ids)) or (response["supported"] and not 1 <= len(ids) <= 3):
            raise ValueError("citation verification needs 1-3 unique supporting fragments")
        if not response["supported"] and ids:
            raise ValueError("unsupported citations must not select fragments")

    response = client.complete_json(
        system_prompt=CITATION_VERIFICATION_PROMPT,
        user_payload={
            "event": item["event"], "process": item["process"],
            "proposed_quote": mismatch.quote,
            "filename": chunks[source_index].get("filename", chunks[source_index].get("file", "")),
            "fragments": [{key: value for key, value in fragment.items() if key != "chunk_id"} for fragment in fragments],
        },
        validate=validate,
        response_schema=citation_verification_response_schema(),
        timeout_seconds=120,
        total_timeout_seconds=300,
    )
    if not response["supported"]:
        raise ValueError(f"segment {mismatch.segment} citation is not supported by the cited or adjacent source pages")
    return [
        {"chunk_id": by_id[value]["chunk_id"], "quote": by_id[value]["text"]}
        for value in response["fragment_ids"]
    ]


def stabilize_segment_ids(
    revised: dict[str, Any], previous: dict[str, Any]
) -> dict[str, Any]:
    """Retain IDs for unchanged causal steps while allowing order to change."""
    result = deepcopy(revised)
    previous_by_key = {
        (normalize_text(item["event"]).casefold(), normalize_text(item["process"]).casefold()): int(
            item["segment"]
        )
        for item in previous["segments"]
    }
    next_id = max((int(item["segment"]) for item in previous["segments"]), default=0) + 1
    assigned: set[int] = set()
    mapping: dict[int, int] = {}
    for item in sorted(result["segments"], key=lambda value: value["causal_order"]):
        key = (normalize_text(item["event"]).casefold(), normalize_text(item["process"]).casefold())
        stable_id = previous_by_key.get(key)
        if stable_id is None or stable_id in assigned:
            stable_id = next_id
            next_id += 1
        mapping[int(item["segment"])] = stable_id
        assigned.add(stable_id)
    for item in result["segments"]:
        original_id = int(item["segment"])
        item["segment"] = mapping[original_id]
        item["predecessor_segment_ids"] = [mapping[int(value)] for value in item["predecessor_segment_ids"]]
    return result


def collect_segments_from_chunks(
    client: ChatClient,
    *,
    doc_id: str,
    chunks: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    seen: set[tuple[str, str]] | None = None,
    max_chars: int,
    starting_batch_index: int = 1,
    correction_instruction: str | None = None,
    language_context: dict[str, Any] | None = None,
    correction: dict[str, Any] | None = None,
    revise_chain: bool = False,
    config: PipelineConfig | None = None,
    source_meta: dict[str, Any] | None = None,
) -> int:
    batches = batch_chunks(chunks, max_chars)

    def _run_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        projected, references = source_payload(batch, language_context, permanent_ids=bool(correction))
        validated_segments: list[dict[str, Any]] = []
        glossary_terms: list[dict[str, str]] = []
        system_prompt = SEGMENTATION_PROMPT + ("\n\n" + SEGMENT_CORRECTION_PROMPT if revise_chain else "")
        if config is None or config.glossary_in_prompts:
            from .translation_agent import GLOSSARY_PROMPT_GUIDANCE, glossary_for_chunks

            glossary_terms = glossary_for_chunks(batch, source_meta)
            if glossary_terms:
                system_prompt = system_prompt + "\n\n" + GLOSSARY_PROMPT_GUIDANCE

        def validate(payload: Any) -> None:
            payload = resolve_chunk_ids(payload, references)
            batch_ids = {normalize_text(chunk["chunk_id"]) for chunk in batch}
            for item in payload["segments"]:
                for citation in item["evidence"]:
                    if normalize_text(citation["chunk_id"]) not in batch_ids:
                        raise ValueError(f"segment {item['segment']} cites unknown chunk {citation['chunk_id']}")
            for _ in range(sum(len(item["evidence"]) for item in payload["segments"]) + 1):
                try:
                    validate_segment_chain(payload, {"chunks": chunks})
                    validated_segments[:] = payload["segments"]
                    return
                except CitationQuoteMismatch as mismatch:
                    item = next(value for value in payload["segments"] if value["segment"] == mismatch.segment)
                    index = next(
                        index for index, citation in enumerate(item["evidence"])
                        if normalize_text(citation["chunk_id"]) == mismatch.chunk_id
                        and normalize_text(citation["quote"]) == mismatch.quote
                    )
                    item["evidence"][index:index + 1] = _verify_nonliteral_citation(client, item, mismatch, chunks)
            raise ValueError("citation verification did not resolve all nonliteral quotes")

        client.complete_json(
            system_prompt=system_prompt,
            user_payload={
                **({"terminology_mappings": glossary_terms} if glossary_terms else {}),
                **projected,
                **(correction or {}),
                "correction_instruction": normalize_text(correction_instruction or "") or None,
            },
            validate=validate,
            response_schema=segment_response_schema(),
        )
        return validated_segments

    workers = min(len(batches), effective_concurrency(config, client)) if config is not None and len(batches) > 1 else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_batch, batch) for batch in batches]
            try:
                batch_results = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    else:
        batch_results = [_run_batch(batch) for batch in batches]

    batch_index = starting_batch_index
    for validated_segments in batch_results:
        reindexed = _reindex_chain(validated_segments, len(segments) + 1)
        segments.extend(reindexed)
        batch_index += 1
    return batch_index


def segment_agent(
    client: ChatClient,
    source: dict[str, Any],
    config: PipelineConfig,
    correction_instruction: str | None = None,
    *,
    previous_answer: dict[str, Any] | None = None,
    review_issues: list[dict[str, Any]] | None = None,
    previous_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chunks = select_semantic_chunks(source["chunks"])
    correction = correction_payload(previous_source or source, previous_answer or {}, review_issues) if review_issues else None
    scoped = previous_answer and affected_segment_ids(
        [issue for issue in review_issues or [] if issue["stage"] in {"translation", "segmentation"}], previous_answer,
    ) is not None
    if scoped:
        revised: list[dict[str, Any]] = []
        try:
            collect_segments_from_chunks(
                client, doc_id=source["doc_id"], chunks=chunks, segments=revised,
                max_chars=max(config.batch_max_chars, sum(sum(len(text) for text in text_payload(chunk).values()) for chunk in chunks)),
                correction_instruction=correction_instruction, correction=correction, revise_chain=True,
                language_context=language_prompt_context(source), config=config, source_meta=source,
            )
        except PipelineError as exc:
            if "exceeding max_request_chars=" not in str(exc):
                raise
            # The complete repair request is too large; use the normal batched full rerun.
        else:
            if not revised:
                raise PipelineError("segment correction produced no causal-process segments")
            return {"doc_id": source["doc_id"], "status": "pass", "segments": revised}
    max_chars = config.batch_max_chars
    batches = batch_chunks(chunks, max_chars)
    preliminary: list[dict[str, Any]] = []
    collect_segments_from_chunks(
        client,
        doc_id=source["doc_id"],
        chunks=chunks,
        segments=preliminary,
        max_chars=max_chars,
        correction_instruction=correction_instruction,
        language_context=language_prompt_context(source),
        correction=correction,
        config=config,
        source_meta=source,
    )
    preliminary = consolidate_exact_duplicates(preliminary)
    validate_segment_chain({"segments": preliminary}, source)

    segments = preliminary
    audit: dict[str, Any] = {}
    if len(batches) > 1:
        def validate_consolidated(payload: Any) -> None:
            _restore_consolidated_evidence(payload, preliminary, source)

        consolidated = client.complete_json(
            system_prompt=CONSOLIDATION_PROMPT,
            user_payload={
                "batch_segments": segment_payload(preliminary, references={citation["chunk_id"]: citation["chunk_id"]
                    for item in preliminary for citation in item["evidence"]} if correction else None),
                **(correction or {}),
                "correction_instruction": normalize_text(correction_instruction or "") or None,
            },
            validate=validate_consolidated,
            response_schema=consolidation_response_schema(),
        )
        audit = {"consolidation_audit": {"input_segments": preliminary, **deepcopy(consolidated)}}
        segments = consolidate_exact_duplicates(_restore_consolidated_evidence(consolidated, preliminary, source))
        validate_segment_chain({"segments": segments}, source)

    if not segments:
        raise PipelineError("segment agent produced no causal-process segments")
    return {"doc_id": source["doc_id"], "status": "pass", "segments": segments, **audit}
