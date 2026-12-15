"""Small offline research smoke check. Run with python test_regressions.py."""

import csv
import importlib
import json
import os
import re
import shutil
import socket
import urllib.request
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from docx import Document
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from multi_hazard_pipeline import core, human_review, language, pipeline, splitter, web
from multi_hazard_pipeline.agents.classification_agent import _classification_prompt, classification_agent
from multi_hazard_pipeline.agents.review_agent import CHECK_NAMES, review_agent
from multi_hazard_pipeline.agents.segment_agent import (
    CONSOLIDATION_PROMPT, SEGMENTATION_PROMPT, batch_chunks, segment_agent, _verify_nonliteral_citation, _restore_consolidated_evidence,
)
from multi_hazard_pipeline.agents.source_agent import extract_pdf, source_agent, split_source_chunks
from multi_hazard_pipeline.agents.translation_agent import (
    filter_glossary_for_batch, load_translation_glossary, project_glossary, translation_agent,
)
from multi_hazard_pipeline.config import DEFAULT_CONFIG, TAXONOMY_DECISION_RULES
from multi_hazard_pipeline.core import read_json, resolve_path, restore_source_quote, write_json
from multi_hazard_pipeline.errors import PipelineError
from multi_hazard_pipeline.llm import ChatClient
from multi_hazard_pipeline.payloads import compact_json, resolve_chunk_ids, source_payload
from multi_hazard_pipeline.schemas import CitationQuoteMismatch, validate_segment_chain
from multi_hazard_pipeline.workspace import timing_statistics


class SmokeClient:
    """Fixed model responses; exercise the real stages without an API key."""

    def __init__(self):
        self.calls = []

    def complete_json(self, **kwargs):
        name = kwargs["response_schema"]["name"]
        data = kwargs["user_payload"]
        self.calls.append((name, data))
        if name == "translated_chunks":
            payload = {"translations": [
                {"chunk_id": chunk["chunk_id"], "source_language": chunk["source_language"],
                 "translated_text": "A debris flow reached the torrent."}
                for chunk in data["chunks"]
            ]}
            bad = deepcopy(payload)
            bad["translations"][0]["chunk_id"] = "c999999"
            with TestCase().assertRaises(ValueError):
                kwargs["validate"](bad)
        elif name == "causal_segments":
            payload = {"segments": [
                {"segment": number, "causal_order": number,
                 "predecessor_segment_ids": [] if number == 1 else [number - 1],
                 "event": "Catchment storm", "process": chunk.get("translated_text", chunk["text"]),
                 "evidence": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}]}
                for number, chunk in enumerate(data["chunks"], start=1)
            ]}
            bad = deepcopy(payload)
            bad["segments"][0]["evidence"][0]["chunk_id"] = "c999999"
            with TestCase().assertRaises(ValueError):
                kwargs["validate"](bad)
        elif name == "classified_segments":
            payload = {"rows": [
                {"segment": item["segment"],
                 "generalized_category": "Material Mobilization" if index == 0 else "Negative Impact on permanent or temporary infrastructure",
                 "interaction_type": "Process-process" if index == 0 else "Process-structure",
                 "sediment_transport_phase": "Erosion" if index == 0 else "Dysconnectivity",
                 "classification_rationale": ["Rainfall recruits sediment." if index == 0 else "Debris blocks the bridge."]}
                for index, item in enumerate(data["segments"])
            ]}
            with TestCase().assertRaises(ValueError):
                kwargs["validate"]({"rows": payload["rows"][:-1]})
            with TestCase().assertRaises(ValueError):
                kwargs["validate"]({"rows": [payload["rows"][0]] * 2})
        elif name == "consolidated_causal_segments":
            payload = {"segments": [
                {key: item[key] for key in ("segment", "causal_order", "predecessor_segment_ids", "event", "process")}
                | {"source_segment_ids": [item["segment"]]}
                for item in data["batch_segments"]
            ], "excluded_observations": []}
        elif name == "whole_report_evaluation":
            assert len(data["candidate_report"]["rows"]) == len(data["source_chunks"])
            chunks = {chunk["chunk_id"]: chunk for chunk in data["source_chunks"]}
            for row in data["candidate_report"]["rows"]:
                for citation in row["evidence"]:
                    assert set(citation) == {"chunk_id", "quote"}
                    assert citation["quote"] in chunks[citation["chunk_id"]]["text"]
            payload = {"status": "pass", "summary": "Synthetic chain is coherent.",
                       "issues": [], "checks": dict.fromkeys(CHECK_NAMES, True)}
        else:
            raise AssertionError(f"Unexpected model call: {name}")
        kwargs["validate"](payload)
        return payload


def check_extraction_and_translation(root):
    inputs = root / "input"
    inputs.mkdir()
    path = inputs / "report.docx"
    document = Document()
    document.add_paragraph("Heavy rainfall mobilized sediment into the channel.")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "The bridge became blocked by debris."
    document.save(path)
    source = source_agent([path], "report")
    assert [chunk["text"] for chunk in source["chunks"]] == [
        "Heavy rainfall mobilized sediment into the channel.", "The bridge became blocked by debris.",
    ]
    assert source["chunks"][0]["paragraph"] == 1
    assert source["chunks"][1]["table"] == source["chunks"][1]["cell"] == 1
    split = split_source_chunks(source["chunks"], 20)
    assert "".join(chunk["text"] for chunk in split) == "".join(chunk["text"] for chunk in source["chunks"])
    assert len({chunk["chunk_id"] for chunk in split}) == len(split)

    client = SmokeClient()
    translated = translation_agent(client, source)
    assert not client.calls
    assert [chunk["translated_text"] for chunk in translated["chunks"]] == [chunk["text"] for chunk in source["chunks"]]
    for original, chunk in zip(source["chunks"], translated["chunks"], strict=True):
        assert all(chunk[key] == value for key, value in original.items())

    german = deepcopy(source)
    german["chunks"] = [german["chunks"][0]]
    german["chunks"][0]["text"] = "Ein Murgang erreichte den Bach; eine Hangmure blieb am Hang."
    translated = translation_agent(client, german)
    assert translated["chunks"][0]["text"] == german["chunks"][0]["text"]
    assert translated["chunks"][0]["paragraph"] == 1
    assert translated["chunks"][0]["translated_text"] == "A debris flow reached the torrent."
    before = deepcopy(translated)
    chain = segment_agent(client, translated, DEFAULT_CONFIG)
    assert translated == before
    assert chain["segments"][0]["evidence"][0]["chunk_id"] == german["chunks"][0]["chunk_id"]
    validate_segment_chain(chain, german)
    glossary = client.calls[0][1]["terminology_mappings"]
    assert all(set(row) == {"English", "German"} for row in glossary)
    assert next(row for row in glossary if row["German"] == "Murgang")["English"] == "debris flow"
    assert language.majority_decision(100, 76, 0, .75)["decision"] == "skip_translation"
    assert language.majority_decision(100, 75, 0, .75)["decision"] == "translate"
    assert language.majority_decision(100, 70, 20, .75)["decision"] == "unresolved"
    return inputs


def check_model_payloads(root):
    chunks = [
        {"chunk_id": "permanent-document-one-page-1", "document_id": "document-one",
         "filename": "Köln.pdf", "source_type": "pdf", "page": 1, "text": "Überflutung.",
         "translated_text": "Flooding.", "source_language": "German"},
        {"chunk_id": "permanent-document-two-page-1", "document_id": "document-two",
         "filename": "Other.pdf", "source_type": "pdf", "page": 1, "text": "Sediment moved.",
         "translated_text": "Sediment moved.", "parent_chunk_id": "parent-two", "char_start": 0, "char_end": 15},
    ]
    original = deepcopy(chunks)
    projected, references = source_payload(chunks)
    assert chunks == original
    assert source_payload(chunks) == (projected, references)
    assert references == {"c1": chunks[0]["chunk_id"], "c2": chunks[1]["chunk_id"]}
    assert projected["chunks"][0]["translated_text"] == "Flooding."
    assert "translated_text" not in projected["chunks"][1]
    assert [item["document_id"] for item in projected["chunks"]] == ["d1", "d2"]
    assert [item["page"] for item in projected["chunks"]] == [1, 1]
    assert projected["documents"][0]["filename"] == "Köln.pdf"
    assert projected["chunks"][1]["char_start"] == 0
    assert projected["chunks"][1]["char_end"] == 15
    legacy = deepcopy(chunks)
    for chunk in legacy:
        del chunk["document_id"]
        chunk["doc_id"] = "one-report"
    assert len(source_payload(legacy)[0]["documents"]) == 2
    assert "Überflutung" in compact_json(projected) and "\\u" not in compact_json(projected)
    assert compact_json({"x": [1, 2]}) == '{"x":[1,2]}'
    assert batch_chunks(chunks, 36) == [chunks]  # 12 + 9 + 15; passthrough counted once.
    with TestCase().assertRaises(PipelineError):
        batch_chunks(chunks, 19)
    response = {"translations": [{"chunk_id": "c2", "translated_text": "Sediment moved."}]}
    resolved = resolve_chunk_ids(response, references, translations=True)
    assert resolved["translations"][0]["chunk_id"] == chunks[1]["chunk_id"]
    assert response["translations"][0]["chunk_id"] == "c2"
    for bad in ("c3", chunks[0]["chunk_id"]):
        with TestCase().assertRaises(ValueError):
            resolve_chunk_ids({"translations": [{"chunk_id": bad}]}, references, translations=True)

    client = SmokeClient()
    chain = segment_agent(client, {"doc_id": "identity", "chunks": chunks}, replace(DEFAULT_CONFIG, batch_max_chars=21))
    assert [row["evidence"][0]["chunk_id"] for row in chain["segments"]] == [chunk["chunk_id"] for chunk in chunks]
    assert [data["chunks"][0]["chunk_id"] for name, data in client.calls if name == "causal_segments"] == ["c1", "c1"]
    validate_segment_chain(chain, {"chunks": chunks})
    assert chunks == original

    class WireResponse:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"ok":true}'

    def capture_wire(req, **kwargs):
        body = req.data.decode("utf-8")
        assert "Köln" in body and "\\u" not in body
        assert body == compact_json(json.loads(body))
        assert json.loads(body)["messages"][1]["content"] == compact_json(projected)
        return WireResponse()

    llm = ChatClient("offline", replace(DEFAULT_CONFIG.llm, api_base_url="https://offline.invalid"), root / "wire-timings.jsonl")
    with patch.object(urllib.request, "urlopen", capture_wire):
        assert llm.complete_json(system_prompt="Check", user_payload=projected,
                                 validate=lambda payload: None) == {"ok": True}
    assert json.loads(llm.timing_path.read_text(encoding="utf-8"))["input_chars"] == len(compact_json(projected))

    class FragmentClient:
        def complete_json(self, **kwargs):
            assert kwargs["timeout_seconds"] == 120 and kwargs["total_timeout_seconds"] == 300
            fragments = kwargs["user_payload"]["fragments"]
            assert len(fragments) == 1  # Adjacent text from a different document cannot repair this citation.
            assert fragments[0]["text"] == chunks[0]["text"] and fragments[0]["page"] == 1
            bad = {"supported": True, "fragment_ids": ["f999"], "reason": "Invented ID"}
            with TestCase().assertRaises(ValueError):
                kwargs["validate"](bad)
            result = {"supported": True, "fragment_ids": [fragments[0]["fragment_id"]], "reason": "Source supports it."}
            kwargs["validate"](result)
            return result

    repaired = _verify_nonliteral_citation(
        FragmentClient(), {"event": "Flood", "process": "Flooding"},
        CitationQuoteMismatch(1, chunks[0]["chunk_id"], "Nonliteral flooding"), chunks,
    )
    assert repaired == [{"chunk_id": chunks[0]["chunk_id"], "quote": chunks[0]["text"]}]
    assert _verify_nonliteral_citation(
        FragmentClient(), {"event": "Flood", "process": "Flooding"},
        CitationQuoteMismatch(1, legacy[0]["chunk_id"], "Nonliteral flooding"), legacy,
    ) == repaired


def check_pipeline_and_exports(root, inputs):
    client = SmokeClient()
    manifest = pipeline.run_pipeline(inputs, root / "runs", client=client)
    assert manifest["status"] == "awaiting_human_review", manifest.get("errors")
    run = Path(manifest["artifact_dir"])
    candidate = read_json(run / "candidate_report.json")
    source = read_json(run / "source.json")
    translated = read_json(run / "translated.json")
    assert source["chunks"] == [{key: value for key, value in chunk.items()
                                 if key not in {"translated_text", "source_language"}}
                                for chunk in translated["chunks"]]
    assert [name for name, _ in client.calls] == [
        "causal_segments", "classified_segments", "whole_report_evaluation",
    ]
    assert [row["process"] for row in candidate["rows"]] == [chunk["text"] for chunk in source["chunks"]]
    assert candidate["rows"][1]["evidence"][0]["provenance"]["table"] == 1
    assert [row["evidence"][0]["chunk_id"] for row in candidate["rows"]] == [chunk["chunk_id"] for chunk in source["chunks"]]
    segmentation_payload = client.calls[0][1]
    assert all("translated_text" not in chunk for chunk in segmentation_payload["chunks"])
    assert segmentation_payload["chunks"][1]["table"] == segmentation_payload["chunks"][1]["cell"] == 1
    assert "controlled_labels" not in client.calls[1][1]

    german_inputs = root / "german"
    german_inputs.mkdir()
    (german_inputs / "Murgang.txt").write_text("Ein Murgang erreichte den Bach; eine Hangmure blieb am Hang.", encoding="utf-8")

    # Default direct original-language mode: skips upstream translation, injects filtered domain glossary in prompts.
    direct_client = SmokeClient()
    german_direct = pipeline.run_pipeline(german_inputs, root / "direct-runs", client=direct_client)
    assert german_direct["status"] == "awaiting_human_review", german_direct.get("errors")
    assert german_direct["stages"]["translation"] == "skipped"
    assert [name for name, _ in direct_client.calls] == [
        "causal_segments", "classified_segments", "whole_report_evaluation",
    ]
    seg_glossary = direct_client.calls[0][1].get("terminology_mappings", [])
    assert any(entry.get("German") == "Murgang" for entry in seg_glossary)
    assert any(entry.get("German") == "Hangmure" for entry in seg_glossary)
    assert all("translated_text" not in chunk for chunk in direct_client.calls[0][1]["chunks"])
    assert direct_client.calls[1][1].get("terminology_mappings")
    assert direct_client.calls[2][1].get("terminology_mappings")
    direct_dir = Path(german_direct["artifact_dir"])
    direct_source = read_json(direct_dir / "source.json")
    direct_translated = read_json(direct_dir / "translated.json")
    assert direct_translated["chunks"][0]["translated_text"] == direct_source["chunks"][0]["text"]
    assert read_json(direct_dir / "candidate_report.json")["rows"][0]["evidence"][0]["chunk_id"] == direct_source["chunks"][0]["chunk_id"]

    # On-demand human-review translation translates chunks without mutating extraction/candidate artifacts.
    review_app = web.create_app(root / "direct-runs")
    review_app.config["REVIEW_TRANSLATION_CLIENT"] = SmokeClient()
    web_client = review_app.test_client()
    before_cand = read_json(direct_dir / "candidate_report.json")
    resp = web_client.post(f"/runs/{german_direct['run_id']}/translate-review", json={})
    assert resp.status_code == 200, resp.get_data(as_text=True)
    body = resp.get_json()
    cid = direct_source["chunks"][0]["chunk_id"]
    assert body["review_translations"]["chunks"][cid]["translated_text"] == "A debris flow reached the torrent."
    assert read_json(direct_dir / "candidate_report.json") == before_cand
    ws_resp = web_client.get(f"/runs/{german_direct['run_id']}/workspace").get_json()
    assert ws_resp["reader"]["review_translations"]["chunks"][cid]["translated_text"] == "A debris flow reached the torrent."

    # Opt-in pre-translation mode retains legacy upstream translation_agent behavior.
    pre_cfg = replace(DEFAULT_CONFIG, pre_translate=True)
    german_run = pipeline.run_pipeline(german_inputs, root / "translated-runs", config=pre_cfg, client=SmokeClient())
    assert german_run["status"] == "awaiting_human_review", german_run.get("errors")
    assert german_run["stages"]["translation"] == "completed"
    german_dir = Path(german_run["artifact_dir"])
    german_source = read_json(german_dir / "source.json")
    german_translated = read_json(german_dir / "translated.json")
    assert all(german_translated["chunks"][0][key] == value for key, value in german_source["chunks"][0].items())
    assert german_translated["chunks"][0]["translated_text"] == "A debris flow reached the torrent."
    assert read_json(german_dir / "candidate_report.json")["rows"][0]["evidence"][0]["chunk_id"] == german_source["chunks"][0]["chunk_id"]

    # Localization _page_view omits duplicate 'english' key when translated_text matches original text.
    from multi_hazard_pipeline.agents.localization_agent import Localizer
    stub = object.__new__(Localizer)
    stub.pages = [
        {"pdf_page": 1, "printed_page": "1", "text": "Ein Murgang.", "translated_text": "Ein Murgang."},
        {"pdf_page": 2, "printed_page": "2", "text": "Ein Murgang.", "translated_text": "A debris flow."},
    ]
    pv = stub._page_view([1, 2])
    assert "english" not in pv[0] and pv[0]["original"] == "Ein Murgang."
    assert pv[1]["english"] == "A debris flow." and pv[1]["original"] == "Ein Murgang."
    assert not (run / "final_rows.json").exists() and not (run / "final_rows.csv").exists()
    invalid = {"segments": deepcopy(candidate["rows"])}
    invalid["segments"][0]["evidence"][0]["quote"] = "Invented source evidence"
    with TestCase().assertRaises(ValueError):
        validate_segment_chain(invalid, source)

    edited = human_review.apply_candidate_edits(
        run, [{"segment": 1, "field": "interaction_type", "new_value": "Process-topography"}],
        client=client,
    )
    assert edited["status"] == "awaiting_human_review"
    candidate = read_json(run / "candidate_report.json")
    assert candidate["candidate_revision"] == 2
    assert read_json(run / "source.json") == source
    assert read_json(run / "translated.json") == translated
    assert read_json(run / "self_evaluation.json")["candidate_revision"] == 2
    history = read_json(run / "self_evaluation.json")
    write_json(run / "self_evaluation.json", history | {"candidate_revision": 1})
    with TestCase().assertRaises(PipelineError):
        human_review.approve_run(run)
    assert not (run / "final_rows.json").exists() and not (run / "final_rows.csv").exists()
    write_json(run / "self_evaluation.json", history)
    approved = human_review.approve_run(run)
    assert approved["status"] == read_json(run / "final_rows.json")["status"] == "approved"
    with (run / "final_rows.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(DEFAULT_CONFIG.export_columns)
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["process"] == source["chunks"][0]["text"]
    assert rows[0]["interaction_type"] == "Process-topography"

    failed = pipeline.run_pipeline(inputs, root / "failed", client=object())
    assert failed["status"] == "failed"
    assert failed["errors"][0]["stage"] == "segmentation"
    assert not (Path(failed["artifact_dir"]) / "final_rows.json").exists()

    manifest = pipeline.run_pipeline(inputs, root / "export_failure", client=SmokeClient())
    run = Path(manifest["artifact_dir"])
    with patch.object(human_review, "write_csv", side_effect=OSError("disk full")):
        with TestCase().assertRaises(OSError):
            human_review.approve_run(run)
    assert read_json(run / "manifest.json")["status"] == "failed"
    assert not (run / "final_rows.json").exists() and not (run / "final_rows.csv").exists()


def blocked_network(*args, **kwargs):
    raise AssertionError("The smoke check must not contact a model service or network")


def check_long_paths(root):
    # Expand Windows short directory names before computing the parent length.
    base = (root / "long-path-check").resolve()
    # Match the reported 220-character parent; the old temporary filename exceeds 260.
    output = base / ("x" * (220 - len(str(base.resolve())) - 1))
    resolved = resolve_path(output)
    assert resolve_path(resolved) == resolved
    if os.name == "nt":
        assert str(resolved).startswith("\\\\?\\")
        with patch.object(Path, "resolve", return_value=Path("\\\\server\\share\\reports")):
            assert str(resolve_path("unused")) == "\\\\?\\UNC\\server\\share\\reports"
    try:
        resolved.mkdir(parents=True)
        source = base / "collection.pdf"
        writer = PdfWriter()
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        heading_detail = " sediment transport, erosion and infrastructure damage" * 12
        first_title = "4.1 Schallerbach" + heading_detail
        second_title = "4.2 Seigesbach" + heading_detail
        texts = [first_title + ". Heavy rainfall mobilized sediment into the channel.",
                 "Debris blocked the bridge.",
                 second_title + ". Heavy rainfall mobilized sediment into the channel.",
                 "Debris blocked the bridge."]
        for text in texts:
            page = writer.add_blank_page(width=600, height=800)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 40 740 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = stream
        writer.write(str(source))
        ranges = [splitter.EventRange(1, first_title, 1, 2),
                  splitter.EventRange(2, second_title, 3, 4)]
        assert len(str(output / ".01-4-1-schallerbach_pages-001-002-12345678.tmp")) == 268
        outputs = splitter._write_ranges(source, output, ranges)
        for index, path in enumerate(outputs):
            pages = PdfReader(str(path)).pages
            assert len(pages) == 2
            assert [page.extract_text() for page in pages] == texts[index * 2:index * 2 + 2]
        assert not list(resolved.glob("*.tmp"))
        # Extended paths do not bypass the per-component filename limit. Real headings
        # can exceed 255 characters; preserve distinct identities and page provenance.
        long_heading = "Catchment sediment transport and infrastructure damage " * 12
        long_ranges = [splitter.EventRange(1, long_heading + "first", 1, 2),
                       splitter.EventRange(2, long_heading + "second", 3, 4)]
        long_outputs = splitter._write_ranges(source, output / "long-headings", long_ranges)
        assert len({path.name for path in long_outputs}) == 2
        assert all(len(path.name) < 180 for path in long_outputs)
        assert all(len(PdfReader(str(path)).pages) == 2 for path in long_outputs)
        assert "pages-001-002" in long_outputs[0].name
        assert splitter.safe_event_filename(long_ranges[0], 4) != splitter.safe_event_filename(
            splitter.EventRange(1, long_heading + "second", 1, 2), 4)
        assert not list(long_outputs[0].parent.glob("*.tmp"))
        # Force failure after one temporary PDF has been written; cleanup must still work.
        with patch.object(splitter.PdfWriter, "write", side_effect=[None, OSError("disk full")]):
            with TestCase().assertRaises(PipelineError):
                splitter._write_ranges(source, output / "failed", ranges)
        assert not list((resolved / "failed").iterdir())

        # A failed split must preserve PDFs written by a previous successful split.
        outputs[0].write_bytes(outputs[0].read_bytes() + b"\n% prior split\n")
        originals = [path.read_bytes() for path in outputs]
        replace_pdf = splitter.replace_file

        def fail_second_pdf(pending, destination):
            if destination == outputs[1]:
                raise OSError("disk full")
            return replace_pdf(pending, destination)

        with patch.object(splitter, "replace_file", side_effect=fail_second_pdf):
            with TestCase().assertRaises(PipelineError):
                splitter._write_ranges(source, output, ranges)
        assert [path.read_bytes() for path in outputs] == originals
        assert not list(resolved.glob(".split-*"))

        class CollectionClient(SmokeClient):
            def complete_json(self, **kwargs):
                if kwargs["response_schema"]["name"] != "event_report_separation":
                    return super().complete_json(**kwargs)
                result = {"status": "pass", "events": [
                    {"title": event.title, "start_page": event.start_page,
                     "heading_quote": event.title, "confidence": 0.99}
                    for event in ranges], "collection_end": None, "warnings": []}
                kwargs["validate"](result)
                return result

        class InlineExecutor:
            def submit(self, operation):
                operation()

        # Exercise the real web preparation, child runs, review, and download paths offline.
        artifact_root = output / ("deep-results-" * 7)
        assert len(str(artifact_root)) > 260
        app = web.create_app(artifact_root, executor=InlineExecutor())
        client = app.test_client()
        with source.open("rb") as handle:
            response = client.post("/runs", data={"files": (handle, source.name)})
        assert response.status_code == 400 and b"single report or a multi-report" in response.data
        with (output / "notes.txt").open("w", encoding="utf-8") as handle:
            handle.write("not a collection")
        with (output / "notes.txt").open("rb") as handle:
            response = client.post("/runs", data={"files": (handle, "notes.txt"), "report_mode": "multi"})
        assert response.status_code == 400 and b"exactly one PDF" in response.data
        real_replace = os.replace
        blocked_parent_updates = []
        blocked_split_updates = []

        def transient_collection_lock(source_path, destination):
            if Path(destination).suffix == ".pdf" and not blocked_split_updates:
                blocked_split_updates.append(str(destination))
                error = PermissionError("Windows temporarily denied the split PDF replacement")
                error.winerror = 32
                raise error
            if Path(destination).name == "manifest.json":
                pending = read_json(Path(source_path))
                if pending.get("status") == "split" and not blocked_parent_updates:
                    blocked_parent_updates.append(str(destination))
                    error = PermissionError("Windows temporarily denied the parent manifest replacement")
                    error.winerror = 5
                    raise error
            return real_replace(source_path, destination)

        with (patch.object(web.ChatClient, "from_config", return_value=CollectionClient()),
              patch.object(core.os, "replace", side_effect=transient_collection_lock),
              patch.object(core.time, "sleep"), source.open("rb") as handle):
            response = client.post("/runs", data={"files": (handle, "Annual Collection " * 25 + ".pdf"), "report_mode": "multi"})
        assert len(blocked_parent_updates) == 1
        assert len(blocked_split_updates) == 1
        assert response.status_code == 303
        run_id = response.headers["Location"].rsplit("/", 1)[-1]
        artifact_root = resolve_path(artifact_root)
        manifest = read_json(artifact_root / run_id / "manifest.json")
        assert manifest["status"] == "split", manifest.get("errors")
        assert len(manifest["child_runs"]) == 2
        collection = client.get(f"/runs/{run_id}/collection").get_json()
        assert collection["status"] == "awaiting_human_review"
        assert [stage["status"] for stage in collection["stages"]] == ["completed", "completed", "awaiting"]
        assert [report["status"] for report in collection["reports"]] == ["awaiting_human_review"] * 2
        assert collection["progress_detail"] == (
            "Stage-based overall progress averaged across 2 reports; it advances when a report changes stage."
        )
        page = client.get(f"/runs/{run_id}").data
        assert (b"MULTI-REPORT COLLECTION" in page and b"Extracted reports" in page
                and b"Stage-based overall progress" in page)
        first, second = (child["run_id"] for child in manifest["child_runs"])
        first_dir = artifact_root / first
        saved_first_manifest = read_json(first_dir / "manifest.json")
        write_json(first_dir / "manifest.json", {
            **saved_first_manifest,
            "status": "running",
            "current_stage": "translation",
            "progress": 20,
        })
        with (first_dir / "timings.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "stage_start", "stage": "translation"}) + "\n")
            handle.write(json.dumps({"type": "llm_call", "task": "translated_chunks", "attempt": 1,
                                     "outcome": "pass", "elapsed_seconds": 1}) + "\n")
        live_collection = client.get(f"/runs/{run_id}/collection").get_json()
        assert live_collection["reports"][0]["model_requests"] == 1
        assert "1 model request completed" in live_collection["activity"]
        write_json(first_dir / "manifest.json", saved_first_manifest)
        assert f"/runs/{second}".encode() in client.get(f"/runs/{first}").data
        assert b"Report 2 of 2" in client.get(f"/runs/{second}").data
        assert first.encode() not in client.get("/").data
        for child in manifest["child_runs"]:
            run = artifact_root / child["run_id"]
            assert read_json(run / "manifest.json")["status"] == "awaiting_human_review"
            assert read_json(run / "manifest.json")["parent_run_id"] == run_id
            human_review.approve_run(run)
            assert len(read_json(run / "final_rows.json")["rows"]) == 2
            for route in ("", "/source/0", "/download/final_rows.csv"):
                response = client.get(f"/runs/{child['run_id']}{route}")
                assert response.status_code == 200, route
                assert response.data
                response.close()
        assert client.get("/").status_code == 200
        assert client.get(f"/runs/{run_id}/download/manifest.json").status_code == 404
        assert client.get(f"/runs/{run_id}/source/../manifest.json").status_code == 404

        # Deleting removes run folders and interface copies, never a user's own report folder.
        page = client.get("/").data
        assert b"delete-dialog" in page and b"cannot be undone" in page
        user_inputs = artifact_root / "inputs"
        user_inputs.mkdir()
        (user_inputs / "own.txt").write_text("A debris flow reached the torrent.", encoding="utf-8")
        own = pipeline.create_run(user_inputs, artifact_root, input_paths=[user_inputs / "own.txt"])
        own_dir = artifact_root / own["run_id"]
        assert client.post(f"/runs/{own['run_id']}/delete").status_code == 409
        assert own_dir.is_dir()
        assert client.post(f"/runs/{first}/delete").status_code == 409
        assert (artifact_root / first).is_dir()
        upload_dirs = list((artifact_root / ".uploads").iterdir())
        assert len(upload_dirs) == 1 and (artifact_root / ".splits" / run_id).is_dir()
        response = client.post(f"/runs/{run_id}/delete")
        assert response.status_code == 303 and "deleted=" in response.headers["Location"]
        assert not any((artifact_root / name).exists()
                       for name in (run_id, first, second, f".splits/{run_id}"))
        assert not upload_dirs[0].exists()
        assert client.post(f"/runs/{run_id}/delete").status_code == 404
        write_json(own_dir / "manifest.json", read_json(own_dir / "manifest.json") | {"status": "failed"})
        assert client.post(f"/runs/{own['run_id']}/delete").status_code == 303
        assert not own_dir.exists() and (user_inputs / "own.txt").is_file()
    finally:
        assert base.resolve().is_relative_to(root.resolve())
        shutil.rmtree(resolve_path(base), ignore_errors=False)


def check_timing_statistics(root):
    run_dir = root / "timing-stats"
    run_dir.mkdir()
    call = {"type": "llm_call", "task": "translated_chunks", "elapsed_seconds": 2.0}
    records = [
        # Legacy logs have no start records: calls belong to the next stage end.
        {**call, "attempt": 1, "outcome": "request_error", "error": "chat completion HTTP 504: Gateway Time-out",
         "retry_delay_seconds": 1},
        {**call, "attempt": 2, "outcome": "pass"},
        {"type": "stage", "stage": "translation", "outcome": "completed", "elapsed_seconds": 5.0, "correction_round": 0},
        {"type": "stage_start", "stage": "segmentation", "correction_round": 0, "timestamp": "2026-01-01T00:00:00+00:00"},
        {**call, "task": "causal_segments", "attempt": 1, "outcome": "parsing_error", "error": "Extra data",
         "retry_delay_seconds": 1},
        {**call, "task": "causal_segments", "attempt": 2, "outcome": "request_error",
         "error": "chat completion exceeded its 45-second attempt time limit"},
    ]
    (run_dir / "timings.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n{partial", encoding="utf-8")
    stats = timing_statistics(run_dir, {"status": "running"})
    translation, segmentation = stats["stages"]
    assert translation == {"stage": "translation", "executions": 1, "elapsed_seconds": 5.0, "running_since": None,
                           "requests": 1, "attempts": 2, "retries": 1, "timeouts": 1, "failed_attempts": 1,
                           "retry_wait_seconds": 1}
    assert segmentation["running_since"] == "2026-01-01T00:00:00+00:00" and segmentation["retries"] == 1
    assert [attempt["timed_out"] for attempt in stats["executions"][1]["attempt_log"]] == [False, True]
    assert stats["totals"]["timeouts"] == 2 and stats["totals"]["requests"] == 2
    assert timing_statistics(run_dir, {"status": "failed"})["executions"][1]["outcome"] == "interrupted"


def check_instruction_contracts(root, inputs):
    """Check prompt wiring and structure, not the semantic behavior of a model."""
    example = SEGMENTATION_PROMPT.split("Representative Schnannerbach example:", 1)[1]
    source = {"chunks": [{"chunk_id": chunk_id, "text": text}
                         for chunk_id, text in re.findall(r'(c\d+)="([^"]+)"', example.split("Output: ", 1)[0])]}
    payload, _ = json.JSONDecoder().raw_decode(example.split("Output: ", 1)[1])
    validate_segment_chain(payload, source)
    assert all(row["predecessor_segment_ids"] == [] for row in payload["segments"])
    unsupported = deepcopy(payload)
    unsupported["segments"][1]["predecessor_segment_ids"] = [1]
    validate_segment_chain(unsupported, source)  # Earlier IDs pass structure even when the input proves no causal link.
    branch_input = re.search(r'Chronology/branch example:\s*Input: c1="([^"]+)"', SEGMENTATION_PROMPT)[1]
    branch = {"segments": [
        {"segment": number, "causal_order": number, "predecessor_segment_ids": [2] if number == 3 else [],
         "event": "Branch example", "process": sentence.strip(),
         "evidence": [{"chunk_id": "c1", "quote": sentence.strip()}]}
        for number, sentence in enumerate(branch_input.split("."), 1) if sentence.strip()
    ]}
    validate_segment_chain(branch, {"chunks": [{"chunk_id": "c1", "text": branch_input}]})
    assert len(branch["segments"]) == 4 and branch["segments"][3]["predecessor_segment_ids"] == []
    assert "Chronology, adjacency, or shared location alone does not establish causation" in CONSOLIDATION_PROMPT

    texts = [
        "Blocks destroyed the nets, releasing trapped sediment downstream.",
        "The nets trapped blocks and stopped their downstream passage.",
        "Blocks partially destroyed the nets.",
    ]
    segments = {"doc_id": "nets", "segments": [
        {"segment": number, "causal_order": number, "predecessor_segment_ids": [],
         "event": "Rockfall", "process": text, "evidence": [{"chunk_id": f"source-{number}", "quote": text}]}
        for number, text in enumerate(texts, 1)
    ]}
    labels = ["Positive Impact on permanent or temporary infrastructure",
              "Negative Impact on permanent or temporary infrastructure",
              "Impact on permanent or temporary infrastructure"]

    class TaxonomyClient:
        def complete_json(self, **kwargs):
            assert kwargs["system_prompt"].count(TAXONOMY_DECISION_RULES) == 1
            if kwargs["response_schema"]["name"] == "classified_segments":
                result = {"rows": [
                    {"segment": row["segment"], "generalized_category": labels[row["segment"] - 1],
                     "interaction_type": "Process-structure",
                     "sediment_transport_phase": "Dysconnectivity" if row["segment"] == 2 else "Transportation",
                     "classification_rationale": ["T2: " + row["evidence"][0]["quote"]]}
                    for row in kwargs["user_payload"]["segments"]
                ]}
            else:
                assert "Independently determine which labels the source supports" in kwargs["system_prompt"]
                assert "source chunk ID and short quote, and rule ID" in kwargs["system_prompt"]
                result = {"status": "pass", "summary": "Fixed fixture only.",
                          "issues": [], "checks": dict.fromkeys(CHECK_NAMES, True)}
            kwargs["validate"](result)
            return result

    client = TaxonomyClient()
    before = deepcopy(segments)
    classified = classification_agent(client, segments, DEFAULT_CONFIG)
    revised = classification_agent(
        client, segments, DEFAULT_CONFIG, segment_ids=[3], existing=classified,
        correction_instruction="Reclassify segment 3 as Negative Impact on permanent or temporary infrastructure.",
    )
    assert revised == classified and segments == before  # No automatic adoption of the proposed replacement.
    assert [row["generalized_category"] for row in revised["rows"]] == labels
    source = {"doc_id": "nets", "chunks": [{"chunk_id": f"source-{number}", "text": text}
                                            for number, text in enumerate(texts, 1)]}
    assert review_agent(client, revised, source, DEFAULT_CONFIG)["status"] == "pass"
    assert _classification_prompt(DEFAULT_CONFIG).count(TAXONOMY_DECISION_RULES) == 1

    class DisagreementClient(SmokeClient):
        def __init__(self):
            super().__init__()
            self.review_count = 0

        def complete_json(self, **kwargs):
            name = kwargs["response_schema"]["name"]
            if name == "classified_segments" and self.review_count:
                # The existing classifier call may return its supported label despite a reviewer proposal.
                assert [row["segment"] for row in kwargs["user_payload"]["segments"]] == [1, 2]
                assert kwargs["user_payload"]["requested_segment_ids"] == [2]
                assert "Positive Impact" in kwargs["user_payload"]["review_issues"][0]["suggested_action"]
                result = {"rows": [{"segment": 2, "generalized_category": labels[1],
                                    "interaction_type": "Process-structure", "sediment_transport_phase": "Dysconnectivity",
                                    "classification_rationale": ["T2: Debris blocks sediment passage at the bridge."]}]}
                kwargs["validate"](result)
                return result
            result = super().complete_json(**kwargs)
            if name == "whole_report_evaluation":
                self.review_count += 1
                if self.review_count == 1:
                    result = {"status": "revision_required", "summary": "Synthetic disagreement for correction routing.",
                              "issues": [{"stage": "categorization", "segment_ids": [2], "code": "wrong_category",
                                          "message": "Synthetic reviewer claim to reassess, not a semantic verdict.",
                                          "suggested_action": "Use Positive Impact on permanent or temporary infrastructure."}],
                              "checks": dict.fromkeys(CHECK_NAMES, True) | {"categories_valid": False}}
                    kwargs["validate"](result)
            return result

    client = DisagreementClient()
    manifest = pipeline.run_pipeline(inputs, root / "disagreement", client=client)
    assert manifest["status"] == "awaiting_human_review", manifest.get("errors")
    run = Path(manifest["artifact_dir"])
    assert read_json(run / "candidate_report.json")["rows"][1]["generalized_category"] == labels[1]
    rounds = read_json(run / "self_evaluation.json")["correction_rounds"]
    assert len(rounds) == 1 and rounds[0]["stages_rerun"] == ["categorization"] and client.review_count == 2


def check_consolidation_exclusions():
    source = {"chunks": [{"chunk_id": "c1", "text": "Rain fell. Heavy rain triggered flow. Historical flood."}]}
    preliminary = [
        {"segment": i, "causal_order": i, "predecessor_segment_ids": [], "event": "Storm",
         "process": quote, "evidence": [{"chunk_id": "c1", "quote": quote}]}
        for i, quote in enumerate(["Rain fell.", "Heavy rain triggered flow.", "Historical flood."], 1)
    ]
    payload = {"segments": [{"segment": 1, "causal_order": 1, "predecessor_segment_ids": [],
                            "event": "Storm", "process": "Heavy rainfall", "source_segment_ids": [1, 2]}],
               "excluded_observations": [{"source_segment_id": 3, "reason": "Historical event"}]}
    result = _restore_consolidated_evidence(payload, preliminary, source)
    assert result[0]["evidence"] == preliminary[0]["evidence"] + preliminary[1]["evidence"]
    assert len(result) == 1
    for exclusions in (None, [], [{"source_segment_id": 3, "reason": " "}],
                       [{"source_segment_id": 99, "reason": "Unknown"}],
                       payload["excluded_observations"] * 2,
                       payload["excluded_observations"] + [{"source_segment_id": 1, "reason": "Already retained"}]):
        invalid = deepcopy(payload)
        invalid["excluded_observations"] = exclusions
        with TestCase().assertRaises(ValueError):
            _restore_consolidated_evidence(invalid, preliminary, source)


def test_tolerant_restore_source_quote():
    # Soft line-break hyphens, en/em-dashes, curly apostrophes, and trailing punctuation.
    source_line = "Der Zubrin- ger führte am 12.\u201314. Juli 5\u201410 m\u00b3 Geschiebe aus l\u2019amont."
    assert restore_source_quote(source_line, "Der Zubringer führte am 12.-14. Juli 5-10 m\u00b3 Geschiebe aus l'amont.") == source_line
    assert restore_source_quote("Der Zubrin- ger brach aus.", "Zubringer") == "Zubrin- ger"
    assert restore_source_quote("Der Zubrin\u00adger brach aus.", "Der Zubringer brach aus.") == "Der Zubrin\u00adger brach aus."
    assert restore_source_quote("Der Zubrin\u00ad ger brach aus.", "Der Zubringer brach aus.") == "Der Zubrin\u00ad ger brach aus."
    assert restore_source_quote("L\u2019eau et l\u2018\u00e9rosion du torrent.", "L'eau et l'\u00e9rosion du torrent.") == "L\u2019eau et l\u2018\u00e9rosion du torrent."
    assert restore_source_quote(
        "Ablagerung oberhalb der Brücke (hm 26,8)",
        "Ablagerung oberhalb der Brücke (hm 26,8).",
    ) == "Ablagerung oberhalb der Brücke (hm 26,8)"
    # Ambiguous and invented quotes must still be rejected.
    assert restore_source_quote("A\u201eB\u201c and A\u00abB\u00bb", "AB") is None
    assert restore_source_quote("5\u201310 m und 5\u201410 m", "5-10 m") is None
    assert restore_source_quote(source_line, "Invented debris flow") is None
    assert restore_source_quote(source_line, '""') is None

    # Chain validation restores original wording without raising CitationQuoteMismatch.
    chain = {"segments": [{
        "segment": 1, "causal_order": 1, "predecessor_segment_ids": [],
        "event": "Debris flow", "process": "Tributary delivered sediment",
        "evidence": [{"chunk_id": "c1", "quote": "Der Zubringer führte am 12.-14. Juli 5-10 m\u00b3 Geschiebe"}],
    }]}
    validate_segment_chain(chain, {"chunks": [{"chunk_id": "c1", "text": source_line}]})
    assert chain["segments"][0]["evidence"][0]["quote"] == "Der Zubrin- ger führte am 12.\u201314. Juli 5\u201410 m\u00b3 Geschiebe"


def test_sentence_splitting_and_pdf_layout_extraction():
    # Sentence-boundary splitting preserves exact contiguous offsets and avoids mid-sentence cuts when possible.
    text = (
        "Heavy rain fell in the upper catchment. "
        "Debris mobilized along the steep channel! "
        "Did the retention basin overflow completely? "
        "Water spilled over the crest; "
        "boulders then blocked the valley bridge."
    )
    chunks = [{"chunk_id": "doc-page-0001", "document_id": "doc", "filename": "r.txt", "text": text}]
    parts = split_source_chunks(chunks, 55)
    assert [part["text"] for part in parts] == [
        "Heavy rain fell in the upper catchment. ",
        "Debris mobilized along the steep channel! ",
        "Did the retention basin overflow completely? ",
        "Water spilled over the crest; ",
        "boulders then blocked the valley bridge.",
    ]
    assert "".join(part["text"] for part in parts) == text
    cursor = 0
    for part in parts:
        assert part["char_start"] == cursor
        assert part["char_end"] - part["char_start"] == len(part["text"])
        cursor = part["char_end"]
    assert cursor == len(text)
    reconstructed = list(language._original_chunks(parts))
    assert len(reconstructed) == 1 and reconstructed[0][0] == text

    # Layout-aware PDF extraction de-interleaves side-by-side captions and lazy-loads PdfReader.
    with TemporaryDirectory(prefix="hazard-pdf-layout-") as directory:
        pdf_path = Path(directory) / "captions.pdf"
        writer = PdfWriter()
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page = writer.add_blank_page(width=600, height=800)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data((
            "BT /F1 11 Tf "
            "40 740 Td (Einleitung zum Ereignis im Schnannerbach.) Tj ET\n"
            "BT /F1 10 Tf "
            "40 500 Td (Abbildung 14: Murgang im Zubringer) Tj "
            "0 -14 Td (oberhalb der Bruecke bei hm 26,8.) Tj ET\n"
            "BT /F1 10 Tf "
            "330 500 Td (Abbildung 15: Ablagerung an der) Tj "
            "0 -14 Td (Landesstrasse bei hm 27,5.) Tj ET"
        ).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(str(pdf_path))

        source_agent_module = importlib.import_module("multi_hazard_pipeline.agents.source_agent")
        with patch.object(source_agent_module, "PdfReader", side_effect=AssertionError("PdfReader must stay lazy")):
            extracted, _ = extract_pdf(pdf_path, "doc", 1)
        assert len(extracted) == 1
        extracted_text = extracted[0]["text"]
        left_caption = "Abbildung 14: Murgang im Zubringer oberhalb der Bruecke bei hm 26,8."
        right_caption = "Abbildung 15: Ablagerung an der Landesstrasse bei hm 27,5."
        assert left_caption in extracted_text and right_caption in extracted_text
        assert extracted_text.index(left_caption) < extracted_text.index(right_caption)

        # Empty pdfplumber page triggers lazy fallback to PdfReader.
        empty_pdf = Path(directory) / "empty.pdf"
        empty_writer = PdfWriter()
        empty_writer.add_blank_page(width=600, height=800)
        empty_writer.write(str(empty_pdf))

        class FallbackPage:
            def extract_text(self):
                return "Fallback text from pypdf."

        class FallbackReader:
            def __init__(self, _path):
                self.pages = [FallbackPage()]

        with patch.object(source_agent_module, "PdfReader", side_effect=FallbackReader) as reader_cls:
            fallback_chunks, _ = extract_pdf(empty_pdf, "doc", 1)
        assert reader_cls.call_count == 1
        assert fallback_chunks[0]["text"] == "Fallback text from pypdf."


def test_batch_relevant_glossary_filtering():
    raw_glossary = load_translation_glossary()
    projected = project_glossary(raw_glossary, {"German"})
    assert len(projected) == 151

    rich_batch = (
        "Mehrere Murgänge und eine Hangmure führten zu Verklausungen im Gerinne des Wildbachs. "
        "Durch Hochwasser und starke Oberflächenabflüsse kam es zu Erosion, Akkumulation und Rutschungen. "
        "Ein Steinschlag beschädigte das Bauwerk, während Wasser weiter fließt und Schäden hinterließ."
    )
    filtered = filter_glossary_for_batch(projected, rich_batch, {"German"})
    german_terms = {row["German"] for row in filtered}
    for expected in ("Murgang", "Hangmure", "Verklausung", "Gerinne", "Wildbach", "Hochwasser",
                     "Oberflächenabfluss", "Erosion", "Akkumulation", "Rutschung", "Steinschlagprozess", "Fließen"):
        assert expected in german_terms, f"missing expected glossary term {expected!r}"
    for unrelated in ("Klimaxbaumart", "Deckungsgrad", "Verbissintensität", "Säbelwuchs"):
        assert unrelated not in german_terms, f"unexpected unrelated term {unrelated!r}"
    assert len(filtered) < 50
    assert all(set(row) == {"English", "German"} for row in filtered)

    sparse = filter_glossary_for_batch(projected, "Ein Murgang erreichte den Bach.", {"German"})
    sparse_terms = {row["German"] for row in sparse}
    assert "Murgang" in sparse_terms and "Hangmure" in sparse_terms and "Verklausung" in sparse_terms
    assert "Klimaxbaumart" not in sparse_terms and len(sparse) < 40

    unmatched = filter_glossary_for_batch(projected, "Am Montag gab es starke Niederschläge.", {"German"})
    assert unmatched == projected


def test_concurrent_translation_and_segmentation_batches():
    class JsonResponse:
        def __init__(self, payload):
            self.body = compact_json({"choices": [{"finish_reason": "stop", "message": {"content": compact_json(payload)}}]}).encode("utf-8")

        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return self.body

    with TemporaryDirectory(prefix="hazard-concurrent-batches-") as directory:
        root = Path(directory)
        cfg = replace(
            DEFAULT_CONFIG,
            batch_max_chars=5000,
            max_concurrency=3,
            llm=replace(DEFAULT_CONFIG.llm, api_base_url="https://offline.invalid/v1", stream=False),
        )
        llm_client = ChatClient("offline", cfg.llm, root / "timings.jsonl")

        # 1. Concurrent translation batches complete out-of-order yet preserve exact deterministic order.
        german_chunks = [
            {"chunk_id": f"doc-page-000{i}", "document_id": "doc", "filename": "report.pdf",
             "source_type": "pdf", "page": i,
             "text": (f"Abschnitt {i}: Ein Murgang mobilisierte viel Sediment im Wildbach. " * 45).strip()}
            for i in (1, 2)
        ]
        t_barrier = Barrier(2)
        t_second_done = Event()

        def translation_endpoint(req, **kwargs):
            body = json.loads(req.data)
            payload = json.loads(body["messages"][1]["content"])
            chunk = payload["chunks"][0]
            is_first = chunk["text"].startswith("Abschnitt 1:")
            t_barrier.wait(timeout=5)
            if is_first:
                assert t_second_done.wait(timeout=5)
            answer = {"translations": [{
                "chunk_id": chunk["chunk_id"],
                "source_language": "German",
                "translated_text": f"Translated section {'1' if is_first else '2'}.",
            }]}
            if not is_first:
                t_second_done.set()
            return JsonResponse(answer)

        with patch.object(urllib.request, "urlopen", side_effect=translation_endpoint):
            translated = translation_agent(llm_client, {"doc_id": "conc-tr", "chunks": german_chunks}, config=cfg)
        assert translated["language_analysis"]["translation_request_count"] == 2
        assert [c["translated_text"] for c in translated["chunks"]] == [
            "Translated section 1.", "Translated section 2.",
        ]

        # 2. Concurrent segmentation batches complete out-of-order yet preserve deterministic order before consolidation.
        seg_chunks = [
            {"chunk_id": "doc-page-0001", "document_id": "doc", "filename": "report.pdf",
             "source_type": "pdf", "page": 1, "text": "Heavy rainfall triggered first erosion in the upper reach."},
            {"chunk_id": "doc-page-0002", "document_id": "doc", "filename": "report.pdf",
             "source_type": "pdf", "page": 2, "text": "Subsequent debris flow deposited boulders at the lower bridge."},
        ]
        seg_cfg = replace(cfg, batch_max_chars=70)
        s_barrier = Barrier(2)
        s_second_done = Event()
        seen_consolidation: list[dict] = []

        def segmentation_endpoint(req, **kwargs):
            body = json.loads(req.data)
            schema_name = body["response_format"]["json_schema"]["name"]
            payload = json.loads(body["messages"][1]["content"])
            if schema_name == "causal_segments":
                chunk = payload["chunks"][0]
                is_first = chunk["page"] == 1
                s_barrier.wait(timeout=5)
                if is_first:
                    assert s_second_done.wait(timeout=5)
                answer = {"segments": [{
                    "segment": 1, "causal_order": 1, "predecessor_segment_ids": [],
                    "event": "Storm",
                    "process": "Upper reach erosion" if is_first else "Lower bridge deposition",
                    "evidence": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}],
                }]}
                if not is_first:
                    s_second_done.set()
                return JsonResponse(answer)
            assert schema_name == "consolidated_causal_segments"
            seen_consolidation.append(payload)
            return JsonResponse({
                "segments": [
                    {key: item[key] for key in ("segment", "causal_order", "predecessor_segment_ids", "event", "process")}
                    | {"source_segment_ids": [item["segment"]]}
                    for item in payload["batch_segments"]
                ],
                "excluded_observations": [],
            })

        with patch.object(urllib.request, "urlopen", side_effect=segmentation_endpoint):
            chain = segment_agent(llm_client, {"doc_id": "conc-seg", "chunks": seg_chunks}, seg_cfg)
        assert len(seen_consolidation) == 1
        assert [item["process"] for item in seen_consolidation[0]["batch_segments"]] == [
            "Upper reach erosion", "Lower bridge deposition",
        ]
        assert [row["evidence"][0]["chunk_id"] for row in chain["segments"]] == [
            "doc-page-0001", "doc-page-0002",
        ]


def test_narrow_caption_gutter_deinterleaves_without_splitting_justified_prose():
    from multi_hazard_pipeline.agents.source_agent import _extract_pdf_page_text

    class _CaptionPage:
        width = 595.22

        def extract_words(self):
            # Reproduces Schnannerbach p.6: 11.5 pt gap between Abb. 14 and Abb. 15 captions (~3 pt intra-word gaps),
            # followed by justified body prose with uniform 10.8 pt gaps across the line.
            return [
                # Line 1: Abb 14 (x=85.1..308.9) | 11.5 pt gap | Abb 15 (x=320.4..523.9)
                {"text": "Abbildung", "x0": 85.1, "x1": 135.0, "top": 348.0, "bottom": 359.0},
                {"text": "14:", "x0": 138.0, "x1": 154.0, "top": 348.0, "bottom": 359.0},
                {"text": "Runsenerosion", "x0": 157.0, "x1": 230.0, "top": 348.0, "bottom": 359.0},
                {"text": "in", "x0": 233.0, "x1": 243.0, "top": 348.0, "bottom": 359.0},
                {"text": "Schutthalden", "x0": 246.0, "x1": 308.9, "top": 348.0, "bottom": 359.0},
                {"text": "Abbildung", "x0": 320.4, "x1": 370.0, "top": 348.0, "bottom": 359.0},
                {"text": "15:", "x0": 373.0, "x1": 389.0, "top": 348.0, "bottom": 359.0},
                {"text": "Geschiebeumlagerung", "x0": 392.0, "x1": 502.0, "top": 348.0, "bottom": 359.0},
                {"text": "(hm", "x0": 505.0, "x1": 523.9, "top": 348.0, "bottom": 359.0},
                # Line 2: (hm 26,8) (x=156..203) | 188.3 pt gap | 27,5) (x=391.3..416.4)
                {"text": "(hm", "x0": 156.0, "x1": 175.0, "top": 360.6, "bottom": 371.6},
                {"text": "26,8)", "x0": 178.0, "x1": 203.0, "top": 360.6, "bottom": 371.6},
                {"text": "27,5)", "x0": 391.3, "x1": 416.4, "top": 360.6, "bottom": 371.6},
                # Justified body prose: uniform 10.8 pt gaps across both lines
                {"text": "Sowohl", "x0": 85.1, "x1": 124.4, "top": 415.1, "bottom": 427.1},
                {"text": "in", "x0": 135.2, "x1": 144.6, "top": 415.1, "bottom": 427.1},
                {"text": "den", "x0": 155.4, "x1": 175.4, "top": 415.1, "bottom": 427.1},
                {"text": "Zubringern", "x0": 186.2, "x1": 244.3, "top": 415.1, "bottom": 427.1},
                {"text": "als", "x0": 255.1, "x1": 270.4, "top": 415.1, "bottom": 427.1},
                {"text": "auch", "x0": 281.2, "x1": 307.3, "top": 415.1, "bottom": 427.1},
                {"text": "im", "x0": 318.1, "x1": 330.8, "top": 415.1, "bottom": 427.1},
                {"text": "Hauptgerinne", "x0": 341.6, "x1": 413.6, "top": 415.1, "bottom": 427.1},
                {"text": "dominierte", "x0": 424.4, "x1": 480.5, "top": 415.1, "bottom": 427.1},
                {"text": "fluviatiler", "x0": 491.3, "x1": 538.6, "top": 415.1, "bottom": 427.1},
                {"text": "Feststofftransport", "x0": 85.1, "x1": 185.0, "top": 435.8, "bottom": 447.8},
                {"text": "während", "x0": 195.8, "x1": 245.0, "top": 435.8, "bottom": 447.8},
                {"text": "des", "x0": 255.8, "x1": 275.0, "top": 435.8, "bottom": 447.8},
                {"text": "lang", "x0": 285.8, "x1": 308.0, "top": 435.8, "bottom": 447.8},
                {"text": "andauernden", "x0": 318.8, "x1": 390.0, "top": 435.8, "bottom": 447.8},
                {"text": "Ereignisses", "x0": 400.8, "x1": 465.0, "top": 435.8, "bottom": 447.8},
                {"text": "im", "x0": 475.8, "x1": 490.0, "top": 435.8, "bottom": 447.8},
                {"text": "Bach.", "x0": 500.8, "x1": 538.6, "top": 435.8, "bottom": 447.8},
            ]

        def extract_text(self):
            return "fallback"

    extracted = _extract_pdf_page_text(_CaptionPage())
    lines = extracted.splitlines()
    assert lines[:4] == [
        "Abbildung 14: Runsenerosion in Schutthalden",
        "(hm 26,8)",
        "Abbildung 15: Geschiebeumlagerung (hm",
        "27,5)",
    ], lines
    assert lines[4] == "Sowohl in den Zubringern als auch im Hauptgerinne dominierte fluviatiler"
    assert lines[5] == "Feststofftransport während des lang andauernden Ereignisses im Bach."


def main():
    check_consolidation_exclusions()
    test_tolerant_restore_source_quote()
    test_sentence_splitting_and_pdf_layout_extraction()
    test_narrow_caption_gutter_deinterleaves_without_splitting_justified_prose()
    test_batch_relevant_glossary_filtering()
    test_concurrent_translation_and_segmentation_batches()
    with (
        TemporaryDirectory(prefix="hazard-smoke-") as directory,
        patch.object(urllib.request.OpenerDirector, "open", blocked_network),
        patch.object(socket.socket, "connect", blocked_network),
        patch.object(socket.socket, "connect_ex", blocked_network),
    ):
        root = Path(directory)
        check_model_payloads(root)
        inputs = check_extraction_and_translation(root)
        check_pipeline_and_exports(root, inputs)
        check_long_paths(root)
        check_timing_statistics(root)
        check_instruction_contracts(root, inputs)
    print("Research smoke check passed (offline; data integrity, prompt wiring, correction routing and export; no model semantic-quality claim).")


if __name__ == "__main__":
    main()
