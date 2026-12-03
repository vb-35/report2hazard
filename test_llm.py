"""Focused offline client checks. Run with python test_llm.py."""

import json
import socket
import ssl
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from email.message import Message
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch
from urllib import error, request

from jsonschema import Draft202012Validator

from multi_hazard_pipeline import human_review, llm, pipeline
from multi_hazard_pipeline.agents.classification_agent import classification_agent
from multi_hazard_pipeline.agents.review_agent import CHECK_NAMES
from multi_hazard_pipeline.agents.segment_agent import segment_agent
from multi_hazard_pipeline.config import DEFAULT_CONFIG, LLMConfig, PipelineConfig, SHARED_PAYLOAD_KEYS, effective_concurrency
from multi_hazard_pipeline.core import DOUBLE_QUOTE_MARKS, model_text, read_json, restore_source_quote
from multi_hazard_pipeline.errors import PipelineError
from multi_hazard_pipeline.payloads import compact_json, model_payload
from multi_hazard_pipeline.schemas import CitationQuoteMismatch, validate_classification_payload, validate_segment_chain
from multi_hazard_pipeline.splitter import _ask, validate_separation
from test_regressions import SmokeClient, blocked_network


TASK = {"system_prompt": "Use only the supplied evidence; return a complete answer.",
        "user_payload": {"chunks": [{"chunk_id": "c1", "text": "Überflutung reached the bridge."}]},
        "response_schema": {"name": "offline_answer", "strict": True,
                            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                       "required": ["ok"], "additionalProperties": False}}}
USAGE = {"prompt_tokens": 73, "completion_tokens": 12, "total_tokens": 85}


def validate(answer):
    if answer != {"ok": True}:
        raise ValueError("ok must be true and no fields may be missing or added")


def completion(answer, **extra):
    return {"choices": [{"finish_reason": "stop", "message": {"content": answer}}], "usage": USAGE, **extra}


class Response:
    def __init__(self, payload):
        self.body = payload if isinstance(payload, bytes) else compact_json(payload).encode("utf-8")

    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return self.body


def http_failure(status, headers=None, detail=None):
    fields = Message()
    for name, value in (headers or {}).items():
        fields[name] = value
    return error.HTTPError("https://offline.invalid/chat/completions", status, "offline failure", fields,
                           BytesIO(compact_json(detail or {"error": {"message": "offline failure"}}).encode()))


def client(root, name, **config):
    return llm.ChatClient("offline", replace(DEFAULT_CONFIG.llm, **{"api_base_url": "https://offline.invalid", **config}),
                          root / f"{name}.jsonl")


def timings(model):
    return [json.loads(line) for line in model.timing_path.read_text(encoding="utf-8").splitlines()]


def check_quotation_preprocessing(root):
    source_text = 'Material upstream of the bridge \u201eLochmure\u201c was eroded.'
    clean_text = 'Material upstream of the bridge Lochmure was eroded.'
    assert model_text(source_text) == clean_text
    for mark in DOUBLE_QUOTE_MARKS:
        text = f'Material at {mark}Lochmure{mark} was eroded.'
        clean = model_text(text)
        assert mark not in clean and restore_source_quote(text, clean) == text
    preserved = "Don't change O'Connor, l\u2019eau, 12\u2033 or 3\u2032; keep \\ and \u00df."
    assert model_text(preserved) == preserved
    assert model_text('A 12" pipe; 3.5" diameter; 0,5" wide.') == 'A 12\u2033 pipe; 3.5\u2033 diameter; 0,5\u2033 wide.'
    assert model_text('Labels "10", "10.5", and \u201e10\u201c.') == 'Labels 10, 10.5, and 10.'
    assert restore_source_quote('A 12" pipe was blocked.', 'A 12\u2033 pipe was blocked.') == 'A 12" pipe was blocked.'
    assert restore_source_quote('Bei der \u201eStra\u00dfe\u201c erodiert.', 'BEI DER STRASSE ERODIERT.') == 'Bei der \u201eStra\u00dfe\u201c erodiert.'
    assert restore_source_quote('A \u201e\u201c B', 'A B') == 'A \u201e\u201c B'
    assert restore_source_quote('A\u201eB\u201c and A\u00abB\u00bb', 'AB') is None
    assert restore_source_quote(source_text, 'Invented erosion at Lochmure') is None
    assert restore_source_quote(source_text, '""') is None

    chunks = [{"chunk_id": 'source-"1', "document_id": "document-1", "filename": '\u201eReport\u201c.pdf',
               "source_type": "pdf", "page": 1, "text": source_text,
               "translated_text": source_text.replace('\u201e', '"').replace('\u201c', '"')}]
    source = {"doc_id": "quotes", "chunks": chunks}
    before = deepcopy(source)
    answer = {"segments": [{"segment": 1, "causal_order": 1, "predecessor_segment_ids": [],
                            "event": "Erosion", "process": clean_text,
                            "evidence": [{"chunk_id": "c1", "quote": clean_text}]}]}
    sent = []

    def endpoint(req, **kwargs):
        body = json.loads(req.data); sent.append(body)
        payload = json.loads(body["messages"][1]["content"])
        assert payload["chunks"][0]["text"] == clean_text
        assert payload["chunks"][0]["translated_text"] == clean_text
        assert payload["documents"][0]["filename"] == chunks[0]["filename"]
        return Response(completion(compact_json(answer)))

    with patch.object(request, "urlopen", endpoint):
        chain = segment_agent(client(root, "quotation-segmentation"), source, DEFAULT_CONFIG)
    assert len(sent) == 1  # Restoring punctuation must not require a semantic citation call.
    assert chain["segments"][0]["evidence"] == [{"chunk_id": chunks[0]["chunk_id"], "quote": source_text}]
    validate_segment_chain(chain, source)
    assert source == before
    invalid = deepcopy(chain); invalid["segments"][0]["evidence"][0]["quote"] = "Invented evidence"
    with TestCase().assertRaises(CitationQuoteMismatch):
        validate_segment_chain(invalid, source)

    nested = {"previous_answer": {"rows": [{"evidence": [{"chunk_id": chunks[0]["chunk_id"], "quote": source_text}]}]},
              "fragments": [{"fragment_id": "f1", "text": source_text}], "proposed_quote": source_text,
              "review_chunk_references": {"c1": chunks[0]["chunk_id"]},
              "controlled_labels": {"labels": ['A "quoted" label']}, "page_context": [[1, source_text]]}
    original = deepcopy(nested); cleaned = model_payload(nested)
    assert nested == original and model_payload(cleaned) == cleaned
    assert cleaned["previous_answer"]["rows"][0]["evidence"][0] == {"chunk_id": chunks[0]["chunk_id"], "quote": clean_text}
    assert cleaned["fragments"][0]["text"] == cleaned["proposed_quote"] == cleaned["page_context"][0][1] == clean_text
    assert cleaned["review_chunk_references"] == nested["review_chunk_references"]
    assert cleaned["controlled_labels"] == nested["controlled_labels"]

    task = {**TASK, "user_payload": nested}
    with (patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":false}')),
                                                       Response(completion('{"ok":true}'))]) as transport):
        client(root, "quotation-repair").complete_json(**task, validate=validate)
    bodies = [json.loads(call.args[0].data) for call in transport.call_args_list]
    assert bodies[0]["messages"][:2] == bodies[1]["messages"][:2]
    assert json.loads(bodies[0]["messages"][1]["content"]) == cleaned

    separation = {"status": "pass", "events": [{"title": "Lochmure", "start_page": 1,
                   "heading_quote": "Report Lochmure", "confidence": .99}],
                  "collection_end": {"page": 2, "heading_quote": "Appendix Data"}, "warnings": []}
    validate_separation(separation, ['Report \u201eLochmure\u201c', 'Appendix \u00abData\u00bb'])
    assert separation["events"][0]["heading_quote"] == 'Report \u201eLochmure\u201c'
    assert separation["collection_end"]["heading_quote"] == 'Appendix \u00abData\u00bb'


def check_request_failures(root):
    for status in (400, 401, 403, 404, 413, 422, 501, 505):
        model = client(root, f"permanent-{status}")
        with (patch.object(request, "urlopen", side_effect=http_failure(status)) as endpoint,
              patch.object(llm, "sleep") as sleep):
            with TestCase().assertRaisesRegex(PipelineError, f"request_error.*1 attempt.*HTTP {status}"):
                model.complete_json(**TASK, validate=validate)
            assert endpoint.call_count == 1 and not sleep.called
        assert [row["outcome"] for row in timings(model)] == ["request_error"]

    # Even a 429 is permanent when the provider explicitly reports exhausted billing quota.
    model = client(root, "quota")
    with patch.object(request, "urlopen", side_effect=http_failure(429, detail={"error": {"code": "insufficient_quota"}})) as endpoint:
        with TestCase().assertRaises(PipelineError):
            model.complete_json(**TASK, validate=validate)
        assert endpoint.call_count == 1

    for name, settings in (("oversized", {"max_request_chars": 50}),
                           ("bad-url", {"api_base_url": "file:///wrong"}),
                           ("bad-port", {"api_base_url": "https://offline.invalid:wrong"}),
                           ("bad-model", {"model": ""}), ("bad-timeout", {"timeout_seconds": 0})):
        model = client(root, name, **settings)
        with patch.object(request, "urlopen", blocked_network), patch.object(llm, "sleep") as sleep:
            with TestCase().assertRaisesRegex(PipelineError, "request_error.*1 attempt"):
                model.complete_json(**TASK, validate=validate)
            assert len(timings(model)) == 1 and not sleep.called

    model = client(root, "bad-key")
    model.api_key = ""
    with patch.object(request, "urlopen", blocked_network):
        with TestCase().assertRaisesRegex(PipelineError, "configuration error"):
            model.complete_json(**TASK, validate=validate)

    for status, headers, delay in ((429, {"Retry-After": "2.5"}, 2.5),
                                   (503, {"retry-after-ms": "250"}, .25), (502, {}, 1)):
        model = client(root, f"transient-{status}")
        with (patch.object(request, "urlopen", side_effect=[http_failure(status, headers), Response(completion('{"ok":true}'))]) as endpoint,
              patch.object(llm, "sleep") as sleep):
            assert model.complete_json(**TASK, validate=validate) == {"ok": True}
            assert endpoint.call_count == 2
            sleep.assert_called_once_with(delay)
            assert endpoint.call_args_list[0].args[0].data == endpoint.call_args_list[1].args[0].data
        assert [row["outcome"] for row in timings(model)] == ["request_error", "pass"]
        assert timings(model)[1]["usage"] == USAGE

    with patch.object(llm, "datetime") as clock:
        clock.now.return_value = datetime(2026, 10, 6, tzinfo=UTC)
        assert llm._retry_after({"Retry-After": "Tue, 06 Oct 2026 00:00:07 GMT"}) == 7
        assert llm._retry_after({"Retry-After": "invalid"}) is None
        assert llm._retry_after({"retry-after-ms": "NaN", "Retry-After": "3"}) == 3

    for name, failure, calls in (("timeout", TimeoutError("offline timeout"), 2),
                                 ("short-read", IncompleteRead(b"partial", 10), 2),
                                 ("connection", error.URLError(ConnectionResetError("offline reset")), 2),
                                 ("url-error", error.URLError("temporary connection failure"), 2),
                                 ("certificate", error.URLError(ssl.SSLCertVerificationError("bad certificate")), 1)):
        model = client(root, name)
        with (patch.object(request, "urlopen", side_effect=[failure, Response(completion('{"ok":true}'))]) as endpoint,
              patch.object(llm, "sleep")):
            if calls == 2:
                assert model.complete_json(**TASK, validate=validate) == {"ok": True}
            else:
                with TestCase().assertRaises(PipelineError):
                    model.complete_json(**TASK, validate=validate)
            assert endpoint.call_count == calls

    for limit in (1, 2, 3):
        model = client(root, f"retry-limit-{limit}", retries=limit)
        with (patch.object(request, "urlopen", side_effect=[http_failure(503) for _ in range(limit)]) as endpoint,
              patch.object(llm, "sleep") as sleep):
            with TestCase().assertRaisesRegex(PipelineError, f"request_error.*{limit} attempt"):
                model.complete_json(**TASK, validate=validate)
            assert endpoint.call_count == limit and sleep.call_count == limit - 1
        assert len(timings(model)) == limit


def check_preparation_connection_resets(root):
    answer = {"status": "pass", "events": [{"title": "Report", "start_page": 1,
              "heading_quote": "Report", "confidence": .99}], "collection_end": None, "warnings": []}
    response = completion(compact_json(answer))

    def reset():
        failure = ConnectionResetError("[WinError 10054] An existing connection was forcibly closed by the remote host")
        failure.winerror = 10054
        return failure

    for name, failures in (("direct", [reset() for _ in range(3)]),
                           ("wrapped", [error.URLError(reset()) for _ in range(3)])):
        model = client(root, f"preparation-{name}")
        with (patch.object(request, "urlopen", side_effect=[*failures, Response(response)]) as endpoint,
              patch.object(llm, "sleep") as sleep):
            assert _ask(model, {"pages": [{"page": 1, "text": "Report"}]}, ["Report"], set(), allow_empty=False) == answer
        assert endpoint.call_count == 4
        assert [call.args[0] for call in sleep.call_args_list] == [5, 10, 20]
        assert len({call.args[0].data for call in endpoint.call_args_list}) == 1
        assert model.config.retries == DEFAULT_CONFIG.llm.retries

    for name, failures, expected in (("persistent", [reset() for _ in range(5)], 5),
                                     ("invalid", [Response(completion('{}')) for _ in range(5)], 3),
                                     ("unauthorized", [http_failure(401)], 1)):
        model = client(root, f"preparation-{name}")
        with (patch.object(request, "urlopen", side_effect=failures) as endpoint,
              patch.object(llm, "sleep") as sleep):
            with TestCase().assertRaisesRegex(PipelineError, f"failed after {expected} attempt"):
                _ask(model, {"pages": [{"page": 1, "text": "Report"}]}, ["Report"], set(), allow_empty=False)
        assert endpoint.call_count == expected
        assert sleep.call_count == (expected - 1 if name == "persistent" else 0)
        if name == "persistent":
            assert [call.args[0] for call in sleep.call_args_list] == [5, 10, 20, 30]


def check_citation_time_limits(root):
    bounded = {**TASK, "response_schema": {**TASK["response_schema"], "name": "citation_semantic_verification"},
               "timeout_seconds": 45, "total_timeout_seconds": 90}
    clock = [0.0]

    def advance(seconds):
        clock[0] += seconds

    def stalled(req, *, timeout):
        advance(timeout)
        raise TimeoutError("offline stalled request")

    model = client(root, "citation-budget")
    with (patch.object(llm, "perf_counter", side_effect=lambda: clock[0]),
          patch.object(llm, "sleep", side_effect=advance) as sleep,
          patch.object(request, "urlopen", side_effect=stalled) as endpoint):
        with TestCase().assertRaisesRegex(PipelineError, "citation_semantic_verification.*90-second total time budget"):
            model.complete_json(**bounded, validate=validate)
        assert [call.kwargs["timeout"] for call in endpoint.call_args_list] == [45, 44]
        sleep.assert_called_once_with(1)
        assert clock[0] == 90
    assert [row["timeout_seconds"] for row in timings(model)] == [45, 44]
    assert all(row["total_timeout_seconds"] == 90 for row in timings(model))
    assert timings(model)[-1]["retry_delay_seconds"] is None

    # A citation deadline must not turn into a parent segmentation repair/retry.
    clock[0] = 0
    model = client(root, "citation-nested-budget")

    def nested_endpoint(req, *, timeout):
        if json.loads(req.data)["response_format"]["json_schema"]["name"] == "offline_answer":
            assert timeout == 1200
            return Response(completion('{"ok":true}'))
        return stalled(req, timeout=timeout)

    with (patch.object(llm, "perf_counter", side_effect=lambda: clock[0]),
          patch.object(llm, "sleep", side_effect=advance),
          patch.object(request, "urlopen", side_effect=nested_endpoint) as endpoint):
        with TestCase().assertRaisesRegex(PipelineError, "request_error.*90-second total time budget"):
            model.complete_json(**TASK, validate=lambda answer: model.complete_json(**bounded, validate=validate))
        assert endpoint.call_count == 3 and clock[0] == 90
    assert timings(model)[-1]["task"] == "offline_answer" and timings(model)[-1]["attempt"] == 1

    model = client(root, "citation-long-backoff")
    with (patch.object(request, "urlopen", side_effect=http_failure(429, {"Retry-After": "120"})) as endpoint,
          patch.object(llm, "sleep") as sleep):
        with TestCase().assertRaisesRegex(PipelineError, "total time budget"):
            model.complete_json(**bounded, validate=validate)
        assert endpoint.call_count == 1 and not sleep.called

    # Output repairs consume the same budget; a success inside the budget is still accepted.
    for succeeds in (False, True):
        clock[0] = 0
        model = client(root, f"citation-repair-budget-{succeeds}")

        def repair_endpoint(req, *, timeout):
            advance(5 if succeeds and clock[0] else timeout)
            return Response(completion('{"ok":true}' if succeeds and clock[0] > 45 else '{"ok":false}'))

        with (patch.object(llm, "perf_counter", side_effect=lambda: clock[0]),
              patch.object(request, "urlopen", side_effect=repair_endpoint) as endpoint):
            if succeeds:
                assert model.complete_json(**bounded, validate=validate) == {"ok": True}
                assert clock[0] == 50
            else:
                with TestCase().assertRaisesRegex(PipelineError, "total time budget"):
                    model.complete_json(**bounded, validate=validate)
                assert clock[0] == 90
            assert endpoint.call_count == 2

    model = client(root, "citation-lower-timeout", timeout_seconds=20)
    with patch.object(request, "urlopen", return_value=Response(completion('{"ok":true}'))) as endpoint:
        assert model.complete_json(**bounded, validate=validate) == {"ok": True}
        assert endpoint.call_args.kwargs["timeout"] == 20

    for key in ("timeout_seconds", "total_timeout_seconds"):
        for invalid in (0, -1, float("inf"), float("nan")):
            with patch.object(request, "urlopen", blocked_network):
                with TestCase().assertRaisesRegex(PipelineError, "finite and positive"):
                    model.complete_json(**{**bounded, key: invalid}, validate=validate)

    # Bound real wall time even if the response body ignores the socket timeout.
    release, finished = Event(), Event()

    class SlowResponse(Response):
        def read(self):
            try:
                release.wait(5)
                return self.body
            finally:
                finished.set()

    model = client(root, "citation-wall-time", retries=1)
    started = perf_counter()
    with patch.object(request, "urlopen", return_value=SlowResponse(completion('{"ok":true}'))):
        try:
            with TestCase().assertRaisesRegex(PipelineError, "time budget"):
                model.complete_json(**{**bounded, "timeout_seconds": .05, "total_timeout_seconds": .05},
                                    validate=validate)
            assert perf_counter() - started < 1 and not finished.is_set()
            assert timings(model)[0]["outcome"] == "request_error"
        finally:
            release.set()
            assert finished.wait(1)


def check_repairs(root):
    faulty = '{"ok":false}'
    model = client(root, "repair")
    task_before = deepcopy(TASK)

    def mutating_validate(answer):
        if not answer["ok"]:
            answer["mutated"] = True
            raise ValueError("ok is false; must be true")
        validate(answer)

    with patch.object(request, "urlopen", side_effect=[Response(completion(faulty)), Response(completion('{"ok":true}'))]) as endpoint:
        assert model.complete_json(**TASK, validate=mutating_validate) == {"ok": True}
    sent = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert TASK == task_before
    assert sent[1]["messages"][:2] == sent[0]["messages"]
    assert sent[1]["response_format"] == sent[0]["response_format"]
    assert sent[1]["messages"][2] == {"role": "assistant", "content": faulty}
    assert "ValueError: ok is false; must be true" in sent[1]["messages"][3]["content"]
    assert [row["outcome"] for row in timings(model)] == ["validation_error", "pass"]
    assert all(row["usage"] == USAGE for row in timings(model))

    model = client(root, "bounded-repair", max_request_chars=1300)
    faulty = '{"ok":false,"noise":' + json.dumps('"\\\nÜ' * 1000) + '}'
    with patch.object(request, "urlopen", side_effect=[Response(completion(faulty)), Response(completion('{"ok":true}'))]) as endpoint:
        assert model.complete_json(**TASK, validate=validate) == {"ok": True}
    original, repaired = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert all(len(call.args[0].data.decode("utf-8")) <= 1300 for call in endpoint.call_args_list)
    assert repaired["messages"][:2] == original["messages"] and repaired["response_format"] == original["response_format"]
    assert repaired["messages"][2]["content"].startswith('{"ok":false')
    assert repaired["messages"][2]["content"].endswith("[failed answer truncated]")
    assert "ok must be true" in repaired["messages"][3]["content"]

    # If feedback cannot fit, fail locally without dropping evidence or submitting an oversize repair.
    model = client(root, "no-repair-room")
    model.config = replace(model.config, max_request_chars=len(model._request_body(**TASK)))
    with patch.object(request, "urlopen", return_value=Response(completion('{"ok":false}'))) as endpoint:
        with TestCase().assertRaisesRegex(PipelineError, "request_error.*original context and error cannot fit"):
            model.complete_json(**TASK, validate=validate)
        assert endpoint.call_count == 1

    # Mixed failures share the original total-attempt budget and retain repair context across a network retry.
    model = client(root, "mixed-limit", retries=3)
    with (patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":false}')), http_failure(503),
                                                        Response(completion('{"ok":false}'))]) as endpoint,
          patch.object(llm, "sleep") as sleep):
        with TestCase().assertRaisesRegex(PipelineError, "validation_error.*3 attempt"):
            model.complete_json(**TASK, validate=validate)
        assert endpoint.call_count == 3 and sleep.call_count == 1
        assert endpoint.call_args_list[1].args[0].data == endpoint.call_args_list[2].args[0].data


def check_classification_repairs(root):
    text = "Blocks partially destroyed the nets."
    segments = {"doc_id": "nets", "segments": [
        {"segment": 1, "causal_order": 1, "predecessor_segment_ids": [], "event": "Rockfall",
         "process": text, "evidence": [{"chunk_id": "source-1", "quote": text}]}
    ]}
    valid = {"rows": [{"segment": 1, "generalized_category": "Impact on permanent or temporary infrastructure",
                       "interaction_type": "Process-structure", "sediment_transport_phase": "Transportation",
                       "classification_rationale": ["T2: Damage alone does not establish connectivity direction."]}]}
    faulty = deepcopy(valid)
    faulty["rows"][0]["segment_id"] = faulty["rows"][0].pop("segment")
    raw = compact_json(faulty)
    model = client(root, "classification-repair")
    before = deepcopy(segments)
    with patch.object(request, "urlopen", side_effect=[Response(completion(raw + "\nCorrection note")),
                                                       Response(completion(raw)),
                                                       Response(completion(compact_json(valid)))]) as endpoint:
        result = classification_agent(model, segments, DEFAULT_CONFIG)
    assert segments == before and result["rows"][0]["segment"] == 1
    assert "segment_id" not in result["rows"][0] and result["rows"][0]["evidence"] == before["segments"][0]["evidence"]
    sent = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert '"segment":1' in sent[0]["messages"][0]["content"]
    assert all(body["messages"][:2] == sent[0]["messages"] and body["response_format"] == sent[0]["response_format"]
               for body in sent[1:])
    assert sent[2]["messages"][2]["content"] == raw
    assert "missing required field 'segment'" in sent[2]["messages"][3]["content"]
    assert "use 'segment', not 'segment_id'" in sent[2]["messages"][3]["content"]
    assert [row["outcome"] for row in timings(model)] == ["parsing_error", "validation_error", "pass"]
    # Each timing row says what that attempt sent: the effort, and which failure it repairs.
    assert [row["repair_of"] for row in timings(model)] == [None, "parsing_error", "validation_error"]
    assert {(row["model"], row["reasoning_effort"]) for row in timings(model)} == {(model.config.model, model.config.reasoning_effort)}

    # Correction calls must report the wrong key before reporting missing requested IDs.
    issue = {"stage": "categorization", "segment_ids": [1], "code": "reassess",
             "message": "Reassess net damage.", "suggested_action": "Use only the source evidence."}
    model = client(root, "classification-correction-repair")
    with patch.object(request, "urlopen", side_effect=[Response(completion(raw)),
                                                       Response(completion(compact_json(valid)))]) as endpoint:
        corrected = classification_agent(model, segments, DEFAULT_CONFIG, segment_ids=[1],
                                         existing=result, review_issues=[issue])
    assert corrected == result
    feedback = json.loads(endpoint.call_args_list[1].args[0].data)["messages"][-1]["content"]
    assert "missing required field 'segment'" in feedback and "omitted requested segments" not in feedback

    for value in ("1", True, 0, -1):
        invalid = deepcopy(valid)
        invalid["rows"][0]["segment"] = value
        with TestCase().assertRaisesRegex(ValueError, "field 'segment' must be a positive integer"):
            validate_classification_payload(invalid, DEFAULT_CONFIG)
    invalid = deepcopy(valid)
    invalid["rows"][0]["segment_id"] = 1
    with TestCase().assertRaisesRegex(ValueError, "unsupported field 'segment_id'"):
        validate_classification_payload(invalid, DEFAULT_CONFIG)
    model = client(root, "classification-invalid-limit")
    with patch.object(request, "urlopen", return_value=Response(completion(raw))) as endpoint:
        with TestCase().assertRaisesRegex(PipelineError, "validation_error.*3 attempt.*missing required field 'segment'"):
            classification_agent(model, segments, DEFAULT_CONFIG)
        assert endpoint.call_count == 3


def check_classification_coverage(root):
    # Reproduce a 12-segment request answered with only segment 1, then a complete repair.
    ids = list(range(1, 13))
    segments = {"doc_id": "coverage", "segments": [
        {"segment": number, "causal_order": number, "predecessor_segment_ids": [], "event": "Flood",
         "process": f"Sediment moved at site {number}.",
         "evidence": [{"chunk_id": f"source-{number}", "quote": f"Sediment moved at site {number}."}]}
        for number in ids
    ]}
    valid = {"rows": [
        {"segment": number, "generalized_category": "Sediment Surge",
         "interaction_type": "Process-process", "sediment_transport_phase": "Transportation",
         "classification_rationale": ["Sediment moved downstream."]}
        for number in ids
    ]}
    partial = {"rows": valid["rows"][:1]}
    before = deepcopy(segments)
    model = client(root, "classification-coverage")
    with patch.object(request, "urlopen", side_effect=[Response(completion(compact_json(partial))),
                                                       Response(completion(compact_json(valid)))]) as endpoint:
        result = classification_agent(model, segments, DEFAULT_CONFIG)
    assert segments == before and [row["segment"] for row in result["rows"]] == ids
    bodies = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert json.loads(bodies[0]["messages"][1]["content"])["requested_segment_ids"] == ids
    schema = bodies[0]["response_format"]["json_schema"]["schema"]
    rows_schema = schema["properties"]["rows"]
    assert rows_schema["minItems"] == rows_schema["maxItems"] == 12
    assert rows_schema["items"]["properties"]["segment"]["enum"] == ids
    assert Draft202012Validator(schema).is_valid(valid)
    assert not Draft202012Validator(schema).is_valid(partial)
    assert bodies[1]["response_format"] == bodies[0]["response_format"]
    assert "missing=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]" in bodies[1]["messages"][-1]["content"]
    assert [row["outcome"] for row in timings(model)] == ["validation_error", "pass"]

    # Targeted calls use permanent, potentially nonconsecutive IDs and retain unaffected rows.
    segments["segments"][-1]["segment"] = 19
    result["rows"][-1]["segment"] = 19
    targeted = {"rows": [valid["rows"][1], valid["rows"][6]]}
    model = client(root, "classification-targeted-coverage")
    with patch.object(request, "urlopen", return_value=Response(completion(compact_json(targeted)))) as endpoint:
        revised = classification_agent(model, segments, DEFAULT_CONFIG, segment_ids=[2, 7], existing=result)
    assert revised == result
    body = json.loads(endpoint.call_args.args[0].data)
    rows_schema = body["response_format"]["json_schema"]["schema"]["properties"]["rows"]
    assert rows_schema["minItems"] == rows_schema["maxItems"] == 2
    assert rows_schema["items"]["properties"]["segment"]["enum"] == [2, 7]

    # A provider ignoring schema constraints must still fail closed after the existing attempt budget.
    model = client(root, "classification-coverage-limit")
    with patch.object(request, "urlopen", return_value=Response(completion(compact_json(partial)))) as endpoint:
        with TestCase().assertRaisesRegex(PipelineError, "validation_error.*3 attempt.*coverage mismatch"):
            classification_agent(model, segments, DEFAULT_CONFIG)
        assert endpoint.call_count == 3


def check_parsing_and_partial_output(root):
    malformed = '{"ok":tru'
    partial = completion('{"ok":true}')
    partial["choices"][0]["finish_reason"] = "length"
    for name, faulty in (("parsing", completion(malformed)), ("bad-envelope", b'{"choices":'),
                         ("trailing-partial", completion('{"ok":true}{"unfinished":')),
                         ("partial", partial), ("failed", completion('{"ok":true}', status="failed")),
                         ("pending", completion('{"ok":true}', status="in_progress")),
                         ("incomplete-output", {"output": [{"content": [{"parsed": {"ok": True}}]},
                                                            {"status": "incomplete", "content": []}]})):
        model = client(root, name)
        with patch.object(request, "urlopen", side_effect=[Response(faulty), Response(completion('{"ok":true}'))]) as endpoint:
            assert model.complete_json(**TASK, validate=validate) == {"ok": True}
        assert [row["outcome"] for row in timings(model)] == ["parsing_error", "pass"]
        feedback = json.loads(endpoint.call_args_list[1].args[0].data)["messages"]
        assert feedback[2]["content"] and "parsing_error" in feedback[3]["content"]

    for name, response, outcome in (("invalid-limit", completion('{"ok":false}'), "validation_error"),
                                     ("partial-limit", partial, "parsing_error"),
                                     ("error-envelope", {"error": {"code": "invalid_api_key"}}, "request_error")):
        model = client(root, name, retries=2)
        with patch.object(request, "urlopen", return_value=Response(response)) as endpoint:
            with TestCase().assertRaisesRegex(PipelineError, outcome):
                model.complete_json(**TASK, validate=validate)
            assert endpoint.call_count == (1 if outcome == "request_error" else 2)

    # A permanent failure inside a validator's nested citation call must not restart the parent call.
    model = client(root, "nested")
    with patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":true}')), http_failure(401)]) as endpoint:
        with TestCase().assertRaisesRegex(PipelineError, "request_error"):
            model.complete_json(**TASK, validate=lambda answer: model.complete_json(**TASK, validate=validate))
        assert endpoint.call_count == 2


def check_human_timing_and_failed_save(root):
    inputs = root / "inputs"
    inputs.mkdir()
    (inputs / "report.txt").write_text("Heavy rainfall mobilized sediment into the channel.", encoding="utf-8")
    manifest = pipeline.run_pipeline(inputs, root / "runs", client=SmokeClient())
    assert manifest["status"] == "awaiting_human_review", manifest["errors"]
    run = Path(manifest["artifact_dir"])
    model = replace(client(root, "unused"), timing_path=None)
    review = {"status": "pass", "summary": "Offline review", "issues": [], "checks": dict.fromkeys(CHECK_NAMES, True)}

    def answer(req, **kwargs):
        body = json.loads(req.data)
        if body["response_format"]["json_schema"]["name"] == "whole_report_evaluation":
            result = review
        else:
            data = json.loads(body["messages"][1]["content"])
            rows = read_json(run / "classified.json")["rows"]
            result = {"rows": [{key: row[key] for key in ("segment", "generalized_category", "interaction_type",
                                                         "sediment_transport_phase", "classification_rationale")}
                               for row in rows if row["segment"] in data["requested_segment_ids"]]}
        return Response(completion(compact_json(result)))

    with patch.object(request, "urlopen", answer):
        assert human_review.apply_candidate_edits(run, [{"segment": 1, "field": "interaction_type",
                                                         "new_value": "Process-topography"}], client=model)["status"] == "awaiting_human_review"
        assert human_review.request_correction(run, requested_stage="categorization", segment_ids=[1],
                                               client=model)["status"] == "awaiting_human_review"
    rows = [json.loads(line) for line in (run / "timings.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [row for row in rows if row["type"] == "llm_call"]
    assert [row["task"] for row in calls] == ["whole_report_evaluation", "classified_segments", "whole_report_evaluation"]
    assert all(row["usage"] == USAGE and row["outcome"] == "pass" for row in calls)
    assert model.timing_path is None

    original_history = read_json(run / "self_evaluation.json")
    with patch.object(request, "urlopen", side_effect=http_failure(401)):
        with TestCase().assertRaises(PipelineError):
            human_review.apply_candidate_edits(run, [{"segment": 1, "field": "interaction_type",
                                                     "new_value": "Process-process"}], client=model)
    assert read_json(run / "manifest.json")["status"] == "failed"
    assert read_json(run / "self_evaluation.json") == original_history
    with TestCase().assertRaises(PipelineError):
        human_review.approve_run(run)
    assert not (run / "final_rows.json").exists() and not (run / "final_rows.csv").exists()

    # Invalid model output cannot become a valid saved segmentation or candidate.
    with patch.object(request, "urlopen", return_value=Response(completion('{"segments":[]}'))):
        failed = pipeline.run_pipeline(inputs, root / "invalid-runs", client=model)
    assert failed["status"] == "failed"
    failed_dir = Path(failed["artifact_dir"])
    assert not (failed_dir / "segments.json").exists() and not (failed_dir / "candidate_report.json").exists()


def _sse_lines(events):
    out = []
    for item in events:
        if isinstance(item, tuple):
            event_name, payload = item
            out.append(f"event: {event_name}\n".encode("utf-8"))
            out.append(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
        elif item == "[DONE]":
            out.append(b"data: [DONE]\n\n")
        else:
            out.append(f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8"))
    return out


class SSEResponse:
    def __init__(self, lines, *, headers=None, on_line=None):
        raw = b"".join(lines).splitlines(keepends=True)
        self._lines = iter(raw)
        self.headers = {"Content-Type": "text/event-stream; charset=utf-8"} if headers is None else headers
        self.closed = False
        self.lines_read = 0
        self._on_line = on_line

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def readline(self):
        if self.closed:
            return b""
        line = next(self._lines, b"")
        if line:
            self.lines_read += 1
            if self._on_line is not None:
                self._on_line(self.lines_read, line)
        return line

    def read(self):
        return b"".join(self._lines)

    def close(self):
        self.closed = True


def test_offline_llm_checks():
    main()


def test_shared_prefix_key_ordering_and_responses_images():
    chat_client = llm.ChatClient("offline", replace(DEFAULT_CONFIG.llm, api_base_url="https://offline.invalid/v1"))
    shared = {"controlled_labels": {"a": ["x"]}, "methods": ["m1"], "candidates": [{"id": "S1"}]}
    body1 = json.loads(chat_client._request_body(
        system_prompt="Place segment",
        user_payload={"segment": 1, "pages": [{"page": 1}], **shared},
        response_schema=None,
    ))
    body2 = json.loads(chat_client._request_body(
        system_prompt="Place segment",
        user_payload={"segment": 2, "controlled_labels": shared["controlled_labels"],
                      "candidates": shared["candidates"], "methods": shared["methods"], "pages": [{"page": 2}]},
        response_schema=None,
    ))
    c1, c2 = body1["messages"][1]["content"], body2["messages"][1]["content"]
    assert list(json.loads(c1).keys()) == ["candidates", "methods", "controlled_labels", "segment", "pages"]
    assert list(json.loads(c2).keys()) == ["candidates", "methods", "controlled_labels", "segment", "pages"]
    # Identical prefix through all shared keys maximizes vLLM KV-cache reuse.
    shared_prefix = compact_json({"candidates": [{"id": "S1"}], "methods": ["m1"], "controlled_labels": {"a": ["x"]}})[:-1] + ","
    assert c1.startswith(shared_prefix) and c2.startswith(shared_prefix)

    # /responses with images splits shared context before images and call-specific payload after images.
    resp_client = llm.ChatClient(
        "offline",
        replace(DEFAULT_CONFIG.llm, api_base_url="https://offline.invalid/v1", text_endpoint="/responses"),
    )
    img = "data:image/png;base64,AAAA"
    with_shared = json.loads(resp_client._request_body(
        system_prompt="Place segment",
        user_payload={"segment": 1, **shared},
        response_schema=None,
        images=[img],
    ))
    parts = with_shared["input"][1]["content"]
    assert len(parts) == 3
    assert parts[0]["type"] == "input_text" and parts[0]["text"].startswith("Shared context")
    assert '"candidates":' in parts[0]["text"] and '"segment":' not in parts[0]["text"]
    assert parts[1] == {"type": "input_image", "image_url": img, "detail": "auto"}
    assert parts[2]["type"] == "input_text" and parts[2]["text"].startswith("This call: ")
    assert json.loads(parts[2]["text"].removeprefix("This call: ")) == {"segment": 1}

    # Payloads without shared keys (e.g. vision.py) keep the single input_text + input_image layout.
    no_shared = json.loads(resp_client._request_body(
        system_prompt="Describe",
        user_payload={"question": "What?", "sources": []},
        response_schema=None,
        images=[img],
    ))
    assert [p["type"] for p in no_shared["input"][1]["content"]] == ["input_text", "input_image"]


def test_openai_streaming_chat_completions_responses_and_json_fallback(tmp_path):
    # /chat/completions SSE stream with reasoning, split content, finish_reason and final usage chunk.
    model = client(tmp_path, "stream-chat")
    stream = SSEResponse(_sse_lines([
        {"id": "cmpl_1", "model": model.config.model,
         "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "step 1 "}, "finish_reason": None}]},
        {"id": "cmpl_1", "model": model.config.model,
         "choices": [{"index": 0, "delta": {"content": '{"ok":'}, "finish_reason": None}]},
        {"id": "cmpl_1", "model": model.config.model,
         "choices": [{"index": 0, "delta": {"content": "true}"}, "finish_reason": "stop"}]},
        {"id": "cmpl_1", "model": model.config.model, "choices": [], "usage": USAGE},
        "[DONE]",
    ]))
    with patch.object(request, "urlopen", return_value=stream) as endpoint:
        assert model.complete_json(**TASK, validate=validate) == {"ok": True}
    sent = json.loads(endpoint.call_args.args[0].data)
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert timings(model)[0]["usage"] == USAGE

    # Strict router rejecting stream_options falls back automatically without failing the call.
    strict_model = client(tmp_path, "stream-no-opts")
    fallback_stream = SSEResponse(_sse_lines([
        {"id": "cmpl_2", "choices": [{"index": 0, "delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ]))
    with patch.object(
        request, "urlopen",
        side_effect=[http_failure(400, detail={"error": {"message": "Extra inputs are not permitted: stream_options"}}),
                     fallback_stream],
    ) as endpoint:
        assert strict_model.complete_json(**TASK, validate=validate) == {"ok": True}
    assert endpoint.call_count == 2
    assert "stream_options" in json.loads(endpoint.call_args_list[0].args[0].data)
    assert "stream_options" not in json.loads(endpoint.call_args_list[1].args[0].data)

    # /responses SSE stream with reasoning delta, output_text deltas, and response.completed.
    resp_model = client(tmp_path, "stream-responses", text_endpoint="/responses")
    resp_usage = {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}
    resp_stream = SSEResponse(_sse_lines([
        ("response.created", {"type": "response.created", "response": {"id": "resp_1", "model": resp_model.config.model, "status": "in_progress"}}),
        ("response.reasoning_text.delta", {"type": "response.reasoning_text.delta", "delta": "checking..."}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": '{"ok":'}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "true}"}),
        ("response.completed", {"type": "response.completed", "response": {
            "id": "resp_1", "model": resp_model.config.model, "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": '{"ok":true}'}]}],
            "usage": resp_usage,
        }}),
    ]))
    with patch.object(request, "urlopen", return_value=resp_stream) as endpoint:
        assert resp_model.complete_json(**TASK, validate=validate) == {"ok": True}
    sent_resp = json.loads(endpoint.call_args.args[0].data)
    assert sent_resp["stream"] is True and "stream_options" not in sent_resp
    assert timings(resp_model)[0]["usage"] == resp_usage

    # Seamless JSON fallback when server responds with application/json despite stream=True, and stream=False omits key.
    json_resp = SSEResponse([compact_json(completion('{"ok":true}')).encode("utf-8")],
                            headers={"Content-Type": "application/json"})
    with patch.object(request, "urlopen", return_value=json_resp):
        assert model.complete_json(**TASK, validate=validate) == {"ok": True}
    no_stream = client(tmp_path, "no-stream", stream=False)
    assert "stream" not in json.loads(no_stream._request_body(**TASK))


def test_streaming_early_abort_whitespace_loop_runaway_reasoning_and_deadline(tmp_path):
    # 1. Whitespace loop aborts stream early, closes response, writes failed_responses.jsonl, and repairs cleanly.
    ws_events = [
        {"choices": [{"index": 0, "delta": {"content": '{"ok":'}, "finish_reason": None}]},
        *[{"choices": [{"index": 0, "delta": {"content": " " * 25}, "finish_reason": None}]} for _ in range(12)],
        {"choices": [{"index": 0, "delta": {"content": "true}"}, "finish_reason": "stop"}]},
        "[DONE]",
    ]
    ws_stream = SSEResponse(_sse_lines(ws_events))
    good_stream = SSEResponse(_sse_lines([
        {"choices": [{"index": 0, "delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ]))
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws_client = client(ws_dir, "timings")
    with patch.object(request, "urlopen", side_effect=[ws_stream, good_stream]):
        assert ws_client.complete_json(**TASK, validate=validate) == {"ok": True}
    assert ws_stream.closed
    assert ws_stream.lines_read < len(ws_events) * 2  # aborted before draining trailing events
    assert [row["outcome"] for row in timings(ws_client)] == ["parsing_error", "pass"]
    assert "whitespace loop" in timings(ws_client)[0]["error"]
    assert "incomplete" in timings(ws_client)[0]["error"]
    failed_records = [json.loads(line) for line in (ws_dir / "failed_responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(failed_records) == 1 and "whitespace loop" in failed_records[0]["error"]
    assert failed_records[0]["content_head"].startswith('{"ok":')

    # 2. Runaway reasoning aborts stream early when max_output_tokens is set and 0 answer chars emitted.
    runaway_events = [
        *[{"choices": [{"index": 0, "delta": {"reasoning_content": f"think-{i:04d} " + "r" * 990}, "finish_reason": None}]}
          for i in range(40)],
        {"choices": [{"index": 0, "delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ]
    runaway_stream = SSEResponse(_sse_lines(runaway_events))
    runaway_dir = tmp_path / "runaway"
    runaway_dir.mkdir()
    runaway_client = client(runaway_dir, "timings", max_output_tokens=10000, retries=1)
    with patch.object(request, "urlopen", return_value=runaway_stream):
        with TestCase().assertRaisesRegex(PipelineError, "runaway reasoning.*incomplete"):
            runaway_client.complete_json(**TASK, validate=validate)
    assert runaway_stream.closed
    assert runaway_stream.lines_read < 65  # aborted around 25k chars (~26 chunks), well before 40 chunks
    failed_records = [json.loads(line) for line in (runaway_dir / "failed_responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(failed_records) == 1
    assert failed_records[0]["content_chars"] == 0
    assert failed_records[0]["reasoning_chars"] > 25000
    assert len(failed_records[0]["reasoning_head"]) == llm.FAILED_RESPONSE_EDGE_CHARS
    assert len(failed_records[0]["reasoning_tail"]) == llm.FAILED_RESPONSE_EDGE_CHARS

    # 3. Deadline expiration during SSE stream closes response immediately and raises retryable _RequestError.
    clock = [0.0]

    def tick(_count, _line):
        clock[0] += 10.0

    slow_stream = SSEResponse(_sse_lines([
        {"choices": [{"index": 0, "delta": {"content": '{"ok":'}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "true}"}, "finish_reason": "stop"}]},
        "[DONE]",
    ]), on_line=tick)
    with patch.object(llm, "perf_counter", side_effect=lambda: clock[0]):
        with TestCase().assertRaisesRegex(llm._RequestError, "exceeded time limit") as exc_info:
            llm._read_openai_stream(slow_stream, is_responses=False, max_output_tokens=None, deadline=15.0)
    assert exc_info.exception.retryable is True and slow_stream.closed

    # 4. _post_with_timeout closes active closeable stream when wall timeout expires.
    block_ev, close_ev = Event(), Event()

    class BlockingStream:
        headers = {"Content-Type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def readline(self):
            block_ev.wait(5)
            return b""

        def close(self):
            close_ev.set()
            block_ev.set()

    timeout_client = client(tmp_path, "stream-wall-timeout", retries=1)
    with patch.object(request, "urlopen", return_value=BlockingStream()):
        with TestCase().assertRaisesRegex(PipelineError, "time"):
            timeout_client.complete_json(**TASK, validate=validate, timeout_seconds=0.05, total_timeout_seconds=0.05)
    assert close_ev.wait(1)


def test_failed_responses_jsonl_written_for_parsing_and_incomplete(tmp_path):
    long_content = "HEAD_CONTENT_" + ("c" * 5000) + "_TAIL_CONTENT"
    long_reasoning = "HEAD_REASON_" + ("r" * 5000) + "_TAIL_REASON"
    truncated = {
        "choices": [{
            "finish_reason": "length",
            "message": {"role": "assistant", "content": long_content, "reasoning_content": long_reasoning},
        }],
        "usage": USAGE,
    }
    model = client(tmp_path, "timings")
    with patch.object(request, "urlopen", side_effect=[Response(truncated), Response(completion('{"ok":true}'))]):
        assert model.complete_json(**TASK, validate=validate) == {"ok": True}
    records = [json.loads(line) for line in (tmp_path / "failed_responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    rec = records[0]
    assert rec["outcome"] == "parsing_error" and rec["task"] == "offline_answer" and rec["attempt"] == 1
    assert rec["content_chars"] == len(long_content)
    assert rec["content_head"].startswith("HEAD_CONTENT_") and len(rec["content_head"]) == llm.FAILED_RESPONSE_EDGE_CHARS
    assert rec["content_tail"].endswith("_TAIL_CONTENT") and len(rec["content_tail"]) == llm.FAILED_RESPONSE_EDGE_CHARS
    assert rec["reasoning_chars"] == len(long_reasoning)
    assert rec["reasoning_head"].startswith("HEAD_REASON_") and len(rec["reasoning_head"]) == llm.FAILED_RESPONSE_EDGE_CHARS
    assert rec["reasoning_tail"].endswith("_TAIL_REASON") and len(rec["reasoning_tail"]) == llm.FAILED_RESPONSE_EDGE_CHARS

    # Incomplete /responses SSE stream also writes to failed_responses.jsonl.
    resp_dir = tmp_path / "resp_incomplete"
    resp_dir.mkdir()
    resp_model = client(resp_dir, "timings", text_endpoint="/responses")
    inc_stream = SSEResponse(_sse_lines([
        ("response.reasoning_summary_text.delta", {"type": "response.reasoning_summary_text.delta", "delta": "partial reasoning"}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": '{"ok":'}),
        ("response.incomplete", {"type": "response.incomplete", "response": {"id": "r1", "status": "incomplete", "output": []}}),
    ]))
    ok_stream = SSEResponse(_sse_lines([
        ("response.completed", {"type": "response.completed", "response": {
            "id": "r2", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": '{"ok":true}'}]}],
        }}),
    ]))
    with patch.object(request, "urlopen", side_effect=[inc_stream, ok_stream]):
        assert resp_model.complete_json(**TASK, validate=validate) == {"ok": True}
    resp_failed = [json.loads(line) for line in (resp_dir / "failed_responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(resp_failed) == 1
    assert resp_failed[0]["content_head"] == '{"ok":'
    assert resp_failed[0]["reasoning_head"] == "partial reasoning"

    # Ordinary validation_error (valid JSON, wrong value) does not clutter failed_responses.jsonl.
    val_dir = tmp_path / "val_only"
    val_dir.mkdir()
    val_model = client(val_dir, "timings")
    with patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":false}')), Response(completion('{"ok":true}'))]):
        assert val_model.complete_json(**TASK, validate=validate) == {"ok": True}
    assert not (val_dir / "failed_responses.jsonl").exists()


def test_task_and_repair_reasoning_efforts_and_concurrency_config(tmp_path):
    cfg = LLMConfig(
        provider="self_hosted",
        api_base_url="https://offline.invalid/v1",
        reasoning_effort="medium",
        task_reasoning_efforts=[["localization_review", "low"], ["localization_frame", "high"]],
        repair_reasoning_effort="low",
    )
    assert cfg.task_reasoning_efforts == (("localization_review", "low"), ("localization_frame", "high"))
    assert hash(cfg) is not None  # frozen & hashable after normalizing list-of-lists
    assert cfg.effort_for("localization_review") == "low"
    assert cfg.effort_for("localization_frame") == "high"
    assert cfg.effort_for("segment_placement") == "medium"
    assert cfg.effort_for("localization_frame", is_repair=True) == "low"
    assert cfg.effort_for("localization_review", is_repair=True, override="xhigh") == "xhigh"

    # Profile effort cap still applies (GPT caps "max" to "xhigh").
    gpt_cfg = LLMConfig(provider="gpt", reasoning_effort="medium", task_reasoning_efforts=(("segment_placement", "max"),))
    assert gpt_cfg.effort_for("segment_placement") == "xhigh"

    # End-to-end: attempt 1 uses task effort ("high"), attempt 2 repair uses repair_reasoning_effort ("low").
    task_schema = {**TASK["response_schema"], "name": "localization_frame"}
    model = llm.ChatClient("offline", cfg, tmp_path / "efforts.jsonl")
    with patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":false}')), Response(completion('{"ok":true}'))]) as endpoint:
        assert model.complete_json(system_prompt=TASK["system_prompt"], user_payload=TASK["user_payload"],
                                   response_schema=task_schema, validate=validate) == {"ok": True}
    bodies = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert [b["reasoning_effort"] for b in bodies] == ["high", "low"]
    assert [row["reasoning_effort"] for row in timings(model)] == ["high", "low"]

    # Explicit per-call override takes precedence over both task and repair efforts.
    model2 = llm.ChatClient("offline", cfg, tmp_path / "override.jsonl")
    with patch.object(request, "urlopen", side_effect=[Response(completion('{"ok":false}')), Response(completion('{"ok":true}'))]) as endpoint:
        assert model2.complete_json(system_prompt=TASK["system_prompt"], user_payload=TASK["user_payload"],
                                    response_schema=task_schema, validate=validate, reasoning_effort="xhigh") == {"ok": True}
    bodies2 = [json.loads(call.args[0].data) for call in endpoint.call_args_list]
    assert [b["reasoning_effort"] for b in bodies2] == ["xhigh", "xhigh"]
    assert [row["reasoning_effort"] for row in timings(model2)] == ["xhigh", "xhigh"]

    # PipelineConfig.max_concurrency validation and effective_concurrency rules.
    assert DEFAULT_CONFIG.max_concurrency == 3
    for bad in (0, -1, True):
        with TestCase().assertRaisesRegex(ValueError, "max_concurrency"):
            PipelineConfig(max_concurrency=bad)
    p_cfg = PipelineConfig(max_concurrency=4)
    assert effective_concurrency(p_cfg, model) == 4
    assert effective_concurrency(PipelineConfig(max_concurrency=1), model) == 1
    assert effective_concurrency(p_cfg, SmokeClient()) == 1
    cli_client = llm.ChatClient("", LLMConfig(provider="claude_code"))
    assert effective_concurrency(p_cfg, cli_client) == 1

    class SubClient(llm.ChatClient):
        def _post(self, **kwargs):
            return super()._post(**kwargs)

    assert effective_concurrency(p_cfg, SubClient("offline", cfg)) == 1


def test_concurrent_complete_json_thread_safety(tmp_path):
    workers = 6
    barrier = Barrier(workers)
    shared_client = client(tmp_path, "concurrent")
    seen_attempts: dict[int, list[tuple[int | None, int | None]]] = {}
    errors: list[Exception] = []

    def fake_urlopen(req, *, timeout):
        body = json.loads(req.data)
        payload = json.loads(body["messages"][1]["content"])
        worker_id = payload["worker"]
        is_repair = len(body["messages"]) > 2
        if worker_id % 2 == 0 and not is_repair:
            return Response(completion(json.dumps({"worker": worker_id, "ok": False})))
        return Response(completion(json.dumps({"worker": worker_id, "ok": True})))

    def run_worker(worker_id: int):
        try:
            records: list[tuple[int | None, int | None]] = []

            def check(ans):
                records.append((shared_client.attempt, shared_client.max_attempts))
                if len(records) == 1:
                    barrier.wait(timeout=5)
                assert shared_client.attempt == len(records)
                assert shared_client.max_attempts == shared_client.config.retries
                if not ans["ok"]:
                    raise ValueError(f"worker {worker_id} retry")

            result = shared_client.complete_json(
                system_prompt="Return worker result",
                user_payload={"worker": worker_id},
                response_schema=TASK["response_schema"],
                validate=check,
            )
            assert result == {"worker": worker_id, "ok": True}
            seen_attempts[worker_id] = records
        except Exception as exc:
            errors.append(exc)

    with patch.object(request, "urlopen", side_effect=fake_urlopen):
        threads = [Thread(target=run_worker, args=(i,)) for i in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    assert not errors
    for worker_id in range(workers):
        expected = [(1, 3), (2, 3)] if worker_id % 2 == 0 else [(1, 3)]
        assert seen_attempts[worker_id] == expected
    rows = timings(shared_client)
    assert len(rows) == 9  # 3 workers * 2 attempts + 3 workers * 1 attempt
    assert sum(1 for r in rows if r["outcome"] == "pass") == workers
    assert sum(1 for r in rows if r["outcome"] == "validation_error") == workers // 2


def main():
    with (TemporaryDirectory(prefix="hazard-llm-") as directory,
          patch.object(request.OpenerDirector, "open", blocked_network),
          patch.object(socket.socket, "connect", blocked_network),
          patch.object(socket.socket, "connect_ex", blocked_network)):
        root = Path(directory)
        check_quotation_preprocessing(root)
        check_request_failures(root)
        check_preparation_connection_resets(root)
        check_citation_time_limits(root)
        check_repairs(root)
        check_classification_repairs(root)
        check_classification_coverage(root)
        check_parsing_and_partial_output(root)
        check_human_timing_and_failed_save(root)
    print("Offline LLM checks passed: permanent/transient failures, bounded retries, repair context/size, usage, timing and save gates.")


if __name__ == "__main__":
    main()
