"""Resuming failed runs from their saved stage outputs (offline)."""

import socket
import urllib.request
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pytest
from docx import Document

from multi_hazard_pipeline import pipeline
from multi_hazard_pipeline.config import DEFAULT_CONFIG
from multi_hazard_pipeline.core import read_json
from multi_hazard_pipeline.errors import PipelineError
from test_corrections import TEXTS, CorrectionClient
from test_regressions import blocked_network

CONFIG = replace(DEFAULT_CONFIG, max_correction_rounds=1)


class UsageLimit(Exception):
    pass


class FailingClient(CorrectionClient):
    """Fails on the nth request of one kind, as a subscription usage limit would."""

    def __init__(self, name, nth):
        super().__init__()
        self.fail_name, self.fail_nth, self.seen = name, nth, 0

    def complete_json(self, **kwargs):
        if kwargs["response_schema"]["name"] == self.fail_name:
            self.seen += 1
            if self.seen == self.fail_nth:
                raise UsageLimit("You've hit your 5-hour limit")
        return super().complete_json(**kwargs)


@pytest.fixture()
def inputs():
    with (TemporaryDirectory(prefix="hazard-resume-") as directory,
          patch.object(urllib.request.OpenerDirector, "open", blocked_network),
          patch.object(socket.socket, "connect", blocked_network)):
        root = Path(directory)
        (root / "inputs").mkdir()
        doc = Document()
        for text in TEXTS:
            doc.add_paragraph(text)
        doc.save(root / "inputs" / "report.docx")
        yield root


def failed_run(root, name, nth):
    manifest = pipeline.run_pipeline(root / "inputs", root / "runs", CONFIG, client=FailingClient(name, nth))
    assert manifest["status"] == "failed"
    return Path(manifest["artifact_dir"])


def names(client):
    return [name for name, _ in client.calls]


def test_first_pass_failure_resumes_without_repeating_earlier_stages(inputs):
    run = failed_run(inputs, "classified_segments", 1)
    client = CorrectionClient()
    manifest = pipeline.execute_run(run, CONFIG, client=client, resume=True)
    assert manifest["status"] == "awaiting_human_review", manifest["errors"]
    # Saved segments are reused: the only segmentation request is the correction round's.
    assert names(client)[0] == "classified_segments" and names(client).count("causal_segments") == 1
    assert manifest["resumes"][0]["failed_stage"] == "categorization"
    assert manifest["resumes"][0]["reused"] == ["source", "translated", "segments"]
    assert manifest["correction_rounds"] == 1 and read_json(run / "candidate_report.json")["rows"][0]["segment"] == 4


def test_failure_inside_a_correction_round_repeats_only_that_round(inputs):
    run = failed_run(inputs, "classified_segments", 2)  # the round's segments.json was already replaced
    assert [row["segment"] for row in read_json(run / "segments.json")["segments"]] == [4, 2, 3]
    client = CorrectionClient()
    client.reviews = 1  # the first evaluation is saved; the next one judges the corrected report
    manifest = pipeline.execute_run(run, CONFIG, client=client, resume=True)
    assert manifest["status"] == "awaiting_human_review", manifest["errors"]
    assert names(client) == ["causal_segments", "classified_segments", "whole_report_evaluation"]
    history = read_json(run / "self_evaluation.json")
    assert manifest["correction_rounds"] == 1 and len(history["correction_rounds"]) == 1
    assert history["candidate_revision"] == read_json(run / "candidate_report.json")["candidate_revision"] == 2


def test_failure_after_the_round_built_its_candidate_only_evaluates_it(inputs):
    run = failed_run(inputs, "whole_report_evaluation", 2)
    client = CorrectionClient()
    client.reviews = 1
    manifest = pipeline.execute_run(run, CONFIG, client=client, resume=True)
    assert manifest["status"] == "awaiting_human_review", manifest["errors"]
    assert names(client) == ["whole_report_evaluation"]
    history = read_json(run / "self_evaluation.json")
    assert history["correction_rounds"][-1]["resumed"] and history["candidate_revision"] == 2
    assert manifest["correction_rounds"] == 1


def test_only_failed_or_interrupted_runs_resume(inputs):
    manifest = pipeline.run_pipeline(inputs / "inputs", inputs / "runs", CONFIG, client=CorrectionClient())
    assert manifest["status"] == "awaiting_human_review"
    with TestCase().assertRaises(PipelineError):
        pipeline.execute_run(manifest["artifact_dir"], CONFIG, client=CorrectionClient(), resume=True)
