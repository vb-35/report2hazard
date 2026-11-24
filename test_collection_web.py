"""Exercise collection status and recovery through the Flask interface."""

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from multi_hazard_pipeline import pipeline, web
from multi_hazard_pipeline.core import read_json
from test_regressions import SmokeClient


class Queue:
    def __init__(self):
        self.tasks = []

    def submit(self, operation):
        self.tasks.append(operation)

    def run_next(self):
        self.tasks.pop(0)()


def submit_collection(client, files):
    response = client.post("/runs", data={
        "files": files, "report_mode": "multi", "provider": "gpt", "model": "test-model", "effort": "low",
    })
    assert response.status_code == 303, response.data
    return response.headers["Location"]


def report_uploads():
    return [(io.BytesIO(b"Heavy rain triggered a debris flow that blocked the main road."), name)
            for name in ("first.txt", "second.txt")]


def collection_state(client, url):
    response = client.get(url + "/collection")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    return response.json


def manifest_path(root, url):
    return root / url.rsplit("/", 1)[-1] / "manifest.json"


def test_interrupted_children_can_retry_individually_with_saved_model(tmp_path, monkeypatch):
    queue = Queue()
    client = web.create_app(tmp_path, executor=queue).test_client()
    url = submit_collection(client, report_uploads())
    assert collection_state(client, url)["status"] == "queued"
    assert len(queue.tasks) == 1

    def simulate_shutdown(run_dir, config):
        state = collection_state(client, url)
        assert [item["status"] for item in state["reports"]] == ["queued", "queued"]
        assert [item["status"] for item in state["stages"]] == ["completed", "pending", "pending"]
        assert state["progress"] == 5
        for report in state["reports"]:
            assert read_json(manifest_path(tmp_path, report["url"]))["worker"]
        raise SystemExit

    with monkeypatch.context() as m:
        m.setattr(web, "execute_run", simulate_shutdown)
        with pytest.raises(SystemExit):
            queue.run_next()
    first, second = [report["url"] for report in collection_state(client, url)["reports"]]
    # A child from an older collection may have only the parent's worker marker.
    legacy_path = manifest_path(tmp_path, second)
    legacy = read_json(legacy_path)
    legacy.pop("worker")
    pipeline.save_manifest(legacy_path.parent, legacy)

    monkeypatch.setattr(web, "worker_alive", lambda worker: False if worker else None)
    client = web.create_app(tmp_path, executor=queue).test_client()
    state = collection_state(client, url)
    assert state["status"] == "failed"
    assert [report["status"] for report in state["reports"]] == ["failed", "failed"]
    assert state["stages"][-1]["status"] == "pending"
    assert b"Retry extraction" in client.get(first).data
    assert b"Interrupted" in str(read_json(legacy_path)["errors"]).encode()
    assert second.encode() in client.get(first).data
    assert first.encode() not in client.get("/").data

    configs = []

    def offline_client(config):
        configs.append((config.provider, config.model, config.reasoning_effort))
        return SmokeClient()

    monkeypatch.setattr(web.ChatClient, "from_config", offline_client)
    assert client.post(first + "/retry").status_code == 303
    assert client.post(first + "/retry").status_code == 409
    assert client.post(url + "/delete").status_code == 409
    queue.run_next()
    assert (manifest_path(tmp_path, first).parent / "source.json").is_file()
    state = collection_state(client, url)
    assert state["status"] == "awaiting_human_review"
    assert "1 failed or unavailable" in state["activity"]
    assert client.post(first + "/decision", data={"decision": "approve"}).status_code == 303
    assert collection_state(client, url)["status"] == "completed_with_errors"
    assert client.post(second + "/retry").status_code == 303
    queue.run_next()
    assert configs == [("gpt", "test-model", "low")] * 2
    assert client.post(first + "/retry").status_code == 409
    assert client.post(second + "/decision", data={"decision": "approve"}).status_code == 303
    assert collection_state(client, url)["status"] == "approved"
    assert client.post(second + "/delete").status_code == 409
    assert client.post(url + "/delete").status_code == 303
    assert not list(tmp_path.glob("*/manifest.json"))
    assert not list((tmp_path / ".uploads").iterdir())


def test_escaped_child_failure_does_not_stop_later_children(tmp_path, monkeypatch):
    queue = Queue()
    client = web.create_app(tmp_path, executor=queue).test_client()
    url = submit_collection(client, report_uploads())

    def execute(run_dir, config):
        manifest = read_json(run_dir / "manifest.json")
        if manifest["inputs"][0]["filename"] == "first.txt":
            raise RuntimeError("could not start extraction")
        manifest.update(status="rejected", current_stage="human_review", progress=90)
        pipeline.save_manifest(run_dir, manifest)

    monkeypatch.setattr(web, "execute_run", execute)
    queue.run_next()
    state = collection_state(client, url)
    assert state["status"] == "completed_with_errors"
    assert [item["status"] for item in state["reports"]] == ["failed", "rejected"]
    assert state["reports"][1]["progress"] == 100
    missing, second = state["reports"]
    pipeline_manifest = manifest_path(tmp_path, missing["url"])
    assert read_json(pipeline_manifest)["errors"][0]["message"] == "could not start extraction"
    pipeline_manifest.unlink()
    assert collection_state(client, url)["reports"][0]["url"] is None
    assert b"Previous report" not in client.get(second["url"]).data
    assert client.post(url + "/delete").status_code == 303
    assert not pipeline_manifest.parent.exists()


def test_failed_preparation_can_delete_unpublished_child(tmp_path, monkeypatch):
    queue = Queue()
    client = web.create_app(tmp_path, executor=queue).test_client()
    url = submit_collection(client, report_uploads())
    created = []

    def create_first(*args, **kwargs):
        if created:
            raise OSError("disk full")
        child = pipeline.create_run(*args, **kwargs)
        created.append(Path(child["artifact_dir"]))
        return child

    monkeypatch.setattr(web, "create_run", create_first)
    queue.run_next()
    state = collection_state(client, url)
    assert state["status"] == "failed"
    assert state["stages"][0]["status"] == "failed"
    assert state["reports"] == []
    assert client.post(f"/runs/{created[0].name}/delete").status_code == 409
    assert client.post(url + "/delete").status_code == 303
    assert not created[0].exists()
    assert not list((tmp_path / ".uploads").iterdir())


def test_restart_recovers_collection_interrupted_before_submit(tmp_path, monkeypatch):
    queue = Queue()
    client = web.create_app(tmp_path, executor=queue).test_client()

    def stop_before_submit(*args):
        raise SystemExit

    with monkeypatch.context() as m:
        m.setattr(web, "_submit", stop_before_submit)
        with pytest.raises(SystemExit):
            submit_collection(client, report_uploads())

    manifest, = tmp_path.glob("*/manifest.json")
    monkeypatch.setattr(web, "worker_alive", lambda worker: False if worker else None)
    client = web.create_app(tmp_path, executor=queue).test_client()
    state = collection_state(client, f"/runs/{manifest.parent.name}")
    assert state["status"] == state["stages"][0]["status"] == "failed"
    assert state["errors"][0]["stage"] == "preparation"
    assert state["errors"][0]["type"] == "Interrupted"


def test_model_review_required_has_diagnostics_and_creates_no_children(tmp_path, monkeypatch):
    queue = Queue()
    client = web.create_app(tmp_path, executor=queue).test_client()
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 18 Tf 20 700 Td (First and second report headings) Tj ET")
    page[NameObject("/Contents")] = stream
    pdf = io.BytesIO()
    writer.write(pdf)
    pdf.seek(0)
    url = submit_collection(client, [(pdf, "collection.pdf")])

    class ReviewClient:
        def complete_json(self, **kwargs):
            result = {"status": "review_required", "events": [], "collection_end": None,
                      "warnings": ["Two reports share a page."]}
            kwargs["validate"](result)
            return result

    def factory(config):
        assert (config.provider, config.model, config.reasoning_effort) == ("gpt", "test-model", "low")
        return ReviewClient()

    monkeypatch.setattr(web.ChatClient, "from_config", factory)
    queue.run_next()
    state = collection_state(client, url)
    assert state["status"] == "separation_review_required"
    assert state["stages"][0]["status"] == "awaiting"
    assert state["errors"] == state["reports"] == []
    assert state["warnings"][0]["message"] == "Two reports share a page."
    html = client.get(url).data
    assert b"Two reports share a page." in html and b"Open source PDF" in html
    assert client.get(state["source_url"]).status_code == 200
    assert client.post(url + "/delete").status_code == 303
