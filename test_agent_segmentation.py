"""Run extraction through both entry points with mocked model subprocesses or HTTP."""
from contextlib import closing
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from multi_hazard_pipeline import agent_runs, agent_segmentation, cli, web
from multi_hazard_pipeline.agents.review_agent import CHECK_NAMES
from multi_hazard_pipeline.config import LLMConfig
from multi_hazard_pipeline.core import read_json, write_json
from multi_hazard_pipeline.llm import ChatClient

GERMAN = ("Am frühen Morgen fiel starker Regen über dem Einzugsgebiet. "
          "Das Wasser löste eine Rutschung aus und mobilisierte Sediment im Bach.")
ENGLISH = "Heavy rainfall triggered a landslide and mobilized sediment in the torrent."
CHECKS = dict.fromkeys(CHECK_NAMES, True)
CLASSIFICATION = {"generalized_category": "Material Mobilization", "interaction_type": "Process-process",
                  "sediment_transport_phase": "Erosion", "classification_rationale": ["Rainfall recruited sediment."]}
REVIEW = {"status": "pass", "summary": "The chain matches the evidence.", "issues": [], "checks": CHECKS}


def row(chunk):
    return {"segment": 1, "causal_order": 1, "predecessor_segment_ids": [], "event": "Rainstorm",
            "process": ENGLISH, "evidence": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}]}


def answer(payload):
    if "terminology_mappings" in payload:
        return {"translations": [
            {"chunk_id": chunk["chunk_id"], "source_language": chunk["source_language"], "translated_text": ENGLISH}
            for chunk in payload["chunks"]
        ]}
    if "candidate_report" in payload:
        return REVIEW
    if "requested_segment_ids" in payload:
        return {"rows": [{"segment": number, **CLASSIFICATION} for number in payload["requested_segment_ids"]]}
    return {"segments": [row(payload["chunks"][0])]}


class InlineExecutor:
    def submit(self, work):
        work()


@pytest.mark.parametrize("provider", ["self_hosted", "claude", "claude_code", "codex", "antigravity"])
def test_pipeline_cli_and_web_extract_translate_edit_and_correct(monkeypatch, tmp_path, provider):
    monkeypatch.setenv("TW_LLM_API_KEY", "test")
    monkeypatch.setenv("TW_LLM_API_BASE_URL", "https://router.invalid/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr("shutil.which", lambda name: f"/test/{name}")
    seen = []
    effort = "xhigh" if provider == "codex" else "max"

    def sse(event):
        return b"data: " + json.dumps(event).encode() + b"\n\n"

    def http(req, *, timeout):
        body = json.loads(req.data)
        assert body["model"] == "test-model" and timeout > 0
        if provider == "self_hosted":
            assert body["reasoning_effort"] == effort
            payload = json.loads(body["messages"][1]["content"])
            seen.append(payload)
            data = {"choices": [{"message": {"content": json.dumps(answer(payload))}}]}
            return closing(BytesIO(json.dumps(data).encode()))
        assert provider == "claude" and req.get_header("X-api-key") == "test"
        assert body["stream"] is True and body["max_tokens"] == 64000
        assert body["output_config"]["effort"] == effort
        content = body["messages"][0]["content"]
        payload = {}
        for part in content:
            payload.update(json.loads(part["text"].split(": ", 1)[-1] if part["text"].startswith(
                ("Shared context", "This call")) else part["text"]))
        seen.append(payload)
        events = [
            {"type": "message_start", "message": {"id": "test", "model": body["model"], "usage": {"input_tokens": 10}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": json.dumps(answer(payload))}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
        return closing(BytesIO(b"".join(map(sse, events))))

    def command(argv, *, input, cwd, env, **kwargs):
        assert "test-model" in argv
        if provider == "claude_code":
            assert argv[argv.index("--effort") + 1] == effort
            assert "ANTHROPIC_API_KEY" not in env
            payload = json.loads(json.loads(input)["message"]["content"][0]["text"])
            events = [{"type": "result", "subtype": "success", "structured_output": answer(payload)}]
        elif provider == "antigravity":
            assert Path(argv[0]).name == "agy" and argv[argv.index("--effort") + 1] == effort
            assert "--sandbox" in argv and env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
            assert json.loads(Path(argv[argv.index("--json-schema") + 1]).read_text())["type"] == "object"
            event = json.loads(input)
            assert event["event"] == "user" and input.endswith("\n")
            payload, _ = json.JSONDecoder().raw_decode(event["message"]["content"].split("Task:\n", 1)[1])
            events = [{"event": "init", "conversation_id": "c1"},
                      {"event": "result", "result": {"conversation_id": "c1", "status": "SUCCESS", "response": "",
                                                     "structured_output": answer(payload),
                                                     "usage": {"output_tokens": 3}}}]
        else:
            assert provider == "codex" and f"model_reasoning_effort={effort}" in argv
            payload, _ = json.JSONDecoder().raw_decode(input.split("Task:\n", 1)[1])
            Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(answer(payload)), encoding="utf-8")
            events = [{"type": "turn.completed", "usage": {"output_tokens": 3}}]
        seen.append(payload)
        return subprocess.CompletedProcess(argv, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr("urllib.request.urlopen", http)
    monkeypatch.setattr(subprocess, "run", command)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "report.txt").write_text(GERMAN, encoding="utf-8")
    root = tmp_path / "cli"
    assert cli.main(["run", str(reports), str(root), "--provider", provider,
                     "--model", "test-model", "--effort", "max"]) == 3
    [manifest_file] = root.glob("*/manifest.json")
    assert read_json(manifest_file)["configuration"]["llm_provider"] == provider
    assert read_json(manifest_file.parent / "translated.json")["chunks"][0]["translated_text"] == ENGLISH

    client = web.create_app(tmp_path / "web", executor=InlineExecutor()).test_client()
    result = client.post("/runs", data={"input_dir": str(reports), "report_mode": "single", "provider": provider,
                                         "model": "test-model", "effort": "max"})
    assert result.status_code == 303
    url = result.headers["Location"]
    run_dir = tmp_path / "web" / url.rsplit("/", 1)[-1]
    assert read_json(run_dir / "manifest.json")["status"] == "awaiting_human_review"
    assert client.post(url + "/edit", data={"segment": 1, "field": "event", "new_value": "Edited rainstorm"}).status_code == 303
    assert client.post(url + "/decision", data={"decision": "request_correction", "requested_stage": "categorization",
                                                "segment_ids": "1", "global_comment": "Recheck"}).status_code == 303
    assert read_json(run_dir / "manifest.json")["status"] == "awaiting_human_review"
    assert read_json(run_dir / "manifest.json")["configuration"]["reasoning_effort"] == "max"
    assert sum("terminology_mappings" in payload for payload in seen) == 2
    assert sum("candidate_report" in payload for payload in seen) == 4


def test_codex_vision_uses_files_and_stdin_without_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr("shutil.which", lambda name: name)

    def command(argv, *, input, env, **kwargs):
        assert "OPENAI_API_KEY" not in env and "--ignore-user-config" in argv
        assert 'forced_login_method="chatgpt"' in argv and "shell_tool" in argv
        assert Path(argv[argv.index("--image") + 1]).read_bytes() == b"fake-png"
        assert ("s" * 35000) in input and max(map(len, argv)) < 2000
        Path(argv[argv.index("--output-last-message") + 1]).write_text('{"answer":"yes"}', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, '{"type":"turn.completed","usage":{"output_tokens":3}}', "")

    monkeypatch.setattr(subprocess, "run", command)
    client = ChatClient.from_config(LLMConfig(provider="codex", max_output_tokens=50).for_images())
    assert client.complete_json(system_prompt="Describe the image", user_payload={"context": "s" * 35000},
                                images=["data:image/png;base64,ZmFrZS1wbmc="], validate=lambda value: None) == {"answer": "yes"}


def make_pdf(path):
    writer = PdfWriter()
    page = writer.add_blank_page(300, 180)
    name = NameObject
    page[name("/Resources")] = DictionaryObject({name("/Font"): DictionaryObject({name("/F1"): DictionaryObject({
        name("/Type"): name("/Font"), name("/Subtype"): name("/Type1"), name("/BaseFont"): name("/Helvetica"),
    })})})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 10 Tf 10 100 Td ({ENGLISH}) Tj ET".encode("ascii"))
    page[name("/Contents")] = writer._add_object(stream)
    writer.write(path)


@pytest.mark.parametrize(("runner", "entry"), [("claude", "cli"), ("codex", "web"), ("agy", "cli")])
def test_free_agent_publishes_candidate_before_approval(monkeypatch, tmp_path, runner, entry):
    reports = tmp_path / "reports"
    reports.mkdir()
    make_pdf(reports / "report.pdf")
    root = tmp_path / "results"
    monkeypatch.setattr("shutil.which", lambda name: f"/test/{name}")

    class AgentProcess:
        pid = 123
        stdin = StringIO()

        def __init__(self, command, *, cwd, **kwargs):
            assert Path(command[0]).name == runner and "test-model" in command
            chunk = read_json(cwd / "source.json")["chunks"][0]
            write_json(cwd / agent_segmentation.RESULT_FILE, {"rows": [row(chunk) | CLASSIFICATION], "evaluation": REVIEW})
            if runner == "codex":
                Path(command[command.index("-o") + 1]).write_text("Done.", encoding="utf-8")
            if runner == "agy":
                assert "--sandbox" in command and "stream-json" in command
                self.stdout = iter(['{"event":"step_update","step_update":{"step_type":"tool","state":"DONE",'
                                    '"tool_name":"write_file","tool_info":{"parameters":{"path":"x"}}}}\n',
                                    '{"event":"result","result":{"status":"SUCCESS","response":"Done.","num_turns":2}}\n'])
            else:
                self.stdout = iter(['{"type":"result","subtype":"success","result":"Done."}\n'])

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", AgentProcess)
    client = web.create_app(root, executor=InlineExecutor()).test_client()
    if entry == "cli":
        assert cli.main(["segment-agent", str(reports), str(root), "--runner", runner,
                         "--model", "test-model", "--effort", "high"]) == 3
    else:
        start = agent_runs.start_agent_run

        def join(*args, **kwargs):
            start(*args, **kwargs).join()

        monkeypatch.setattr(agent_runs, "start_agent_run", join)
        response = client.post("/runs", data={"input_dir": str(reports), "report_mode": "single", "agent_runner": runner,
                                               "agent_model": "test-model", "agent_effort": "high"})
        assert response.status_code == 303 and response.headers["Location"].startswith("/agent-runs/")
    [manifest_path] = root.glob("*/manifest.json")
    run_dir = manifest_path.parent
    manifest = read_json(manifest_path)
    assert manifest["status"] == "awaiting_human_review"
    assert manifest["configuration"]["llm_provider"] == agent_runs.RUNNER_APIS[runner]
    assert not (run_dir / "final_rows.json").exists()
    [candidate] = read_json(run_dir / "candidate_report.json")["rows"]
    assert candidate["evidence"][0]["provenance"]["page"] == 1
    assert (run_dir / "segmentation" / "agent" / "final_message.txt").read_text() == "Done."
    url = f"/runs/{run_dir.name}"
    assert client.get(url).status_code == 200
    assert client.get(f"/agent-runs/{run_dir.name}/status").get_json()["review_url"] == url
    assert client.post(url + "/decision", data={"decision": "approve"}).status_code == 303
    assert read_json(run_dir / "final_rows.json")["rows"] == [candidate]
    assert "Rainstorm" in agent_runs.table_from_run(run_dir)
    assert client.get(f"/runs/{run_dir.name}/localization").status_code == 200


def test_invalid_agent_evidence_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: name)
    reports = tmp_path / "reports"
    reports.mkdir()
    make_pdf(reports / "report.pdf")
    run_dir = agent_runs.create_segmentation_run(reports, tmp_path / "results", runner="claude")

    def launch(args, prompt, **kwargs):
        folder = Path(args.run)
        chunk = read_json(folder / "source.json")["chunks"][0]
        candidate = row(chunk) | CLASSIFICATION
        candidate["evidence"][0]["quote"] = "Invented evidence"
        write_json(folder / agent_segmentation.RESULT_FILE, {"rows": [candidate], "evaluation": REVIEW})
        return {"exit_code": 0}

    monkeypatch.setattr("segment_mapping.agent_launch.launch", launch)
    agent_runs.start_agent_run(run_dir).join()
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["status"] == "failed" and "quote not found" in manifest["error"]
    assert not (run_dir / "candidate_report.json").exists()


def test_agent_evaluation_uses_reported_issues_to_mark_failed_checks(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: name)
    reports = tmp_path / "reports"
    reports.mkdir()
    make_pdf(reports / "report.pdf")
    run_dir = agent_runs.create_segmentation_run(reports, tmp_path / "results", runner="claude")

    def launch(args, prompt, **kwargs):
        folder = Path(args.run)
        chunk = read_json(folder / "source.json")["chunks"][0]
        evaluation = {**REVIEW, "status": "revision_required", "issues": [{
            "stage": "categorization", "segment_ids": [1], "code": "wrong_phase",
            "message": "The phase needs review.", "suggested_action": "Check the phase against the cited evidence.",
        }]}
        write_json(folder / agent_segmentation.RESULT_FILE, {"rows": [row(chunk) | CLASSIFICATION],
                                                           "evaluation": evaluation})
        return {"exit_code": 0}

    monkeypatch.setattr("segment_mapping.agent_launch.launch", launch)
    agent_runs.start_agent_run(run_dir).join()
    assert read_json(run_dir / "manifest.json")["status"] == "revision_required"
    assert read_json(run_dir / "candidate_report.json")["rows"]
    evaluation = read_json(run_dir / "self_evaluation.json")
    assert evaluation["latest_evaluation"]["checks"]["categories_valid"] is False


def test_antigravity_images_and_reports_quota_errors_as_retryable(monkeypatch):
    from multi_hazard_pipeline.llm import _RequestError

    monkeypatch.setattr("shutil.which", lambda name: name)
    def image_command(argv, *, input, cwd, **kwargs):
        prompt = json.loads(input)["message"]["content"]
        image = Path(cwd) / "image_001.png"
        assert image.read_bytes() == b"fake-png"
        assert str(image) in prompt and "visually inspect every" in prompt
        result = {"status": "SUCCESS", "structured_output": {"seen": True}}
        return subprocess.CompletedProcess(argv, 0, json.dumps({"event": "result", "result": result}), "")

    monkeypatch.setattr(subprocess, "run", image_command)
    client = ChatClient.from_config(LLMConfig(provider="antigravity", max_output_tokens=50).for_images())
    client.complete_json(system_prompt="Describe", user_payload={}, images=["data:image/png;base64,ZmFrZS1wbmc="],
                         validate=lambda value: None)

    calls = []

    def command(argv, *, input, **kwargs):
        calls.append(argv)
        assert "--model" not in argv  # the "default" model lets agy choose
        result = {"status": "ERROR", "error": "RESOURCE_EXHAUSTED: quota exceeded for this plan"}
        return subprocess.CompletedProcess(argv, 1, json.dumps({"event": "result", "result": result}), "")

    monkeypatch.setattr(subprocess, "run", command)
    from multi_hazard_pipeline import agy_provider

    chat = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "{}"}]}
    with pytest.raises(_RequestError) as caught:
        agy_provider.send(chat, profile={}, model="default", effort=None, timeout_seconds=5, max_output_tokens=None,
                          images=None, schema=None, request_error=_RequestError)
    assert caught.value.retryable and "quota exceeded" in str(caught.value) and len(calls) == 1


def test_antigravity_status_needs_the_cli_and_no_config_dir(monkeypatch):
    from multi_hazard_pipeline import agy_provider
    from multi_hazard_pipeline.config import provider_status

    monkeypatch.setattr("shutil.which", lambda name: None)
    assert any("`agy`" in problem for problem in provider_status("antigravity")["problems"])
    monkeypatch.setattr("shutil.which", lambda name: name)
    assert provider_status("antigravity")["ready"]
    assert agy_provider.status_problems({"config_dir": "~/.gemini-work"})
