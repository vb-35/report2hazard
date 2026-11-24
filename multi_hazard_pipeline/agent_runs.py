"""Launch, stop and monitor Claude Code, Codex or the Antigravity CLI for localization or segmentation."""
from __future__ import annotations

import argparse
import atexit
import csv
import io
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .config import DEFAULT_CONFIG, PROVIDERS, PipelineConfig, llm_from_choices
from .core import read_json, run_lock, worker_marker, write_json
from .errors import PipelineError
from .pipeline import create_run, new_run_id, save_manifest, utc_now

AGENT_KIND = "agent_localization"
SEGMENTATION_KIND = "agent_segmentation"
RUNNERS: dict[str, dict[str, Any]] = {
    "claude": {"label": "Claude Code", "efforts": ("low", "medium", "high", "xhigh", "max"),
               "model_hint": "e.g. claude-opus-5-5 or claude-sonnet-5-5; empty = Claude Code default"},
    "codex": {"label": "Codex", "efforts": ("minimal", "low", "medium", "high", "xhigh"),
              "model_hint": "empty = Codex default model"},
    "agy": {"label": "Antigravity", "efforts": ("low", "medium", "high", "xhigh", "max"),
            "model_hint": "empty = Antigravity default model (list them with `agy models`)"},
}
# The provider API that records the run and serves later corrections and edits.
RUNNER_APIS = {"claude": "claude_code", "codex": "codex", "agy": "antigravity"}
BUSY = {"queued", "running", "stopping"}
STATUS_LABELS = {"queued": "Waiting to start", "running": "Agent working", "stopping": "Stopping",
                 "completed": "Map delivered", "failed": "Failed", "stopped": "Stopped",
                 "awaiting_human_review": "Awaiting human review", "revision_required": "Needs revision",
                 "approved": "Approved", "rejected": "Rejected"}
LOG_FILES = {"prompt.txt": "Prompt", "transcript.jsonl": "Transcript (JSON lines)",
             "final_message.txt": "Agent's final message", "agent_run.json": "Run summary"}
TABLE_HEADER = ["Segment", "Event", "Process", "Generalized Category", "Interaction Type", "Sediment Transport Phase"]

_PROCESSES: dict[Path, Any] = {}


def is_launched(manifest: dict) -> bool:
    return manifest.get("kind") in {AGENT_KIND, SEGMENTATION_KIND} and bool((manifest.get("agent") or {}).get("launched"))


def work_dir(run_dir: Path, manifest: dict) -> Path:
    return run_dir / ("segmentation" if manifest.get("kind") == SEGMENTATION_KIND else "localization")


def runner_availability() -> dict[str, bool]:
    return {name: shutil.which(name) is not None for name in RUNNERS}


def model_label(runner: str, model: str | None, effort: str | None) -> str:
    label = f"{RUNNERS[runner]['label']} · {model or 'default model'}"
    return f"{label} · {effort} effort" if effort else label


def runner_settings(runner: str, model: str | None, effort: str | None) -> tuple[str | None, str | None]:
    if runner not in RUNNERS:
        raise PipelineError(f"Choose {', '.join(item['label'] for item in RUNNERS.values())} (got {runner!r}).")
    if shutil.which(runner) is None:
        raise PipelineError(f"{RUNNERS[runner]['label']} (`{runner}`) is not installed or not on PATH.")
    model, effort = (model or "").strip() or None, (effort or "").strip().lower() or None
    if effort and effort not in RUNNERS[runner]["efforts"]:
        raise PipelineError(f"{RUNNERS[runner]['label']} effort must be one of {', '.join(RUNNERS[runner]['efforts'])}.")
    return model, effort


def table_from_run(run_dir: Path) -> str:
    """The approved segments of a pipeline run as a toolkit segment table (TSV)."""
    path = run_dir / "final_rows.json"
    if not path.is_file():
        raise PipelineError("This report has no approved segments yet. Approve it before starting an agent run.")
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(TABLE_HEADER)
    for row in read_json(path)["rows"]:
        writer.writerow([row["segment"], row.get("event", ""), row["process"], row["generalized_category"],
                         row["interaction_type"], row["sediment_transport_phase"]])
    return buffer.getvalue()


def report_from_run(manifest: dict) -> Path:
    pdfs = [Path(item["path"]) for item in manifest.get("inputs", []) if str(item.get("path", "")).lower().endswith(".pdf")]
    if not pdfs:
        raise PipelineError("Agent runs read a PDF report; this report has no PDF input. Enter a PDF path instead.")
    if len(pdfs) > 1:
        raise PipelineError("This report has several PDF files; enter the one the agent should read.")
    return pdfs[0]


def create_agent_run(root: Path, *, report: Path, table_text: str, event: str = "", runner: str,
                     model: str | None = None, effort: str | None = None, full_access: bool = False,
                     dem: str | None = None, dem_info: str = "", catchment: str | None = None, catchment_info: str = "",
                     source_run_id: str | None = None, run_id: str | None = None) -> Path:
    """Create the run folder, segment table and prompt. Nothing runs until start_agent_run."""
    from segment_mapping.cli import build_prompt

    from .localization_compare import signature
    from .provided_localization import prepare_table

    model, effort = runner_settings(runner, model, effort)
    report = Path(report).resolve()
    if not report.is_file() or report.suffix.lower() != ".pdf":
        raise PipelineError(f"Report: {report} is not a PDF file on this computer.")
    for path, label in ((dem, "DEM"), (catchment, "Catchment")):
        if path and not Path(path).is_file():
            raise PipelineError(f"{label}: {path} was not found.")
    table_text, segments, event = prepare_table(table_text, event)
    run_id = run_id or new_run_id(f"{event or report.stem} {runner}")
    run_dir = root / run_id
    try:
        (run_dir / "inputs").mkdir(parents=True)
        table = run_dir / "inputs" / "segments.tsv"
        table.write_text(table_text, encoding="utf-8")
        args = argparse.Namespace(report=str(report), segments=str(table), run=str(run_dir / "localization"),
                                  dem=dem or None, dem_info=dem_info or None, catchment=catchment or None,
                                  catchment_info=catchment_info or None)
        try:
            prompt = build_prompt(args)
        except SystemExit as exc:  # the CLI helper reports bad inputs this way
            raise PipelineError(str(exc)) from exc
        (run_dir / "inputs" / "prompt.txt").write_text(prompt, encoding="utf-8")
        manifest = dict(
            run_id=run_id, kind=AGENT_KIND, event=event or report.stem, status="queued", created_at=utc_now(),
            activity="Waiting to start", log=[],
            inputs=[dict(filename=report.name, path=str(report), source_type="pdf")],
            agent=dict(launched=True, runner=runner, model=model_label(runner, model, effort), model_name=model,
                       effort=effort, full_access=bool(full_access), source_run_id=source_run_id,
                       signature=signature(segments), segments=len(segments),
                       dem=dem or None, catchment=catchment or None),
        )
        save_manifest(run_dir, manifest)
    except Exception:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return run_dir


def create_segmentation_run(input_dir: Path, root: Path, *, runner: str, model: str | None = None,
                            effort: str | None = None, config: PipelineConfig = DEFAULT_CONFIG,
                            input_paths: list[Path] | None = None, doc_id: str | None = None) -> Path:
    """Create a normal pipeline manifest so approval, export and localization can reuse it."""
    model, effort = runner_settings(runner, model, effort)
    paths = input_paths if input_paths is not None else sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not paths or any(path.suffix.lower() != ".pdf" or not path.is_file() for path in paths):
        raise PipelineError("Agent segmentation requires one or more companion PDF files.")
    api = RUNNER_APIS[runner]
    provider = api if PROVIDERS.get(api, {}).get("api") == api else next(
        (key for key, profile in PROVIDERS.items() if profile["api"] == api), None
    )
    if provider is None:
        raise PipelineError(f"Configure a {api} provider profile for segmentation and subsequent review corrections.")
    # Record the same model for free extraction and later pipeline edits or corrections.
    llm = llm_from_choices(config.llm, provider, model)
    effort = effort or llm.reasoning_effort
    config = replace(config, llm=replace(llm, reasoning_effort=effort))
    manifest = create_run(input_dir, root, config, input_paths=paths, doc_id=doc_id)
    run_dir = Path(manifest["artifact_dir"])
    manifest.update(
        kind=SEGMENTATION_KIND, status="queued", current_stage="extraction", worker=worker_marker(),
        event=paths[0].stem, activity="Waiting to start", log=[],
        agent=dict(launched=True, runner=runner, model=model_label(runner, llm.model, effort),
                   model_name=llm.model, effort=effort, full_access=False),
    )
    save_manifest(run_dir, manifest)
    return run_dir


def _update(run_dir: Path, **changes: Any) -> dict:
    with run_lock(run_dir):
        manifest = read_json(run_dir / "manifest.json")
        manifest.update(changes)
        save_manifest(run_dir, manifest)
        return manifest


def _log(run_dir: Path, message: str) -> None:
    with run_lock(run_dir):
        manifest = read_json(run_dir / "manifest.json")
        manifest["activity"] = message
        manifest["log"] = (manifest.get("log", []) + [dict(time=utc_now(), message=message)])[-200:]
        save_manifest(run_dir, manifest)


def _label_toolkit_run(run_dir: Path, agent: dict) -> None:
    """Best effort: name the agent in the toolkit run.json, so Compare and exported bundles show it."""
    from .localization_compare import signature

    config_path = run_dir / "localization" / "run.json"
    if not config_path.is_file():
        return
    config = read_json(config_path)
    config.update(model=agent.get("model"), agent_runner=agent.get("runner"))
    write_json(config_path, config)
    agent["signature"] = signature(config.get("segments") or []) or agent.get("signature")


def _finish(run_dir: Path, summary: dict | None, error: str | None, config: PipelineConfig = DEFAULT_CONFIG) -> None:
    """Record the terminal status. Runs under the run lock, so a Stop request cannot interleave."""
    outputs = run_dir / "localization" / "outputs"
    with run_lock(run_dir):
        _PROCESSES.pop(run_dir, None)
        manifest = read_json(run_dir / "manifest.json")
        agent = manifest.get("agent") or {}
        code = (summary or {}).get("exit_code")
        if manifest.get("kind") == SEGMENTATION_KIND:
            from .agent_segmentation import publish

            if manifest["status"] == "stopping":
                manifest.update(status="stopped", activity="Agent stopped")
                manifest["stages"][manifest["current_stage"]] = "stopped"
            elif code == 0 and not error:
                try:
                    publish(run_dir, manifest, config)
                    manifest["activity"] = "The agent delivered candidates for review"
                except Exception as exc:
                    error = f"Could not publish agent candidates: {exc}"
            elif not error:
                error = f"The agent stopped with exit code {code}. See the transcript."
            if error and manifest["status"] != "stopped":
                stage = manifest["current_stage"]
                manifest.update(status="failed", activity=error, error=error)
                manifest["stages"][stage] = "failed"
                manifest["errors"].append({"stage": stage, "type": "AgentError", "message": error, "timestamp": utc_now()})
            manifest.update(finished_at=utc_now(), exit_code=code)
            save_manifest(run_dir, manifest)
            return
        try:
            _label_toolkit_run(run_dir, agent)
        except Exception as exc:  # noqa: BLE001 - an unreadable run.json must not keep the run "running"
            note = f"run.json could not be labelled: {type(exc).__name__}: {exc}"
            manifest.setdefault("warnings", []).append(note)
        delivered = (outputs / "segments_map.html").is_file() and (outputs / "segments.geojson").is_file()
        if manifest.get("status") == "stopping":
            status, activity = "stopped", "Stopped from the interface"
        elif code == 0 and delivered and not error:
            status, activity = "completed", "The agent delivered the map"
        elif error:
            status, activity = "failed", error
        elif code == 0:
            status, activity = "failed", "The agent finished without delivering a map (see the transcript)"
        else:
            status, activity = "failed", f"The agent stopped with exit code {code}"
        manifest.update(status=status, activity=activity, finished_at=utc_now(), agent=agent, exit_code=code,
                        error=activity if status == "failed" else None)
        save_manifest(run_dir, manifest)


def start_agent_run(run_dir: Path, log_hook: Callable[[str], None] | None = None, *,
                    config: PipelineConfig = DEFAULT_CONFIG) -> threading.Thread:
    """Run the agent in a background thread; extraction and localization keep their own worker."""
    from segment_mapping.agent_launch import launch, stop_process

    manifest = read_json(run_dir / "manifest.json")
    agent = manifest["agent"]
    segmentation = manifest.get("kind") == SEGMENTATION_KIND
    folder = work_dir(run_dir, manifest)
    args = argparse.Namespace(runner=agent["runner"], run=str(folder),
                              report=manifest["inputs"][0]["path"], model=agent.get("model_name"),
                              effort=agent.get("effort"), full_access=agent.get("full_access", False), dry_run=False)
    if segmentation:
        from .agent_segmentation import RESULT_FILE

        args.cwd = str(folder)
        args.result_file = RESULT_FILE
        api = RUNNER_APIS[agent["runner"]]
        from .claude_code_provider import config_dir

        profile = PROVIDERS.get(manifest["configuration"]["llm_provider"], {})
        if account_dir := config_dir(profile):
            args.config_dir = str(account_dir.resolve())
        args.subscription_only = api == "codex"

    def log(message: str) -> None:
        _log(run_dir, message)
        if log_hook:
            log_hook(message)

    def started(process) -> None:
        with run_lock(run_dir):
            _PROCESSES[run_dir] = process
            if read_json(run_dir / "manifest.json")["status"] == "stopping":
                stop_process(process)
            _update(run_dir, pid=process.pid)

    def work() -> None:
        summary, error = None, None
        try:
            if segmentation:
                from .agent_segmentation import prepare

                prompt = prepare(run_dir, manifest, config)
                with run_lock(run_dir):
                    if read_json(run_dir / "manifest.json")["status"] == "stopping":
                        _finish(run_dir, None, None, config)
                        return
                    _update(run_dir, current_stage="segmentation", progress=35,
                            stages=manifest["stages"] | {"extraction": "completed", "segmentation": "running"},
                            activity="Starting the agent")
            else:
                prompt = (run_dir / "inputs" / "prompt.txt").read_text(encoding="utf-8")
            summary = launch(args, prompt, log=log, on_start=started)
        except SystemExit as exc:
            error = str(exc)
        except Exception as exc:  # noqa: BLE001 - every failure must be visible on the run page
            error = f"{type(exc).__name__}: {exc}"
        try:
            _finish(run_dir, summary, error, config)
        except Exception as exc:  # noqa: BLE001 - last resort: never leave the run looking busy
            try:
                _update(run_dir, status="failed", activity=f"Could not record the result: {exc}", finished_at=utc_now())
            except Exception:  # noqa: BLE001
                pass

    with run_lock(run_dir):
        if read_json(run_dir / "manifest.json")["status"] != "queued":
            raise PipelineError("This agent run has already started.")
        if segmentation:
            manifest["stages"]["extraction"] = "running"
        _update(run_dir, status="running", activity="Reading reports" if segmentation else "Starting the agent",
                stages=manifest.get("stages", {}), started_at=utc_now(), worker=worker_marker())
        thread = threading.Thread(target=work, name=f"agent-{run_dir.name}", daemon=True)
        thread.start()
    return thread


def stop_agent_run(run_dir: Path) -> None:
    from segment_mapping.agent_launch import stop_process

    with run_lock(run_dir):
        manifest = read_json(run_dir / "manifest.json")
        if manifest.get("status") not in BUSY or manifest.get("finished_at"):
            raise PipelineError("This agent run is not running.")
        process = _PROCESSES.get(run_dir)
        if process is None and manifest.get("worker") != worker_marker():
            raise PipelineError("This agent run was started by another interface process; stop it there.")
        _update(run_dir, status="stopping", activity="Stopping the agent")
    # Outside the lock: the worker needs it to record "stopped" once the process exits.
    if process is not None:
        stop_process(process)


def _stop_all() -> None:
    """On orderly interface shutdown, stop running agents instead of leaving them unsupervised."""
    from segment_mapping.agent_launch import stop_process

    for process in list(_PROCESSES.values()):
        try:
            stop_process(process)
        except Exception:  # noqa: BLE001
            pass


atexit.register(_stop_all)


def log_files(run_dir: Path) -> dict[str, Path]:
    manifest = read_json(run_dir / "manifest.json")
    folder = work_dir(run_dir, manifest) / "agent"
    return {name: folder / name for name in LOG_FILES if (folder / name).is_file()}
