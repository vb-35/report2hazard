from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import DEFAULT_CONFIG, EFFORT_LEVELS, llm_from_choices, provider_choices
from .human_review import approve_run, reject_run, request_correction
from .llm import ChatClient, check_connection
from .pipeline import execute_run, run_pipeline
from .splitter import split_event_reports


EXIT_CODES = {
    "approved": 0,
    "awaiting_human_review": 3,
    "revision_required": 4,
    "rejected": 5,
    "failed": 1,
}


COMMANDS = {"run", "resume", "segment-agent", "split", "approve", "reject", "correct", "serve", "localize", "analyze-image", "providers"}


def add_model_options(command: argparse.ArgumentParser) -> None:
    """--provider/--model/--effort for every command that calls a model (profiles: llm_providers.toml)."""
    command.add_argument("--provider", choices=provider_choices(),
                         help="model provider profile from llm_providers.toml (default: TW_LLM_PROVIDER or the file's "
                              "default); list them with: python -m multi_hazard_pipeline providers")
    command.add_argument("--model", help="model (default: the provider's default model)")
    command.add_argument("--effort", choices=EFFORT_LEVELS, help="reasoning effort (default: medium)")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="python -m multi_hazard_pipeline")
    subcommands = command.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="run through whole-report self-evaluation")
    run.add_argument("input_dir")
    run.add_argument("output_dir", nargs="?", default="results")
    run.add_argument(
        "--pre-translate", action="store_true",
        help="translate non-English reports to English before extraction (default: direct original-language extraction with glossary)",
    )
    add_model_options(run)
    resume = subcommands.add_parser(
        "resume", help="continue a failed or interrupted run from its last saved stage, with the run's provider and model")
    resume.add_argument("artifact_dir", help="the run folder (it contains manifest.json)")
    from .agent_runs import RUNNERS

    agent = subcommands.add_parser("segment-agent", help="extract a PDF report with Claude Code, Codex or the Antigravity CLI for human review")
    agent.add_argument("input_dir", help="directory containing companion PDFs for one report")
    agent.add_argument("output_dir", help="directory in which to create the run")
    agent.add_argument("--runner", choices=RUNNERS, required=True)
    agent.add_argument("--model", help="model (default: the runner's provider profile)")
    agent.add_argument("--effort", help="reasoning effort supported by the chosen runner")
    split = subcommands.add_parser("split", help="split a PDF collection into event-report PDFs")
    split.add_argument("input_pdf")
    split.add_argument("output_dir", nargs="?", default="results/split")
    add_model_options(split)
    providers = subcommands.add_parser("providers", help="list the model providers and whether each is set up")
    providers.add_argument("--test", metavar="PROVIDER", nargs="?", const="", default=None,
                           help="also send one small request to this provider (default: the default provider)")
    providers.add_argument("--model", help="model to test (default: the provider's default model)")
    vision = subcommands.add_parser("analyze-image", help="analyze an image or selected PDF pages using vision")
    vision.add_argument("input_file")
    vision.add_argument("--pages", help="1-based PDF page numbers, comma-separated; required for PDFs (up to 8)")
    vision.add_argument("--question", default="Describe the visible hazard processes, figures and map evidence.")
    add_model_options(vision)
    vision.add_argument("--api-base-url", help="OpenAI-compatible providers only: override the profile's vision service")
    vision.add_argument("--max-dimension", type=int, default=1600, help="longest image side in pixels (256-4096)")
    vision.add_argument("--max-output-tokens", type=int, default=4096, help="includes reasoning tokens")
    vision.add_argument("--output", help="save JSON to a new file; otherwise print JSON")
    approve = subcommands.add_parser("approve", help="approve an evaluation-passed candidate")
    approve.add_argument("artifact_dir")
    approve.add_argument("--comment", default="")
    reject = subcommands.add_parser("reject", help="reject a candidate")
    reject.add_argument("artifact_dir")
    reject.add_argument("--comment", default="")
    correct = subcommands.add_parser("correct", help="request a targeted correction")
    correct.add_argument("artifact_dir")
    correct.add_argument(
        "--stage", choices=("translation", "segmentation", "categorization"), required=True
    )
    correct.add_argument("--segments", default="", help="comma-separated segment IDs")
    correct.add_argument("--comment", default="")
    localize = subcommands.add_parser("localize", help="place approved segments on a map using text and report images")
    localize.add_argument("artifact_dir")
    localize.add_argument("--package", required=True, help="spatial package JSON (layers, rasters, roles, name fields)")
    localize.add_argument("--segments-table", help="TSV/CSV segment table to map instead of the approved rows")
    localize.add_argument("--only", default="", help="comma-separated segment IDs (partial run, for testing)")
    localize.add_argument("--no-review", action="store_true", help="skip the self-review call")
    localize.add_argument("--no-browser", action="store_true", help="skip the headless browser map check")
    localize.add_argument("--text-only", action="store_true", help="disable report images and use the configured text API")
    add_model_options(localize)
    localize.add_argument("--api-base-url", help="OpenAI-compatible providers only: override the profile's service "
                                                 "(with images: its vision service)")
    localize.add_argument("--resume", action="store_true", help="resume saved placements when inputs/settings match; existing outputs are preserved")
    localize.add_argument("--allow-network", action="store_true", help="allow bounded model-requested public GIS acquisition from configured providers")
    localize.add_argument("--figure-manifest", help="reviewed georeferenced report outline candidates (JSON)")
    localize.add_argument("--max-output-tokens", type=int, default=24000,
                          help="cap on generated tokens per model call (reasoning included); ends runaway generations")
    serve = subcommands.add_parser("serve", help="start the local human-review interface")
    serve.add_argument("output_dir", nargs="?", default="results")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=5000, type=int)
    return command


def main(argv: list[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if len(raw) == 2 and raw[0] not in COMMANDS:
        raw = ["run", *raw]
    args = parser().parse_args(raw)
    if args.command == "providers":
        return list_providers(args.test, args.model)
    if args.command in ("run", "split"):
        try:
            llm = llm_from_choices(DEFAULT_CONFIG.llm, args.provider, args.model, args.effort)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 2
        config = replace(
            DEFAULT_CONFIG,
            llm=llm,
            **({"pre_translate": bool(getattr(args, "pre_translate", False))} if args.command == "run" else {}),
        )
    if args.command == "analyze-image":
        from .vision import analyze_image

        try:
            if args.max_output_tokens < 1:
                raise ValueError("max-output-tokens must be positive")
            if args.output and Path(args.output).exists():
                raise ValueError("output already exists; choose a new file")
            pages = [int(page.strip()) for page in args.pages.split(",")] if args.pages is not None else None
            llm = llm_from_choices(DEFAULT_CONFIG.llm, args.provider, args.model, args.effort)
            config = replace(llm.for_images(args.api_base_url), max_output_tokens=args.max_output_tokens,
                             max_request_chars=12_000_000)
            result = analyze_image(ChatClient.from_config(config), Path(args.input_file),
                                   question=args.question, pages=pages, max_dimension=args.max_dimension)
            serialized = json.dumps(result, indent=2, ensure_ascii=True)
            if args.output:
                with Path(args.output).open("x", encoding="utf-8") as stream:
                    stream.write(serialized + "\n")
                print(f"Image analysis: {args.output}")
            else:
                print(serialized)
        except Exception as exc:
            print(f"image analysis failed: {exc}", file=sys.stderr)
            return 1
        return 0
    elif args.command == "run":
        result = run_pipeline(args.input_dir, args.output_dir, config)
    elif args.command == "resume":
        from .errors import PipelineError

        try:
            result = execute_run(args.artifact_dir, DEFAULT_CONFIG, resume=True)
        except (OSError, PipelineError) as exc:
            print(f"resume failed: {exc}", file=sys.stderr)
            return 1
    elif args.command == "segment-agent":
        from .agent_runs import create_segmentation_run, start_agent_run, stop_agent_run
        from .core import read_json, resolve_path
        from .errors import PipelineError

        try:
            run_dir = create_segmentation_run(resolve_path(args.input_dir), resolve_path(args.output_dir),
                                              runner=args.runner, model=args.model, effort=args.effort)
            worker = start_agent_run(run_dir, lambda message: print(message, file=sys.stderr, flush=True))
            try:
                worker.join()
            except KeyboardInterrupt:
                try:
                    stop_agent_run(run_dir)
                except PipelineError:
                    pass  # The agent finished while the interrupt was arriving.
                _wait_for_agent(run_dir)
                return 130
            result = read_json(run_dir / "manifest.json")
        except (OSError, ValueError, PipelineError) as exc:
            print(f"agent segmentation failed: {exc}", file=sys.stderr)
            return 1
    elif args.command == "split":
        try:
            paths = split_event_reports(
                Path(args.input_pdf),
                Path(args.output_dir),
                ChatClient.from_config(config.llm),
                config,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        for path in paths:
            print(path)
        return 0
    elif args.command == "approve":
        result = approve_run(args.artifact_dir, global_comment=args.comment)
    elif args.command == "reject":
        result = reject_run(args.artifact_dir, global_comment=args.comment)
    elif args.command == "correct":
        segment_ids = [int(item) for item in args.segments.split(",") if item.strip()]
        result = request_correction(
            args.artifact_dir,
            requested_stage=args.stage,
            segment_ids=segment_ids,
            global_comment=args.comment,
        )
    elif args.command == "localize":
        from .agents.localization_agent import localize_run

        only = [s.strip() for s in args.only.split(",") if s.strip()] or None
        try:
            result = localize_run(args.artifact_dir, args.package, segments_table=args.segments_table, only=only,
                                  review=not args.no_review, browser_check=not args.no_browser,
                                  max_output_tokens=args.max_output_tokens, vision=not args.text_only,
                                  api_base_url=args.api_base_url, model=args.model, resume=args.resume,
                                  allow_network=args.allow_network, figure_manifest=args.figure_manifest,
                                  provider=args.provider, reasoning_effort=args.effort)
        except Exception as exc:
            print(f"localization failed: {exc}", file=sys.stderr)
            return 1
        summary = {k: result.get(k) for k in ("status", "model_calls", "correction_rounds", "outputs", "report", "zip")}
        summary["build_errors"] = (result.get("build") or {}).get("errors")
        summary["review_issues"] = len((result.get("review") or {}).get("issues", []))
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0 if result.get("status") in ("delivered", "delivered_with_unresolved") else 1
    else:
        from .web import create_app

        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        create_app(args.output_dir).run(host=args.host, port=args.port, debug=False, use_reloader=False)
        return 0
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if result.get("artifact_dir"):
        print(f"Run artifacts: {result['artifact_dir']}")
        human_path = Path(result["artifact_dir"]) / "human_review.json"
        if human_path.exists():
            print(f"Human review: {human_path}")
    return EXIT_CODES.get(result.get("status"), 1)


def _wait_for_agent(run_dir: Path) -> None:
    """After Ctrl-C, allow the worker to record the terminal state and its transcript."""
    from time import sleep

    from .core import read_json

    while read_json(run_dir / "manifest.json").get("status") == "stopping":
        sleep(0.1)


def list_providers(test: str | None = None, model: str | None = None) -> int:
    """Print every provider profile with what is missing; with --test, send one small structured request."""
    from .config import PROVIDERS, provider_from_env, provider_status, resolve_provider

    try:
        default = resolve_provider(provider_from_env())
    except ValueError as exc:
        print(f"TW_LLM_PROVIDER: {exc}", file=sys.stderr)
        default = next(iter(PROVIDERS))
    for key in PROVIDERS:
        status = provider_status(key)
        mark = "ready" if status["ready"] else "not set up: " + "; ".join(status["problems"])
        print(f"{'*' if key == default else ' '} {key:<14} {status['label']} ({status['api']} API, model {status['model']})")
        print(f"    {mark}" + "".join(f"; {note}" for note in status["notes"])
              + (f"; service {status['base_url']}" if status["base_url"] else ""))
    print("* default provider. Profiles: llm_providers.toml (and llm_providers.local.toml for this computer).")
    if test is None:
        return 0
    try:
        key = resolve_provider(test or default)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    llm = DEFAULT_CONFIG.llm.with_provider(key, model)
    try:
        answer = check_connection(llm)
    except Exception as exc:
        print(f"\nTest of {key} ({llm.model}) failed: {exc}", file=sys.stderr)
        return 1
    print(f"\nTest of {key} ({llm.model}) succeeded: {answer}")
    return 0
