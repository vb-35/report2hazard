# Multi-hazard report pipeline

The pipeline extracts a single qualitative report, detects its languages offline, translates when it is not mainly English, builds one ordered causal chain, categorizes every segment, evaluates the complete candidate, and pauses for a real human decision. Authoritative `final_rows.json` and `final_rows.csv` files are created only after approval.

Workflow: extraction → translation → segmentation → categorization → candidate report → self-evaluation/correction → human review → final export.

## Report grouping

One run contains only files explicitly selected together as companion parts or supplements of one logical report. The pipeline does not guess relationships from filenames. Put unrelated reports in separate input directories or upload them as separate runs. This rule and the selected files are recorded in `source.json` and `manifest.json`.

Supported inputs are DOCX, PDF, and UTF-8 TXT files containing English, German, French, or Italian text. `source.json` remains the authoritative extraction. `translated.json` preserves every original chunk and its provenance and adds `source_language` and `translated_text`; English chunks pass through without semantic rewriting. Segmentation interprets translations and original-language passthrough directly, produces English event/process fields, and keeps evidence quotes as exact or whitespace-normalized substrings of the original text. Unchanged causal steps retain their segment IDs across revisions; newly introduced steps receive new IDs independently of causal order.

Lingua 2.1.1 detects language spans locally with confidence and paragraph/page context checks; no detection request uses the LLM. The report gate counts alphabetic characters across all selected companion files, reassembling split source chunks first. More than 75% confidently English text skips translation entirely, retaining minority-language passages for segmentation. Exactly 75% enables translation. Unresolved text contributes to share bounds; when those bounds cross the threshold, processing fails explicitly without a translation call. Reports with no alphabetic text also fail. Detection is a heuristic restricted to four languages and does not guarantee recognition of unsupported languages or corrupted OCR.

`PipelineConfig.mainly_english_threshold`, `language_min_confidence` (0.80), and `language_min_margin` (0.20) are recorded per run and reused by corrections. Translation batches include only substantive non-English, mixed, or unresolved chunks, with glossary columns projected to English plus the batch's source languages. `translated.json.language_analysis` records detector version, counts, share bounds, spans, and translation flags; the manifest and review page show a compact summary. Zero-request translation stages are marked `skipped` while retaining the artifact. Old artifacts without analysis keep their English-translation contract until translation is explicitly rerun.

Verified on Windows with Python 3.13.9 and the Lingua 2.1.1 Windows wheel. Offline checks cover all four languages, mixed passages, and saved extracted report text. In a saved Schnannerbach extract, the English share bounds were 88.8%–98.6% and translation batches fell from one to zero; the German Vals report retained one batch. Local analysis took approximately 0.48 seconds including cold detector loading and 0.02 seconds for the subsequent Vals check; analysis reuse took about 0.002 seconds. These are local checks with fake translation responses, not live end-to-end runtime measurements. With standard ASCII JSON serialization, the glossary measured 18,858 characters before projection, 9,345 for German, and 13,290 for French plus Italian; these are character counts, not token counts.

## Easy interface (Windows)

Before processing reports, set `TW_LLM_API_BASE_URL` in your Windows user environment to your provider's API base URL (including its API version path). The app reads the saved Windows user setting if the launcher's inherited environment lacks it. Restart an already-running interface after changing the setting. No service address is bundled: requests with images go to the same service unless the profile sets `vision_base_url` (see *Choosing the model provider*). Browsing existing results does not require this setting.

Requires Python 3.11 or newer. From the project folder, create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Double-click **Start Interface.cmd** in the project folder. It opens the app in your browser using a free local port. If asked, paste your LLM API key (the input is hidden); it is used only for this session. Press Enter without a key to browse existing results. Keep the launcher window open while using the app.

New runs default to `nvidia/Qwen3.8-27B-NVFP4` (the NVIDIA quantization of the same model; until November 2026 the default was `Inferact/Qwen3.8-27B-NVFP4`) with `medium` reasoning and a 1200-second request timeout (the GPU router no longer stops requests at 600 s). These defaults also apply to the command line. Restart an already-running interface to load them.

1. Choose a PDF, DOCX, or TXT report and click **Extract report**.
2. Wait for processing, then check the events and expand their source evidence.
3. Click **Approve report**, then **Download approved CSV** to use the results in Excel.

Previous reports remain under **Your reports**. Results are saved in the ignored `results` folder. **Delete** removes a finished run's folder from `results` after a warning; deleting a multi-report collection also deletes its separated reports. Uploaded and separated report copies go with it, but files chosen with **Use a folder on this computer** are never deleted. A run that is still processing cannot be deleted. To request changes, expand **Add an issue or request a correction** on the review page. On a new computer, install Python and run `python -m pip install -r requirements.txt` once before launching.

On Windows, the pipeline uses extended-length filesystem paths for deeply nested project folders, including PDF splitting and exports. No Windows long-path setting change is required.

After approving an individual report, click **Localize segments** next to its approved downloads. Choose the local spatial `package.json` (including catchment, streams, and DEM), then start localization. This also works for each approved child of a multi-report collection. The page shows live activity, saved segment decisions, model calls, diagnostics, spatial outcomes, an interactive map, and available GIS/review downloads. Localization uses the same single-worker queue as extraction. Its failures preserve the report's approval and approved CSV/JSON; active localization prevents deletion of the report or its collection.

Localization defaults to report text plus images, spatial self-review, and a browser map check. Text-only processing, optional public GIS acquisition, reviewed figure outlines, model/service overrides, segment subsets, and alternative segment tables are available on the page. Existing localization folders require **Resume** with matching inputs/settings; incompatible checkpoints fail without replacing saved outputs. Spatial results still require inspection; this interface does not record spatial approval.

Uploaded filenames and split event headings are bounded with stable hashes when shortened, and split PDF temporary names stay short. This handles Windows' separate filename-component limit as well as deep folder paths, retaining distinct names for reports whose long headings share a prefix.

## Command-line usage

Install dependencies and set the server-side LLM key:

```powershell
python -m pip install -r requirements.txt
$env:TW_LLM_API_KEY = "..."
$env:TW_LLM_API_BASE_URL = "<your provider's API base URL>"
```

Run through self-evaluation:

```powershell
python -m multi_hazard_pipeline run INPUT_DIR results
```

Continue a failed or interrupted run (for example after a subscription usage limit) from its last saved stage. It keeps the run's provider and model and reuses finished stages; a failed correction round is repeated from the last evaluated candidate.

```powershell
python -m multi_hazard_pipeline resume RUN_ARTIFACT_DIR
```

### Choosing the model provider

Model provider profiles define the protocol and default model. HTTP profiles use `api = "openai"` or `api = "anthropic"` and can specify a service URL and an environment variable for the API key. Subscription profiles use `api = "claude_code"`, `api = "codex"` or `api = "antigravity"` and use the installed CLI's sign-in. Put machine-specific settings in the gitignored `llm_providers.local.toml`. Profiles there extend or override the shared profiles by ID. [Shared provider profiles](llm_providers.toml)

For example, a local override can configure an institutional router.

```toml
[providers.self_hosted]
label = "Our GPU router"
base_url = "https://llm.example.org/v1"
vision_base_url = "https://vision.example.org/v1"
```

| Provider | Service | Key variable | Default model |
| --- | --- | --- | --- |
| `self_hosted` (default) | Your own OpenAI-compatible router at `TW_LLM_API_BASE_URL` (images too, unless `vision_base_url` is set) | `TW_LLM_API_KEY` | `nvidia/Qwen3.8-27B-NVFP4` |
| `claude` | Claude API (Messages) | `ANTHROPIC_API_KEY` (or an `ant auth login` profile) | `claude-opus-5-5` |
| `gpt` | OpenAI API (Responses) | `OPENAI_API_KEY` | `gpt-6.1` (check the IDs your account offers) |
| `claude_code` | Claude Code subscription | Claude Code sign-in | `claude-opus-5-5` |
| `codex` | ChatGPT subscription via Codex | `codex login` with ChatGPT | `gpt-6.2-sol` |
| `antigravity` | Google account via the Antigravity CLI (`agy`) | run `agy` once to sign in | `default` (the CLI's choice; `agy models` lists IDs) |

The Antigravity CLI runs each request with `agy -p` in an empty, sandboxed folder. Install it with the [official installer](https://antigravity.google/docs/install) and run `agy` once interactively to sign in. Report images are saved as temporary files and inspected with the native file-viewing tool; stream-json itself accepts only text blocks. It has no setting for a separate sign-in folder (`config_dir`). Whether automated runs on a Google subscription are allowed is not settled in Google's documentation; check the Antigravity terms before using it unattended.

To add another service (OpenRouter, Azure OpenAI, a local vLLM or Ollama server), copy a profile in the file and change its URL, key variable and model. Older runs recorded `openai` and `anthropic`; these remain aliases of `self_hosted` and `claude`.

In the interface, **Settings › Model providers** shows each provider's status and lets you add or edit profiles, make one the default, test the connection, and enter an API key for the current session. It writes only to `llm_providers.local.toml`; for a shared profile it stores just the settings you changed, and *Restore shared settings* undoes them. Changes apply to new runs without a restart.

Choose the provider per run:

- **Interface:** the start form's *Model* section lists the providers and their setup status. HTTP provider status checks credentials and the service URL. For subscription providers, use the connection test to check the CLI sign-in.
- **Command line:** every command that calls a model takes `--provider`, `--model` and `--effort`, for example `python -m multi_hazard_pipeline run INPUT_DIR results --provider claude --model claude-sonnet-5-5`.
- **Default for all runs:** `$env:TW_LLM_PROVIDER = "gpt"`, or `default` in `llm_providers.toml`.

Check the setup with `python -m multi_hazard_pipeline providers`; `providers --test gpt` sends one small request and reports the error if the connection fails.

Requested reasoning effort is sent as given unless the profile's `efforts` list is narrower; then the closest lower level is used (for example `max` becomes `xhigh` for `gpt`). Profiles for reasoning models set `send_temperature = false`. `strict_schema = false` sends the JSON schemas as guidance when a service's strict mode rejects them; every answer is still validated and repaired by the pipeline. With Claude, the shared request context is prompt-cached.

The legacy two-argument form remains valid. A passing candidate stops at `awaiting_human_review`; it is not yet a success or approved export.

Human operations use the same backend as the web interface:

```powershell
python -m multi_hazard_pipeline approve RUN_ARTIFACT_DIR --comment "Approved"
python -m multi_hazard_pipeline reject RUN_ARTIFACT_DIR --comment "Reason"
python -m multi_hazard_pipeline correct RUN_ARTIFACT_DIR --stage categorization --segments 2,4 --comment "Reclassify these segments"
python -m multi_hazard_pipeline correct RUN_ARTIFACT_DIR --stage translation --comment "Correct the terminology"
```

Exit codes are 0 approved, 1 failed, 2 invalid command usage, 3 awaiting human review, 4 revision required, and 5 rejected.

### Segment a PDF report with a free agent

Choose **Claude Code agent**, **Codex agent** or **Antigravity agent** under **Extraction method** on the start form to let the signed-in CLI read the PDFs and extract segments. The run page shows agent progress and lets you stop it. The agent interprets the report in its original language and supplies evidence quotes for each segment. The pipeline validates the candidate before opening it in the standard review workspace. Approved rows can go directly to localization.

```sh
python -m multi_hazard_pipeline segment-agent INPUT_DIR results --runner claude --effort low
python -m multi_hazard_pipeline segment-agent INPUT_DIR results --runner codex --effort low
python -m multi_hazard_pipeline segment-agent INPUT_DIR results --runner agy --effort low
```

Supply the PDFs for one report together in `INPUT_DIR`. Use `--model` to select a model supported by the runner. The command uses the exit codes above and prints the run artifact directory for review or approval. If you use a separate CLI profile, point the provider's `config_dir` to its signed-in configuration folder.

## Selected images and PDF pages

Use `analyze-image` to ask a question about a PNG, JPEG, WebP, or explicitly selected PDF pages. OpenAI-compatible profiles use the vision service (`vision_base_url`, else its service URL) and the configured vision endpoint. Claude API profiles attach images through Messages, and subscription profiles pass images to the installed CLI. Use `--model` to override the model, or `--api-base-url` to override an OpenAI-compatible service.

```powershell
.\.venv\Scripts\python.exe -m multi_hazard_pipeline analyze-image "report.pdf" --pages 2,5 --question "What does the map show about sediment deposition?" --output "analysis.json"
.\.venv\Scripts\python.exe -m multi_hazard_pipeline analyze-image "figure.png" --question "Describe the visible damage."
```

PDF page numbers start at 1 and refer to file pages, not printed labels. Select up to eight distinct pages; their supplied order is preserved. Pictures are sent as base64 JPEG attachments, with transparency flattened onto white. PDF renders have a longest side of 1600 pixels; larger picture files are reduced to that limit. Use `--max-dimension 2400` for smaller labels (allowed range 256-4096). Large requests above 12 million JSON characters fail locally; use fewer pages or a smaller dimension. The default `--max-output-tokens 4096` includes reasoning; increase it if responses exhaust that budget.

The result contains the model, ordered source filenames/page numbers/render dimensions, an answer, and uncertainties. Without `--output`, JSON is printed; with it, a new file is created and existing files are never overwritten. Only completed, valid JSON answers are accepted; reasoning text is not used as the answer. Source images and PDFs are not modified. This command does not add generated observations to the extraction evidence or approved report artifacts. Web extraction retains its existing behavior; localization uses report images as described below.

For Python callers, `ChatClient` supports `LLMConfig(text_endpoint="/responses", ...)` with `complete_json(..., images=[data_url, ...])`. `multi_hazard_pipeline.vision.load_images` prepares local images or selected PDF pages. Set an appropriate `max_request_chars` for image payloads (the command uses 12,000,000); the text client's default remains 200,000. Structured output, reasoning effort, output-token limits, validation repairs, and usage logging are translated to the Responses format. The existing `/chat/completions` path remains available for text calls. See the [vLLM Responses protocol](https://docs.vllm.ai/en/stable/api/vllm/entrypoints/openai/responses/protocol/).

Offline checks: `python -m unittest test_vision` and `python test_llm.py`.

## Repeated model comparison

`benchmark_models.py` runs the real pipeline across explicitly selected reports and independent repetitions. It leaves the application's default model unchanged. List currently available IDs with `python benchmark_models.py models`. Prepare a JSON specification with `models` (explicit API IDs), `repeats` (at least 2), and `reports` (at least 2 objects containing a unique `id` and an `inputs` list of companion file paths). Optional `timeout_seconds` defaults to the application timeout (1200 s). Optional `model_reasoning_effort` maps explicit model IDs to their requested effort, for example `{"Inferact/Qwen3.8-27B-NVFP4": "medium"}`. The effort is recorded per run; models absent from that mapping retain their defaults. Reasoning benchmarks check the router's OpenAPI schema before launch to prevent silently ignored settings; `router_openapi_url` can point to that schema through an SSH tunnel when it is not publicly exposed. Other pipeline settings, prompts, batching, temperature, three-attempt call budget, and two-round correction budget are identical between models.

```powershell
python benchmark_models.py prepare results/run_support/model_benchmark_spec.json results/run_support/model_benchmark
python benchmark_models.py run results/run_support/model_benchmark
python benchmark_models.py summarize results/run_support/model_benchmark
python test_benchmark_models.py
```

The prepared plan hashes inputs, code, schemas, and glossary and records settings and dependency versions. All reports and repetitions run with the first model before switching to the next model, minimizing loading overhead. This fixed order can confound timings with changes in server load; repeat a later benchmark in reversed model order if that matters. A small availability warmup before each model switch records loading time and calls separately. Warmup time is excluded from report timings; the first full report can still incur prompt/schema cache warmup. The benchmark runs one report at a time; use an otherwise idle API for a controlled timing comparison. The suite directory must be new. Completed jobs can be skipped on rerun; an interrupted running job stops for inspection instead of overwriting artifacts.

`comparison.md`, `summary.json`, and `runs.csv` update after each run. They include wall time and its variation, stages, reviewer readiness, candidate availability, first-attempt call pass rate, extra attempts, request/parsing/validation failures, retry wait, semantic correction rounds, and actual token usage with reporting coverage. Failure-adjusted time includes the time spent on failed runs. Unknown-label fraction and segment count are diagnostics, not quality scores. An exact-source quote and chain/label validation checks structure; they do not establish that a statement or causal link is justified.

For semantic quality, score the anonymized `review/C*.json` packets against their complete original source before opening `model_key.json` or the model timing table. Fill `ratings.csv` with 0–4 ratings for factual support (claims match source and uncertainty), taxonomy (T1–T5 labels), completeness (important source-supported steps captured without duplicates), causality (only justified direct links), and translation (preserved meaning, terminology, numbers and uncertainty). Score each dimension: 4 = no material error, 3 = minor errors, 2 = one material error or several minor errors, 1 = multiple material errors, 0 = unusable. Check the *whole* source to assess omissions. Record erroneous labels, unsupported links, and missing steps in `notes`; refer to segment IDs and source quotes. For translation skipped by the language gate, assess whether original-language interpretation is preserved. Missing candidates receive 0 for all dimensions with the failure recorded. Unfilled ratings remain pending rather than becoming zero. Re-run `summarize` after scoring for totals out of 20. For stronger ground truth, adjudicate reference steps, labels and links from the sources before reading any candidates; repeat scoring with a second reviewer on a subset.

Compare both models within each report before pooling. Prefer the model with fewer source-grounded material errors and missing steps, then compare its first-attempt reliability and failure-adjusted time. Reviewer pass rate alone does not determine the winner. Three repetitions on four reports are a pilot from one report collection, not a statistically conclusive comparison across languages or report domains. Extend the specification with independent reports and more repetitions if the results are close.

Segmentation summarizes major stages of the main event, using roughly 8?12 rows as guidance for a moderately complex event rather than a fixed count. Repeated observations, quantities, locations, and damage examples are grouped with their evidence. Historical events and unrelated context are excluded. For multi-batch consolidation, `segments.json` includes `consolidation_audit` with input observations, output mappings, and explicit exclusion reasons; every input observation must be accounted for exactly once. Classification still uses the existing taxonomy rules.

## Local web review

```powershell
python -m multi_hazard_pipeline serve results --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The local server accepts uploads, runs one job at a time in a background thread, polls artifact manifests, and supports review, edits, correction requests, rejection, approval, and downloads. The LLM key never enters browser HTML or JavaScript.

Each run opens a workspace with a searchable segment table, selected-segment evidence and editing, an expandable report reader, and persistent review actions. Original, Translation, and Compare modes follow chunk IDs across companion documents; citations highlight normalized quotations in the original extracted text and the corresponding translated chunk. Repeated or unmatched quotations use an explained containing-chunk fallback. Original PDF mode uses the browser's PDF viewer and cited page references; DOCX and TXT remain available as extracted text and source downloads. Each stage chip shows the step's processing time (live while running) and flags retried and timed-out model requests. **Processing statistics** opens a per-step breakdown of time, model requests, retries, timeouts, failed attempts, and retry wait, plus a history of every step run (including correction rounds) with each request attempt and its error. These are read from `timings.jsonl`; stage start records make running steps and their calls attributable, while older logs attribute calls to the next completed stage. Polling preserves selection, filters, reading position, and unsaved input, sends report text only when its artifacts change, and labels retained results during corrections. Older runs without revision identities wait for stage completion before treating downstream artifacts as current.

Choose **Single report** for one report and its companion files. Choose **Report collection** to split a combined PDF or process several files as individual reports. The worker extracts the child reports one at a time. The collection page shows separation, extraction, and review progress, with links to each report. Use **Previous report** and **Next report** to navigate the collection, or **Retry extraction** on a failed child to rerun it with its saved model settings. If PDF separation needs review, the collection page shows the reason and links to the source PDF. Upload individual files if the PDF has no verifiable report boundaries.

Separation resolves contents entries against actual content headings, allowing appended author credits and removing dotted contents leaders. Every bookmark destination, including leaf bookmarks, receives page context. Heading-centered excerpts retain headings below body text or figure captions; larger evidence sets are batched with the document outline and contents retained in each request. The splitter verifies returned headings against the original page text and rejects boundaries on pages outside the supplied batch. Ambiguous event structure still requires review. Offline checks: `python -m unittest test_splitter`.

The localization and comparison 3D viewers offer **Use run DEM**, **Retrieve online terrain**, and **Upload DEM**. Online terrain reads the mapped area from the public Copernicus GLO-30 AWS dataset (no API key) and caches a display raster in `localization/visualization/`. It is an approximately 30 m surface model, including vegetation and buildings; coverage and internet access are required. Upload a single-band elevation GeoTIFF with a defined CRS and heights in metres (the web upload limit is 100 MB). Terrain is reprojected for viewing; these choices do not change localization inputs or results. Visualization caches are local and are not included in exported run bundles.

This version intentionally uses a single-process, in-memory worker. Restarting the server loses queued/running jobs, while completed artifact directories remain reopenable. Do not enable Flask's development reloader because it can duplicate the worker. The UI has no authentication or CSRF layer and is intended only for localhost; do not bind it to an untrusted network.

The correction maximum is run-wide, including automatic and human-requested reruns. Corrections receive structured review issues with affected segment IDs, the previous chain, translations, labels, and rationale. All feedback survives downstream reruns, including simultaneous segmentation and categorization issues and unresolved issues accompanying a human request. Correction requests use permanent citation IDs throughout their context; `review_chunk_references` maps the evaluator's request-local IDs back to the source.

A translation correction reuses matching saved language analysis and repairs the chunks reliably located through affected segments' source citations, retaining other translations. For mainly English reports, translation remains skipped and feedback reaches segmentation and categorization. Scoped segmentation corrections revise the existing complete chain and its dependencies, permitting additions, removals, merges, reordering, and changes to other affected steps. Unchanged steps retain stable IDs and source provenance. Broad or unlocatable scopes use a full rerun; a repair request exceeding the request-size ceiling falls back to normal batched segmentation. Correction batches are not automatically halved.

Categorization receives the whole chain and may correct additional affected segments. Existing classifications are retained only for unchanged content and causal context; changed steps, their causal neighbors, and other steps in the same event are reassessed conservatively. Every corrected candidate receives whole-report evaluation against the original source and translated/passthrough text before human approval. The evaluator checks translation fidelity where translation was applied and treats missed minority-language content as a segmentation issue.

Candidates in `revision_required` remain editable. Manual edits can be re-evaluated even when automatic correction rounds are exhausted; approval requires a passing evaluation. Invalid or unchanged edits and invalid correction requests display an error without modifying saved artifacts.

All three classification fields allow `unknown` when the field applies but the evidence is insufficient, and `not applicable` when the field does not apply to the evidenced step. The classification rationale must explain the choice. Pre-event conditions or triggers without sediment movement or retention/blockage use `not applicable` for sediment transport phase rather than defaulting to `Transportation`.

Classification and independent review now insert the same `TAXONOMY_DECISION_RULES` from `multi_hazard_pipeline/config.py`: T1 evidence/applicability, T2 infrastructure connectivity direction, T3 causal role, T4 interaction precedence, and T5 sediment phase. This replaces their separate disambiguation blocks and removes the classifier's fixed-label Schnannerbach calibrations. T2 assigns `Positive Impact on permanent or temporary infrastructure` to evidenced increased sediment passage, `Negative Impact on permanent or temporary infrastructure` to evidenced decreased passage, and unqualified `Impact on permanent or temporary infrastructure` to an affected/involved structure with unclear direction. Damage, protective purpose, and traffic closure alone do not establish that direction or sediment dysconnectivity.

The reviewer must independently assess source evidence, then put the affected segment, field/current label, source chunk ID/short quote, and violated rule ID/explanation in each categorization disagreement's existing `message`. Its concise `suggested_action` proposes a replacement only when supported. The classifier treats correction instructions as claims to reassess, can retain a supported label, and explains unsupported replacement proposals. The schema, controlled vocabulary, correction limit, and model stages are unchanged.

Segmentation and consolidation now order evidenced causes before effects while allowing independent branches and later steps with empty predecessors. Chronology, adjacency, and shared location alone do not establish a predecessor link. All four unsupported links were removed from the Schnannerbach example; its backflow-to-flooding claim remains within one step. A second example explicitly uses `[]`, `[]`, `[2]`, `[]`: a later unrelated tributary event does not follow causally from road damage, while the stated tributary sediment-to-basin relationship does.

DOCX extraction includes tables and nested tables in document order, with table, row, and cell provenance. Long source chunks are divided before translation, retaining their parent ID and zero-based character offsets (exclusive end). Model payloads project only stage-relevant fields, retain document boundaries and source locations, and omit `translated_text` when identical to `text`; prompts then require direct interpretation of the original language. Batches count the original and any distinct translation actually sent; oversized chunks fail explicitly. Requests use compact Unicode JSON and request-local citation IDs, resolved to permanent IDs before evidence validation and saving; unknown references are rejected. Saved artifacts retain full source text, translations, provenance, and permanent IDs. Classification supplies controlled labels in its prompt and schema without repeating the list in its input; review retains its input taxonomy because its response schema contains no classification labels.

`LLMConfig.max_request_chars` caps the complete serialized request, including its schema, at 200,000 characters by default. Timing logs count the serialized model input actually sent. These are character measurements, not token or runtime savings: whole-report evaluation above the ceiling fails before submission, so adjust the ceiling to your provider's capacity when needed.

`LLMConfig.retries` is the maximum total attempts per model call, including request retries and output repairs. Oversized requests, invalid local configuration, authentication/unsupported-request HTTP errors, and explicit exhausted billing quota fail immediately. Transient connection errors, timeouts, HTTP 408/409/425/429, and server errors (except 501/505) retry with bounded exponential backoff, honoring `Retry-After` seconds/dates or `retry-after-ms` when supplied. Parsing and validation repairs receive the failed answer and specific error while retaining the original instructions, evidence, and response schema. Only the faulty-answer copy may be truncated to fit; if the preserved context and feedback cannot fit, repair fails locally. Partial, failed, refused, and malformed/trailing JSON output cannot pass through as completed answers.

Citation verification has a 120-second limit per attempt and a 300-second total budget per citation, including retries, output repairs, and retry delays. These limits allow for slower generation when the GPU is shared. Each attempt is also capped by the configured request timeout and remaining budget. A retry whose delay cannot fit fails immediately. Exhaustion fails segmentation without accepting unverified evidence or restarting the parent model call. The time budget applies separately to each citation, not to the report as a whole. Timed-out requests may still finish on the server; their late responses are discarded.

Before every model request, straight, curly, guillemet, ornamental, CJK double and full-width quotation marks are removed from text values to avoid quotation-triggered structured-decoding loops. Apostrophes, single quotes, and measurement prime symbols are retained; numeric ASCII inch marks (for example, `12"`) become double primes (`12\u2033`) instead of losing their unit. Cleanup applies to source/translated text, citation fragments, previous answers and correction context; JSON syntax, schemas, identities, filenames and controlled labels are preserved. Source artifacts retain their original text. Evidence and PDF heading quotes are restored to original source substrings by matching the cleaned text; ambiguous or unsupported matches still require verification or fail. Quotation emphasis is omitted from the model's view, and inch-mark recognition is a punctuation heuristic. This mitigates the reproduced quotation trigger; it does not guarantee that the server decoder cannot stall for another reason.

Initial runs, human correction requests, and reviews after manual edits append model calls to the run's `timings.jsonl`. Each attempt distinguishes request, parsing, and validation failures, records its effective timeout, total time budget and retry delays, and preserves the endpoint's actual `usage` object when supplied; token counts are never estimated from characters.

## Run states and artifacts

Run folders use the input report name followed by the UTC start time, for example `schnannerbach__2026-09-28_08-36-16-123456Z`. The final six digits are microseconds to distinguish closely spaced runs. Companion-file runs use the first selected file's name; split collections use each event report's filename.

Statuses are `running`, `revision_required`, `awaiting_human_review`, `rejected`, `failed`, and `approved`. The interface shows a `running` run that has not left the worker queue as Queued. A collection parent records `report_mode: multi` and uses `split` once its child runs have been created; each child records `parent_run_id`.

Each extraction run directory preserves `source.json`, `translated.json`, `segments.json`, `classified.json`, `candidate_report.json`, `self_evaluation.json`, `human_review.json`, and `manifest.json` as stages complete. Collection parents hold their preparation manifest and child-run links. Only approved runs add authoritative `final_rows.json` and `final_rows.csv`.

Run the small offline research smoke check without an API key. It exercises the real pipeline with fixed model responses, covering extraction/provenance, translated and untranslated payloads, batching, request-local citation identity and unknown references, Unicode serialization, translation/glossary, evidence, classification coverage, human edits and approval, and CSV/JSON export. Network access is blocked:

```powershell
python test_regressions.py
```

The check also verifies shared-rule prompt wiring, the corrected example's literal citations, valid branches/multiple roots, controlled labels for three fixed infrastructure fixtures, and targeted correction/review routing without automatic adoption of a reviewer proposal. It deliberately shows that an unsupported link to an earlier ID still passes structural validation. These are structural and integration checks with mocked responses: they cannot prove improved classification, causal inference, or reviewer behavior.

Run the focused offline correction check as well:

```powershell
python test_corrections.py
```

Run `python test_llm.py` for focused offline client checks: permanent/transient failures, server retry guidance, attempt limits, faulty-answer repair and request ceilings, partial-output rejection, actual usage, human-operation timing, and failed-save/approval gates. Network access is blocked.

It verifies a correction to one segment changes another segment's dependency and classification while retaining independent work, followed by complete report review. It also covers simultaneous feedback, retained translation chunks, chain additions/removals/merges/reordering, broad and request-size fallbacks, correction limits, and approval gating. Responses are fixed and network access is blocked; this checks workflow behavior, not model semantic quality.

Proposed semantic comparison (not run; live calls require authorization): use these three saved runs' original `source.json`, frozen `translated.json`, `segments.json`, candidate, and review history.

| Saved run under `results/` | Evidence questions to adjudicate |
| --- | --- |
| `01-bergsturz-vals-pages-036-042__2026-10-06_09-22-44-564311Z` | Segment 4: blocks partially destroyed protection nets; no direction is stated. Earlier reviewer rounds proposed Negative solely from damage, and the final classifier adopted that rationale. T2 supports unqualified Impact unless additional cited evidence establishes direction; rejecting Positive does not establish Negative. Segment 5: traffic isolation does not establish sediment blockage. |
| `11-erlachgraben-pages-154-158__2026-09-28_16-15-50-805105Z` | Segment 6: barrier clogged with wood and sedimentation area filled (retention). Segment 7: examine whether the masoned channel conveys sediment or only water; protection from damage alone cannot justify Positive. |
| `09-hassbach-gemeinde-warth-pages-136-146__2026-09-29_06-41-24-385931Z` | Segments 7/9/11: distinguish backwater, jamming, and basin filling/downstream erosion using the cited mechanism. Segment 12: undermined bridge foundation does not by itself prove decreased connectivity. Check the saved reviewer objections to predecessor links against source causality. |

First manually adjudicate labels and direct causal links from source passages, retaining uncertainty. Compare old versus revised classification/review on the same frozen segments to isolate taxonomy effects; separately compare segmentation on the same frozen source/translation to count unsupported links and missed supported links. Keep model, temperature, batching, and correction budget identical. Record source-supported label accuracy (including unclear direction), evidence-plus-rule coverage of disagreements, unsupported replacement proposals, correction label flips, omitted steps, and output length. Reviewer pass rate alone is not a quality metric. Preserve saved artifacts and write any authorized comparison into a separate run directory.

OCR and external knowledge retrieval are deliberately deferred. GIS placement of approved segments is handled outside the pipeline by the `segment_mapping` toolkit (see below). Scanned-PDF OCR is not supported, and Tesseract `.traineddata` files are not required.

## Repository contents and local data

The repository includes the application, one research smoke check, and the required `Translation resources/multi_hazard_keywords.csv` glossary. Keep that CSV at its existing path. Keep future checks focused on research results and data integrity; detailed UI, launcher, and exhaustive edge-case suites are unnecessary for this project.

All local outputs belong in `results/`, which is excluded by `.gitignore`. The launcher and CLI default to this folder; PDF splitting defaults to `results/split/`. Explicit CLI output directories remain supported. Preserved source documents live in `results/inputs/`, spreadsheet exports in `results/exports/`, and supporting logs and split inputs in `results/run_support/`. Run directories are directly inside `results/` so the review interface can find them. Obsolete local files are collected in `results/obsolete/`. Python environments and caches are also ignored.

The smoke check uses synthetic inputs and temporary outputs. `check_example.py` is an optional local integration check requiring `results/inputs/tmp_single_input/Schnannerbach_extract1.docx` and a live API key; it replaces `results/example_check` when run.

Processing with the default provider requires `TW_LLM_API_BASE_URL` and `TW_LLM_API_KEY` in the environment before starting the application (see *Choosing the model provider* for the Claude API). Use a compatible chat-completions service; the client appends `/chat/completions` to the base URL. Configure providers and models in `llm_providers.toml`. 

## GIS placement of segments (`segment_mapping`)

The [segment_mapping](segment_mapping/README.md) toolkit places approved segments on a map: report inspection, data download (any region; Land Tirol preset), terrain models, figure georeferencing, mixed geometry GeoJSON + evidence CSV, polygon-only compatibility shapefile, interactive map, report and reviewer ZIP. All run-specific decisions are data in `scripts/placements.json` ([SPEC.md](segment_mapping/SPEC.md)), so a model never writes code. Generate a task prompt with `python -m segment_mapping prompt ...` (template: `segment_mapping/prompt_template.txt`; see the toolkit README), or run it unattended with Claude Code or Codex using `python -m segment_mapping agent --runner claude|codex ...`.

To localize an approved run with text and report pictures, use:

```powershell
python -m multi_hazard_pipeline localize RUN_DIR --package package.json
# Continue the same inputs/settings after interruption:
python -m multi_hazard_pipeline localize RUN_DIR --package package.json --resume
```

Localization sends report images through the selected provider's vision support described above. Use `--text-only` to disable pictures. Missing or unreadable report pages are logged and available text evidence is retained. Provider failures are reported.

Vision mode sends the extracted text together with the figures and photos embedded in the report PDF (not pictures of whole pages), each with its page and the captions on that page. The frame, segment and correction calls receive up to eight figures from their evidence pages and the neighboring pages; the self-review receives only the figures the answer cites. Logos repeated on several pages are skipped, and captioned figures drawn as vector graphics are listed as not seen. Source PDFs must remain at the manifest's input paths; duplicate filenames across inputs are skipped as ambiguous.

Visual observations retain source IDs, source filenames, original file pages and available printed/text page mappings. They appear in the evidence CSV and report, separately from exact text quotations. Geometry and confidence rules still apply: vision helps interpret evidence and choose GIS candidates; it does not invent coordinates, digitize outlines or measure distances from pixels. `--figure-manifest reviewed_outlines.json` additionally offers analyst-reviewed pixel outlines through the verified figure workflow: explicit event/date interpretation, independently checked georeferencing, and an explicit link to original segment IDs are required. Each part still requires a verified original-language quotation.

Every input segment receives a `located` or `unresolved` result with a reason and separate event, location and boundary confidence (`high`, `medium`, `low`, `unknown`). Unresolved segments have no geometry. Located parts retain native points, lines or polygons and their role: `event_extent`, `location`, `context` or `search_area`. A point/reach or a known feature does not establish an affected-area boundary.

`outputs/segments.geojson` is the canonical mixed geometry export (EPSG:4326); `segments.shp` is an optional polygon subset in the run CRS. `segment_results.json` and `.csv` retain all segments, including unresolved ones. The map, evidence CSV, report and reviewer ZIP handle an entirely unresolved run. Processing failures, partial selections, review failures and outstanding review issues remain explicit (`incomplete`, `partial`, `review_incomplete`, `revision_required`); `delivered_with_unresolved` means the run completed with stated spatial gaps, not that all segments were located.

`--allow-network` permits bounded GIS requests only to providers declared in the spatial package; it is not generic web search. Source URLs and field mappings are configured by the caller. See [package acquisition and reviewed outline examples](segment_mapping/README.md#optional-public-data-acquisition).

Results go to `RUN_DIR/localization/` and leave approved rows unchanged. Existing localization folders are preserved: use `--resume` to restore checkpoints when the approved artifacts, package/source fingerprints, optional segment table, figure inputs and relevant settings match. Changed inputs require a fresh run folder. `llm/image_inventory.json` records the extracted figures, which were attached and any extraction failures; `llm/images/` preserves them, and call JSON records their order without base64 payloads. Tests: `python -m unittest test_localization_stage test_segment_mapping test_localization_outcomes test_vision`.

For the full offline suite, including the spatial acquisition and preflight tests, install the optional test runner and run:

```powershell
python -m pip install pytest
python -m pytest -q
python test_llm.py
python test_corrections.py
python test_regressions.py
python test_benchmark_models.py
```

`pytest.ini` excludes downloaded reports, generated results, scratch runs and virtual environments from test discovery. Runtime dependencies remain in `requirements.txt`.
