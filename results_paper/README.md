# Report2Hazard — Manuscript Experimental Run Archives (`results_paper/`)

This directory contains compressed, path-sanitised archives of all primary pipeline run outputs and blind-evaluation records used to produce the quantitative results, tables, and figures in the final submitted *Report2Hazard* manuscript (complementing the machine-readable CSV ledgers, scoring rubric, verbatim Dec 15 evaluator prompts, and `verify_archive.py` script in [`outputs/evaluation_archive/`](../outputs/evaluation_archive/)).

## Archive Index

| Archive | Runs / Scope | Manuscript Sections, Tables & Figures |
|---|---|---|
| `01_dec14_qwen_translation_ablation_and_batch_control.zip` | 24 runs (`nvidia/Qwen3.8-27B-NVFP4`: `pre_translate`, `direct_raw`, `direct_glossary` across 8 German Alpine inputs) + 3 runs (`batch_max_chars = 6,000` control on *Schnannerbach*, *Maierhofgraben*, *Schallerbach*) + blind judge scores & audit summaries | Sects. 2.2, 3.1, 3.2, 4.1, 4.3; Table 1 (14 Dec baseline); Fig. 3a; Table S1; Table S2a |
| `02_dec15_commit_28e0347_3arm_benchmark.zip` | 24 commit-`28e0347` co-shuffled 3-arm benchmark runs (`qwen_staged_28e0347`, `claude_staged_28e0347`, `claude_agent_28e0347` across all 8 events; `qwen_staged_28e0347` includes the 3 reused sequential `rep4`/`r3` runs on *Firschnitzbach*, *Glyssibach*, *Seigesbach* so each arm is self-contained) + joint blind judge scores & audit summaries | Abstract; Sects. 2.8, 3.2, 4.2; Table 1; Fig. 3c; Table S1; Table S2a |
| `03_dec15_commit_28e0347_repeatability_and_swiss_control.zip` | 9 commit-`28e0347` `temperature = 0` repeatability runs (`rep2`–`rep4` / `r1`–`r3` on *Firschnitzbach*, *Glyssibach*, *Seigesbach*; 105 stages, 108 edges) + 3 completed anonymised Swiss CLI-agent scoping control runs (`case_1` = *Glyssibach*, `case_2` = *Rotlauibach*, `case_3` = *Trachtbach*) | Abstract; Sects. 2.8, 3.2, 4.2, 4.3; Table S1; Table S2b & Table S2 note |
| `04_oct20_gis_localization_8events.zip` | 8 October 20, 2026 Component 2 GIS localisation runs (`Inferact/Qwen3.8-27B-NVFP4`, near commit `a87dcd4`; 80 curated input stages → 64 located / 67 exported GeoJSON features, 16 unresolved) including `segments.geojson`, shapefiles, `segment_results.*`, `segments_evidence.csv`, `placements.json`, `checks.json`, `data_report.md`, `README.md`, interactive offline `segments_map.html`, preflight checks, and review/timing logs + `oct15_analysis_findings.json` (24-issue Oct 14–15 baseline tracker) | Abstract; Sects. 2.7, 2.8, 3.2, 3.3, 4.1, 4.3; Table 2; Fig. 3b; Table S1 |
| `05_dec14_seigesbach_gis_direct_raw_fig1b2.zip` | 1 December 14, 2026 *Seigesbach* GIS localisation rerun on the untranslated German PDF (`seigesbach__direct_raw`; 8/9 stages located, 22 exported parts, incl. `segments.geojson`, `segments_evidence.csv`, `placements.json`, and interactive `segments_map.html`) | Sect. 3.2; Fig. 1b2; Table S1 |

## Copyright, Size, and Sanitisation Policy

To honour source-document redistribution constraints (BOKU IAN monographs and BAFU / WSL 2007 are publicly readable from their publishers without third-party redistribution) and keep the Git repository lightweight:

- **Excluded copyrighted full-document artefacts:** Raw source PDFs (`report.pdf`), full extracted/translated document text dumps (`source.json`, `translated.json`, `report_text.json`, `report_captions.json`, `geographic_clues.csv`, `facts.json`), rendered PDF page images (`localization/llm/images/*.jpg`), blinded evaluation packets containing full source chunks (`*_packets/`), raw CLI-agent transcripts (`transcript.jsonl`), and per-segment GIS LLM request dumps (`localization/llm/segment_*.json`, `review_*.json`, `frame.json`, `data_requests.json`, `checkpoint.json`). Short analytical evidence quotations produced as part of the model outputs (`candidate_report.json`, `segments_evidence.csv`, `placements.json`) are retained for provenance verification.
- **Excluded raw GIS raster/vector caches & redundant bundles:** Downloaded DEMs, orthophotos, and basemaps (`*.tif`), OSM/regional vector caches (`sources.gpkg`), and redundant reviewer zip copies (`*_review.zip`).
- **Path & host sanitisation:** Local filesystem prefixes and internal hostnames in metadata/log files have been normalised to `<repo>/`, `<oct20>/`, `<oct14>/`, `<home>/`, and `<host>`.

## Reproducibility

Independent zero-dependency verification of all manuscript summary tables and claims is provided by:

```bash
python3 outputs/evaluation_archive/verify_archive.py
```
