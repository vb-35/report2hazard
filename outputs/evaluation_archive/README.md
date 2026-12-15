# Report2Hazard — Non-Restricted Reproducible Evaluation Archive

This directory contains the non-restricted, machine-readable evaluation ledgers, scoring documentation, audit rationales, and verification script needed to independently verify the quantitative tables, figures, and summary claims in the *Report2Hazard* manuscript without redistributing copyrighted German reconnaissance reports or verbatim excerpts.

## Independent Verification (Zero External Dependencies)

Run from any directory with standard Python 3.10+:

```bash
python3 verify_archive.py
```

`verify_archive.py` reads **only** the CSV files inside this directory (using relative `Path(__file__).parent` paths) and asserts the summary totals, country (AT/CH) splits, quote denominators, unlinked starting-stage counts, blind win tallies, uncued Austrian control events (*Schallerbach* & *Maierhofgraben*), four-event *Schnannerbach*-excluded sensitivity metrics, six identical-output Dec 14 rescoring differences (`MAD = 1.16/20`, incl. denominators), pairwise repeatability Jaccards, per-event Table 2 segment/feature/hypothesis/boundary reconstructions from `spatial_audit_80_segments_67_features.csv` (plus per-event flag and timestamp-derived runtime assertions on `spatial_event_summary.csv`), eligibility–mechanism consistency (zero ineligible rows marked raw `yes`), 80-stage abstention cross-tabulation & `63a` sensitivity, and 24-issue tracker counts (incl. AT/CH splits) reported in the manuscript. Note: `20/80` unsupported links on 14 December are derived from passing-run rows (`status == "pass"`), where absence of final review flags was verified in the original pipeline logs.

## Archive Contents

| File | Description |
|---|---|
| `verify_archive.py` | Portable, stdlib-only verification script reproducing manuscript totals, country splits, Table 1–2 & Table S2 metrics, sensitivity checks, and pairwise Jaccard stability statistics from the CSVs below. |
| `blind_scoring_rubric_and_provenance.md` | Exact scoring procedures, Dec 14 (`Candidate_1–3` vs. `Option_1–3`) & Dec 15 (`Arm_1–3`) packet layouts, `gemini-4-neon` judge provenance, first-candidate-per-reference taxonomy convention, blinding scope & residuals, and the uniform 3-condition + worst-case spatial rule. |
| `dec15_evaluator_prompt_template.txt` | Verbatim path-sanitised (`<repo>/`) prompts for all eight Dec 15 commit-`28e0347` `gemini-4-neon` evaluation sessions—preserving every instruction, symmetric event diagnostic cue, and original illustrative JSON output template—plus an appended standalone expanded machine-readable JSON Schema matching all eight returned scoring records. |
| `reference_47_eligibility_ledger.csv` | Complete 80-row reference-segment eligibility ledger (`47/80` evidenced in supplied PDFs: `39/50` AT, `8/30` CH; `33/80` absent, contradicted, or historical-chronicle). |
| `translation_ablation_dec14_ledger.csv` | Per-event metrics for the Dec 14, 2026 24-run translation ablation on self-hosted `Qwen3.8-27B-NVFP4` (`--pre-translate`, `direct_raw`, `direct_glossary`: tokens, runtime, calls, fallbacks, exact/case-folded/total quotes, starting & branching stage counts, gate status, repairs, blind 5-axis scores, recall, valid edges, `T1–T5`, and first-candidate-per-reference taxonomy match). |
| `batch_density_control_dec14_ledger.csv` | Three-event (*Schnannerbach*, *Maierhofgraben*, *Schallerbach*) batch-size control (`batch_max_chars = 6,000` vs. `12,000` vs. `--pre-translate`), verifying half-gap completeness recovery (`2.93 → 3.33` vs. `3.70/4`). |
| `component1_audit_and_taxonomy.md` | Component 1 evaluation protocol summary and full 3-axis taxonomy distribution across the `86` Dec 14 `direct_glossary` stages. |
| `benchmark_28e0347_3arm_blind_ledger.csv` & `benchmark_28e0347_summary.md` | Pure single-commit (`28e0347`) 24-run co-shuffled 3-arm head-to-head blind benchmark (`nvidia/Qwen3.8-27B-NVFP4` Staged [reusing `rep4`/`r3` on 3 events + 5 fresh runs] vs. `claude-opus-5-5` Staged vs. `claude-opus-5-5` Full-Document CLI Agent), reporting All-8, Austria-5, Austria-4 (excluding *Schnannerbach*: `13.58 → 18.28`, `+4.70/20`), Switzerland-3, unlinked starting stages (`10 / 23 / 10`), and blind causality means. |
| `swiss_anon_agent_control.csv` & `swiss_anon_agent_control.md` | Named-folder vs. anonymized-folder (`case_1`–`case_3`, `report.pdf` only, zero `segments_input.tsv`) scoping control for the single-session `claude-opus-5-5` CLI agent on the three Swiss synthesis excerpts (recording `attempted_failed` PDF access on both named *Trachtbach* and anonymized `case_2` on a host lacking PDF utilities). |
| `repeatability_28e0347_9runs.csv` & `repeatability_28e0347_9runs.md` | Pure single-commit (`28e0347`) 3×3 (`n = 9`) `temperature = 0` repeatability dataset (`r1–r2` concurrent, `r3` sequential) with verified sorted round-0 `causal_segments` batch prompt tokens (`[5782]`, `[2934, 5505]`, `[4236, 5644, 5837]`), per-run cited-page lists, and per-axis taxonomy count dictionaries reproducing all Jaccard and multiset Jaccard statistics. |
| `spatial_audit_80_segments_67_features.csv` & `.md`, plus `spatial_event_summary.csv` | Exhaustive 80-segment / 67-feature source-grounded spatial audit (including exact exported GeoJSON `exported_part_label` strings for independent verification of all 11 `narrowed_yes` calls) and per-event Table 2 summary (`270.89 min`, `11` AT / `0` CH post-repair auto-flags) of the October 20, 2026 GIS localization batch under the uniform 3-condition rule (`33/67` = `49.3%` supported; `3/13` = `23.1%` `event_extent` vs. `30/54` = `55.6%` `location`-only; `32/32/16` segments; `19/8/5/2` error classes; `0` cross-catchment). |
| `oct15_to_oct20_24_issues_tracker.csv` & `oct15_to_oct20_24_issues_tracker.md` | Complete 24-issue Oct 14–15 → Oct 20 spatial development transition tracker (`11` resolved, `11` partially resolved, `2` persisted). |

## Source Document Access & Release Provenance

- **Austrian BOKU IAN monographs** (Reports `109` Bands 1–2, `175`, `192`, `217`) are publicly accessible for reading via BOKU's institutional archive (`boku.ac.at`), whereas third-party redistribution of source PDFs/excerpts is omitted here.
- **Swiss BAFU / WSL 2005 flood synthesis** (BAFU / WSL, 2007; eds. Bezzola and Hegg, *Umwelt-Wissen* Nr. 0707) is publicly published by BAFU/WSL; restricted cantonal *Lokale Lösungsorientierte Ereignisanalyse (LLE)* reports are not redistributed.
- **Software & Release Provenance:** Report2Hazard was evaluated at commit `28e0347` (`https://github.com/vb-35/report2hazard`). The MIT Licence (`LICENSE`) and this non-restricted evaluation archive (`outputs/evaluation_archive/`) are tracked in the accompanying archival submission-release commit for public GitHub release and Zenodo DOI deposition.
