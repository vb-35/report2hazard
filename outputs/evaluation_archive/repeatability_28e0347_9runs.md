# Pure Single-Commit (`28e0347`) 3×3 Repeatability Experiment (`n = 9` Runs)

**Design:** Three replicates (`r1–r2` concurrent, `r3` sequential) on each of three events (*Firschnitzbach*, *Glyssibach*, *Seigesbach*) running exact commit `28e0347` on `nvidia/Qwen3.8-27B-NVFP4` (`vLLM` `vllm-stable-text`, `temperature = 0.0`, `reasoning_effort = medium`, `pre_translate = False`, `glossary_in_prompts = True`). Sorted round-0 `causal_segments` batch prompt-token sets are **100% identical** across all three replicates per event (`[5782]` on *Firschnitzbach*; `[2934, 5505]` on *Glyssibach*; `[4236, 5644, 5837]` on *Seigesbach* — differing only in concurrent worker completion order in `timings.jsonl`).

- **Totals (`n = 9`):** `9/9` schema-valid non-circular chains; `280/280` (`100%`) empirically observed exact case-sensitive quotes (validated by construction under case-folded substring checking); `8/9` Pass / `1/9` Blocked (*Firschnitzbach* `r2`); `7` repairs; `105` stages (`32 + 36 + 37`); `108` edges; `4266.1 s` summed wall time.

| Event | Rep | Mode | Status | Repairs | Segs | Starts | Edges | Exact Quotes | Fallbacks | Wall (s) | Sorted R0 Seg Batch Prompt Tokens |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| Firschnitzbach | `r1` (`rep2`) | concurrent | pass | 0 | 11 | 1 | 10 | 18/18 | 0 | 180.7 | `5782` |
| Firschnitzbach | `r2` (`rep3`) | concurrent | blocked | 2 | 10 | 1 | 9 | 16/16 | 0 | 445.2 | `5782` |
| Firschnitzbach | `r3` (`rep4`) | sequential | pass | 0 | 11 | 1 | 10 | 16/16 | 1 | 185.0 | `5782` |
| Glyssibach | `r1` (`rep2`) | concurrent | pass | 0 | 10 | 1 | 15 | 24/24 | 9 | 380.3 | `2934/5505` |
| Glyssibach | `r2` (`rep3`) | concurrent | pass | 1 | 14 | 2 | 18 | 24/24 | 3 | 668.1 | `2934/5505` |
| Glyssibach | `r3` (`rep4`) | sequential | pass | 1 | 12 | 1 | 11 | 25/25 | 5 | 467.1 | `2934/5505` |
| Seigesbach | `r1` (`rep2`) | concurrent | pass | 1 | 11 | 2 | 10 | 52/52 | 4 | 612.5 | `4236/5644/5837` |
| Seigesbach | `r2` (`rep3`) | concurrent | pass | 1 | 13 | 1 | 12 | 57/57 | 4 | 673.0 | `4236/5644/5837` |
| Seigesbach | `r3` (`rep4`) | sequential | pass | 1 | 13 | 2 | 13 | 48/48 | 3 | 654.2 | `4236/5644/5837` |

## Pairwise Stability Summary (Recomputed Directly from `repeatability_28e0347_9runs.csv`)

| Event | Mean Pairwise Cited-Page Jaccard | Cat Multiset Jaccard | Int Multiset Jaccard | Sed Multiset Jaccard |
|---|---:|---:|---:|---:|
| Firschnitzbach | 0.5222 (0.52) | 0.8838 (0.88) | 0.8308 (0.83) | 0.6859 (0.69) |
| Glyssibach | 0.9048 (0.90) | 0.6752 (0.68) | 0.8016 (0.80) | 0.7546 (0.75) |
| Seigesbach | 0.8204 (0.82) | 0.6825 (0.68) | 0.6904 (0.69) | 0.6524 (0.65) |
