# Pure Single-Commit (`28e0347`) Joint Co-Shuffled 3-Arm Blind Benchmark (`n = 24` Runs)

**Design:** All three extraction arms ran on exact commit `28e0347` across all eight German Alpine inputs (`10` PDFs, `109` processed page instances / `100` unique printed pages): (1) self-hosted `nvidia/Qwen3.8-27B-NVFP4` Staged (`direct_glossary`, reusing the sequential `rep4`/`r3` commit-`28e0347` runs on *Firschnitzbach*, *Glyssibach*, and *Seigesbach* alongside five fresh 2-worker runs), (2) cloud `claude-opus-5-5` (`medium` effort) Staged (`direct_glossary`), and (3) cloud `claude-opus-5-5` (`medium` effort) Full-Document CLI Agent (`segment-agent`, reading `source.json` directly with optional PDF path; Tier 1 checks only). All three arms per event were co-shuffled into strictly identical blinded packets containing the full original German `source_chunks`, normalized `c1..cN` chunk IDs, and raw `segments_input.tsv` + binary `47/80` eligibility mask (zero gate/repair/model/route/prior-note metadata) and evaluated head-to-head in one session by independent `gemini-4-neon` read-only evaluators.

## All 8 Events (`n = 8`)

| Arm (`commit 28e0347`) | Segs (Spur.) | Recall | Valid Edges | `T1–T5` | Ref Tax Match | Exact Quotes (FB) | Gate (Repairs) | Runtime | Blind `/20` (1st) |
|---|---:|---|---|---|---|---|---|---:|---|
| `qwen_staged_28e0347` | 93 (0) | 45/47 (95.7%) | 74/93 (79.6%) | 225/279 (80.6%) | 72/135 (53.3%) | 256/258 (fold 258/258) (`27`) | 8/8 (`6`) | 61.7 min (`3703.1` s) | **12.86** (`0`) |
| `claude_staged_28e0347` | 98 (0) | 45/47 (95.7%) | 97/103 (94.2%) | 282/294 (95.9%) | 61/135 (45.2%) | 393/393 (fold 393/393) (`1`) | 5/8 (`14`) | 40.5 min (`2431.7` s) | **17.14** (`3`) |
| `claude_agent_28e0347` | 78 (1) | 44/47 (93.6%) | 76/90 (84.4%) | 227/234 (97.0%) | 65/132 (49.2%) | 284/284 (fold 284/284) (`0`) | 8/8 (`0`) | 12.7 min (`762.6` s) | **17.96** (`5`) |

## Austria Only (`n = 5` BOKU IAN Chapters)

| Arm (`commit 28e0347`) | Segs (Spur.) | Recall | Valid Edges | `T1–T5` | Ref Tax Match | Exact Quotes (FB) | Gate (Repairs) | Runtime | Blind `/20` (1st) |
|---|---:|---|---|---|---|---|---|---:|---|
| `qwen_staged_28e0347` | 59 (0) | 38/39 (97.4%) | 47/60 (78.3%) | 141/177 (79.7%) | 63/114 (55.3%) | 194/195 (fold 195/195) (`17`) | 5/5 (`4`) | 42.5 min (`2552.8` s) | **13.52** (`0`) |
| `claude_staged_28e0347` | 61 (0) | 37/39 (94.9%) | 63/68 (92.6%) | 175/183 (95.6%) | 49/111 (44.1%) | 291/291 (fold 291/291) (`1`) | 2/5 (`9`) | 27.1 min (`1626.0` s) | **18.02** (`3`) |
| `claude_agent_28e0347` | 59 (1) | 36/39 (92.3%) | 55/68 (80.9%) | 170/177 (96.0%) | 53/108 (49.1%) | 236/236 (fold 236/236) (`0`) | 5/5 (`0`) | 9.4 min (`564.3` s) | **17.20** (`2`) |

## Austria Sensitivity Excluding *Schnannerbach* (`n = 4` — controlling for `segment_agent.py` worked prompt example)

| Arm (`commit 28e0347`) | Segs (Spur.) | Recall | Valid Edges | `T1–T5` | Ref Tax Match | Exact Quotes (FB) | Gate (Repairs) | Runtime | Blind `/20` (1st) |
|---|---:|---|---|---|---|---|---|---:|---|
| `qwen_staged_28e0347` | 49 (0) | 34/35 (97.1%) | 40/50 (80.0%) | 118/147 (80.3%) | 56/102 (54.9%) | 165/166 (fold 166/166) (`16`) | 4/4 (`3`) | 36.4 min (`2182.3` s) | **13.58** (`0`) |
| `claude_staged_28e0347` | 51 (0) | 33/35 (94.3%) | 55/60 (91.7%) | 146/153 (95.4%) | 43/99 (43.4%) | 254/254 (fold 254/254) (`1`) | 2/4 (`7`) | 24.3 min (`1456.4` s) | **18.28** (`3`) |
| `claude_agent_28e0347` | 47 (1) | 32/35 (91.4%) | 46/57 (80.7%) | 136/141 (96.5%) | 47/96 (49.0%) | 189/189 (fold 189/189) (`0`) | 4/4 (`0`) | 7.5 min (`449.6` s) | **17.00** (`1`) |

## Switzerland Only (`n = 3` BAFU/WSL Synthesis Excerpts)

| Arm (`commit 28e0347`) | Segs (Spur.) | Recall | Valid Edges | `T1–T5` | Ref Tax Match | Exact Quotes (FB) | Gate (Repairs) | Runtime | Blind `/20` (1st) |
|---|---:|---|---|---|---|---|---|---:|---|
| `qwen_staged_28e0347` | 34 (0) | 7/8 (87.5%) | 27/33 (81.8%) | 84/102 (82.4%) | 9/21 (42.9%) | 62/63 (fold 63/63) (`10`) | 3/3 (`2`) | 19.2 min (`1150.3` s) | **11.77** (`0`) |
| `claude_staged_28e0347` | 37 (0) | 8/8 (100.0%) | 34/35 (97.1%) | 107/111 (96.4%) | 12/24 (50.0%) | 102/102 (fold 102/102) (`0`) | 3/3 (`5`) | 13.4 min (`805.7` s) | **15.67** (`0`) |
| `claude_agent_28e0347` | 19 (0) | 8/8 (100.0%) | 21/22 (95.5%) | 57/57 (100.0%) | 12/24 (50.0%) | 48/48 (fold 48/48) (`0`) | 3/3 (`0`) | 3.3 min (`198.3` s) | **19.23** (`3`) |

## Per-Event Head-to-Head Blind Scores (`/20`) & Valid Causal Edges

| Event | Ctry | Qwen Staged (`/20`, Edges) | Claude Staged (`/20`, Edges) | Claude CLI Agent (`/20`, Edges) | Blind Winner |
|---|---|---|---|---|---|
| Seigesbach | AT | 13.1 (11/13) | 17.1 (12/13) | 18.2 (14/15) | `claude_agent_28e0347` |
| Schallerbach | AT | 13.6 (14/16) | 18.6 (16/17) | 17.6 (16/17) | `claude_staged_28e0347` |
| Schnannerbach | AT | 13.3 (7/10) | 17.0 (8/8) | 18.0 (9/11) | `claude_agent_28e0347` |
| Firschnitzbach | AT | 15.2 (9/10) | 19.1 (10/10) | 16.3 (9/12) | `claude_staged_28e0347` |
| Maierhofgraben | AT | 12.4 (6/11) | 18.3 (17/20) | 15.9 (7/13) | `claude_staged_28e0347` |
| Glyssibach | CH | 12.7 (9/11) | 16.1 (17/17) | 19.5 (7/7) | `claude_agent_28e0347` |
| Rotlauibach | CH | 11.2 (11/14) | 15.4 (12/13) | 19.1 (9/10) | `claude_agent_28e0347` |
| Trachtbach | CH | 11.4 (7/8) | 15.5 (5/5) | 19.1 (5/5) | `claude_agent_28e0347` |

## Unlinked Starting Stages, Edge Density, & Worked-Example Check (`commit 28e0347`, All 8 Events)

- `qwen_staged_28e0347`: **10** unlinked starts (`6` AT, `4` CH); mean blind causality score **`2.29/4`** (`2.44` AT, `2.03` CH).
- `claude_staged_28e0347`: **23** unlinked starts (`10` AT, `13` CH); mean blind causality score **`3.03/4`** (`3.30` AT, `2.57` CH).
- `claude_agent_28e0347`: **10** unlinked starts (`7` AT, `3` CH); mean blind causality score **`3.26/4`** (`2.94` AT, `3.80` CH).
- **Staged prompt worked-example check (`segment_agent.py:63-75`):** Automated string matching across all `24` commit-`28e0347` candidate runs confirmed **0** occurrences of any of the five *Schnannerbach* worked-example sentences (`0/24` runs); excluding *Schnannerbach* yields the four-event Austrian sensitivity gain (`13.58 → 18.28/20`, `+4.70/20`, `40/50 → 55/60` valid edges).
