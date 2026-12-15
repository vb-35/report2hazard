# Component 1 Source-Grounded Audit, Taxonomy Breakdown, and Translation Ablation Archive

## Evaluation Protocol & Matching Conventions
- **Blinded audit procedure:** Candidate outputs from three translation arms (`direct_glossary`, `direct_raw`, `pre_translate`) per event were shuffled into anonymised packets (`prepare_blind_eval.py`; note that automated gate status and correction counts were present in Dec 14 packets, whereas Dec 15 commit-`28e0347` co-shuffled 3-arm packets stripped all gate/repair/model/route metadata) and evaluated by an independent non-Qwen/non-Claude internal LLM-assisted evaluator (`gemini-4-neon`; author-verified) under a five-axis 4-point rubric (`completeness`, `causality`, `factual_support`, `terminology_clarity`, `taxonomy_rules`), cross-verified against the German source PDFs and a pre-existing 80-stage research-group reference compilation (`47/80` PDF-evidenced: `39/50` AT, `8/30` CH). See `blind_scoring_rubric_and_provenance.md` for full operational rules.
- **Document-level non-spurious criterion (`0/86` spurious):** A candidate stage is judged non-spurious when grounded in evidence present in the supplied PDF; on regional multi-catchment Swiss synthesis excerpts (e.g., *Trachtbach*), document-supported regional stages outside the target catchment pass the document-level check while target-event recall (`0/1` on *Trachtbach*) captures scope mismatch.
- **Reference taxonomy agreement (`69/126` = `54.8%`):** Computed via case-folded, whitespace-stripped normalised label agreement using the first mapped candidate stage when a single reference stage mapped to multiple candidate stages (`13` multi-stage mappings).
- **Corpus page accounting:** `109` processed page instances across `100` unique printed pages (`10` PDF files grouped into `8` inputs: `107` core report pages + `2` one-page supplemental context excerpts on *Schnannerbach* [IAN 109 Band 1 p. 44, 2005] and *Maierhofgraben* [IAN 192 p. 50, 2018]; `91` unique Austrian pages + `9` unique Swiss pages across `18` instances).

## Complete Three-Axis Taxonomy Distribution (n = 86 `direct_glossary` stages)
### Generalized Category
- `Material Mobilization`: **17** (19.8%)
- `Alteration of channel dynamics`: **13** (15.1%)
- `Impact on permanent or temporary infrastructure`: **12** (14.0%)
- `Changes in geomorphology`: **11** (12.8%)
- `Triggering Event`: **9** (10.5%)
- `Negative Impact on permanent or temporary infrastructure`: **9** (10.5%)
- `Sediment Surge`: **8** (9.3%)
- `Unstable pre-event conditions`: **4** (4.7%)
- `Post-event redistribution`: **2** (2.3%)
- `Positive Impact on permanent or temporary infrastructure`: **1** (1.2%)

### Interaction Type
- `Process-process`: **32** (37.2%)
- `Process-structure`: **31** (36.0%)
- `Process-topography`: **20** (23.3%)
- `Feedback`: **3** (3.5%)

### Sediment Transport Phase
- `Erosion`: **23** (26.7%)
- `not applicable`: **20** (23.3%)
- `Deposition`: **18** (20.9%)
- `Transportation`: **14** (16.3%)
- `Dysconnectivity`: **11** (12.8%)
