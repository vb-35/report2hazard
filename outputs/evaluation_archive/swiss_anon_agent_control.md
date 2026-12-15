# Named vs. Anonymized Swiss CLI-Agent Scoping Control (Commit `28e0347`)

**Design:** Evaluates whether removing catchment identifiers from input directory paths and structural document/chunk IDs alters the single-session `claude-opus-5-5` CLI agent's target-catchment focus on overlapping 5–7 page Swiss BAFU/WSL national synthesis excerpts. In the anonymized arm (`case_1` = *Glyssibach*, `case_2` = *Rotlauibach*, `case_3` = *Trachtbach*), only `report.pdf` was placed in a clean directory (no catchment name in file paths or structural `doc_id`/`chunk_id` identifiers; `segments_input.tsv` physically absent; initial UNIL attempt hit a quota limit and completed via authorized OAW failover 2–3 s later).

**Key finding:** Removing directory and structural catchment identifiers reduced literal target-name coverage in two of three Swiss excerpts—*Glyssibach* (`6 → 14` stages; `5/6 → 4/14` mentioning *Glyssibach*) and *Trachtbach* (`5 → 12` stages; `4/5 → 2/12` mentioning *Trachtbach*) reverted to pan-Swiss regional syntheses covering unrelated rivers—consistent with source scoping contributing to their focus. Conversely, *Rotlauibach* stayed focused (`8` stages, `4/8 → 6/8` explicit *Rotlaui*/*Rotlauibach*) via its dedicated *Rotlaui* case page (`p. 197`). Because the host lacked PDF extraction/rendering utilities (`pdftoppm`, `pdftotext`, `fitz`; `Read` PDF access also failed), no PDF pages were obtained across any run (`Trachtbach` named and `Rotlauibach` anonymized `case_2` both recorded `attempted_failed`; all runs relied on `source.json`).

| Event | Condition | `doc_id` | `segments_input.tsv` | Segs | Target-Mentions | Edges | Exact Quotes | Direct PDF Open |
|---|---|---|---|---:|---:|---:|---|---|
| Glyssibach | named_folder | `glyssibach` | yes_unread | 6 | 5/6 | 7 | 19/19 | no |
| Glyssibach | anonymized_folder | `case_1` | no | 14 | 4/14 | 20 | 46/46 | no |
| Rotlauibach | named_folder | `rotlauibach` | yes_unread | 8 | 4/8 | 10 | 17/17 | no |
| Rotlauibach | anonymized_folder | `case_2` | no | 8 | 6/8 | 8 | 17/17 | attempted_failed |
| Trachtbach | named_folder | `trachtbach` | yes_unread | 5 | 4/5 | 5 | 12/12 | attempted_failed |
| Trachtbach | anonymized_folder | `case_3` | no | 12 | 2/12 | 14 | 34/34 | no |
