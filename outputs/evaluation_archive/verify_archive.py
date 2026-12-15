#!/usr/bin/env python3
"""Portable, stdlib-only verification script for the Report2Hazard evaluation archive.
Reads ONLY files in Path(__file__).parent (zero hardcoded paths, zero external dependencies)
and asserts manuscript totals, country splits (AT/CH), Table 1-2 & Table S2 metrics,
sensitivity checks, unlinked starting stages, wins, and pairwise Jaccard stability statistics.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def r2(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def set_jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def multiset_jaccard(c1: dict[str, int], c2: dict[str, int]) -> float:
    keys = set(c1) | set(c2)
    inter = sum(min(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    union = sum(max(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    return inter / union if union else 1.0


def main() -> None:
    # 1. Reference eligibility (47/80)
    ref = read_csv("reference_47_eligibility_ledger.csv")
    assert len(ref) == 80
    ev_all = sum(1 for r in ref if r["evidenced_in_pdf"] == "yes")
    ev_at = sum(1 for r in ref if r["country"] == "AT" and r["evidenced_in_pdf"] == "yes")
    ev_ch = sum(1 for r in ref if r["country"] == "CH" and r["evidenced_in_pdf"] == "yes")
    assert (ev_all, ev_at, ev_ch) == (47, 39, 8)
    print(f"[OK] Reference eligibility: {ev_all}/80 evidenced ({ev_at}/50 AT, {ev_ch}/30 CH)")

    # 2. Dec 14 translation ablation (24 runs) + 3-event batch-density control (9 rows)
    abl = read_csv("translation_ablation_dec14_ledger.csv")
    assert len(abl) == 24
    by_arm = {}
    for arm in ("pre_translate", "direct_raw", "direct_glossary"):
        sub = [r for r in abl if r["arm"] == arm]
        at_s = [r for r in sub if r["country"] == "AT"]
        ch_s = [r for r in sub if r["country"] == "CH"]
        by_arm[arm] = {
            "tok": sum(int(r["total_tokens"]) for r in sub),
            "wall": round(sum(float(r["wall_seconds"]) for r in sub), 1),
            "calls": sum(int(r["llm_calls"]) for r in sub),
            "fb": sum(int(r["citation_fallbacks"]) for r in sub),
            "segs": sum(int(r["segments"]) for r in sub),
            "spur": sum(int(r["spurious_segments"]) for r in sub),
            "rec": sum(int(r["ref_covered"]) for r in sub),
            "rec_at": sum(int(r["ref_covered"]) for r in at_s),
            "rec_ch": sum(int(r["ref_covered"]) for r in ch_s),
            "ev": sum(int(r["causal_valid"]) for r in sub),
            "et": sum(int(r["causal_total"]) for r in sub),
            "ev_at": sum(int(r["causal_valid"]) for r in at_s),
            "et_at": sum(int(r["causal_total"]) for r in at_s),
            "ev_ch": sum(int(r["causal_valid"]) for r in ch_s),
            "et_ch": sum(int(r["causal_total"]) for r in ch_s),
            "t_ok": sum(int(r["t1_t5_ok"]) for r in sub),
            "t_mx": sum(int(r["t1_t5_max"]) for r in sub),
            "rt_ok": sum(int(r["ref_tax_ok"]) for r in sub),
            "rt_mx": sum(int(r["ref_tax_max"]) for r in sub),
            "qe": sum(int(r["exact_quotes"]) for r in sub),
            "qf": sum(int(r["casefold_quotes"]) for r in sub),
            "qt": sum(int(r["total_quotes"]) for r in sub),
            "qe_at": sum(int(r["exact_quotes"]) for r in at_s),
            "qt_at": sum(int(r["total_quotes"]) for r in at_s),
            "qe_ch": sum(int(r["exact_quotes"]) for r in ch_s),
            "qt_ch": sum(int(r["total_quotes"]) for r in ch_s),
            "mean20": r2(sum(float(r["blind_total_20"]) for r in sub) / 8),
            "at20": r2(sum(float(r["blind_total_20"]) for r in at_s) / 5),
            "ch20": r2(sum(float(r["blind_total_20"]) for r in ch_s) / 3),
            "comp": r2(sum(float(r["score_completeness"]) for r in sub) / 8),
            "caus": r2(sum(float(r["score_causality"]) for r in sub) / 8),
            "caus_at": r2(sum(float(r["score_causality"]) for r in at_s) / 5),
            "caus_ch": r2(sum(float(r["score_causality"]) for r in ch_s) / 3),
            "fb_at": sum(int(r["citation_fallbacks"]) for r in at_s),
            "fb_ch": sum(int(r["citation_fallbacks"]) for r in ch_s),
            "pass_n": sum(1 for r in sub if r["status"] == "pass"),
            "rep": sum(int(r["correction_rounds"]) for r in sub),
            "starts": sum(int(r["starting_stages"]) for r in sub),
            "starts_at": sum(int(r["starting_stages"]) for r in at_s),
            "starts_ch": sum(int(r["starting_stages"]) for r in ch_s),
            "branch": sum(int(r["branching_stages"]) for r in sub),
        }
    pt, dr, dg = by_arm["pre_translate"], by_arm["direct_raw"], by_arm["direct_glossary"]
    tok_drop = (dg["tok"] - pt["tok"]) / pt["tok"] * 100
    wall_drop = (dg["wall"] - pt["wall"]) / pt["wall"] * 100
    fb_drop = (dg["fb"] - pt["fb"]) / pt["fb"] * 100
    assert abs(tok_drop - (-40.7)) < 0.1 and abs(wall_drop - (-33.2)) < 0.1 and abs(fb_drop - (-53.0)) < 0.1
    assert (dg["segs"], dg["spur"], dg["rec"], dg["rec_at"], dg["rec_ch"]) == (86, 0, 42, 36, 6)
    assert (dg["ev"], dg["et"], dg["ev_at"], dg["et_at"], dg["ev_ch"], dg["et_ch"]) == (68, 90, 41, 55, 27, 35)
    assert (dg["t_ok"], dg["t_mx"], dg["rt_ok"], dg["rt_mx"], dg["qe"], dg["qf"], dg["qt"]) == (224, 258, 69, 126, 277, 278, 278)
    assert (dg["fb_at"], dg["fb_ch"], dg["pass_n"], dg["rep"], dg["calls"], dr["calls"], pt["calls"]) == (13, 26, 7, 6, 96, 102, 174)
    assert (dg["mean20"], dg["at20"], dg["ch20"], dg["comp"], dg["caus"], dg["caus_at"], dg["caus_ch"]) == (13.99, 14.98, 12.33, 2.84, 2.49, 2.65, 2.23)
    assert (dg["starts"], dg["starts_at"], dg["starts_ch"], dg["branch"]) == (11, 7, 4, 18)
    assert (dr["starts"], dr["starts_at"], dr["starts_ch"], dr["qe"], dr["qf"], dr["qt"], dr["t_ok"], dr["t_mx"], dr["pass_n"]) == (10, 7, 3, 271, 272, 272, 213, 255, 8)
    assert (dr["rec_at"], dr["rec_ch"], dr["ev_at"], dr["et_at"], dr["ev_ch"], dr["et_ch"], dr["qe_at"], dr["qt_at"], dr["qe_ch"], dr["qt_ch"]) == (35, 7, 38, 50, 31, 33, 203, 204, 68, 68)
    assert (pt["starts"], pt["starts_at"], pt["starts_ch"], pt["qe"], pt["qf"], pt["qt"], pt["t_ok"], pt["t_mx"], pt["pass_n"]) == (12, 5, 7, 337, 337, 337, 250, 291, 8)
    assert (pt["rec_at"], pt["rec_ch"], pt["ev_at"], pt["et_at"], pt["ev_ch"], pt["et_ch"], pt["qe_at"], pt["qt_at"], pt["qe_ch"], pt["qt_ch"]) == (38, 7, 49, 60, 25, 33, 246, 246, 91, 91)
    assert (dg["qe_at"], dg["qt_at"], dg["qe_ch"], dg["qt_ch"]) == (207, 208, 70, 70)
    assert (dr["mean20"], dr["at20"], dr["ch20"], dr["spur"], dr["ev"], dr["et"], dr["comp"], dr["caus"]) == (14.04, 14.02, 14.07, 3, 69, 83, 2.96, 2.83)
    assert (pt["mean20"], pt["at20"], pt["ch20"], pt["spur"], pt["ev"], pt["et"], pt["comp"], pt["caus"]) == (14.55, 15.44, 13.07, 2, 74, 93, 3.38, 2.71)
    dg_pass = [r for r in abl if r["arm"] == "direct_glossary" and r["status"] == "pass"]
    assert (sum(int(r["causal_total"]) - int(r["causal_valid"]) for r in dg_pass), sum(int(r["causal_total"]) for r in dg_pass)) == (20, 80)
    print(f"[OK] Dec 14 translation ablation: tokens {tok_drop:.1f}%, wall {wall_drop:.1f}%, fb {fb_drop:.1f}%, dg={dg['segs']} segs (11 starts, 18 branching, 20/80 unsupported links on passing-run rows) / {dg['ev']}/{dg['et']} edges / all AT/CH splits & quotes verified")

    bc = read_csv("batch_density_control_dec14_ledger.csv")
    assert len(bc) == 9
    bc_comp = {
        arm: r2(sum(float(r["score_completeness"]) for r in bc if r["arm"] == arm) / 3)
        for arm in ("direct_glossary_12k", "direct_glossary_6k", "pre_translate")
    }
    assert bc_comp == {"direct_glossary_12k": 2.93, "direct_glossary_6k": 3.33, "pre_translate": 3.70}
    # Assert 6 identical-output cross-context rescoring differences (MAD = 1.16/20, max = 2.40)
    abl_idx = {(r["event"], r["arm"]): r for r in abl}
    bc_idx = {(r["event"], r["arm"]): r for r in bc}
    rescore_diffs = [
        abs(float(abl_idx[(ev, a1)]["blind_total_20"]) - float(bc_idx[(ev, a2)]["blind_total_20"]))
        for ev in ("Schnannerbach", "Maierhofgraben", "Schallerbach")
        for a1, a2 in (("direct_glossary", "direct_glossary_12k"), ("pre_translate", "pre_translate"))
    ]
    assert r2(sum(rescore_diffs) / len(rescore_diffs)) == 1.16 and r2(max(rescore_diffs)) == 2.40
    assert (
        int(abl_idx[("Maierhofgraben", "direct_glossary")]["causal_valid"]),
        int(abl_idx[("Maierhofgraben", "direct_glossary")]["causal_total"]),
        int(bc_idx[("Maierhofgraben", "direct_glossary_12k")]["causal_valid"]),
        int(bc_idx[("Maierhofgraben", "direct_glossary_12k")]["causal_total"]),
    ) == (6, 13, 11, 13)
    # Assert combined 3-event rescoring shift on the 7 passing direct_glossary runs: 20/80 -> 18/80
    ev_link_shifts = {
        ev: (
            int(abl_idx[(ev, "direct_glossary")]["causal_valid"]),
            int(bc_idx[(ev, "direct_glossary_12k")]["causal_valid"]),
            int(abl_idx[(ev, "direct_glossary")]["causal_total"]),
        )
        for ev in ("Schnannerbach", "Maierhofgraben", "Schallerbach")
    }
    assert ev_link_shifts == {
        "Schnannerbach": (7, 5, 8),
        "Maierhofgraben": (6, 11, 13),
        "Schallerbach": (11, 10, 13),
    }, ev_link_shifts
    rescored_unsupp = sum(
        (int(bc_idx[(r["event"], "direct_glossary_12k")]["causal_total"]) - int(bc_idx[(r["event"], "direct_glossary_12k")]["causal_valid"]))
        if r["event"] in ev_link_shifts
        else (int(r["causal_total"]) - int(r["causal_valid"]))
        for r in dg_pass
    )
    assert rescored_unsupp == 18, rescored_unsupp
    print(f"[OK] Dec 14 3-event batch control completeness: 12k={bc_comp['direct_glossary_12k']:.2f} -> 6k={bc_comp['direct_glossary_6k']:.2f} vs pre_translate={bc_comp['pre_translate']:.2f}; 6 identical-output rescore MAD=1.16/20 (max 2.40); combined passing-run unsupported links 20/80 -> 18/80")

    # 3. Commit-28e0347 Co-Shuffled 3-Arm Benchmark (24 runs; All-8, AT-5, AT-4 excl. Schnannerbach, CH-3)
    b3 = read_csv("benchmark_28e0347_3arm_blind_ledger.csv")
    assert len(b3) == 24
    def agg(arm: str, pred=lambda r: True):
        sub = [r for r in b3 if r["arm"] == arm and pred(r)]
        return {
            "segs": sum(int(r["segments"]) for r in sub),
            "starts": sum(int(r["starting_stages"]) for r in sub),
            "spur": sum(int(r["spurious_document_segments"]) for r in sub),
            "rec": sum(int(r["ref_covered"]) for r in sub),
            "cv": sum(int(r["causal_valid"]) for r in sub),
            "ct": sum(int(r["causal_total"]) for r in sub),
            "tok": sum(int(r["t1_t5_ok"]) for r in sub),
            "tmx": sum(int(r["t1_t5_max"]) for r in sub),
            "rt_ok": sum(int(r["ref_tax_ok"]) for r in sub),
            "rt_mx": sum(int(r["ref_tax_max"]) for r in sub),
            "qe": sum(int(r["exact_quotes"]) for r in sub),
            "qf": sum(int(r["casefold_quotes"]) for r in sub),
            "qt": sum(int(r["total_quotes"]) for r in sub),
            "fb": sum(int(r["citation_fallbacks"]) for r in sub),
            "rep": sum(int(r["repairs"]) for r in sub),
            "wins": sum(1 for r in sub if int(r["blind_rank"]) == 1),
            "wall": round(sum(float(r["wall_seconds"]) for r in sub), 1),
            "m20": r2(sum(float(r["blind_total_20"]) for r in sub) / len(sub)),
            "mcomp": r2(sum(float(r["score_completeness"]) for r in sub) / len(sub)),
            "mcaus": r2(sum(float(r["score_causality"]) for r in sub) / len(sub)),
            "hm": sum(int(r["hm_km_unit_errors"]) for r in sub),
            "blk": sum(1 for r in sub if r["status"] == "blocked"),
        }

    q_all, cs_all, ca_all = agg("qwen_staged_28e0347"), agg("claude_staged_28e0347"), agg("claude_agent_28e0347")
    assert (q_all["segs"], q_all["starts"], q_all["rec"], q_all["cv"], q_all["ct"], q_all["tok"], q_all["tmx"], q_all["rt_ok"], q_all["rt_mx"], q_all["qe"], q_all["qf"], q_all["qt"], q_all["fb"], q_all["wins"], q_all["hm"], q_all["m20"], q_all["mcomp"], q_all["mcaus"], q_all["blk"]) == (93, 10, 45, 74, 93, 225, 279, 72, 135, 256, 258, 258, 27, 0, 0, 12.86, 2.86, 2.29, 0)
    assert (cs_all["segs"], cs_all["starts"], cs_all["rec"], cs_all["cv"], cs_all["ct"], cs_all["tok"], cs_all["tmx"], cs_all["rt_ok"], cs_all["rt_mx"], cs_all["qe"], cs_all["qf"], cs_all["qt"], cs_all["fb"], cs_all["rep"], cs_all["wins"], cs_all["hm"], cs_all["m20"], cs_all["mcomp"], cs_all["mcaus"], cs_all["blk"]) == (98, 23, 45, 97, 103, 282, 294, 61, 135, 393, 393, 393, 1, 14, 3, 0, 17.14, 3.25, 3.03, 3)
    assert (ca_all["segs"], ca_all["starts"], ca_all["spur"], ca_all["rec"], ca_all["cv"], ca_all["ct"], ca_all["tok"], ca_all["tmx"], ca_all["rt_ok"], ca_all["rt_mx"], ca_all["qe"], ca_all["qf"], ca_all["qt"], ca_all["fb"], ca_all["wins"], ca_all["m20"], ca_all["mcomp"], ca_all["mcaus"], ca_all["blk"]) == (78, 10, 1, 44, 76, 90, 227, 234, 65, 132, 284, 284, 284, 0, 5, 17.96, 3.64, 3.26, 0)
    # Verify Claude Staged beat Qwen Staged on 8/8 events
    by_ev_arm = {(r["event"], r["arm"]): float(r["blind_total_20"]) for r in b3}
    events_8 = sorted({r["event"] for r in b3})
    assert sum(1 for ev in events_8 if by_ev_arm[(ev, "claude_staged_28e0347")] > by_ev_arm[(ev, "qwen_staged_28e0347")]) == 8
    assert abs((cs_all["wall"] - q_all["wall"]) / q_all["wall"] * 100 - (-34.3)) < 0.1
    assert abs(q_all["wall"] / ca_all["wall"] - 4.9) < 0.1 and abs(cs_all["wall"] / ca_all["wall"] - 3.2) < 0.1

    for ctry, exp in [
        ("AT", ((47, 60, 13.52, 6, 2.44, 38, 141, 177, 4, 0, 194, 195, 0), (63, 68, 18.02, 10, 3.30, 37, 175, 183, 9, 3, 291, 291, 3), (55, 68, 17.20, 7, 2.94, 36, 170, 177, 0, 0, 236, 236, 2))),
        ("CH", ((27, 33, 11.77, 4, 2.03, 7, 84, 102, 2, 0, 62, 63, 0), (34, 35, 15.67, 13, 2.57, 8, 107, 111, 5, 0, 102, 102, 0), (21, 22, 19.23, 3, 3.80, 8, 57, 57, 0, 0, 48, 48, 3))),
    ]:
        for arm, e in zip(("qwen_staged_28e0347", "claude_staged_28e0347", "claude_agent_28e0347"), exp):
            a = agg(arm, lambda r, c=ctry: r["country"] == c)
            assert (a["cv"], a["ct"], a["m20"], a["starts"], a["mcaus"], a["rec"], a["tok"], a["tmx"], a["rep"], a["blk"], a["qe"], a["qt"], a["wins"]) == e, (ctry, arm, a, e)
    assert sum(int(r["llm_calls"]) for r in b3 if r["arm"] == "claude_agent_28e0347") == 66

    q_at4 = agg("qwen_staged_28e0347", lambda r: r["country"] == "AT" and r["event"] != "Schnannerbach")
    cs_at4 = agg("claude_staged_28e0347", lambda r: r["country"] == "AT" and r["event"] != "Schnannerbach")
    ca_at4 = agg("claude_agent_28e0347", lambda r: r["country"] == "AT" and r["event"] != "Schnannerbach")
    assert (q_at4["cv"], q_at4["ct"], q_at4["m20"]) == (40, 50, 13.58)
    assert (cs_at4["cv"], cs_at4["ct"], cs_at4["m20"]) == (55, 60, 18.28)
    assert (ca_at4["cv"], ca_at4["ct"], ca_at4["m20"]) == (46, 57, 17.00)
    assert r2(cs_at4["m20"] - q_at4["m20"]) == 4.70
    # Uncued Austrian control events (Schallerbach & Maierhofgraben received only generic unit/terminology check)
    b3_idx = {(r["event"], r["arm"]): r for r in b3}
    for ev, q_exp, c_exp in [
        ("Schallerbach", (13.6, 14, 16), (18.6, 16, 17)),
        ("Maierhofgraben", (12.4, 6, 11), (18.3, 17, 20)),
    ]:
        qr, cr = b3_idx[(ev, "qwen_staged_28e0347")], b3_idx[(ev, "claude_staged_28e0347")]
        assert (float(qr["blind_total_20"]), int(qr["causal_valid"]), int(qr["causal_total"])) == q_exp
        assert (float(cr["blind_total_20"]), int(cr["causal_valid"]), int(cr["causal_total"])) == c_exp
    print(f"[OK] Commit-28e0347 3-arm benchmark verified (All-8 + AT/CH + starts 10/23/10 + uncued AT controls + AT-excl-Schnannerbach: 13.58 -> 18.28, +4.70/20)")

    # 4. Swiss anonymized CLI-agent control
    sw = read_csv("swiss_anon_agent_control.csv")
    assert len(sw) == 6
    sw_map = {(r["event"], r["condition"]): (int(r["target_catchment_segments"]), int(r["total_segments"]), r["pdf_opened_directly"]) for r in sw}
    assert sw_map[("Glyssibach", "named_folder")] == (5, 6, "no") and sw_map[("Glyssibach", "anonymized_folder")] == (4, 14, "no")
    assert sw_map[("Trachtbach", "named_folder")] == (4, 5, "attempted_failed") and sw_map[("Trachtbach", "anonymized_folder")] == (2, 12, "no")
    assert sw_map[("Rotlauibach", "named_folder")] == (4, 8, "no") and sw_map[("Rotlauibach", "anonymized_folder")] == (6, 8, "attempted_failed")
    print("[OK] Swiss anonymized CLI-agent control verified (incl. attempted_failed on Trachtbach named & Rotlauibach case_2)")

    # 5. Repeatability 9 runs + Jaccard recomputation
    rep = read_csv("repeatability_28e0347_9runs.csv")
    assert len(rep) == 9
    assert sum(int(r["segments"]) for r in rep) == 105
    assert sum(int(r["edges"]) for r in rep) == 108
    assert sum(int(r["exact_quotes"]) for r in rep) == 280 and sum(int(r["total_quotes"]) for r in rep) == 280
    assert sum(int(r["repairs"]) for r in rep) == 7
    assert sum(1 for r in rep if r["status"] == "pass") == 8
    assert abs(sum(float(r["wall_seconds"]) for r in rep) - 4266.1) < 0.2
    j_res = {}
    for ev, exp_q in (("Firschnitzbach", 50), ("Glyssibach", 73), ("Seigesbach", 157)):
        sub = [r for r in rep if r["event"] == ev]
        assert len({r["r0_seg_batch_prompt_tokens"] for r in sub}) == 1
        assert sum(int(r["exact_quotes"]) for r in sub) == exp_q and sum(int(r["total_quotes"]) for r in sub) == exp_q
        pages = [set(json.loads(r["cited_pages_json"])) for r in sub]
        cats = [json.loads(r["cat_counts_json"]) for r in sub]
        ints = [json.loads(r["int_counts_json"]) for r in sub]
        seds = [json.loads(r["sed_counts_json"]) for r in sub]
        j_res[ev] = (
            r2(sum(set_jaccard(a, b) for a, b in combinations(pages, 2)) / 3),
            r2(sum(multiset_jaccard(a, b) for a, b in combinations(cats, 2)) / 3),
            r2(sum(multiset_jaccard(a, b) for a, b in combinations(ints, 2)) / 3),
            r2(sum(multiset_jaccard(a, b) for a, b in combinations(seds, 2)) / 3),
        )
    assert j_res == {
        "Firschnitzbach": (0.52, 0.88, 0.83, 0.69),
        "Glyssibach": (0.90, 0.68, 0.80, 0.75),
        "Seigesbach": (0.82, 0.68, 0.69, 0.65),
    }
    print(f"[OK] Repeatability 9 runs verified: 105 segs, 108 edges, 280/280 quotes, Jaccards={j_res}")

    # 6. Spatial audit (80 segments / 67 features under uniform 3-condition rule) + Table 2 per-event summary
    sp = read_csv("spatial_audit_80_segments_67_features.csv")
    feats = [r for r in sp if r["part_id"] != "UNRESOLVED"]
    unres = [r for r in sp if r["part_id"] == "UNRESOLVED"]
    assert len(feats) == 67 and len(unres) == 16
    assert all(r["exported_part_label"].strip() for r in feats) and all(not r["exported_part_label"].strip() for r in unres)
    supp = [r for r in feats if r["audit_verdict"] == "source_supported"]
    errs = [r for r in feats if r["audit_verdict"] == "substantive_error"]
    ext_s = [r for r in supp if r["geometry_role"] == "event_extent"]
    loc_s = [r for r in supp if r["geometry_role"] == "location"]
    cls_c = Counter(r["primary_error_class"] for r in errs)
    unmech = [r for r in errs if r["mechanism_supported_in_pdf"] in ("no", "partial_contradicted")]
    seg_v = {}
    for r in sp:
        k = (r["event"], r["seg_id"])
        if r["audit_verdict"] == "justified_abstention":
            seg_v[k] = "justified_abstention"
        elif r["audit_verdict"] == "substantive_error":
            seg_v[k] = "substantive_error"
        else:
            seg_v.setdefault(k, "source_supported")
    scnt = Counter(seg_v.values())
    assert (len(supp), len(errs), len(ext_s), len(loc_s), len(unmech)) == (33, 34, 3, 30, 11)
    assert (sum(1 for r in supp if r["country"] == "AT"), sum(1 for r in supp if r["country"] == "CH")) == (27, 6)
    assert (sum(1 for r in errs if r["country"] == "AT"), sum(1 for r in errs if r["country"] == "CH")) == (24, 10)
    assert dict(cls_c) == {
        "overbroad_or_unsupported": 19,
        "stream_stationing_offset": 8,
        "metadata_confidence_contradiction": 5,
        "historical_bleed_through": 2,
    }
    assert dict(scnt) == {"source_supported": 32, "substantive_error": 32, "justified_abstention": 16}
    ny_supp = sorted(r["part_id"] for r in feats if r["mechanism_supported_in_pdf"] == "narrowed_yes" and r["audit_verdict"] == "source_supported")
    ny_err = sorted(r["part_id"] for r in feats if r["mechanism_supported_in_pdf"] == "narrowed_yes" and r["audit_verdict"] == "substantive_error")
    assert ny_supp == ["15a", "21a", "51a", "70a", "75a", "80a"], ny_supp
    assert ny_err == ["24a", "46a", "56a", "71a", "9a"], ny_err
    assert sorted(r["part_id"] for r in ext_s) == ["10a", "47a", "5a"]
    assert (sum(1 for r in unmech if r["country"] == "AT"), sum(1 for r in unmech if r["country"] == "CH")) == (6, 5)
    gtypes = Counter("Poly" if "Polygon" in r["geometry_type"] else r["geometry_type"] for r in feats)
    assert dict(gtypes) == {"Point": 22, "LineString": 20, "Poly": 25}, gtypes
    by_pid = {r["part_id"]: r for r in feats}
    assert by_pid["51a"]["audit_verdict"] == "source_supported" and by_pid["51a"]["location_confidence"] == "medium"
    assert by_pid["63a"]["audit_verdict"] == "substantive_error" and by_pid["63a"]["location_confidence"] == "high"
    assert all(r["primary_error_class"] == "overbroad_or_unsupported" for r in errs if r["country"] == "CH")
    # Assert eligibility-mechanism consistency: zero ineligible rows carry raw mechanism_supported_in_pdf == 'yes'
    ref_map = {r["seg_id"]: r["evidenced_in_pdf"] for r in ref}
    assert not [r["part_id"] for r in feats if ref_map[r["seg_id"]] == "no" and r["mechanism_supported_in_pdf"] == "yes"]
    xtab = Counter((ref_map[sid], verd) for (_, sid), verd in seg_v.items())
    assert dict(xtab) == {
        ("yes", "source_supported"): 27, ("yes", "substantive_error"): 20,
        ("no", "justified_abstention"): 16, ("no", "substantive_error"): 12, ("no", "source_supported"): 5,
    }, dict(xtab)
    # Accepting 63a sensitivity: 34/67 (50.7%) supported, 9/16 CH errors
    assert (len(supp) + 1, sum(1 for r in errs if r["country"] == "CH") - 1) == (34, 9)

    sev = read_csv("spatial_event_summary.csv")
    assert len(sev) == 8
    # Re-derive EVERY per-event Table 2 row directly from spatial_audit_80_segments_67_features.csv
    bnd_rank = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
    for row in sev:
        ev = row["event"]
        ev_rows = [r for r in sp if r["event"] == ev]
        ev_feats = [r for r in ev_rows if r["part_id"] != "UNRESOLVED"]
        by_seg: dict[str, list[dict[str, str]]] = {}
        for r in ev_rows:
            by_seg.setdefault(r["seg_id"], []).append(r)
        assert len(by_seg) == int(row["segments_total"]), ev
        s_supp = s_err = s_unr = s_ext = s_loc = 0
        bnd_c = Counter()
        for sid, srows in by_seg.items():
            if any(r["audit_verdict"] == "justified_abstention" for r in srows):
                s_unr += 1
                continue
            if any(r["audit_verdict"] == "substantive_error" for r in srows):
                s_err += 1
            else:
                s_supp += 1
            if any(r["geometry_role"] == "event_extent" for r in srows):
                s_ext += 1
            else:
                s_loc += 1
            best_b = max((r["boundary_confidence"] for r in srows), key=lambda x: bnd_rank[x])
            bnd_c[best_b] += 1
        assert (s_supp, s_err, s_unr, s_ext, s_loc) == (
            int(row["seg_supported"]), int(row["seg_error"]), int(row["seg_unresolved"]),
            int(row["seg_event_extent"]), int(row["seg_location_only"]),
        ), (ev, s_supp, s_err, s_unr, s_ext, s_loc, row)
        assert (
            sum(1 for r in ev_feats if r["audit_verdict"] == "source_supported"),
            sum(1 for r in ev_feats if r["audit_verdict"] == "substantive_error"),
            len(ev_feats),
            sum(int(r["is_hypothesis"]) for r in ev_feats),
            bnd_c["unknown"], bnd_c["low"], bnd_c["medium"], bnd_c["high"],
        ) == (
            int(row["feat_supported"]), int(row["feat_error"]), int(row["feat_total"]),
            int(row["feat_hypotheses"]),
            int(row["bnd_unknown"]), int(row["bnd_low"]), int(row["bnd_medium"]), int(row["bnd_high"]),
        ), (ev, bnd_c, row)
    assert sum(int(r["seg_supported"]) for r in sev) == 32
    assert sum(int(r["seg_error"]) for r in sev) == 32
    assert sum(int(r["seg_unresolved"]) for r in sev) == 16
    assert sum(int(r["feat_supported"]) for r in sev) == 33
    assert sum(int(r["feat_error"]) for r in sev) == 34
    assert sum(int(r["feat_hypotheses"]) for r in sev) == 29
    assert (sum(int(r["bnd_unknown"]) for r in sev), sum(int(r["bnd_low"]) for r in sev), sum(int(r["bnd_medium"]) for r in sev), sum(int(r["bnd_high"]) for r in sev)) == (55, 8, 1, 0)
    assert (sum(int(r["auto_review_flags"]) for r in sev if r["country"] == "AT"), sum(int(r["auto_review_flags"]) for r in sev if r["country"] == "CH")) == (11, 0)
    # Assert individual per-event flags and timestamp-derived runtimes (from Oct 20 results_summary.json)
    exp_ev_meta = {
        "Seigesbach": (1, 34.82), "Schallerbach": (5, 55.48), "Schnannerbach": (1, 28.67),
        "Firschnitzbach": (2, 56.76), "Maierhofgraben": (2, 39.80),
        "Glyssibach": (0, 15.08), "Rotlauibach": (0, 26.80), "Trachtbach": (0, 13.48),
    }
    assert {r["event"]: (int(r["auto_review_flags"]), float(r["wall_minutes"])) for r in sev} == exp_ev_meta
    assert r2(sum(float(r["wall_minutes"]) for r in sev)) == 270.89
    print("[OK] Spatial audit & all 8 Table 2 rows verified (segment/feature/boundary reconstructed; per-event flags & timestamp-derived runtimes asserted): 33/67 (49.3%) supported (63a sens. 34/67), 0 ineligible raw-'yes', 16/16 abstention precision (16/33 recall), 11 AT / 0 CH flags, 270.89 min")

    # 7. Oct 15 -> Oct 20 24-issue tracker (incl. AT/CH splits)
    tr = read_csv("oct15_to_oct20_24_issues_tracker.csv")
    assert len(tr) == 24
    tc = Counter(r["oct20_status"] for r in tr)
    tc_at = Counter(r["oct20_status"] for r in tr if r["country"] == "AT")
    tc_ch = Counter(r["oct20_status"] for r in tr if r["country"] == "CH")
    assert dict(tc) == {"resolved": 11, "partially_resolved": 11, "persisted": 2}
    assert dict(tc_at) == {"resolved": 6, "partially_resolved": 8, "persisted": 1}
    assert dict(tc_ch) == {"resolved": 5, "partially_resolved": 3, "persisted": 1}
    print("[OK] Oct 15 -> Oct 20 24-issue tracker verified: 11 resolved (6 AT/5 CH), 11 partially_resolved (8 AT/3 CH), 2 persisted (1 AT/1 CH)")
    print("\nALL ARCHIVE VERIFICATIONS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
