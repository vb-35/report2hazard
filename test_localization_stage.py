"""Offline tests for localization: spatial packages, text/visual evidence, templates and delivery."""
import json
import shutil
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from segment_mapping.runctx import Run, parse_segment_table, write_json

CRS = "EPSG:31254"
SEGMENTS = (
    "Segment\tEvent\tProcess\tGeneralized Category\tInteraction Type\tSediment Transport Phase\n"
    "1\tTestbach\tHeavy rain\tTriggering event\tProcess-topography\tDysconnectivity\n"
)
PIPE_PAGES = [
    "IAN Test Seite 10 Das Einzugsgebiet des Testbaches umfasst 2,5 km². Der Testbach mündet in den Hauptfluss.",
    "IAN Test Seite 11 Der Murgang erreichte die Testbrücke bei hm 4 und zerstörte das Gelän- der.",
    "IAN Test Seite 12 Im Mittellauf zwischen hm 2 und hm 12 kam es zu Erosion. Abbildung 3: Luftbild",
]


def make_package(root: Path) -> Path:
    """Synthetic spatial package: catchment, main stream into a receiving river, bridge, buildings, DEM."""
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import LineString, Polygon, box

    root.mkdir(parents=True, exist_ok=True)
    xs = np.arange(0, 2000, 10) + 5
    ys = np.arange(2000, 0, -10) - 5
    X, Y = np.meshgrid(xs, ys)
    z = (1000 + 0.2 * Y + 0.15 * np.abs(X - 1000) + 0.02 * X).astype("float32")
    with rasterio.open(root / "dem.tif", "w", driver="GTiff", width=200, height=200, count=1, dtype="float32", crs=CRS,
                       transform=from_origin(0, 2000, 10, 10)) as ds:
        ds.write(z, 1)
    gpd.GeoDataFrame({"NAME": ["Testbach"], "CODE": ["T-1"]},
                     geometry=[Polygon([(600, 100), (1400, 100), (1400, 1950), (600, 1950)])], crs=CRS).to_file(root / "catchment.gpkg")
    gpd.GeoDataFrame({"NAME": ["Testbach", "Hauptfluss"], "CODE": ["T-1", "H"]},
                     geometry=[LineString([(1000, 1900), (1000, 100)]), LineString([(300, 100), (1900, 100)])], crs=CRS).to_file(root / "streams.gpkg")
    gpd.GeoDataFrame({"NAME": ["Testbrücke"]}, geometry=[LineString([(990, 500), (1010, 500)])], crs=CRS).to_file(root / "bridges.gpkg")
    gpd.GeoDataFrame({"name": ["", ""]}, geometry=[box(1100, 150, 1120, 170), box(1300, 400, 1315, 415)], crs=CRS).to_file(root / "buildings.gpkg")
    pkg = {"name": "synthetic", "crs": CRS,
           "layers": [{"name": "catchments", "path": "catchment.gpkg", "role": "catchment", "name_field": "NAME", "id_field": "CODE"},
                      {"name": "streams", "path": "streams.gpkg", "role": "streams", "name_field": "NAME", "id_field": "CODE"},
                      {"name": "bridges", "path": "bridges.gpkg", "role": "bridges", "name_field": "NAME"},
                      {"name": "buildings", "path": "buildings.gpkg", "role": "buildings"}],
           "rasters": [{"name": "dem", "path": "dem.tif", "role": "dem"}],
           "sources": [{"name": "streams", "provider": "synthetic", "licence": "test"}]}
    (root / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
    return root / "package.json"


def make_pipeline_run(root: Path) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    chunks = [{"chunk_id": f"doc-page-{i + 1:04d}", "file": "report.pdf", "page": i + 1, "text": t, "translated_text": t}
              for i, t in enumerate(PIPE_PAGES)]
    write_json(run / "translated.json", {"chunks": chunks})
    rows = [dict(segment=1, event="Testbach", process="Heavy rain over the catchment", generalized_category="Triggering Event",
                 interaction_type="Process-topography", sediment_transport_phase="not applicable"),
            dict(segment=2, event="Testbach", process="Erosion in the middle course between hm 2 and hm 12",
                 generalized_category="Material Mobilization", interaction_type="Process-topography", sediment_transport_phase="Erosion"),
            dict(segment=3, event="Testbach", process="Debris flow damaged the Testbrücke",
                 generalized_category="Impact on permanent or temporary infrastructure", interaction_type="Process-structure",
                 sediment_transport_phase="Transportation")]
    write_json(run / "final_rows.json", {"rows": rows, "status": "approved"})
    ev = {1: (1, "Das Einzugsgebiet des Testbaches umfasst 2,5 km²."), 2: (3, "Im Mittellauf zwischen hm 2 und hm 12 kam es zu Erosion."),
          3: (2, "Der Murgang erreichte die Testbrücke bei hm 4")}
    write_json(run / "segments.json", {"segments": [{"segment": k, "evidence": [{"chunk_id": f"doc-page-{p:04d}", "quote": q}]}
                                                    for k, (p, q) in ev.items()]})
    write_json(run / "manifest.json", {"status": "approved", "inputs": [{"path": str(root / "report.pdf")}], "doc_id": "test"})
    return run


class FakeModel:
    timing_path = None

    def __init__(self, links=None):
        self.calls = []
        self.requests = []
        self.links = links or {}

    def complete_json(self, *, system_prompt, user_payload, validate, response_schema=None, **kw):
        name = response_schema["name"]
        self.calls.append(name)
        self.requests.append(dict(name=name, prompt=system_prompt, payload=user_payload, images=kw.get("images", [])))
        if name == "localization_evidence":
            ans = {"links": [{"segment": s["segment"], "passages": list(self.links.get(s["segment"], []))}
                             for s in user_payload["segments"]]}
        elif name == "localization_frame":
            cands = user_payload["candidates"]
            pick = lambda kind, nm: next(c["id"] for c in cands if c["kind"] == kind and c["name"] == nm)
            self.bridge = pick("bridges", "Testbrücke")
            ans = {"main_stream": pick("streams", "Testbach"), "catchment": pick("catchment", "Testbach"),
                   "receiving_river": pick("streams", "Hauptfluss"),
                   "named_features": [{"report_name": "Testbrücke", "candidate": self.bridge, "certainty": "named", "basis": "same name", "page": 2}],
                   "chainage_anchors": [{"value": 0, "point": "mouth", "page": None, "quote": ""}],
                   "report_numbers": {"catchment_area_km2": 2.5, "main_stream_length_km": None}, "notes": ""}
        elif name == "segment_placement":
            seg = int(user_payload["segment"]["segment"])
            ev = user_payload["segment"]["evidence"][0]
            arg_keys = response_schema["schema"]["properties"]["parts"]["items"]["properties"]["args"]["properties"]
            args = {k: None for k in arg_keys}
            base = dict(label=f"part {seg}", parameter={"value": None, "basis": "none", "justification": "", "report_area_ha": None},
                        is_hypo=0, confidence="medium", evidence_type="text", quotes=[{"page": ev["page"], "text": ev["quote"]}],
                        rep_value="", reasoning="r", uncertainty="u", alternatives="none identified", reason_is_hypo="h", reason_confidence="c")
            if seg == 1:
                part = dict(base, method="catchment", confidence="high", args=dict(args, candidate="catch"))
            elif seg == 2:
                part = dict(base, method="reach_corridor", alternatives="narrower bed-only band",
                            args=dict(args, from_point="hm:2", to_point="hm:12", max_dist_m=60),
                            parameter={"value": 4, "basis": "assumption", "justification": "no width stated", "report_area_ha": None})
            else:
                part = dict(base, method="feature", confidence="high", args=dict(args, candidate=self.bridge),
                            parameter={"value": 7, "basis": "data_measurement", "justification": "deck width", "report_area_ha": None})
            part.update(geometry_role="event_extent", event_confidence="medium",
                        location_confidence=part["confidence"], boundary_confidence="unknown")
            part["parameter"]["fit_report_area"] = False
            ans = {"segment": str(seg), "parts": [part], "localization_status": "located", "reason": "Supported by synthetic evidence",
                   "event_confidence": "medium", "location_confidence": part["confidence"], "boundary_confidence": "unknown",
                   "data_requests": []}
            if "visual_observations" in response_schema["schema"]["properties"]["parts"]["items"]["properties"]:
                part["visual_observations"] = []
                if kw.get("images"):
                    source = user_payload["image_sources"][0]
                    part["evidence_type"] = "mixed"
                    part["reasoning"] = f"Test observation from {source['source_id']}"
                    part["visual_observations"] = [{"source_id": source["source_id"],
                        "observation": "A red rectangle is visible.", "date_relevance": "unknown date",
                        "identification_method": "synthetic page; no geographic inference"}]
        else:
            ans = {"status": "pass", "summary": "ok", "issues": [], "source_notes": []}
        validate(ans)
        return ans


class LocalizationStageTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.pkg = make_package(self.tmp / "package")
        self.pipe = make_pipeline_run(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_package_text_and_facts(self):
        from segment_mapping.facts import Facts
        from segment_mapping.package import import_package
        from segment_mapping.report import import_text, pages_from_pipeline, resolve_quote

        run = Run(self.tmp / "toolkit")
        run.ensure_dirs()
        segs, header = parse_segment_table(SEGMENTS)
        run.config = dict(event="t", report="", crs="EPSG:4326", segments=segs, segment_header=header, rasters={}, printed_page_offset=None)
        run.save_config()
        import_package(run, self.pkg)
        run = Run(run.dir)
        self.assertEqual((run.crs, run.config["default_dem"]), (CRS, "dem"))
        self.assertIsNotNone(run.bbox())
        info = import_text(run, pages_from_pipeline(self.pipe))
        self.assertEqual((info["pages"], info["offset"]), (3, 9))
        self.assertTrue(resolve_quote(Run(run.dir), {"text": "zerstörte das Geländer"})["verified"])  # soft hyphen 'Gelän- der'
        f = Facts(Run(run.dir)).build()
        by = {(c["kind"], c["name"]): c for c in f["candidates"]}
        main, river = by[("streams", "Testbach")], by[("streams", "Hauptfluss")]
        self.assertEqual(main["facts"]["flows_into"], river["id"])
        self.assertIn(1, main["mention_pages"])  # genitive 'Testbaches' matched
        self.assertIn(2, by[("bridges", "Testbrücke")]["mention_pages"])

    def test_localize_stage_end_to_end(self):
        import geopandas as gpd

        from multi_hazard_pipeline.agents.localization_agent import localize_run

        model = FakeModel()
        res = localize_run(self.pipe, self.pkg, client=model, browser_check=False, log=lambda m: None)
        self.assertEqual(res["status"], "delivered", res.get("build"))
        self.assertEqual(model.calls, ["localization_evidence", "localization_frame"] + ["segment_placement"] * 3 + ["localization_review"])
        loc = self.pipe / "localization"
        g = gpd.read_file(loc / "outputs/segments.shp").set_index("part_id")
        self.assertEqual(list(g.index), ["1a", "2a", "3a"])
        self.assertEqual((g.loc["2a", "placement"], g.loc["2a", "is_hypo"], g.loc["2a", "confidence"]), ("modelled", 1, "low"))  # rule 5d
        self.assertEqual((g.loc["3a", "placement"], g.loc["3a", "confidence"]), ("approximate", "high"))
        manifest = json.loads((self.pipe / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["localization"]["status"], "delivered")
        self.assertIn("Text-only run", (loc / "outputs/data_report.md").read_text(encoding="utf-8"))

    def test_prepare_preserves_noncontiguous_pages_and_basemaps(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer
        from segment_mapping.report import resolve_quote

        page_map = {"1": 133, "2": 137, "3": 44}
        basemaps = [{"name": "Provided map", "url": "https://example.org/{z}/{x}/{y}.png", "attr": "Test"}]
        manifest = json.loads((self.pipe / "manifest.json").read_text(encoding="utf-8"))
        manifest["localization_input"] = {"printed_page_map": page_map, "basemaps": basemaps}
        write_json(self.pipe / "manifest.json", manifest)
        translated = json.loads((self.pipe / "translated.json").read_text(encoding="utf-8"))
        translated["chunks"][2].update(file="report_context.pdf", page=1)
        write_json(self.pipe / "translated.json", translated)

        localizer = Localizer(self.pipe, self.pkg, FakeModel(), log=lambda m: None)
        localizer.prepare()
        run = Run(self.pipe / "localization")
        self.assertEqual(run.config["printed_page_map"], page_map)
        self.assertEqual(run.config["basemaps"], basemaps)
        self.assertEqual([p["printed_page"] for p in run.pages()], [133, 137, 44])
        self.assertEqual((run.pages()[2]["file"], run.pages()[2]["file_page"]), ("report_context.pdf", 1))
        quote = resolve_quote(run, {"printed_page": 137, "text": "Der Murgang erreichte"})
        self.assertTrue(quote["verified"])
        self.assertEqual((quote["pdf_page"], quote["printed_page"]), (2, 137))
        captions = json.loads((run.raw / "report_captions.json").read_text(encoding="utf-8"))
        self.assertEqual(captions[0]["printed_page"], 44)
        self.assertIn("belongs to text page 2", localizer._verify_quote(3, "Der Murgang erreichte"))

    def test_linked_evidence_reaches_segment_calls_and_unverified_quotes_are_dropped(self):
        from multi_hazard_pipeline.agents.localization_agent import localize_run

        links = {"3": [{"page": 2, "quote": "zerstörte das Gelän- der", "kind": "place", "note": "bridge railing"},
                       {"page": 2, "quote": "eine erfundene Brücke bei km 99", "kind": "place", "note": "invented"}]}
        model = FakeModel(links)
        res = localize_run(self.pipe, self.pkg, client=model, browser_check=False, vision=False, log=lambda m: None)
        self.assertEqual(res["status"], "delivered", res.get("build"))
        linked = json.loads((self.pipe / "localization/llm/evidence_links.json").read_text(encoding="utf-8"))
        self.assertEqual([p["quote"] for p in linked["links"]["3"]], ["zerstörte das Gelän- der"])
        self.assertEqual(linked["dropped"][0]["error"], "quote not verified")
        seg3 = next(r for r in model.requests if r["name"] == "segment_placement" and r["payload"]["segment"]["segment"] == "3")
        self.assertIn("place: bridge railing", [e["note"] for e in seg3["payload"]["segment"]["evidence"]])

    def test_vision_localize_end_to_end(self):
        import csv
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_agent import localize_run

        figures = [Image.new("RGB", (320, 240), colour) for colour in ("red", "green", "blue", "yellow")]
        figures[0].save(self.tmp / "report.pdf", save_all=True, append_images=figures[1:])  # one distinct figure per page
        for figure in figures:
            figure.close()
        before = (self.pipe / "final_rows.json").read_bytes()
        model = FakeModel()
        res = localize_run(self.pipe, self.pkg, client=model, browser_check=False, log=lambda m: None)
        self.assertEqual(res["status"], "delivered", res.get("build"))
        self.assertEqual(model.calls, ["localization_evidence", "localization_frame"] + ["segment_placement"] * 3 + ["localization_review"] * 3)
        # Evidence pages and their neighbours only; reviews get just the pages the answer cites.
        self.assertEqual([len(r["images"]) for r in model.requests], [0, 3, 2, 3, 3, 1, 1, 1])
        placements = [r for r in model.requests if r["name"] == "segment_placement"]
        reviews = [r for r in model.requests if r["name"] == "localization_review"]
        self.assertEqual([r["payload"]["image_sources"][0]["file_page"] for r in placements], [1, 3, 2])
        self.assertEqual([[s["file_page"] for s in r["payload"]["image_sources"]] for r in reviews], [[1], [3], [2]])
        for placement, review in zip(placements, reviews):
            self.assertEqual(review["images"], placement["images"][:1])
        loc = self.pipe / "localization"
        inventory = json.loads((loc / "llm/image_inventory.json").read_text(encoding="utf-8"))
        self.assertIsNone(inventory["sources"][3]["page"])  # image-only page has no invented text-page mapping
        self.assertEqual(inventory["uninspected"], [])
        self.assertEqual(len(list((loc / "llm/images").glob("*.jpg"))), 4)
        with (loc / "outputs/segments_evidence.csv").open(encoding="utf-8-sig", newline="") as f:
            evidence = list(csv.DictReader(f))
        self.assertTrue(all(r["evidence_type"] == "mixed" for r in evidence))
        self.assertTrue(all("A red rectangle" in r["visual_observations_json"] for r in evidence))
        self.assertTrue(all(r["placement"] != "documented" for r in evidence))
        report = (loc / "outputs/data_report.md").read_text(encoding="utf-8")
        self.assertIn("vision-assisted", report)
        self.assertNotIn("Text-only run", report)
        self.assertIn("file page 3", report)
        self.assertIn("3 imported text-page records", report)
        self.assertNotIn("base64,", (loc / "llm/segment_2.json").read_text(encoding="utf-8"))
        self.assertEqual((self.pipe / "final_rows.json").read_bytes(), before)

    def test_explicit_text_only(self):
        from unittest.mock import patch
        from multi_hazard_pipeline.agents.localization_agent import localize_run

        model = FakeModel()
        with patch("multi_hazard_pipeline.agents.localization_vision.ReportImages", side_effect=AssertionError("must not render")):
            result = localize_run(self.pipe, self.pkg, client=model, vision=False, browser_check=False, log=lambda m: None)
        self.assertEqual(result["status"], "delivered", result.get("review_error"))
        self.assertFalse(any(r["images"] for r in model.requests))

    def test_rejects_unattached_visual_reference(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        class InvalidVisualModel(FakeModel):
            def complete_json(self, **kwargs):
                validate = kwargs.pop("validate")
                answer = super().complete_json(validate=lambda a: None, **kwargs)
                if kwargs["response_schema"]["name"] == "segment_placement":
                    answer["parts"][0]["visual_observations"] = [{"source_id": "image-9999", "observation": "invented",
                        "date_relevance": "unknown", "identification_method": "none"}]
                validate(answer)
                return answer

        localizer = Localizer(self.pipe, self.pkg, InvalidVisualModel(), log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        with self.assertRaisesRegex(ValueError, "was not attached"):
            localizer.segment_call(localizer.run.segments[0])

    def test_misquoted_anchor_gets_the_report_wording_then_is_dropped_on_the_last_attempt(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        class Misquoting(FakeModel):
            attempt, max_attempts = 1, 3

            def complete_json(self, **kwargs):
                validate = kwargs.pop("validate")
                answer = super().complete_json(validate=lambda a: None, **kwargs)
                if kwargs["response_schema"]["name"] == "localization_frame":
                    answer["chainage_anchors"].append({"value": 4, "point": self.bridge, "page": 2,
                                                       "quote": "erreichte die Testbrücke bei hm 4 und beschädigte das Gelinder"})
                    self.errors = []
                    for self.attempt in (1, 2, 3):
                        try:
                            validate(answer)
                            break
                        except ValueError as exc:
                            self.errors.append(str(exc))
                return answer

        model = Misquoting()
        localizer = Localizer(self.pipe, self.pkg, model, log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        self.assertEqual(len(model.errors), 2)
        self.assertIn("the closest report text (page 2) is: 'erreichte die Testbrücke bei hm 4 und zerstörte das Geländer.'",
                      model.errors[0])
        self.assertEqual([a["point"] for a in localizer.frame["chainage_anchors"]], ["mouth"])
        self.assertIn("Code adjustment: anchor hm 4", localizer.frame["notes"])

    def test_unapproved_run_is_refused(self):
        from multi_hazard_pipeline.agents.localization_agent import localize_run
        from multi_hazard_pipeline.errors import PipelineError

        write_json(self.pipe / "manifest.json", {"status": "awaiting_human_review", "inputs": []})
        with self.assertRaises(PipelineError):
            localize_run(self.pipe, self.pkg, client=FakeModel(), browser_check=False, log=lambda m: None)

    def test_classification_rules_raise_for_repair(self):
        from segment_mapping.templates import Compiler, TemplateError

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "A", "expr": {}, "layer": "s"},
                                {"id": "C1", "kind": "catchment", "name": "A", "expr": {}, "layer": "c"},
                                {"id": "P1", "kind": "names", "name": "X", "expr": {}, "geom_type": "Point", "layer": "n"},
                                {"id": "P2", "kind": "names", "name": "Y", "expr": {}, "geom_type": "Polygon", "layer": "n"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": []}, {"b": {"role": "buildings"}}, chainage=False)
        with self.assertRaises(TemplateError):  # proximity is not damage
            comp.compile_part("1", "1a", {"method": "buildings_near", "args": {"center": "P1", "radius_m": 50}, "is_hypo": 0, "confidence": "low"})
        with self.assertRaises(TemplateError):  # high needs a 'named' frame feature
            comp.compile_part("1", "1a", {"method": "feature", "args": {"candidate": "P2"}, "is_hypo": 0, "confidence": "high"})
        # an assumed width on a point feature is rule 5d: high/0 is overridden to low/1, not an error
        cp = comp.compile_part("1", "1a", {"method": "feature", "args": {"candidate": "P1"}, "is_hypo": 0, "confidence": "high",
                                           "parameter": {"value": 10, "basis": "assumption"}})
        self.assertEqual((cp["placement"], cp["is_hypo"], cp["confidence"], cp["rule_5d"]), ("modelled", 1, "low", True))
        with self.assertRaises(TemplateError):  # no stationing in the frame
            comp.point("hm:4")

    def test_feature_rejects_constraints_it_cannot_apply(self):
        from segment_mapping.templates import Compiler, TemplateError

        facts = {"candidates": [{"id": "R1", "kind": "roads", "name": "Road", "expr": {},
                                 "geom_type": "LineString", "layer": "roads"},
                                {"id": "K1", "kind": "road_km", "name": "km 11", "expr": {},
                                 "geom_type": "Point", "layer": "road_km"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1"}, {}, chainage=False)
        for constraint in ({"center": "K1"}, {"length_m": 100}):
            with self.subTest(constraint=constraint), self.assertRaisesRegex(TemplateError, "entire candidate"):
                comp.compile_part("8", "8b", {"method": "feature", "args": {"candidate": "R1", **constraint}})
        part = comp.compile_part("8", "8b", {"method": "road_stretch", "args": {
            "candidate": "R1", "center": "K1", "length_m": 100}})
        window = part['geometry']['buffer']['geom']['window']
        self.assertEqual(window, {"line": "R1", "center": {"representative_point": "K1"}, "length_m": 100.0})

    def test_agent_lowers_rule_bound_confidences_instead_of_rejecting(self):
        from segment_mapping.templates import Compiler

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "A", "expr": {}, "layer": "s"},
                                {"id": "C1", "kind": "catchment", "name": "A", "expr": {}, "layer": "c"},
                                {"id": "P1", "kind": "names", "name": "X", "expr": {}, "geom_type": "Point", "layer": "n"},
                                {"id": "P2", "kind": "names", "name": "Y", "expr": {}, "geom_type": "Polygon", "layer": "n"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": []}, {}, chainage=False)
        high = {"method": "feature", "args": {"candidate": "P2"}, "is_hypo": 0, "confidence": "high",
                "location_confidence": "high", "boundary_confidence": "medium", "geometry_role": "location",
                "reason_confidence": "named in the report"}
        cp = comp.compile_part("1", "1a", high, adjust=True)
        self.assertEqual((cp["confidence"], cp["location_confidence"], cp["boundary_confidence"]), ("medium", "medium", "unknown"))
        self.assertIn("Code adjustment: confidence lowered to medium", cp["reason_confidence"])
        # A corrected answer that echoes the stored note gets it once, not twice.
        again = comp.compile_part("1", "1a", dict(high, reason_confidence=cp["reason_confidence"]), adjust=True)
        self.assertEqual(again["reason_confidence"], cp["reason_confidence"])
        assumed = {"method": "feature", "args": {"candidate": "P1"}, "is_hypo": 0, "confidence": "medium",
                   "geometry_role": "event_extent", "boundary_confidence": "medium", "reason_confidence": "x",
                   "parameter": {"value": 10, "basis": "assumption"}}
        cp = comp.compile_part("1", "1a", assumed, adjust=True)
        self.assertEqual((cp["confidence"], cp["boundary_confidence"]), ("low", "low"))
        again = comp.compile_part("1", "1a", dict(assumed, reason_confidence=cp["reason_confidence"]), adjust=True)
        self.assertEqual(again["reason_confidence"], cp["reason_confidence"])
        self.assertEqual(cp["reason_confidence"].count("rule 5d: extent without basis"), 1)
        # A reason written for is_hypo 0 is replaced, not prefixed, so it cannot contradict the flag; echoes stay stable.
        cp = comp.compile_part("1", "1a", dict(assumed, reason_is_hypo="is_hypo 0 because the place is named"), adjust=True)
        self.assertTrue(cp["reason_is_hypo"].startswith("rule 5d: the report gives no extent for this part (parameter is an "
                                                        "assumption); is_hypo set to 1. Code adjustment: raised from is_hypo 0"))
        echo = comp.compile_part("1", "1a", dict(assumed, is_hypo=1, reason_is_hypo=cp["reason_is_hypo"]), adjust=True)
        self.assertEqual(echo["reason_is_hypo"], "rule 5d: the report gives no extent for this part (parameter is an "
                                                 "assumption); is_hypo set to 1.")
        kept = comp.compile_part("1", "1a", dict(assumed, is_hypo=1, reason_is_hypo="extent assumed"), adjust=True)
        self.assertTrue(kept["reason_is_hypo"].endswith("; extent assumed"))

    def test_area_fit_accepts_a_close_fit_and_rejects_a_far_one(self):
        from shapely.geometry import box
        from segment_mapping.build import evaluate_parameter
        from segment_mapping.geom import SpecError
        from segment_mapping.templates import FIT_ACCEPT_PCT

        class Steps:  # area in ha jumps in steps, so bisection cannot hit every target exactly
            def geom(self, expr, v=None):
                return box(0, 0, 100, 100 * (10 if v < 30 else 12))

        def fit(target, tol=FIT_ACCEPT_PCT):
            return evaluate_parameter(Steps(), {}, {"fit_area_ha": target, "bounds": [0, 60], "tolerance_pct": tol})[1]

        self.assertAlmostEqual(abs(fit(11)["error_pct"]), 9.091, places=2)  # 10 or 12 ha for 11 ha: accepted up to 25%
        with self.assertRaisesRegex(SpecError, "differs"):
            fit(11, tol=5)
        self.assertAlmostEqual(fit(14)["error_pct"], -14.286, places=2)  # above the reachable 12 ha but within 25%
        self.assertIn("closest fit differs", fit(14)["note"])
        with self.assertRaisesRegex(SpecError, "outside the range reachable"):
            fit(20)

    def test_stored_answers_match_the_built_parts(self):
        from multi_hazard_pipeline.agents.localization_agent import localize_run

        class Overconfident(FakeModel):
            def complete_json(self, **kwargs):
                validate = kwargs.pop("validate")
                answer = super().complete_json(validate=lambda a: None, **kwargs)
                if kwargs["response_schema"]["name"] == "segment_placement":
                    answer["event_confidence"] = "high"  # above every part's medium
                validate(answer)
                return answer

        res = localize_run(self.pipe, self.pkg, client=Overconfident(), vision=False, browser_check=False, log=lambda m: None)
        self.assertEqual(res["status"], "delivered", res.get("build"))
        llm = self.pipe / "localization/llm"
        seg1 = json.loads((llm / "segment_1.json").read_text(encoding="utf-8"))["answer"]
        self.assertEqual(seg1["event_confidence"], "medium")
        self.assertIn("Code adjustment: event_confidence lowered from high to medium", seg1["reason"])
        # Rule 5d (assumed band height) makes segment 2 low and a hypothesis: the stored answer says so too.
        part = json.loads((llm / "segment_2.json").read_text(encoding="utf-8"))["answer"]["parts"][0]
        self.assertEqual((part["confidence"], part["is_hypo"]), ("low", 1))
        self.assertTrue(part["reason_confidence"].startswith("rule 5d:"))

    def test_only_corrected_segments_are_reviewed_again(self):
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_agent import localize_run

        figures = [Image.new("RGB", (320, 240), colour) for colour in ("red", "green", "blue", "yellow")]
        figures[0].save(self.tmp / "report.pdf", save_all=True, append_images=figures[1:])  # one distinct figure per page
        for figure in figures:
            figure.close()

        class OneIssue(FakeModel):
            reviewed = []

            def complete_json(self, **kwargs):
                if kwargs["response_schema"]["name"] != "localization_review":
                    return super().complete_json(**kwargs)
                super().complete_json(**kwargs)
                sid = kwargs["user_payload"]["placement"]["segment"]
                self.reviewed.append(sid)
                if sid == "2" and self.reviewed.count("2") == 1:
                    return {"status": "revision_required", "summary": "fix", "source_notes": [], "issues": [{"segment": "2", "part_id": "2a",
                            "code": "quote_support", "message": "m", "suggested_action": "a"}]}
                return {"status": "pass", "summary": "ok", "issues": [], "source_notes": []}

        model = OneIssue()
        res = localize_run(self.pipe, self.pkg, client=model, browser_check=False, log=lambda m: None)
        self.assertEqual(res["status"], "delivered", res.get("build"))
        self.assertEqual(model.reviewed, ["1", "2", "3", "2"])
        self.assertEqual(res["review"]["status"], "pass")
        self.assertEqual(len(res["review"]["summary"].splitlines()), 3)
        # Resuming with unchanged placements reuses the saved reviews instead of calling the model again.
        again = OneIssue()
        again.reviewed = []
        res = localize_run(self.pipe, self.pkg, client=again, browser_check=False, log=lambda m: None, resume=True)
        self.assertEqual(again.reviewed, [])
        self.assertEqual(res["status"], "delivered", res.get("build"))
        self.assertEqual(res["review"]["status"], "pass")

    def test_compact_preflight_and_shared_payload_key_order(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer, _compact_preflight

        sample = {
            "ok": True,
            "errors": [],
            "warnings": ["dem: minor nodata gap"],
            "primary_dem": "dem",
            "layers": [{"name": "streams", "role": "streams", "count": 2}],
            "rasters": [{
                "name": "dem", "role": "dem", "actual_crs": CRS, "width": 200, "height": 200,
                "resolution": [10.0, 10.0], "coverage_fraction": 0.995, "gap_count": 50, "is_primary": True,
                "gaps": [{"kind": "nodata", "area_m2": 100.0, "bounds": [0, 0, 10, 10]} for _ in range(50)],
                "gaps_truncated": False, "method": "pixel footprint",
            }],
        }
        compact = _compact_preflight(sample)
        self.assertEqual(compact["warnings"], ["dem: minor nodata gap"])
        self.assertEqual(compact["primary_dem"], "dem")
        self.assertEqual(compact["layers"], sample["layers"])
        self.assertEqual(compact["rasters"], [{
            "name": "dem", "role": "dem", "actual_crs": CRS,
            "resolution": [10.0, 10.0], "coverage_fraction": 0.995, "gap_count": 50, "is_primary": True,
        }])
        self.assertNotIn("gaps", compact["rasters"][0])
        self.assertIn("gaps", sample["rasters"][0])  # original preflight untouched

        model = FakeModel()
        localizer = Localizer(self.pipe, self.pkg, model, vision=False, log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        localizer.segment_call(localizer.run.segments[0])
        seg_req = next(r for r in model.requests if r["name"] == "segment_placement")
        keys = list(seg_req["payload"].keys())
        self.assertEqual(keys[:6], ["frame", "candidates", "methods", "point_tokens", "spatial_preflight", "acquisition_providers"])
        self.assertNotIn("gaps", seg_req["payload"]["spatial_preflight"]["rasters"][0])

    def test_static_schemas_property_order_and_alternatives_constraint(self):
        from jsonschema import Draft202012Validator, ValidationError
        from multi_hazard_pipeline.agents.localization_agent import review_schema, segment_schema

        s1 = segment_schema("1", ["S1", "C1"], ["catchment", "reach_corridor"], visual=False, allow_data_requests=True)
        s2 = segment_schema("2", ["S1", "C1"], ["catchment", "reach_corridor"], visual=False, allow_data_requests=True)
        self.assertEqual(s1, s2)
        props = list(s1["schema"]["properties"].keys())
        self.assertEqual(
            props,
            ["segment", "localization_status", "reason", "event_confidence", "location_confidence",
             "boundary_confidence", "parts", "data_requests"],
        )
        self.assertEqual(s1["schema"]["required"], props)
        self.assertEqual(s1["schema"]["properties"]["segment"], {"type": "string"})
        self.assertEqual(s1["schema"]["properties"]["parts"]["items"]["properties"]["alternatives"]["minLength"], 1)
        self.assertEqual(s1["schema"]["properties"]["data_requests"]["maxItems"], 2)

        no_req = segment_schema("1", ["S1", "C1"], ["catchment"], visual=False, allow_data_requests=False)
        self.assertEqual(no_req["schema"]["properties"]["data_requests"]["maxItems"], 0)
        validator = Draft202012Validator(no_req["schema"])
        with self.assertRaises(ValidationError):
            validator.validate({
                "segment": "1", "localization_status": "unresolved", "reason": "none",
                "event_confidence": "unknown", "location_confidence": "unknown", "boundary_confidence": "unknown",
                "parts": [], "data_requests": [{"provider": "p", "role": "roads", "query": "x", "reason": "y"}],
            })

        r1 = review_schema(["1"])
        r2 = review_schema(["2"])
        r_all = review_schema(["1", "2", "3"])
        self.assertEqual(r1, r2)
        self.assertEqual(r1, r_all)
        self.assertEqual(r1["schema"]["properties"]["issues"]["items"]["properties"]["segment"], {"type": "string"})

    def test_frame_auto_sorts_unsorted_chainage_anchors(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        class UnsortedAnchors(FakeModel):
            def complete_json(self, **kwargs):
                validate = kwargs.pop("validate")
                answer = super().complete_json(validate=lambda a: None, **kwargs)
                if kwargs["response_schema"]["name"] == "localization_frame":
                    answer["chainage_anchors"] = [
                        {"value": 4, "point": self.bridge, "page": 2, "quote": "Der Murgang erreichte die Testbrücke bei hm 4"},
                        {"value": 0, "point": "mouth", "page": None, "quote": ""},
                    ]
                validate(answer)
                return answer

        localizer = Localizer(self.pipe, self.pkg, UnsortedAnchors(), vision=False, log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        self.assertEqual([a["value"] for a in localizer.frame["chainage_anchors"]], [0, 4])

    def test_segment_call_auto_corrects_unambiguous_quote_page_mismatch(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        class WrongQuotePage(FakeModel):
            def complete_json(self, **kwargs):
                validate = kwargs.pop("validate")
                answer = super().complete_json(validate=lambda a: None, **kwargs)
                if kwargs["response_schema"]["name"] == "segment_placement":
                    # Segment 3's quote is actually on page 2; give wrong page 3.
                    answer["parts"][0]["quotes"][0]["page"] = 3
                validate(answer)
                return answer

        localizer = Localizer(self.pipe, self.pkg, WrongQuotePage(), vision=False, log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        # Without fix_quote (e.g. batch-scoped link_evidence), page mismatch is still rejected.
        self.assertIn("belongs to text page 2", localizer._verify_quote(3, "Der Murgang erreichte die Testbrücke bei hm 4"))
        # In segment_call, the mismatch is auto-corrected in place on both stored answer and compiled part.
        localizer.segment_call(localizer.run.segments[2])
        self.assertEqual(localizer.answers["3"]["parts"][0]["quotes"][0]["page"], 2)
        self.assertEqual(localizer.parts["3"][0]["quotes"][0]["pdf_page"], 2)
        self.assertEqual(localizer.parts["3"][0]["rep_page"], str(localizer.run.printed(2)))

    def test_evidence_bundle_reserves_linked_pages_and_uses_six_pages(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        localizer = Localizer(self.pipe, self.pkg, FakeModel(), vision=False, log=lambda m: None)
        localizer.prepare()
        localizer.seg_quotes["1"] = [{"pdf_page": p, "quote": f"approved p{p}"} for p in (1, 2, 3, 4, 5, 6)]
        localizer.links["1"] = [
            {"page": 12, "quote": "station hm 4", "kind": "station", "note": "station"},
            {"page": 15, "quote": "fan extent", "kind": "extent", "note": "extent"},
            {"page": 18, "quote": "timing", "kind": "timing", "note": "timing"},
        ]
        ev = localizer._segment_evidence("1")
        selected = [q["pdf_page"] for q in localizer._evidence_bundle_quotes("1", ev, max_pages=6)]
        self.assertEqual(len(selected), 6)
        self.assertIn(12, selected)
        self.assertIn(15, selected)
        self.assertEqual(selected[:4], [1, 2, 3, 4])

    def test_correction_prompt_instruction_appended_on_correction_calls(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer, SEGMENT_CORRECTION_INSTRUCTION

        model = FakeModel()
        localizer = Localizer(self.pipe, self.pkg, model, vision=False, log=lambda m: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        localizer.segment_call(localizer.run.segments[0])
        localizer.segment_call(localizer.run.segments[0], correction={
            "previous_answer": localizer.answers["1"],
            "review_issues": [{"segment": "1", "part_id": "1a", "code": "missing_place", "message": "m", "suggested_action": "a"}],
        })
        seg_calls = [r for r in model.requests if r["name"] == "segment_placement"]
        self.assertNotIn(SEGMENT_CORRECTION_INSTRUCTION, seg_calls[0]["prompt"])
        self.assertIn(SEGMENT_CORRECTION_INSTRUCTION, seg_calls[1]["prompt"])

    def test_localize_run_configures_repair_and_task_reasoning_efforts_and_fingerprint(self):
        from dataclasses import replace
        from unittest.mock import patch
        from multi_hazard_pipeline.agents.localization_agent import Localizer, localize_run
        from multi_hazard_pipeline.agents.localization_state import input_fingerprint
        from multi_hazard_pipeline.config import DEFAULT_CONFIG

        base_settings = {"model": "m", "vision": False, "network": False, "reasoning": "medium"}
        fp_plain = input_fingerprint(self.pipe, self.pkg, settings=base_settings)
        fp_empty_opt = input_fingerprint(self.pipe, self.pkg, settings={**base_settings, "task_efforts": {}, "repair_effort": None})
        fp_with_efforts = input_fingerprint(self.pipe, self.pkg, settings={**base_settings, "task_efforts": {"localization_evidence": "low"}})
        self.assertEqual(fp_plain, fp_empty_opt)
        self.assertNotEqual(fp_plain, fp_with_efforts)

        with patch("multi_hazard_pipeline.llm.ChatClient.from_config") as mock_client, \
             patch.object(Localizer, "run_all", return_value={}):
            localize_run(
                self.pipe, self.pkg, config=DEFAULT_CONFIG, vision=False,
                task_reasoning_efforts={"localization_evidence": "low", "localization_review": "low"},
            )
            llm = mock_client.call_args.args[0]
            self.assertEqual(llm.repair_reasoning_effort, "low")
            self.assertEqual(dict(llm.task_reasoning_efforts), {"localization_evidence": "low", "localization_review": "low"})

            low_cfg = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, reasoning_effort="low"))
            localize_run(self.pipe, self.pkg, config=low_cfg, vision=False)
            self.assertIsNone(mock_client.call_args.args[0].repair_reasoning_effort)

    def test_concurrent_localizer_execution_is_deterministic_and_checkpoints_intact(self):
        import threading
        import time
        from dataclasses import replace
        from unittest.mock import patch
        from PIL import Image
        import geopandas as gpd
        from multi_hazard_pipeline.agents.localization_agent import localize_run
        from multi_hazard_pipeline.config import DEFAULT_CONFIG, effective_concurrency
        from multi_hazard_pipeline.llm import ChatClient

        figures = [Image.new("RGB", (320, 240), colour) for colour in ("red", "green", "blue", "yellow")]
        figures[0].save(self.tmp / "report.pdf", save_all=True, append_images=figures[1:])
        for figure in figures:
            figure.close()

        # Run a baseline sequential pass first to compare exact outputs against concurrent execution.
        seq_res = localize_run(self.pipe, self.pkg, client=FakeModel(), browser_check=False, log=lambda m: None)
        self.assertEqual(seq_res["status"], "delivered")
        seq_parts = list(gpd.read_file(self.pipe / "localization/outputs/segments.shp")["part_id"])
        seq_results = json.loads((self.pipe / "localization/outputs/segment_results.json").read_text(encoding="utf-8"))

        # Fresh pipeline run for concurrent execution using a real ChatClient (effective_concurrency == 3).
        conc_root = self.tmp / "conc"
        conc_pipe = make_pipeline_run(conc_root)
        shutil.copy2(self.tmp / "report.pdf", conc_root / "report.pdf")

        llm_cfg = replace(
            DEFAULT_CONFIG.llm,
            api_base_url="https://example.invalid/v1",
            text_endpoint="/responses",
            retries=1,
            stream=False,
            max_request_chars=12_000_000,
        )
        config = replace(DEFAULT_CONFIG, llm=llm_cfg, max_concurrency=3)
        client = ChatClient(api_key="test-key", config=llm_cfg)
        self.assertEqual(effective_concurrency(config, client), 3)

        state_lock = threading.Lock()
        helper = FakeModel()
        in_flight = 0
        max_in_flight = 0

        class _FakeHTTPResponse:
            def __init__(self, payload: bytes):
                self._payload = payload

            def read(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            nonlocal in_flight, max_in_flight
            body = json.loads(req.data.decode("utf-8"))
            fmt = body["text"]["format"]
            schema = {"name": fmt["name"], "schema": fmt["schema"]}
            user_content = body["input"][1]["content"]
            images = []
            if isinstance(user_content, list):
                merged = {}
                for block in user_content:
                    if block["type"] == "input_text":
                        text = block["text"]
                        if text.startswith("Shared context"):
                            merged.update(json.loads(text.split(": ", 1)[1]))
                        elif text.startswith("This call: "):
                            merged.update(json.loads(text.split(": ", 1)[1]))
                        else:
                            merged.update(json.loads(text))
                    elif block["type"] == "input_image":
                        images.append(block["image_url"])
                user_payload = merged
            else:
                user_payload = json.loads(user_content)

            if schema["name"] in ("segment_placement", "localization_review"):
                with state_lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                try:
                    time.sleep(0.05)
                finally:
                    with state_lock:
                        in_flight -= 1

            with state_lock:
                ans = helper.complete_json(
                    system_prompt="", user_payload=user_payload, validate=lambda a: None,
                    response_schema=schema, images=images,
                )
            resp = {
                "status": "completed",
                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(ans)}]}],
            }
            return _FakeHTTPResponse(json.dumps(resp).encode("utf-8"))

        with patch("multi_hazard_pipeline.llm.request.urlopen", side_effect=fake_urlopen):
            conc_res = localize_run(conc_pipe, self.pkg, client=client, config=config, browser_check=False, log=lambda m: None)

        self.assertEqual(conc_res["status"], "delivered", conc_res.get("build"))
        self.assertGreaterEqual(max_in_flight, 2)
        conc_parts = list(gpd.read_file(conc_pipe / "localization/outputs/segments.shp")["part_id"])
        conc_results = json.loads((conc_pipe / "localization/outputs/segment_results.json").read_text(encoding="utf-8"))
        self.assertEqual(conc_parts, seq_parts)
        self.assertEqual(conc_results, seq_results)
        checkpoint = json.loads((conc_pipe / "localization/llm/checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(checkpoint["answers"].keys()), ["1", "2", "3"])
        self.assertEqual(sorted(checkpoint["parts"].keys()), ["1", "2", "3"])
        inventory = json.loads((conc_pipe / "localization/llm/image_inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(inventory["uninspected"], [])


class RunPageTests(TestCase):
    def test_constant_offset_is_backward_compatible(self):
        run = Run(".")
        run.config = {"printed_page_offset": 9}
        self.assertEqual((run.printed(2), run.pdf_page(11)), (11, 2))

    def test_explicit_map_overrides_offset(self):
        run = Run(".")
        run.config = {"printed_page_offset": 9, "printed_page_map": {"1": 133, "2": 137, "3": 44}}
        self.assertEqual((run.printed(2), run.pdf_page(137)), (137, 2))

    def test_duplicate_printed_page_is_ambiguous(self):
        run = Run(".")
        run.config = {"printed_page_map": {"1": 10, "2": 10}}
        with self.assertRaisesRegex(ValueError, "multiple PDF pages"):
            run.pdf_page(10)


class VisionSourceTests(TestCase):
    def test_embedded_figures_with_provenance_captions_and_neighbours(self):
        import base64
        from io import BytesIO
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import MAX_EDGE_PX, ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # report.pdf: pages 1-3 repeat one picture (a logo: dropped), page 4 is an icon (too small: dropped),
            # pages 5-10 hold distinct figures, page 10 a very wide one. companion.pdf: one figure.
            pictures = [Image.new("RGB", (320, 240), "grey") for _ in range(3)] + [Image.new("RGB", (80, 100), "black")]
            pictures += [Image.new("RGB", (320, 240), (40 * k, 200 - 30 * k, 90)) for k in range(5)]
            pictures += [Image.new("RGB", (3000, 400), "purple")]
            pictures[0].save(root / "report.pdf", save_all=True, append_images=pictures[1:])
            with Image.new("RGB", (320, 240), "blue") as blue:
                blue.save(root / "companion.pdf")
            pages = [{"pdf_page": 1, "file": "report.pdf", "file_page": 7, "printed_page": 133},
                     {"pdf_page": 2, "file": "companion.pdf", "file_page": 1, "printed_page": 44},
                     {"pdf_page": 3, "file": "report.pdf", "file_page": 2, "printed_page": 128}]
            captions = [{"kind": "Abbildung", "pdf_page": 1, "caption": "Abbildung 70: Ablagerungen"},
                        {"kind": "Abbildung", "pdf_page": 3, "caption": "Abbildung 65: Längsprofil"},
                        {"kind": "Tabelle", "pdf_page": 3, "caption": "Tabelle 8: Chronik"}]
            reports = ReportImages({"inputs": [{"path": str(root / f)} for f in ("report.pdf", "companion.pdf")]},
                                   pages, root / "llm/images", lambda m: None, captions=captions)
            self.assertEqual([(s["filename"], s["file_page"]) for s in reports.sources.values()],
                             [("report.pdf", n) for n in range(5, 11)] + [("companion.pdf", 1)])
            images, sources = reports.attach(reports.select([2, 1]))
            repeated, _ = reports.attach([s["source_id"] for s in sources])
            self.assertEqual(images, repeated)
            self.assertEqual([(s["filename"], s["file_page"], s["page"], s["printed_page"]) for s in sources],
                             [("companion.pdf", 1, 2, 44), ("report.pdf", 7, 1, 133), ("report.pdf", 6, None, None),
                              ("report.pdf", 8, None, None)])
            self.assertEqual(sources[1]["captions_on_page"], ["Abbildung 70: Ablagerungen"])
            self.assertTrue(all(s["kind"] == "report figure" and "path" not in s for s in sources))
            with Image.open(BytesIO(base64.b64decode(images[0].split(",", 1)[1]))) as figure:
                self.assertEqual((figure.format, figure.size), ("JPEG", (320, 240)))
            wide = next(s for s in reports.sources.values() if s["file_page"] == 10)
            self.assertEqual(wide["width"], MAX_EDGE_PX)
            summary = reports.summary()
            self.assertEqual(len(summary["uninspected"]), 3)
            # Page 2 has a figure caption but only the logo: a vector figure, listed, never rendered. Tables are text.
            self.assertEqual([f["caption"] for f in summary["vector_figures_not_attached"]], ["Abbildung 65: Längsprofil"])
            self.assertEqual(reports.select([99]), [])  # no figure on the evidence pages: the call is text-only

    def test_text_only_evidence_page_selects_neighbouring_figure(self):
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Pages 1-3: repeated logo (dropped), page 4: small icon (dropped -> text-only), page 5: distinct figure.
            pictures = [Image.new("RGB", (320, 240), "grey") for _ in range(3)]
            pictures += [Image.new("RGB", (80, 100), "black"), Image.new("RGB", (320, 240), "green")]
            pictures[0].save(root / "report.pdf", save_all=True, append_images=pictures[1:])
            pages = [{"pdf_page": 4, "file": "report.pdf", "file_page": 4, "printed_page": 130}]
            reports = ReportImages({"inputs": [{"path": str(root / "report.pdf")}]}, pages, root / "llm/images", lambda m: None)
            selected = reports.select([4])
            self.assertEqual(len(selected), 1)
            self.assertEqual(reports.sources[selected[0]]["file_page"], 5)
            self.assertEqual(reports.select([99]), [])

    def test_adaptive_resolution_for_photos_vs_maps_and_uncaptioned(self):
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import MAX_EDGE_PX, PHOTO_MAX_EDGE_PX, ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pictures = [
                Image.new("RGB", (2400, 1200), "red"),     # p1: damage photo -> PHOTO_MAX_EDGE_PX
                Image.new("RGB", (2400, 1200), "green"),   # p2: overview map -> MAX_EDGE_PX
                Image.new("RGB", (2400, 1200), "blue"),    # p3: orthophoto (contains "foto" & "Orthofoto") -> MAX_EDGE_PX
                Image.new("RGB", (2400, 1200), "yellow"),  # p4: uncaptioned -> MAX_EDGE_PX
            ]
            pictures[0].save(root / "report.pdf", save_all=True, append_images=pictures[1:])
            pages = [{"pdf_page": i, "file": "report.pdf", "file_page": i, "printed_page": i} for i in range(1, 5)]
            captions = [
                {"kind": "Abbildung", "pdf_page": 1, "caption": "Abbildung 1: Foto der beschädigten Brücke"},
                {"kind": "Abbildung", "pdf_page": 2, "caption": "Abbildung 2: Übersichtskarte mit Foto-Standorten"},
                {"kind": "Abbildung", "pdf_page": 3, "caption": "Abbildung 3: Orthofoto des Schwemmkegels"},
            ]
            reports = ReportImages(
                {"inputs": [{"path": str(root / "report.pdf")}]}, pages, root / "llm/images", lambda m: None, captions=captions
            )
            widths = {s["file_page"]: s["width"] for s in reports.sources.values()}
            self.assertEqual(widths[1], PHOTO_MAX_EDGE_PX)
            self.assertEqual(widths[2], MAX_EDGE_PX)
            self.assertEqual(widths[3], MAX_EDGE_PX)
            self.assertEqual(widths[4], MAX_EDGE_PX)

    def test_opt_in_vector_figure_rendering_and_fallback(self):
        from unittest.mock import patch
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Only small icon on page 1 -> no embedded figure; figure caption makes it a vector figure.
            Image.new("RGB", (80, 80), "white").save(root / "report.pdf")
            pages = [{"pdf_page": 1, "file": "report.pdf", "file_page": 1, "printed_page": 10}]
            captions = [{"kind": "Abbildung", "pdf_page": 1, "caption": "Abbildung 1: Längsprofil"}]

            rendered = ReportImages(
                {"inputs": [{"path": str(root / "report.pdf")}]}, pages, root / "llm_render/images",
                lambda m: None, captions=captions, render_vector_figures=True,
            )
            self.assertEqual(len(rendered.sources), 1)
            self.assertEqual(rendered.vector_figures, [])

            with patch("pypdfium2.PdfDocument", side_effect=RuntimeError("render boom")):
                fallback = ReportImages(
                    {"inputs": [{"path": str(root / "report.pdf")}]}, pages, root / "llm_fallback/images",
                    lambda m: None, captions=captions, render_vector_figures=True,
                )
            self.assertEqual(fallback.sources, {})
            self.assertEqual([f["caption"] for f in fallback.vector_figures], ["Abbildung 1: Längsprofil"])
            self.assertTrue(any("vector figure render failed" in e for e in fallback.errors))

    def test_attach_is_thread_safe_under_concurrent_calls(self):
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pictures = [Image.new("RGB", (320, 240), (30 * k, 40 * k, 100)) for k in range(1, 7)]
            pictures[0].save(root / "report.pdf", save_all=True, append_images=pictures[1:])
            pages = [{"pdf_page": i, "file": "report.pdf", "file_page": i, "printed_page": i} for i in range(1, 7)]
            reports = ReportImages({"inputs": [{"path": str(root / "report.pdf")}]}, pages, root / "llm/images", lambda m: None)
            all_ids = list(reports.sources.keys())
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(reports.attach, [sid]) for sid in all_ids]
                for f in futures:
                    imgs, srcs = f.result()
                    self.assertEqual(len(imgs), 1)
                    self.assertEqual(len(srcs), 1)
            inv = json.loads((root / "llm/image_inventory.json").read_text(encoding="utf-8"))
            self.assertEqual(inv["inspected"], sorted(all_ids))
            self.assertEqual(inv["uninspected"], [])

    def test_picture_inputs_and_unreadable_files(self):
        from PIL import Image
        from multi_hazard_pipeline.agents.localization_vision import ReportImages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with Image.new("RGB", (400, 300), "green") as photo, Image.new("RGB", (50, 50)) as icon:
                photo.save(root / "photo.png")
                icon.save(root / "icon.png")
            (root / "broken.jpg").write_bytes(b"not an image")
            reports = ReportImages({"inputs": [{"path": str(root / f)} for f in ("photo.png", "icon.png", "broken.jpg")]},
                                   [], root / "llm/images", lambda m: None)
            self.assertEqual([s["filename"] for s in reports.sources.values()], ["photo.png", "icon.png"])
            images, sources = reports.attach(reports.select([]))  # separate pictures are always offered
            self.assertEqual(len(images), 2)
            self.assertEqual(len(reports.summary()["errors"]), 1)
            self.assertIn("broken.jpg", reports.summary()["errors"][0])

    def test_ambiguous_filenames_are_not_attached(self):
        from multi_hazard_pipeline.agents.localization_vision import ReportImages

        reports = ReportImages({"inputs": [{"path": "a/report.pdf"}, {"path": "b/report.pdf"}]}, [],
                               Path("unused"), lambda m: None)
        self.assertEqual(reports.sources, {})
        self.assertEqual(len(reports.errors), 2)
        self.assertTrue(all("ambiguous" in e for e in reports.errors))

    def test_localization_client_configuration(self):
        from dataclasses import replace
        from unittest.mock import patch
        from multi_hazard_pipeline.config import DEFAULT_CONFIG
        from multi_hazard_pipeline.agents.localization_agent import Localizer, localize_run

        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, api_base_url="https://text.invalid/v1"))
        from multi_hazard_pipeline.config import PROVIDERS

        with patch("multi_hazard_pipeline.llm.ChatClient.from_config") as client, patch.object(Localizer, "run_all", return_value={}), \
             patch.dict(PROVIDERS["self_hosted"], vision_base_url="http://vision.invalid/v1"):
            localize_run("unused", "package.json", config=config)
            llm = client.call_args.args[0]
            self.assertEqual((llm.api_base_url, llm.text_endpoint, llm.max_request_chars),
                             ("http://vision.invalid/v1", "/responses", 12_000_000))
            localize_run("unused", "package.json", config=config, vision=False)
            self.assertEqual(client.call_args.args[0].api_base_url, "https://text.invalid/v1")
            self.assertEqual(client.call_args.args[0].text_endpoint, "/chat/completions")
            localize_run("unused", "package.json", config=config, api_base_url="https://custom.invalid/v1", model="vision-model")
            self.assertEqual(client.call_args.args[0].api_base_url, "https://custom.invalid/v1")
            self.assertEqual(client.call_args.args[0].model, "vision-model")


class NameMatchingTests(TestCase):
    def test_exact_match_wins_over_spelling_variant(self):
        from segment_mapping.facts import _token_match, find_mentions

        self.assertEqual(_token_match("seigesalm", "seigesalm"), "exact")  # not 'fuzzy' via the ai-variant
        self.assertEqual(_token_match("saigesbach", "seigesbach"), "exact")  # ei/ai spelling variant
        pages = [{"pdf_page": 1, "text": "Die Erosion beginnt unterhalb der Seigesalm bei hm 28."}]
        self.assertTrue(find_mentions(pages, {"Seigesalm": []}, strict={"Seigesalm"}))
        self.assertFalse(find_mentions([{"pdf_page": 1, "text": "Es kam anders als erwartet."}], {"Anders": []}, strict={"Anders"}))


class PointTokenTests(TestCase):
    def test_mouth_and_source_follow_the_reach_stream(self):
        from segment_mapping.templates import Compiler

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "Main", "expr": {}, "layer": "s"},
                                {"id": "S4", "kind": "streams", "name": "Trib", "expr": {}, "layer": "s", "facts": {"flows_into": "S1"}},
                                {"id": "C1", "kind": "catchment", "name": "Main", "expr": {}, "layer": "c"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": []}, {}, chainage=False)
        self.assertEqual(comp.point("source"), {"end": "main"})
        self.assertEqual(comp.point("source", line="S4"), {"end": "S4"})
        self.assertEqual(comp.point("confluence:S4", line="S4"), {"start": "S4"})
        self.assertEqual(comp.point("confluence:S4"), {"endpoint_near": {"line": "S4", "to": "S1"}})

    def test_hm_stations_count_from_the_mouth_without_anchors(self):
        from segment_mapping.templates import Compiler

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "Main", "expr": {}, "layer": "s"},
                                {"id": "C1", "kind": "catchment", "name": "Main", "expr": {}, "layer": "c"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": [], "chainage_anchors": []}, {}, chainage=True)
        anchors = comp.chainages()["hm"]["anchors"]
        self.assertEqual([(a["value"], a["at"]) for a in anchors], [(0.0, "start")])
        self.assertEqual(comp.point("hm:6"), {"chainage_point": {"chainage": "hm", "at": 6.0}})
        part = comp.compile_part("3", "3a", {"method": "reach_corridor", "args": {"from_point": "hm:6", "to_point": "hm:32"},
                                             "parameter": {"value": 3, "basis": "assumption"}, "is_hypo": 1, "confidence": "low"})
        self.assertEqual(part["geometry"]["terrain"]["channels"][0], {"reach": {"chainage": "hm", "from": 6.0, "to": 32.0}})

    def test_location_methods_get_location_role_when_adjusting(self):
        from segment_mapping.templates import Compiler, TemplateError

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "Main", "expr": {}, "layer": "s"},
                                {"id": "C1", "kind": "catchment", "name": "Main", "expr": {}, "layer": "c"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": []}, {}, chainage=True)
        ans = {"method": "channel_reach", "args": {"from_point": "hm:1", "to_point": "hm:5"}, "geometry_role": "event_extent",
               "is_hypo": 1, "confidence": "low", "reason_confidence": "Reach named by stations."}
        with self.assertRaises(TemplateError):
            comp.compile_part("3", "3a", dict(ans))
        part = comp.compile_part("3", "3a", dict(ans), adjust=True)
        self.assertEqual(part["geometry_role"], "location")
        self.assertIn("geometry_role set to location", part["reason_confidence"])

    def test_hm_on_tributary_is_projected_and_distance_checked(self):
        from segment_mapping.templates import Compiler

        facts = {"candidates": [{"id": "S1", "kind": "streams", "name": "Main", "expr": {}, "layer": "s"},
                                {"id": "S4", "kind": "streams", "name": "Trib", "expr": {}, "layer": "s"},
                                {"id": "C1", "kind": "catchment", "name": "Main", "expr": {}, "layer": "c"}]}
        comp = Compiler(facts, {"main_stream": "S1", "catchment": "C1", "named_features": [],
                                "chainage_anchors": [{"value": 0, "point": "mouth"}]}, {}, chainage=True)
        part = comp.compile_part("2", "2a", {"method": "reach_corridor", "args": {"stream": "S4", "from_point": "source", "to_point": "hm:18.3"},
                                             "parameter": {"value": 3, "basis": "assumption"}, "is_hypo": 1, "confidence": "low"})
        line = part["geometry"]["terrain"]["channels"][0]["between"]
        self.assertEqual((line["line"], line["from"]), ("S4", {"end": "S4"}))
        self.assertEqual(comp.near_checks, [("S4", "hm:18.3")])

    def test_valley_floor_banks_look_downstream(self):
        from shapely.geometry import Point
        from segment_mapping.geom import Evaluator
        from segment_mapping.templates import Compiler

        # Canonical stream heads north (mouth to source), so downstream left is east.
        comp = Compiler({"candidates": []}, {"main_stream": "main", "receiving_river": "river"}, {}, False)
        evaluator = Evaluator(None, {"refs": {"river": {"line": [[0, 0], [0, 100]]}}})
        for side, inside, outside in [("left", (10, 50), (-10, 50)),
                                       ("right", (-10, 50), (10, 50)),
                                       ("east", (10, 50), (-10, 50))]:
            with self.subTest(side=side):
                geometry = comp._geometry("valley_floor", dict(river="river", upstream="xy:0,80",
                                          downstream="xy:0,20", max_dist_m=30, side=side))
                footprint = evaluator.geom(geometry["terrain"]["within"])
                self.assertTrue(footprint.contains(Point(inside)))
                self.assertFalse(footprint.contains(Point(outside)))
