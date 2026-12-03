"""Integration checks for evidence-limited results, recovery and bounded acquisition."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multi_hazard_pipeline.agents.localization_agent import localize_run
from multi_hazard_pipeline.errors import PipelineError
from test_localization_stage import FakeModel, make_package, make_pipeline_run


class EditedModel(FakeModel):
    def __init__(self, edit):
        super().__init__()
        self.edit = edit

    def complete_json(self, **kwargs):
        validate = kwargs["validate"]
        def edited(answer):
            self.edit(answer, kwargs)
            validate(answer)
        return super().complete_json(**{**kwargs, "validate": edited})


class HonestLocalizationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.package = make_package(self.root / "package")
        self.run = make_pipeline_run(self.root)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def localize(self, model, **kwargs):
        return localize_run(self.run, self.package, client=model, vision=False,
                            browser_check=False, log=lambda _: None, **kwargs)

    def test_frame_rejects_coordinates_and_tokens_outside_provided_candidates(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer
        from jsonschema import ValidationError

        def edit(answer, request):
            if request["response_schema"]["name"] == "localization_frame":
                answer["chainage_anchors"].append(dict(value=4, point=token, page=2,
                    quote="Der Murgang erreichte die Testbrücke bei hm 4"))

        localizer = Localizer(self.run, self.package, EditedModel(edit), vision=False, log=lambda _: None)
        localizer.prepare()
        localizer.build_facts()
        for token in ("xy:1000,600", "building:1", "source", "hm:4", "confluence:S999"):
            with self.subTest(token=token), self.assertRaises(ValidationError):
                localizer.frame_call()

    def test_resumed_frame_rejects_invented_coordinates(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        localizer = Localizer(self.run, self.package, FakeModel(), vision=False, log=lambda _: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        localizer.frame["chainage_anchors"].append(dict(value=4, point="xy:1000,600", page=2,
            quote="Der Murgang erreichte die Testbrücke bei hm 4"))
        localizer.saved_state = {"frame": localizer.frame}
        with self.assertRaisesRegex(ValueError, "provided point/feature candidate"):
            localizer.frame_call()

    def test_frame_accepts_verified_bridge_anchor(self):
        def edit(answer, request):
            if request["response_schema"]["name"] == "localization_frame":
                bridge = answer["named_features"][0]["candidate"]
                answer["chainage_anchors"].append(dict(value=4, point=bridge, page=2,
                    quote="Der Murgang erreichte die Testbrücke bei hm 4"))

        self.assertEqual(self.localize(EditedModel(edit), review=False)["status"], "delivered")

    def test_unresolved_is_a_complete_result_without_a_polygon(self):
        def unresolved(answer, request):
            if "segment" in answer:
                answer.update(parts=[], localization_status="unresolved", reason="No geographic anchor in supplied evidence",
                              location_confidence="unknown", boundary_confidence="unknown")
        result = self.localize(EditedModel(unresolved), review=False)
        self.assertEqual(result["status"], "delivered_with_unresolved")
        out = self.run / "localization" / "outputs"
        self.assertFalse((out / "segments.shp").exists())
        self.assertEqual(len(json.loads((out / "segments.geojson").read_text())["features"]), 0)
        results = json.loads((out / "segment_results.json").read_text())
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["localization_status"] == "unresolved" for r in results))

    def test_native_reach_and_bridge_do_not_gain_unsupported_widths(self):
        def native(answer, request):
            if "segment" not in answer or answer["segment"] == "1":
                return
            part = answer["parts"][0]
            part.update(method="channel_reach" if answer["segment"] == "2" else "feature_geometry",
                        geometry_role="location", boundary_confidence="unknown")
            part["parameter"].update(value=None, basis="none")
        result = self.localize(EditedModel(native), review=False)
        self.assertEqual(result["status"], "delivered")
        data = json.loads((self.run / "localization/outputs/segments.geojson").read_text())
        features = {f["properties"]["seg_id"]: f for f in data["features"]}
        self.assertEqual(features["2"]["geometry"]["type"], "LineString")
        self.assertEqual(features["3"]["geometry"]["type"], "LineString")
        self.assertIsNone(features["2"]["properties"]["area_ha"])

    def test_named_bridge_can_be_a_point_with_unknown_damage_boundary(self):
        def point(answer, request):
            if answer.get("segment") == "3":
                part = answer["parts"][0]
                part["args"]["center"] = part["args"]["candidate"]
                part.update(method="location_point", geometry_role="location")
                part["parameter"].update(value=None, basis="none")
        result = self.localize(EditedModel(point), review=False)
        self.assertEqual(result["status"], "delivered")
        data = json.loads((self.run / "localization/outputs/segments.geojson").read_text())
        bridge = next(f for f in data["features"] if f["properties"]["seg_id"] == "3")
        self.assertEqual(bridge["geometry"]["type"], "Point")
        self.assertEqual(bridge["properties"]["boundary_confidence"], "unknown")

    def test_partial_run_resumes_without_repeating_completed_placements(self):
        first = self.localize(FakeModel(), only=["1"], review=False)
        self.assertEqual(first["status"], "partial")
        model = FakeModel()
        # The fixture learns this during frame; a resumed model does not repeat the frame call.
        checkpoint = json.loads((self.run / "localization/llm/checkpoint.json").read_text())
        model.bridge = checkpoint["frame"]["named_features"][0]["candidate"]
        resumed = self.localize(model, resume=True, review=False)
        self.assertEqual(resumed["status"], "delivered")
        self.assertEqual(model.calls, ["segment_placement", "segment_placement"])
        self.assertTrue((self.run / "localization/outputs/segment_results.csv").exists())

    def test_changed_inputs_refuse_resume_and_preserve_checkpoint(self):
        self.localize(FakeModel(), only=["1"], review=False)
        checkpoint = self.run / "localization/llm/checkpoint.json"
        original = checkpoint.read_bytes()
        translated = self.run / "translated.json"
        translated.write_text(translated.read_text() + "\n")
        with self.assertRaisesRegex(PipelineError, "inputs or settings changed"):
            self.localize(FakeModel(), resume=True, review=False)
        self.assertEqual(checkpoint.read_bytes(), original)

    def test_existing_results_are_not_deleted_without_resume(self):
        self.localize(FakeModel(), review=False)
        ledger = self.run / "localization/outputs/segment_results.csv"
        original = ledger.read_bytes()
        with self.assertRaisesRegex(PipelineError, "already exists"):
            self.localize(FakeModel(), review=False)
        self.assertEqual(ledger.read_bytes(), original)

    def test_processing_failure_stays_incomplete_even_when_export_succeeds(self):
        class FailingModel(FakeModel):
            def complete_json(self, **kwargs):
                if kwargs["response_schema"]["name"] == "segment_placement":
                    raise PipelineError("incomplete generation")
                return super().complete_json(**kwargs)
        result = self.localize(FailingModel(), review=False)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(set(result["processing_failures"]), {"1", "2", "3"})
        self.assertTrue((self.run / "localization/outputs/segments_map.html").exists())

    def test_review_issues_remain_revision_required_after_attempted_correction(self):
        def review_issue(answer, request):
            if request["response_schema"]["name"] == "localization_review":
                answer.update(status="revision_required", issues=[dict(segment="1", part_id="1a", code="scope",
                    message="Scope not established", suggested_action="Keep unresolved")])
        result = self.localize(EditedModel(review_issue))
        self.assertEqual(result["status"], "revision_required")
        self.assertTrue(result["review"]["issues"])

    def test_vision_review_cannot_pass_a_revision_status_without_issues(self):
        from PIL import Image
        Image.new("RGB", (30,30), "white").save(self.root / "report.pdf", "PDF")
        def revision(answer, request):
            if request["response_schema"]["name"] == "localization_review":
                answer.update(status="revision_required", issues=[])
        result = localize_run(self.run, self.package, client=EditedModel(revision), browser_check=False, log=lambda _: None)
        self.assertEqual(result["status"], "revision_required")

    def test_interrupted_acquisition_discards_candidate_dependent_checkpoint(self):
        self.localize(FakeModel(), only=["1"], review=False)
        path = self.run / "localization/llm/checkpoint.json"
        checkpoint = json.loads(path.read_text())
        checkpoint["data_refresh_pending"] = True
        path.write_text(json.dumps(checkpoint))
        model = FakeModel()
        result = self.localize(model, resume=True, review=False)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(model.calls[0], "localization_frame")
        self.assertEqual(model.calls.count("segment_placement"), 3)

    def test_acquisition_during_review_rebuilds_every_invalidated_segment(self):
        package = json.loads(self.package.read_text())
        package["acquisition"] = {"providers": [dict(id="extra", role="roads", name="extra", type="file", url="unused.gpkg")]}
        self.package.write_text(json.dumps(package))
        state = {"reviewed": False, "acquired": False}
        def edit(answer, request):
            if request["response_schema"]["name"] == "localization_review" and not state["reviewed"]:
                state["reviewed"] = True
                answer.update(status="revision_required", issues=[dict(segment="1", part_id="1a", code="missing",
                    message="Need another source", suggested_action="Request source")])
            elif answer.get("segment") == "1" and (request["user_payload"].get("correction") or {}).get("review_issues") and not state["acquired"]:
                state["acquired"] = True
                answer["data_requests"] = [dict(provider="extra", role="roads", query="Testbach", reason="Need source")]
        with patch("segment_mapping.acquisition.acquire_source", return_value=dict(status="success", request={})):
            result = self.localize(EditedModel(edit))
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(len(result["build"]["segment_results"]), 3)
        self.assertTrue(all(r["localization_status"] == "located" for r in result["build"]["segment_results"]))

    def test_incomplete_generation_has_one_lower_reasoning_recovery(self):
        from dataclasses import replace
        from multi_hazard_pipeline.config import DEFAULT_CONFIG
        from multi_hazard_pipeline.llm import ChatClient
        from multi_hazard_pipeline.agents.localization_agent import Localizer
        client = ChatClient(api_key="synthetic-key", config=replace(DEFAULT_CONFIG.llm, retries=1))
        localizer = Localizer(self.run, self.package, client, vision=False, log=lambda _: None)
        localizer.prepare()
        schema = dict(name="small", strict=True, schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
        responses = [{"status": "incomplete", "output": []}, {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": '{"ok":true}'}]}]}]
        with patch.object(ChatClient, "_post", side_effect=responses) as post:
            answer = localizer._call("small", "Return JSON", {}, schema, lambda _: None)
        self.assertTrue(answer["ok"])
        self.assertEqual(post.call_count, 2)
        self.assertTrue((self.run / "localization/llm/small_recovery.json").exists())

    def test_acquisition_refresh_rebuilds_previous_candidate_references(self):
        package = json.loads(self.package.read_text())
        package["acquisition"] = {"providers": [dict(id="extra", role="roads", name="extra", type="file", url="unused.gpkg")]}
        self.package.write_text(json.dumps(package))
        asked = []
        def request_data(answer, request):
            if answer.get("segment") == "2" and not asked:
                asked.append(True)
                answer["data_requests"] = [dict(provider="extra", role="roads", query="Testbach", reason="Need road identity")]
        result_dict = dict(status="success", request={"role": "roads", "query": "Testbach", "provider": "extra"})
        model = EditedModel(request_data)
        with patch("segment_mapping.acquisition.acquire_source", return_value=result_dict) as acquire:
            result = self.localize(model, review=False)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(acquire.call_count, 1)
        self.assertEqual(model.calls.count("localization_frame"), 2)
        calls_for_one = [r for r in model.requests if r["name"] == "segment_placement" and r["payload"]["segment"]["segment"] == "1"]
        self.assertEqual(len(calls_for_one), 2)

    def test_remote_only_providers_disable_data_requests_when_network_disallowed(self):
        package = json.loads(self.package.read_text())
        package["acquisition"] = {"providers": [
            dict(id="remote_arcgis", role="roads", name="roads", type="arcgis", url="https://example.invalid/arcgis"),
            dict(id="remote_wcs", role="dem", name="dem2", type="wcs", url="https://example.invalid/wcs"),
        ]}
        self.package.write_text(json.dumps(package))
        seen_schemas = []

        class InspectingModel(FakeModel):
            def complete_json(self, **kwargs):
                if kwargs["response_schema"]["name"] == "segment_placement":
                    seen_schemas.append(kwargs["response_schema"])
                return super().complete_json(**kwargs)

        model = InspectingModel()
        with patch("segment_mapping.acquisition.acquire_source", side_effect=AssertionError("must not acquire")):
            result = self.localize(model, allow_network=False, review=False)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(model.calls.count("segment_placement"), 3)
        self.assertTrue(all(s["schema"]["properties"]["data_requests"]["maxItems"] == 0 for s in seen_schemas))
        seg_reqs = [r for r in model.requests if r["name"] == "segment_placement"]
        self.assertTrue(all(r["payload"]["acquisition_providers"] == [] for r in seg_reqs))

    def test_review_call_rejects_out_of_scope_segment_ids(self):
        from multi_hazard_pipeline.agents.localization_agent import Localizer

        class WrongSegmentReview(FakeModel):
            def complete_json(self, **kwargs):
                if kwargs["response_schema"]["name"] == "localization_review":
                    ans = {"status": "revision_required", "summary": "bad", "source_notes": [],
                           "issues": [{"segment": "999", "part_id": "999a", "code": "scope", "message": "m", "suggested_action": "a"}]}
                    kwargs["validate"](ans)
                    return ans
                return super().complete_json(**kwargs)

        localizer = Localizer(self.run, self.package, WrongSegmentReview(), vision=False, log=lambda _: None)
        localizer.prepare()
        localizer.build_facts()
        localizer.frame_call()
        localizer.required_segments.update(s["seg_id"] for s in localizer.run.segments)
        localizer._process_missing()
        localizer.assemble()
        localizer.build()
        with self.assertRaisesRegex(ValueError, "not in reviewed segments"):
            localizer.review_call()

    def test_report_area_is_compared_without_automatic_fitting(self):
        from segment_mapping.templates import Compiler
        facts = {"candidates": [dict(id="S1", kind="streams", layer="s", name="A", expr="s"),
                                dict(id="C1", kind="catchment", layer="c", name="A", expr="c")]}
        compiler = Compiler(facts, dict(main_stream="S1", catchment="C1", named_features=[]), {}, chainage=False)
        part = compiler.compile_part("1", "1a", dict(method="reach_corridor", args=dict(from_point="mouth", to_point="source"),
            parameter=dict(value=2, basis="assumption", report_area_ha=7.5), is_hypo=1, confidence="low"))
        self.assertNotIn("fit_area_ha", part["parameter"])
        self.assertEqual(part["report_area_ha"], 7.5)

    def test_report_area_is_fitted_when_the_caller_allows_it(self):
        from segment_mapping.templates import Compiler
        facts = {"candidates": [dict(id="S1", kind="streams", layer="s", name="A", expr="s"),
                                dict(id="C1", kind="catchment", layer="c", name="A", expr="c")]}
        compiler = Compiler(facts, dict(main_stream="S1", catchment="C1", named_features=[]), {}, chainage=False)
        answer = dict(method="reach_corridor", args=dict(from_point="mouth", to_point="source"), is_hypo=0, confidence="medium",
                      reason_is_hypo="named limits", reason_confidence="stationing",
                      parameter=dict(value=2, basis="assumption", report_area_ha=7.5, fit_report_area=False))
        part = compiler.compile_part("1", "1a", answer, adjust=True, auto_fit=True)
        self.assertEqual(part["parameter"]["fit_area_ha"], 7.5)
        self.assertFalse(part["rule_5d"])  # the extent now rests on the report value, not an assumption
        self.assertIn("Code adjustment: band height fitted to the report area of 7.5 ha", part["reason_confidence"])
        # A band height the report states is kept.
        stated = {**answer, "parameter": dict(value=12, basis="report_value", report_area_ha=7.5, fit_report_area=False)}
        self.assertNotIn("fit_area_ha", compiler.compile_part("1", "1a", stated, adjust=True, auto_fit=True)["parameter"])


class OutlineIntegrationTests(unittest.TestCase):
    def test_resume_fingerprint_includes_referenced_figure_metadata_and_image(self):
        from multi_hazard_pipeline.agents.localization_state import input_fingerprint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = make_package(root / "package")
            run = make_pipeline_run(root)
            figure = root / "candidate.json"
            figure.write_text(json.dumps({"image": "image.png", "georef": {}}))
            image = root / "image.png"
            image.write_bytes(b"original image")
            manifest = root / "outlines.json"
            manifest.write_text(json.dumps({"outlines": [{"candidate": "candidate.json"}]}))
            original = input_fingerprint(run, package, figure_manifest=manifest)
            figure.write_text(json.dumps({"image": "image.png", "georef": {"changed": True}}))
            changed = input_fingerprint(run, package, figure_manifest=manifest)
            self.assertNotEqual(original, changed)
            image.write_bytes(b"changed image")
            self.assertNotEqual(changed, input_fingerprint(run, package, figure_manifest=manifest))

    def test_only_verified_event_outline_enters_compiler(self):
        from PIL import Image
        from segment_mapping.figure_workflow import prepare_figure
        from multi_hazard_pipeline.agents.localization_figures import load_outline_manifest
        from segment_mapping.templates import Compiler, TemplateError
        from test_figure_workflow import candidate, LIMITS, INTERPRETATION
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (100, 100), "white").save(root / "image.png")
            prepare_figure(root / "image.png", root / "figure", candidate())
            interpretation = {**INTERPRETATION, "event_date": "2015-06", "event_confidence": "high",
                              "target_event_verified": True, "outline_explicit": True}
            entry = dict(id="F1", candidate="figure/figure_candidate.json", segments=["2"], limits=LIMITS,
                         pixel_geometry={"type": "Polygon", "coordinates": [[[10,10],[40,10],[40,40],[10,40],[10,10]]]},
                         interpretation=interpretation)
            manifest = root / "outlines.json"
            manifest.write_text(json.dumps({"outlines": [entry]}))
            figures, gaps = load_outline_manifest(manifest, "EPSG:32632")
            self.assertFalse(gaps)
            compiler = Compiler({"candidates": []}, {"named_features": []}, {}, False, figure_candidates=figures)
            part = compiler.compile_part("2", "2a", dict(method="report_outline", args={"candidate": "F1"},
                is_hypo=0, confidence="medium", geometry_role="event_extent", boundary_confidence="low"))
            self.assertEqual(part["placement"], "documented")
            with self.assertRaises(TemplateError):
                compiler.compile_part("3", "3a", dict(method="report_outline", args={"candidate": "F1"}))
            entry["interpretation"]["target_event_verified"] = False
            manifest.write_text(json.dumps({"outlines": [entry]}))
            figures, gaps = load_outline_manifest(manifest, "EPSG:32632")
            self.assertFalse(figures)
            self.assertIn("verified target event", gaps[0]["reason"])


if __name__ == "__main__":
    unittest.main()


class ReviewAndElevationRuleTests(unittest.TestCase):
    def test_report_inconsistencies_become_notes_not_corrections(self):
        from multi_hazard_pipeline.agents.localization_agent import split_source_notes
        review = {"status": "revision_required", "summary": "s", "source_notes": [], "issues": [
            {"segment": "6", "part_id": "6a", "code": "source_discrepancy", "message": "Legend says 2016, text 2015",
             "suggested_action": "none"}]}
        result = split_source_notes(review)
        self.assertEqual((result["status"], result["issues"]), ("pass", []))
        self.assertEqual(result["source_notes"][0]["note"], "Legend says 2016, text 2015")
        review["issues"].append({"segment": "6", "part_id": "6b", "code": "missing_place", "message": "m", "suggested_action": "a"})
        result = split_source_notes(review)
        self.assertEqual((result["status"], len(result["issues"]), len(result["source_notes"])), ("revision_required", 1, 1))

    def test_split_source_notes_reconciles_pass_with_issues_while_preserving_empty_revision(self):
        from multi_hazard_pipeline.agents.localization_agent import split_source_notes

        contradictory = {
            "status": "pass", "summary": "s", "source_notes": [],
            "issues": [{"segment": "1", "part_id": "1a", "code": "missing_place", "message": "m", "suggested_action": "a"}],
        }
        normalized = split_source_notes(contradictory)
        self.assertEqual((normalized["status"], len(normalized["issues"])), ("revision_required", 1))
        # Empty issues with explicit revision_required must remain revision_required.
        empty_rev = split_source_notes({"status": "revision_required", "summary": "s", "source_notes": [], "issues": []})
        self.assertEqual((empty_rev["status"], empty_rev["issues"]), ("revision_required", []))

    def test_elevations_are_not_stations_or_distances(self):
        from multi_hazard_pipeline.agents.localization_agent import elevation_misreads
        part = {"args": {"from_point": "hm:15", "to_point": "hm:25", "max_dist_m": 1500},
                "quotes": [{"text": "Anbrüche zwischen 1.500 und 2.500 m Seehöhe"}]}
        self.assertEqual(len(elevation_misreads(part)), 3)
        part["quotes"].append({"text": "Die Erosionsstrecke beginnt bei hm 15."})  # also a quoted station: not flagged
        self.assertEqual([m.split("=")[0] for m in elevation_misreads(part)], ["args.to_point", "args.max_dist_m"])
        self.assertEqual(elevation_misreads({"args": {"from_point": "hm:6"}, "quotes": [{"text": "bei hm 6 auf 1.200 m ü. A."}]}), [])

    def test_hm_unit_misreads_flags_10x_and_100x_metre_conversions(self):
        from multi_hazard_pipeline.agents.localization_agent import hm_unit_misreads

        # Real Seigesbach seg 5b case: '450 m' misconverted as hm:45.0 instead of hm:4.5
        bad_10x = {
            "args": {"stream": "S1", "from_point": "hm:45.0", "to_point": "mouth"},
            "quotes": [{"text": "auf einer Gesamtlänge von ca. 450 m mit Geschiebe verfüllt"}],
        }
        errs = hm_unit_misreads(bad_10x)
        self.assertEqual(len(errs), 1)
        self.assertIn("hm:4.5", errs[0])

        # 100x raw-metres-as-hm error and km conversion error
        bad_100x = {
            "args": {"from_point": "hm:450", "to_point": "mouth"},
            "quotes": [{"text": "über eine Länge von 450 Metern verschottert"}],
        }
        self.assertEqual(len(hm_unit_misreads(bad_100x)), 1)
        bad_km = {
            "args": {"from_point": "hm:45", "to_point": "mouth"},
            "quotes": [{"text": "Ablagerung auf 0,45 km Fließstrecke"}],
        }
        self.assertEqual(len(hm_unit_misreads(bad_km)), 1)

        # Correct conversion hm:4.5, explicit hm citation in quotes or extra_text, elevations, and small depths pass cleanly
        self.assertEqual(hm_unit_misreads({
            "args": {"from_point": "hm:4.5", "to_point": "mouth"},
            "quotes": [{"text": "auf einer Gesamtlänge von ca. 450 m mit Geschiebe verfüllt"}],
        }), [])
        self.assertEqual(hm_unit_misreads(bad_10x, extra_text="Oberlauf bis hm 45,0 dokumentiert."), [])
        self.assertEqual(hm_unit_misreads({
            "args": {"from_point": "hm:150"},
            "quotes": [{"text": "Anbrüche auf 1.500 m Seehöhe"}],
        }), [])
        self.assertEqual(hm_unit_misreads({
            "args": {"from_point": "hm:0.8"},
            "quotes": [{"text": "Höhe der Verschotterung bis zu 8 m."}],
        }), [])
