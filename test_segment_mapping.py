"""Offline tests for the segment_mapping toolkit (synthetic DEM, layers and report text; no network)."""
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from segment_mapping.build import build
from segment_mapping.deliver import ZIP_FILES, deliver, validate
from segment_mapping.geom import Chainage, Evaluator
from segment_mapping.georef import Georef, eval_color_rule
from segment_mapping.report import closest_passage, resolve_quote
from segment_mapping.runctx import Run, parse_segment_table, write_json

CRS = "EPSG:31254"
SEGMENTS = (
    "Segment\tEvent\tProcess\tGeneralized Category\tInteraction Type\tSediment Transport Phase\n"
    "1\tTestbach\tHeavy rain\tTriggering event\tProcess-topography\tDysconnectivity\n"
    "2\tTestbach\tDebris flow in channel\tSediment surge\tProcess-topography\tTransportation \n"
    "3\tTestbach\tBridge damaged\tImpact on infrastructure\tProcess-structure\tTransportation\n"
)
PAGES = [
    "Header Report 1\nSeite 10\nDas Einzugsgebiet Testbach umfasst eine Fläche von 2,5 km². Der Murgang erreichte die Brü-\ncke bei hm 4.\n",
    "Header Report 1\nSeite 11\nDie Ablagerungen bedeckten rund 3 ha am Schwemmkegel und der Bach wurde verfüllt, so dass\n",
    "Header Report 1\nSeite 12\ndie Straße auf 50 m unterbrochen wurde.\nAbbildung 3: Luftbild des Kegels\n",
]


def _make_run(root: Path) -> Run:
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import LineString, Polygon, box

    run = Run(root)
    run.ensure_dirs()
    segments, header = parse_segment_table(SEGMENTS)
    run.config = dict(event="Testbach test", report=str(root / "missing_report.pdf"), crs=CRS, printed_page_offset=9,
                      segments=segments, segment_header=header, rasters={"dem": "data_raw/dem.tif"}, default_dem="dem",
                      bbox=[0, 0, 2000, 2000])
    run.save_config()
    # DEM: valley along x = 1000 sloping down to y = 0; 10 m cells
    xs = np.arange(0, 2000, 10) + 5
    ys = np.arange(2000, 0, -10) - 5
    X, Y = np.meshgrid(xs, ys)
    z = (1000 + 0.2 * Y + 0.15 * np.abs(X - 1000)).astype("float32")
    with rasterio.open(root / "data_raw/dem.tif", "w", driver="GTiff", width=200, height=200, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(0, 2000, 10, 10)) as ds:
        ds.write(z, 1)
    stream = LineString([(1000, 1900), (1000, 100)])  # drawn from the top: the toolkit must orient it
    run.write_layer("streams", gpd.GeoDataFrame({"NAME": ["Testbach"]}, geometry=[stream], crs=CRS))
    run.write_layer("catchments", gpd.GeoDataFrame({"NAME": ["Testbach EZG"]}, geometry=[Polygon([(600, 100), (1400, 100), (1400, 1950), (600, 1950)])], crs=CRS))
    run.write_layer("bridges", gpd.GeoDataFrame({"NAME": ["Testbrücke"]}, geometry=[LineString([(990, 500), (1010, 500)])], crs=CRS))
    run.write_layer("buildings", gpd.GeoDataFrame({"NAME": ["A", "B"]}, geometry=[box(1100, 300, 1120, 320), box(1200, 400, 1215, 415)], crs=CRS))
    write_json(root / "data_raw/report_text.json", [dict(pdf_page=i + 1, printed_page=i + 10, text=t) for i, t in enumerate(PAGES)])
    write_json(root / "data_raw/report_captions.json", [dict(kind="Abbildung", number="3", pdf_page=3, printed_page=12, caption="Abbildung 3: Luftbild des Kegels")])
    run.record_source(dict(name="streams", kind="vector", provider="synthetic", url="", layer="streams", licence="test", used_for="test", role="streams"))
    return run


def _spec():
    common = dict(evidence_type="text", geom_basis="test basis", data_src="test layers", rep_page="10",
                  reasoning="r", uncertainty="u", reason_placement="p", reason_is_hypo="h", reason_confidence="c")
    return {
        "event": "Testbach test",
        "refs": {
            "bach": {"stream": {"layer": "streams", "where": {"NAME": "Testbach"}}},
            "catch": {"layer": "catchments", "merge": "first"},
            "bridge": {"layer": "bridges", "where": {"NAME": "Testbrücke"}, "merge": "first"},
        },
        "chainages": {"hm": {"line": "bach", "unit_m": 100, "anchors": [{"value": 0, "at": "start"}, {"value": 4, "point": {"centroid": "bridge"}, "label": "bridge"}]}},
        "georef": {"img": {"figure": "3", "image": "tmp/report_inspection/fake.png", "method": "affine",
                           "gcps": [{"label": "a", "pixel": [0, 0], "target": [900, 700]}, {"label": "b", "pixel": [100, 0], "target": [1100, 700]},
                                    {"label": "c", "pixel": [0, 100], "target": [900, 500]}, {"label": "d", "pixel": [100, 100], "target": [1100, 500]}],
                           "checks": [{"label": "e", "pixel": [50, 50], "target": [1000, 600]}]}},
        "visuals": [{"figure": "3", "evidence_type": "orthophoto", "observation": "fan deposits", "date_relevance": "post-event", "method": "affine"}],
        "parts": [
            {"part_id": "1a", "seg_id": "1", "part_label": "Catchment", "geometry": "catch", "placement": "approximate", "is_hypo": 0,
             "confidence": "high", "quotes": [{"text": "Das Einzugsgebiet Testbach umfasst eine Fläche von 2,5 km²."}], **common},
            {"part_id": "2a", "seg_id": "2", "part_label": "Fitted fan deposit", "placement": "modelled", "is_hypo": 0, "confidence": "medium",
             "geometry": {"terrain": {"channels": [{"reach": {"chainage": "hm", "from": 0, "to": 6}}], "max_dist_m": 300, "height_m": "$param"}},
             "parameter": {"name": "height above channel", "unit": "m", "fit_area_ha": 3, "bounds": [0, 60], "sensitivity": [5, 20]},
             "quotes": [{"printed_page": 11, "start": "Die Ablagerungen", "end": "Straße auf 50 m unterbrochen wurde."}], **common},
            {"part_id": "2b", "seg_id": "2", "part_label": "Mapped deposit", "placement": "documented", "is_hypo": 0, "confidence": "medium",
             "geometry": {"georef_pixels": {"georef": "img", "pixels": [[10, 10], [90, 10], [90, 90], [10, 90]]}}, "figures": ["3"], "georef": ["img"],
             "quotes": [], **{**common, "evidence_type": "orthophoto"}},
            {"part_id": "3a", "seg_id": "3", "part_label": "Bridge", "placement": "modelled", "is_hypo": 1, "confidence": "low", "rule_5d": True,
             "alternatives": "another crossing", "geometry": {"buffer": {"geom": "bridge", "width": "$param", "cap": "flat"}},
             "parameter": {"name": "deck width", "unit": "m", "value": 6, "sensitivity": [4, 8]},
             "quotes": [{"text": "Der Murgang erreichte die Brücke bei hm 4."}], **common},
        ],
        "checks": [{"label": "catchment", "measure": {"area_km2": "catch"}, "report_value": 2.5}],
        "map": {"context": [{"geom": "bach", "label": "Testbach"}], "chainage_ticks": {"chainage": "hm", "every": 2}},
    }


class SegmentTableTests(TestCase):
    def test_parse_keeps_values(self):
        segs, header = parse_segment_table(SEGMENTS)
        self.assertEqual([s["seg_id"] for s in segs], ["1", "2", "3"])
        self.assertEqual(segs[1]["phase"], "Transportation ")
        self.assertEqual(segs[2]["interact"], "Process-structure")


class ChainageTests(TestCase):
    def test_piecewise_then_translation(self):
        from shapely.geometry import LineString

        ch = Chainage("hm", LineString([(0, 0), (5000, 0)]), 100, [dict(value=0, raw_m=0), dict(value=18.3, raw_m=1783.741)])
        self.assertAlmostEqual(ch.raw(18.3), 1783.741)
        self.assertAlmostEqual(ch.raw(9.15), 1783.741 / 2)
        self.assertAlmostEqual(ch.raw(28), 1783.741 + 970)
        self.assertAlmostEqual(ch.value(ch.raw(7.7)), 7.7)
        self.assertAlmostEqual(ch.anchors[1]["offset_m"], -46.259, places=3)


class GeorefTests(TestCase):
    def test_affine_recovers_transform(self):
        M = np.array([[0.6, -0.05], [0.04, -0.62], [65800, 231000]])
        px = np.array([[10, 10], [900, 30], [40, 800], [850, 870], [400, 400]], float)
        tg = np.c_[px, np.ones(len(px))] @ M
        gcps = [dict(label=str(i), pixel=list(p), target=list(t)) for i, (p, t) in enumerate(zip(px[:4], tg[:4]))]
        gr = Georef("t", {"method": "affine"}, gcps, [dict(label="chk", pixel=list(px[4]), target=list(tg[4]))])
        self.assertLess(gr.rms, 1e-6)
        self.assertLess(gr.checks[0]["error_m"], 1e-6)
        self.assertAlmostEqual(gr.pixel_size, np.sqrt(abs(0.6 * -0.62 - (-0.05 * 0.04))), places=6)

    def test_minimum_gcps_and_methods(self):
        g2 = [dict(pixel=[0, 0], target=[0, 0]), dict(pixel=[10, 0], target=[20, 0])]
        with self.assertRaises(ValueError):
            Georef("t", {"method": "affine"}, list(g2), [])
        sim = Georef("t", {"method": "similarity"}, list(g2), [])
        self.assertIn("Exactly determined", sim.note)
        proj = Georef("p", {"method": "projective"}, [dict(pixel=[0, 0], target=[0, 0]), dict(pixel=[1, 0], target=[2, 0]),
                                                      dict(pixel=[0, 1], target=[0, 2]), dict(pixel=[1, 1], target=[2, 2])], [])
        self.assertTrue(np.allclose(proj.apply(np.array([[0.5, 0.5]])), [[1, 1]]))

    def test_color_rule_safe(self):
        rgb = np.zeros((2, 2, 3), int)
        rgb[0, 0] = [220, 30, 30]
        m = eval_color_rule("(R>175)&(G<110)&(R-G>95)", rgb)
        self.assertTrue(m[0, 0] and not m[1, 1])
        with self.assertRaises(ValueError):
            eval_color_rule("__import__('os')", rgb)


class QuoteTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = _make_run(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hyphenation_and_pages(self):
        q = resolve_quote(self.run, {"text": "Der Murgang erreichte die Brücke bei hm 4."})
        self.assertTrue(q["verified"])
        self.assertEqual((q["pdf_page"], q["printed_page"]), (1, 10))

    def test_cross_page_with_running_header(self):
        q = resolve_quote(self.run, {"start": "der Bach wurde verfüllt", "end": "auf 50 m unterbrochen wurde."})
        self.assertTrue(q["verified"], q)
        self.assertEqual(q.get("pdf_page_end"), 3)
        self.assertNotIn("Header", q["text"])

    def test_unknown_quote_flagged(self):
        self.assertFalse(resolve_quote(self.run, {"text": "Dieser Satz steht nicht im Bericht."})["verified"])


class TolerantQuoteTests(TestCase):
    """Quotations that are the report's wording up to text-layer and copying noise."""
    PAGES = [
        # Two side-by-side figure captions interleaved by the PDF text layer.
        "Fotodokumentation\nAbbildung 67: Geschiebeablagerungsbecken der Bogensperre mit ca.\n"
        "Abbildung 68: Ausfluss aus 7.000 m³ teilverfüllt (Quelle: WLV) Sperrenöffnung während des Ereignisses\n",
        # A suspended hyphen lost in the text layer, a typo, and polarity/spatial/table cases.
        "Tiefenund Seitenerosion entlang des gesamten Grabenlaufes bis auf den anstehenden Fels.\n"
        "Durch die Fluten wurde ein Nebengbäude des Sägewerkes bei hm 12 weggerissen.\n"
        "The bridge at hm 12.5 was not damaged by the debris flow during the event on 7 June 2015 in the upper reach.\n"
        "Die Brücke am linken Ufer oberhalb der Mündung blieb trotz starker Erosion im Gerinne unbeschädigt.\n"
        "Eine Beschädigung der Landesstraße im Bereich des Talbodens trat nicht.\n"
        "Entlang des Bachlaufes wurde der Hangfuß unterschnitten und destabilisiert.\n"
        "3 Schluchtstrecke hm 5 hm 11 470 -14.758 3.805 -10.953\n",
    ]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        _make_run(self.tmp)
        write_json(self.tmp / "data_raw/report_text.json",
                   [dict(pdf_page=i + 1, printed_page=i + 1, text=t) for i, t in enumerate(self.PAGES)])
        self.run = Run(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_interleaved_caption_is_found_in_pieces(self):
        q = resolve_quote(self.run, {"text": "Abbildung 67: Geschiebeablagerungsbecken der Bogensperre mit ca. 7.000 m³ "
                                             "teilverfüllt (Quelle: WLV)", "pdf_page": 1})
        self.assertTrue(q["verified"], q)
        self.assertEqual((q["match"], q["fragments"]), ("fragments", 2))
        self.assertIn("Bogensperre mit ca. … 7.000 m³ teilverfüllt", q["text"])

    def test_suspended_hyphen_and_final_period(self):
        q = resolve_quote(self.run, {"text": "Tiefen- und Seitenerosion entlang des gesamten Grabenlaufes."})
        self.assertTrue(q["verified"], q)
        self.assertEqual((q["match"], q["text"]), ("loose", "Tiefenund Seitenerosion entlang des gesamten Grabenlaufes"))

    def test_corrected_typo_is_rejected_with_closest_passage_hint(self):
        text = "Durch die Fluten wurde ein Nebengebäude des Sägewerkes bei hm 12 weggerissen."
        q = resolve_quote(self.run, {"text": text})
        self.assertFalse(q["verified"], q)
        hint = closest_passage(self.run, text)
        self.assertIsNotNone(hint)
        self.assertEqual(hint["pdf_page"], 2)
        self.assertIn("Nebengbäude", hint["text"])

    def test_changed_numbers_or_words_are_not_accepted(self):
        for text in ("Durch die Fluten wurde ein Nebengbäude des Sägewerkes bei hm 13 weggerissen.",
                     "Abbildung 67: Geschiebeablagerungsbecken der Bogensperre mit ca. 9.000 m³ teilverfüllt",
                     "Durch das Hochwasser wurde ein Wohnhaus des Ortes bei hm 12 zerstört."):
            self.assertFalse(resolve_quote(self.run, {"text": text})["verified"], text)

    def test_negations_direction_flips_and_word_substitutions_are_rejected(self):
        for text in (
            # Dropped or inserted negation (must not pass via Tier 1, Tier 2 fragments, or removed Tier 3)
            "The bridge at hm 12.5 was damaged by the debris flow during the event on 7 June 2015 in the upper reach.",
            "Durch die Fluten wurde ein Nebengbäude des Sägewerkes bei hm 12 nicht weggerissen.",
            "Eine Beschädigung der Landesstraße im Bereich des Talbodens trat.",
            # Dropped morphological negation prefix ("un-")
            "Die Brücke am linken Ufer oberhalb der Mündung blieb trotz starker Erosion im Gerinne beschädigt.",
            # Spatial direction flips
            "Die Brücke am rechten Ufer oberhalb der Mündung blieb trotz starker Erosion im Gerinne unbeschädigt.",
            "Die Brücke am linken Ufer unterhalb der Mündung blieb trotz starker Erosion im Gerinne unbeschädigt.",
            # Subtle 1-char real-word swaps and hallucinated hm prefix on table row number
            "Die Brücke am linken Ufer oberhalb der Mündung blieb trotz starker Erosion im Geringe unbeschädigt.",
            "Entlang des Bachlaufes wurde der Hangfuß unterschritten und destabilisiert.",
            "hm 3 Schluchtstrecke hm 5 hm 11 470 -14.758 3.805 -10.953",
        ):
            self.assertFalse(resolve_quote(self.run, {"text": text})["verified"], text)


class BuildDeliverTests(TestCase):
    def setUp(self):
        from PIL import Image

        self.tmp = Path(tempfile.mkdtemp())
        self.run = _make_run(self.tmp)
        Image.new("RGB", (100, 100), "white").save(self.tmp / "tmp/report_inspection/fake.png")
        write_json(self.tmp / "scripts/placements.json", _spec())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stream_oriented_from_mouth(self):
        ev = Evaluator(self.run, _spec())
        self.assertEqual(ev.geom("bach").coords[0], (1000.0, 100.0))
        self.assertAlmostEqual(ev.chainage("hm").anchors[1]["raw_m"], 400.0)

    def test_build_and_deliver(self):
        r = build(Run(self.tmp))
        self.assertEqual(r["errors"], [], r)
        self.assertEqual(r["parts"], 4)
        ev = {e["part_id"]: e for e in __import__("csv").DictReader(open(self.tmp / "outputs/segments_evidence.csv", encoding="utf-8-sig"))}
        fit = json.loads(ev["2a"]["fit_json"])["part"]
        self.assertLessEqual(abs(fit["error_pct"]), 5)
        self.assertEqual(len(json.loads(ev["3a"]["sensitivity_json"])), 3)
        self.assertIn("pdf_page_end", ev["2a"]["quotations_json"])
        geo = json.loads(ev["2b"]["georeferencing_json"])["img"]
        self.assertLess(geo["rms_m"], 1e-6)
        self.assertAlmostEqual(float(ev["2b"]["area_ha"]), 160 * 160 / 1e4, places=3)
        out = deliver(Run(self.tmp), browser_check=False)
        self.assertEqual(out["validation"]["errors"], [], out["validation"])
        with zipfile.ZipFile(out["zip"]) as z:
            self.assertEqual(sorted(z.namelist()), sorted(ZIP_FILES))
        rep = (self.tmp / "outputs/data_report.md").read_text(encoding="utf-8")
        for heading in ("## Data found and used", "## Checks", "## Visual evidence used", "## Sensitivity", "## Uncertain interpretations"):
            self.assertIn(heading, rep)
        html = (self.tmp / "outputs/segments_map.html").read_text(encoding="utf-8")
        from segment_mapping.webmap import embedded_counts

        counts = embedded_counts(html)
        self.assertEqual((counts["parts"], counts["hypotheses"], counts["leaflet_inlined"]), (4, 1, True))
        self.assertNotIn("cdn.jsdelivr", html)  # works offline

    def test_rule_violations_are_errors(self):
        spec = _spec()
        spec["parts"][3]["confidence"] = "high"  # high with is_hypo 1 and rule 5d
        spec["parts"][0]["quotes"] = [{"text": "Nicht im Bericht."}]
        spec["parts"] = spec["parts"][:1] + spec["parts"][3:]  # segment 2 missing
        write_json(self.tmp / "scripts/placements.json", spec)
        errs = "\n".join(build(Run(self.tmp), write=False)["errors"])
        self.assertIn("confidence high requires is_hypo 0", errs)
        self.assertIn("rule_5d parts must be", errs)
        self.assertIn("quotation not found", errs)
        self.assertIn("segment 2 has no part", errs)
        v = validate(Run(self.tmp))
        self.assertTrue(v["errors"])


class FixesFromToolkitRunTests(TestCase):
    def test_similarity_handles_image_y_down(self):
        # map = image scaled by 2, y flipped, shifted
        px = [[0, 0], [100, 0], [0, 100], [100, 100]]
        tg = [[1000 + 2 * x, 5000 - 2 * y] for x, y in px]
        gr = Georef("s", {"method": "similarity"}, [dict(pixel=p, target=t) for p, t in zip(px, tg)], [])
        self.assertLess(gr.rms, 1e-6)

    def test_param_inside_strings(self):
        from segment_mapping.geom import _substitute

        self.assertEqual(_substitute({"rule": "(R>$param)&(G<110)"}, 175), {"rule": "(R>175)&(G<110)"})
        self.assertEqual(_substitute({"width": "$param"}, 7.5), {"width": 7.5})

    def test_unknown_spec_keys_reported(self):
        from segment_mapping.build import spec_key_issues

        issues = spec_key_issues({"parts": [{"part_id": "1a", "geomtery": {}}], "data_gaps": [{"item": "x", "status": "y"}]})
        self.assertTrue(any("geomtery" in i for i in issues))
        self.assertTrue(any("data_gaps" in i and "item" in i for i in issues))


class PromptTemplateTests(TestCase):
    def test_prompt_fills_every_placeholder(self):
        import re
        import subprocess
        import sys

        tmp = Path(tempfile.mkdtemp()).resolve()
        try:
            (tmp / "report.pdf").write_bytes(b"%PDF-1.4\n")
            (tmp / "segments.tsv").write_text(SEGMENTS, encoding="utf-8")
            (tmp / "dem.tif").write_bytes(b"")
            out = tmp / "prompt.txt"
            cmd = [sys.executable, "-m", "segment_mapping", "prompt", "--report", str(tmp / "report.pdf"), "--segments",
                   str(tmp / "segments.tsv"), "--run", str(tmp / "run folder"), "--dem", str(tmp / "dem.tif"), "--out", str(out)]
            subprocess.run(cmd, check=True, capture_output=True, cwd=Path(__file__).parent)
            text = out.read_text(encoding="utf-8")
            left = set(re.findall(r"\[[a-zA-Z][^\]\n]*\]", text)) - {"[options]"}
            self.assertEqual(left, set())
            self.assertIn("2\tTestbach\tDebris flow in channel", text)
            self.assertIn('--dem "', text)
            self.assertNotIn("--catchment \"", text)
            self.assertIn(f'init "{tmp / "run folder"}"', text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_map_check_uses_a_browser_readable_file_uri(tmp_path):
    # The web interface works on resolve_path() folders (long-path prefix on Windows); the headless
    # map check must still hand the browser a plain file:/// URI, or it renders an error page.
    from multi_hazard_pipeline.core import resolve_path
    from segment_mapping.deliver import _plain_path

    page = resolve_path(tmp_path / "segments_map.html")
    assert not _plain_path(page).startswith("\\\\?\\")
    assert Path(_plain_path(page)).as_uri().startswith("file:///")
    assert _plain_path(Path("\\\\?\\UNC\\server\\share\\map.html")) == "\\\\server\\share\\map.html"


class CroppedTerrainAndBisectionTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = _make_run(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cropped_channel_height_matches_full_dem_and_fast_bisection(self):
        from scipy.ndimage import label
        from scipy.spatial import cKDTree
        from shapely.geometry import LineString
        from segment_mapping.build import evaluate_parameter
        from segment_mapping.terrain import ChannelHeightModel, FlowModel

        dem = self.run.dem()
        line = LineString([(1000, 100), (1000, 700)])
        model = ChannelHeightModel(dem, [line], max_dist_m=200)
        self.assertLess(model._local_shape[0], dem.shape[0])
        self.assertLess(model._local_shape[1], dem.shape[1])

        # Reference full-DEM computation
        d = np.r_[np.arange(0, line.length, dem.res), line.length]
        pts = [(p.x, p.y) for p in (line.interpolate(float(v)) for v in d)]
        zs = [dem.window_min(x, y, 8.0) for x, y in pts]
        rr, cc = np.where(dem.mask(model.zone) & dem.valid)
        xs, ys = dem.xy(rr, cc)
        dist, idx = cKDTree(np.array(pts)).query(np.c_[xs, ys])
        rel = dem.z[rr, cc] - np.asarray(zs)[idx]
        seed = np.zeros(dem.shape, bool)
        near = dist <= max(8.0, dem.res)
        seed[rr[near], cc[near]] = True
        for h in (0.0, 2.0, 10.0, 25.0):
            use = (rel <= h) & (dist <= 200)
            m = np.zeros(dem.shape, bool)
            m[rr[use], cc[use]] = True
            lab, _ = label(m, structure=np.ones((3, 3)))
            keep = np.unique(lab[seed & m])
            keep = keep[keep > 0]
            ref_mask = np.isin(lab, keep) & m
            self.assertTrue(np.array_equal(model.mask(h), ref_mask), f"mask mismatch at h={h}")
            self.assertAlmostEqual(model.area_ha(h), float(ref_mask.sum()) * (dem.res ** 2) / 1e4, places=9)

        # Fast bisection uses raster-space terrain_area_ha and polygonizes only once
        ev = Evaluator(self.run, _spec())
        expr = {"terrain": {"channels": [{"reach": {"chainage": "hm", "from": 0, "to": 6}}], "max_dist_m": 300, "height_m": "$param"}}
        self.assertIsNotNone(ev.terrain_area_ha(expr, 5.0))
        self.assertIsNone(ev.terrain_area_ha({"buffer": {"geom": "bridge", "width": "$param"}}, 6.0))
        orig_geom = ChannelHeightModel.geom
        geom_calls = []

        def spy_geom(self_m, h_val):
            geom_calls.append(h_val)
            return orig_geom(self_m, h_val)

        ChannelHeightModel.geom = spy_geom
        try:
            g, fit = evaluate_parameter(ev, expr, {"fit_area_ha": 3.0, "bounds": [0, 60], "tolerance_pct": 5}, label="2a")
        finally:
            ChannelHeightModel.geom = orig_geom
        self.assertEqual(len(geom_calls), 1)
        self.assertTrue(g.is_valid and not g.is_empty)
        self.assertLessEqual(abs(fit["error_pct"]), 5.0)
        self.assertAlmostEqual(fit["fitted_ha"], g.area / 1e4, places=5)

        # FlowModel cropped bounds matches full-DEM D8 watershed inside the cropped window
        fm_full = FlowModel(dem)
        fm_crop = FlowModel(dem, bounds=(500, 50, 1500, 1950))
        r_full, c_full = fm_full.snap(1000, 500, 20)
        r_crop, c_crop = fm_crop.snap(1000, 500, 20)
        self.assertEqual(r_crop, r_full)
        self.assertLessEqual(abs(int(c_crop) - int(c_full)), 1)
        ws_crop = fm_crop.watershed(r_crop, c_crop)
        ws_full = fm_full.watershed(r_crop, c_crop)
        r0, r1, c0, c1 = fm_crop._window
        self.assertEqual(ws_crop.shape, dem.shape)
        self.assertTrue(np.array_equal(ws_crop[r0:r1, c0:c1], ws_full[r0:r1, c0:c1]))
        self.assertFalse(ws_crop[:r0, :].any() or ws_crop[r1:, :].any())

    def test_negative_height_for_convex_alluvial_fan(self):
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import LineString
        from segment_mapping.build import evaluate_parameter
        from segment_mapping.terrain import ChannelHeightModel, Dem

        xs = np.arange(0, 1000, 5) + 2.5
        ys = np.arange(1000, 0, -5) - 2.5
        X, Y = np.meshgrid(xs, ys)
        z = (1000 + 0.01 * Y - 0.02 * np.abs(X - 500)).astype("float32")
        fan_tif = self.tmp / "data_raw/fan.tif"
        with rasterio.open(fan_tif, "w", driver="GTiff", width=200, height=200, count=1, dtype="float32",
                           crs=CRS, transform=from_origin(0, 1000, 5, 5)) as ds:
            ds.write(z, 1)
        dem = Dem(fan_tif, name="fan")
        line = LineString([(500, 100), (500, 500)])
        model = ChannelHeightModel(dem, [line], max_dist_m=200)
        self.assertGreater(model.area_ha(0.0), 10.0)
        self.assertGreater(model.area_ha(-1.5), 0.0)
        self.assertLess(model.area_ha(-1.5), model.area_ha(0.0))

        self.run.register_raster("fan", "data_raw/fan.tif")
        ev = Evaluator(self.run, {"refs": {"fan_line": {"line": [[500, 100], [500, 500]]}}})
        expr = {"terrain": {"dem": "fan", "channels": ["fan_line"], "max_dist_m": 200, "height_m": "$param"}}
        g, fit = evaluate_parameter(ev, expr, {"fit_area_ha": 10.0, "bounds": [-2, 60], "tolerance_pct": 5}, label="fan")
        self.assertTrue(g.is_valid and not g.is_empty)
        self.assertLess(fit["parameter_value"], 0.0)
        self.assertLessEqual(abs(fit["error_pct"]), 5.0)


class RawPunctuationQuoteTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = _make_run(self.tmp)
        write_json(self.tmp / "data_raw/report_text.json", [
            dict(pdf_page=1, printed_page=10,
                 text="Zwischen hm 4 – hm 6 traten „Lochmure“-Ablagerungen im Bereich 2015 – 2016 auf.\n"
                      "Tiefenund Seitenerosion zwischen hm 8 – hm 12 entlang des gesamten Grabenlaufes.\n"),
        ])
        self.run = Run(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_resolve_quote_preserves_endash_and_quotes(self):
        q = resolve_quote(self.run, {"text": "Zwischen hm 4 - hm 6 traten Lochmure-Ablagerungen im Bereich 2015 - 2016 auf."})
        self.assertTrue(q["verified"], q)
        self.assertIn("hm 4 – hm 6", q["text"])
        self.assertIn("2015 – 2016", q["text"])
        self.assertIn("„Lochmure“", q["text"])

        # Tolerant loose match also preserves original en-dash
        q_loose = resolve_quote(self.run, {"text": "Tiefen- und Seitenerosion zwischen hm 8 - hm 12 entlang des gesamten Grabenlaufes."})
        self.assertTrue(q_loose["verified"], q_loose)
        self.assertIn("hm 8 – hm 12", q_loose["text"])

    def test_import_text_handles_missing_and_synthetic_pdf_tables(self):
        from segment_mapping.report import import_text

        (self.tmp / "fake.pdf").write_bytes(b"%PDF-1.4 broken")
        self.run.config["report"] = str(self.tmp / "fake.pdf")
        self.run.save_config()
        info = import_text(Run(self.tmp), [dict(text="Seite 10\nTesttext.\n")])
        self.assertEqual(info["tables"], 0)
        self.assertEqual(json.loads((self.tmp / "data_raw/report_tables.json").read_text(encoding="utf-8")), [])


class FactsDiscoveryTests(TestCase):
    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import LineString, Point, Polygon
        from segment_mapping.facts import Facts

        self.tmp = Path(tempfile.mkdtemp())
        self.run = _make_run(self.tmp)
        write_json(self.tmp / "data_raw/report_text.json", [
            dict(pdf_page=1, printed_page=10,
                 text="Im Testbach kam es bei der Moosangerbrücke und beim Sägewerksgebäude zu Schäden.\n"
                      "Der Hochwasserabfluss erreichte die Hauptfluss-Pegelstelle bei km 12,5.\n"
                      "Die Bodenzeitung berichtete später darüber.\n"),
        ])
        streams = gpd.GeoDataFrame(
            {"NAME": ["Testbach", "Nebenbach", "Culvertbach", "Hauptfluss"]},
            geometry=[
                LineString([(1000, 1900), (1000, 100)]),
                LineString([(1300, 900), (1000, 700)]),        # tributary inside catchment, 0 m gap
                LineString([(1300, 1200), (1080, 1000)]),      # culverted tributary inside catchment, 80 m gap
                LineString([(100, 100), (1900, 100)]),         # receiving river (>1000 m), touching Testbach mouth
            ],
            crs=CRS,
        )
        self.run.write_layer("streams", streams)
        bridges = gpd.GeoDataFrame(
            {"NAME": ["Testbrücke", "Nebenbrücke", "Flussbrücke"]},
            geometry=[
                LineString([(990, 500), (1010, 500)]),         # on Testbach
                LineString([(1145, 790), (1155, 810)]),        # on Nebenbach (added from catchment)
                LineString([(500, 90), (500, 110)]),           # on Hauptfluss (added as receiving river)
            ],
            crs=CRS,
        )
        self.run.write_layer("bridges", bridges)
        local_roads = gpd.GeoDataFrame(
            {"CLASS": ["municipal", "municipal", "far"]},
            geometry=[
                LineString([(940, 500), (1000, 500)]),         # crosses Testbach at hm 4 (left half)
                LineString([(1000, 500), (1060, 500)]),        # crosses Testbach at hm 4 (right half -> grouped)
                LineString([(100, 1800), (150, 1800)]),        # far away (>300 m from stream and catchment)
            ],
            crs=CRS,
        )
        self.run.write_layer("local_roads", local_roads)
        river_km = gpd.GeoDataFrame(
            {"FLUSSKM": ["12.5", "99.0"], "GEW_NAME": ["Hauptfluss", "Hauptfluss"]},
            geometry=[
                LineString([(700, 95), (700, 105)]),           # tick line on Hauptfluss -> Point candidate
                Point(1800, 100),                              # unmentioned km
            ],
            crs=CRS,
        )
        self.run.write_layer("river_km", river_km)
        places = gpd.GeoDataFrame(
            {"NAME": ["Moosanger", "Sägewerk", "Boden"]},
            geometry=[Point(1020, 520), Point(1040, 600), Point(1050, 700)],
            crs=CRS,
        )
        self.run.write_layer("places", places)
        self.run.config["package"] = {
            "name": "test",
            "layers": {
                "catchments": {"role": "catchment", "name_field": "NAME"},
                "streams": {"role": "streams", "name_field": "NAME"},
                "bridges": {"role": "bridges", "name_field": "NAME"},
                "local_roads": {"role": "roads"},
                "river_km": {"role": "stream_km"},
                "places": {"role": "names", "name_field": "NAME"},
            },
        }
        self.run.save_config()
        self.facts = Facts(Run(self.tmp)).build()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_bridges_on_tributary_and_receiving_river_discovered(self):
        bridges = {c["name"]: c for c in self.facts["candidates"] if c["kind"] == "bridges"}
        self.assertIn("Nebenbrücke", bridges)
        self.assertIn("Flussbrücke", bridges)
        self.assertIn("crosses", bridges["Nebenbrücke"]["facts"])
        self.assertIn("crosses", bridges["Flussbrücke"]["facts"])

    def test_unnamed_local_roads_crossing_stream_surfaced(self):
        roads = [c for c in self.facts["candidates"] if c["kind"] == "roads" and c["layer"] == "local_roads"]
        self.assertEqual(len(roads), 1, roads)
        road = roads[0]
        self.assertIn("crossing Testbach", road["name"])
        self.assertIn("hm 4.0", road["name"])
        self.assertIn("crosses", road["facts"])
        self.assertIn("near_stream", road["facts"])

    def test_stream_km_indexed_when_mentioned(self):
        skms = [c for c in self.facts["candidates"] if c["kind"] == "stream_km"]
        self.assertEqual(len(skms), 1, skms)
        m = skms[0]
        self.assertTrue(m["id"].startswith("M"))
        self.assertEqual(m["geom_type"], "Point")
        self.assertIn("12.5", m["name"])
        self.assertIn("near_stream", m["facts"])

    def test_strict_german_compound_prefix_matching(self):
        places = {c["name"] for c in self.facts["candidates"] if c["kind"] == "names"}
        self.assertIn("Moosanger", places)
        self.assertIn("Sägewerk", places)
        self.assertNotIn("Boden", places)  # Bodenzeitung is not a hazard/infrastructure compound

    def test_culverted_tributary_within_100m_detected(self):
        streams = {c["name"]: c for c in self.facts["candidates"] if c["kind"] == "streams"}
        main = streams["Testbach"]
        culv = streams["Culvertbach"]
        self.assertEqual(culv["facts"].get("flows_into"), main["id"])
        self.assertAlmostEqual(culv["facts"].get("confluence_gap_m"), 80.0, places=1)
        trib_entry = next(t for t in main["facts"]["tributaries"] if t["stream"] == culv["id"])
        self.assertAlmostEqual(trib_entry["confluence_gap_m"], 80.0, places=1)


class AdaptiveTemplateTests(TestCase):
    def test_adaptive_max_dist_flag_and_valley_floor_river_endpoints(self):
        from segment_mapping.templates import Compiler

        facts = {"candidates": [
            {"id": "S1", "kind": "streams", "name": "Testbach", "expr": {}, "layer": "streams"},
            {"id": "S2", "kind": "streams", "name": "ReceivingRiver", "expr": {}, "layer": "streams"},
            {"id": "C1", "kind": "catchment", "name": "Testbach EZG", "expr": {}, "layer": "catchments"},
        ]}
        comp = Compiler(facts, {"main_stream": "S1", "receiving_river": "S2", "catchment": "C1", "named_features": []}, {}, chainage=True)

        # Fitting without explicit max_dist_m keeps 50 m default initially and enables adaptive_max_dist fallback + [-2, 60] bounds
        ans = {"method": "reach_corridor", "args": {"from_point": "hm:0", "to_point": "hm:4"},
               "parameter": {"report_area_ha": 8.0, "fit_report_area": True, "basis": "report_value"},
               "is_hypo": 0, "confidence": "medium", "reason_is_hypo": "reported area", "reason_confidence": "reach"}
        part = comp.compile_part("2", "2a", ans)
        self.assertEqual(part["geometry"]["terrain"]["max_dist_m"], 50.0)
        self.assertTrue(part["parameter"].get("adaptive_max_dist"))
        self.assertEqual(part["parameter"]["bounds"], [-2, 60])

        # auto_fit=True also enables adaptive_max_dist when unset
        auto_ans = {"method": "reach_corridor", "args": {"from_point": "hm:0", "to_point": "hm:4"},
                    "parameter": {"value": 2.0, "basis": "assumption", "report_area_ha": 2.73, "fit_report_area": False},
                    "is_hypo": 0, "confidence": "medium", "reason_is_hypo": "fan", "reason_confidence": "fan"}
        auto_part = comp.compile_part("2", "2a", auto_ans, adjust=True, auto_fit=True)
        self.assertEqual(auto_part["geometry"]["terrain"]["max_dist_m"], 50.0)
        self.assertTrue(auto_part["parameter"].get("adaptive_max_dist"))

        # Explicit max_dist_m disables adaptive override; non-fit reach_corridor keeps default 50 m
        explicit = comp.compile_part("2", "2a", {**ans, "args": {**ans["args"], "max_dist_m": 75}})
        self.assertEqual(explicit["geometry"]["terrain"]["max_dist_m"], 75.0)
        self.assertNotIn("adaptive_max_dist", explicit["parameter"])
        non_fit = comp.compile_part("2", "2a", {"method": "reach_corridor", "args": {"from_point": "hm:0", "to_point": "hm:4"},
                                                "parameter": {"value": 3.0, "basis": "assumption"},
                                                "is_hypo": 1, "confidence": "low"})
        self.assertEqual(non_fit["geometry"]["terrain"]["max_dist_m"], 50.0)

        # valley_floor resolves 'mouth'/'source' on args.river (not 'main') and sets adaptive_max_dist when fitting
        vf_ans = {"method": "valley_floor", "args": {"river": "S2", "upstream": "confluence:S1", "downstream": "mouth"},
                  "parameter": {"report_area_ha": 2.73, "fit_report_area": True, "basis": "report_value"},
                  "is_hypo": 0, "confidence": "medium", "reason_is_hypo": "fan", "reason_confidence": "fan"}
        vf_part = comp.compile_part("2", "2b", vf_ans)
        self.assertEqual(vf_part["geometry"]["terrain"]["channels"][0]["between"]["to"], {"start": "S2"})
        self.assertTrue(vf_part["parameter"].get("adaptive_max_dist"))

    def test_evaluate_parameter_adapts_max_dist_widening_and_tightening(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import LineString, Point
        from segment_mapping.build import evaluate_parameter
        from segment_mapping.terrain import ChannelHeightModel, Dem

        with tempfile.TemporaryDirectory() as tmp:
            # 10 m grid, 600 m x 600 m: channel along x=300, y=100..500 (400 m long)
            # Gentle slope within |x-300| <= 120 m (z = 100 + 0.05*|dx|), then sudden drop to z=99.0 beyond |dx| > 140 m
            # (simulating a convex alluvial fan bordering a lower receiving-river valley floor).
            nx = ny = 60
            res = 10.0
            xs = (np.arange(nx) + 0.5) * res
            ys = 600.0 - (np.arange(ny) + 0.5) * res
            xx, _ = np.meshgrid(xs, ys)
            dx = np.abs(xx - 300.0)
            z = np.where(dx <= 140.0, 100.0 + 0.05 * dx, 99.0)
            dem_path = Path(tmp) / "fan.tif"
            with rasterio.open(
                dem_path, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float64",
                crs="EPSG:32632", transform=from_origin(0.0, 600.0, res, res),
            ) as ds:
                ds.write(z, 1)
            dem = Dem(dem_path)
            channel = LineString([(300.0, 100.0), (300.0, 500.0)])

            # Degenerate Point part is skipped cleanly by ChannelHeightModel alongside a valid line
            chm = ChannelHeightModel(dem, [Point(300.0, 100.0), channel], max_dist_m=50.0)
            self.assertGreater(chm.area_ha(5.0), 0.0)

            class _FakeEv:
                def __init__(self):
                    self._models = {}

                def _model(self, terr):
                    key = (float(terr["max_dist_m"]), str(terr.get("within")))
                    if key not in self._models:
                        within = channel.buffer(float(terr["max_dist_m"]), cap_style="flat") if terr.get("within") else None
                        self._models[key] = ChannelHeightModel(dem, [channel], float(terr["max_dist_m"]), within=within)
                    return self._models[key]

                def terrain_area_ha(self, expr, param=None):
                    return self._model(expr["terrain"]).area_ha(float(param))

                def geom(self, expr, param=None):
                    return self._model(expr["terrain"]).geom(float(param))

            ev = _FakeEv()
            # 1) Widening: target 6.0 ha exceeds 400 m x 100 m = 4.0 ha capacity at max_dist_m=50 -> widens to 100 m
            expr_narrow = {"terrain": {"channels": ["S1"], "max_dist_m": 50.0, "height_m": "$param"}}
            param = {"name": "height_above_channel_m", "unit": "m", "fit_area_ha": 6.0, "bounds": [-2, 60],
                     "tolerance_pct": 25.0, "adaptive_max_dist": True}
            geom_w, fit_w = evaluate_parameter(ev, expr_narrow, param, label="widen")
            self.assertGreater(fit_w["fitted_max_dist_m"], 50.0)
            self.assertLessEqual(abs(fit_w["error_pct"]), 10.0)
            self.assertAlmostEqual(geom_w.area / 1e4, 6.0, delta=0.5)

            # 2) Tightening: at max_dist_m=280, connecting across dx=140 jumps straight into the z=99 valley floor
            # (causing a huge step jump past 2.5 ha if a higher threshold bridges it). Force step jump by raising a levee at dx=130.
            z_levee = np.where(dx <= 10.0, 100.0, np.where(dx <= 120.0, 100.0 + 0.03 * dx, np.where(dx <= 130.0, 100.5, 99.0)))
            with rasterio.open(
                dem_path, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float64",
                crs="EPSG:32632", transform=from_origin(0.0, 600.0, res, res),
            ) as ds:
                ds.write(z_levee, 1)
            dem = Dem(dem_path)
            ev._models.clear()
            expr_wide = {
                "terrain": {
                    "channels": ["S1"],
                    "max_dist_m": 280.0,
                    "within": {"buffer": {"geom": "S1", "distance": 280.0, "cap": "flat"}},
                    "height_m": "$param",
                }
            }
            param_t = {"name": "height_above_channel_m", "unit": "m", "fit_area_ha": 2.5, "bounds": [-2, 60],
                       "tolerance_pct": 25.0, "adaptive_max_dist": True}
            geom_t, fit_t = evaluate_parameter(ev, expr_wide, param_t, label="tighten")
            self.assertLessEqual(abs(fit_t["error_pct"]), 25.0)
            self.assertAlmostEqual(geom_t.area / 1e4, 2.5, delta=0.6)
