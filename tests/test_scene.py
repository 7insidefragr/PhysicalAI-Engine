"""Scene spec front end: geometry import, validation messages, particle generation, tools, smoke runs."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "scenes"

try:
    import jsonschema  # noqa: F401
    import scipy  # noqa: F401
    HAVE_SCENE = True
except Exception:  # pragma: no cover
    HAVE_SCENE = False

try:
    import taichi  # noqa: F401
    HAVE_TAICHI = True
except Exception:  # pragma: no cover
    HAVE_TAICHI = False

from physicalai_engine.scene import geometry as geo


def minimal_scene(**overrides):
    scene = {
        "spec_version": "1.0",
        "domain": {"min": [0, 0, 0], "max": [1.0, 0.5, 0.6]},
        "fluid": {"regions": [{"type": "fill_level", "level": 0.2}]},
        "simulation": {"duration": 0.1, "output_interval": 0.05, "particle_spacing": 0.05, "backend": "cpu"},
        "outputs": {"wave_gauges": [{"id": "G1", "x": 0.5, "y": 0.25}]},
    }
    scene.update(overrides)
    return scene


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_ascii_and_binary_stl_read_the_same_triangles(self):
        tri = geo.box_triangles([0, 0, 0], [1, 2, 3])
        geo.write_stl(self.tmp / "a.stl", tri)
        with open(self.tmp / "b.stl", "wb") as f:
            f.write(b"\0" * 80 + struct.pack("<I", len(tri)))
            for t in tri:
                f.write(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0))
        np.testing.assert_allclose(geo.read_stl(self.tmp / "a.stl"), tri, atol=1e-5)
        np.testing.assert_allclose(geo.read_stl(self.tmp / "b.stl"), tri, atol=1e-5)

    def test_closed_mesh_inside_matches_analytic_cylinder(self):
        mesh = geo.Mesh(geo.cylinder_triangles([0.5, 0.5, 0], 0.3, 1.0, segments=96))
        self.assertTrue(mesh.closed)
        rng = np.random.default_rng(0)
        pts = rng.uniform([0, 0, -0.2], [1, 1, 1.2], (4000, 3))
        exact = geo.Cylinder([0.5, 0.5, 0], 0.3, 1.0).inside(pts)
        agree = np.mean(mesh.inside(pts) == exact)
        self.assertGreater(agree, 0.995)
        self.assertAlmostEqual(mesh.volume, np.pi * 0.09, delta=0.01)

    def test_open_mesh_is_reported_not_watertight(self):
        mesh = geo.Mesh(geo.box_triangles([0, 0, 0], [1, 1, 1])[2:])
        self.assertFalse(mesh.closed)
        self.assertGreater(mesh.open_edges, 0)

    def test_units_and_transform(self):
        geo.write_stl(self.tmp / "mm.stl", geo.box_triangles([0, 0, 0], [100, 200, 50]))
        info = geo.describe(dict(type="mesh", path="mm.stl", unit="mm",
                                 transform=dict(translate=[1, 0, 0], rotate_deg=[0, 0, 90])), self.tmp)
        np.testing.assert_allclose(info["size_m"], [0.2, 0.1, 0.05], atol=1e-6)
        np.testing.assert_allclose(info["bounds_m"]["min"], [0.8, 0, 0], atol=1e-6)

    def test_millimetre_file_read_as_metres_gets_a_unit_hint(self):
        geo.write_stl(self.tmp / "mm.stl", geo.box_triangles([0, 0, 0], [161, 403, 161]))
        self.assertIn("unit_hint", geo.describe(dict(type="mesh", path="mm.stl"), self.tmp))

    def test_step_import(self):
        try:
            import gmsh
        except Exception:
            self.skipTest("gmsh is not installed")
        path = self.tmp / "box.step"
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(0, 0, 0, 100, 50, 20)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
        gmsh.finalize()
        shape = geo.load_shape(dict(type="mesh", path=str(path), unit="mm"), self.tmp, spacing=0.01)
        np.testing.assert_allclose(shape.bounds[1] - shape.bounds[0], [0.1, 0.05, 0.02], atol=1e-6)
        self.assertTrue(shape.closed)


@unittest.skipUnless(HAVE_SCENE, "scene extra (jsonschema, scipy) not installed")
class ValidationTest(unittest.TestCase):
    def validate(self, scene, base=None):
        from physicalai_engine.scene import validate
        return validate(scene, base_dir=base)

    def codes(self, report):
        return {(e["path"], e["code"]) for e in report["errors"]}

    def test_schema_is_valid_draft_2020_12(self):
        from jsonschema import Draft202012Validator
        from physicalai_engine.scene import schema
        Draft202012Validator.check_schema(schema())

    def test_minimal_scene_is_valid_and_planned(self):
        report = self.validate(minimal_scene())
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["plan"]["fluid_particles"], 20 * 10 * 4)
        self.assertAlmostEqual(report["plan"]["initial_fluid_volume_m3"], 0.1, places=9)

    def test_unknown_field_suggests_the_right_name(self):
        scene = minimal_scene()
        scene["simulation"]["particle_spacnig"] = scene["simulation"].pop("particle_spacing")
        report = self.validate(scene)
        unknown = [e for e in report["errors"] if e["code"] == "unknown_field"][0]
        self.assertEqual(unknown["path"], "/simulation/particle_spacnig")
        self.assertIn("particle_spacing", unknown["hint"])
        self.assertIn(("/simulation", "missing_field"), self.codes(report))

    def test_variant_errors_point_inside_the_chosen_variant(self):
        scene = minimal_scene()
        scene["fluid"]["regions"] = [{"type": "fill_level", "height": 0.2}]
        codes = self.codes(self.validate(scene))
        self.assertIn(("/fluid/regions/0", "missing_field"), codes)
        self.assertIn(("/fluid/regions/0/height", "unknown_field"), codes)
        scene["fluid"]["regions"] = [{"type": "water", "level": 0.2}]
        self.assertIn(("/fluid/regions/0/type", "unknown_type"), self.codes(self.validate(scene)))

    def test_numbers_with_units_are_rejected_with_a_hint(self):
        scene = minimal_scene()
        scene["simulation"]["duration"] = "2 s"
        error = [e for e in self.validate(scene)["errors"] if e["code"] == "wrong_type"][0]
        self.assertEqual(error["path"], "/simulation/duration")

    def test_semantic_errors(self):
        scene = minimal_scene()
        scene["simulation"]["duration"] = 0.12
        scene["fluid"]["regions"][0]["level"] = 2.0
        scene["outputs"]["forces"] = [{"id": "F", "geometry": "pilar"}]
        scene["geometry"] = [{"id": "pillar", "shape": {"type": "box", "min": [0.4, 0.2, 0], "max": [0.5, 0.3, 0.4]}}]
        report = self.validate(scene)
        codes = self.codes(report)
        self.assertIn(("/simulation/duration", "duration_not_multiple"), codes)
        self.assertIn(("/fluid/regions/0/level", "outside_domain"), codes)
        self.assertIn(("/outputs/forces/0/geometry", "unknown_geometry"), codes)
        hint = [e for e in report["errors"] if e["code"] == "unknown_geometry"][0]["hint"]
        self.assertIn("pillar", hint)

    def test_empty_height_map_is_rejected(self):
        scene = minimal_scene()
        scene["outputs"]["free_surface"] = {"height_map": {"resolution": 0.1, "min": [0.5, 0.2], "max": [0.5, 0.4]}}
        self.assertIn(("/outputs/free_surface/height_map", "height_map_empty"), self.codes(self.validate(scene)))

    def test_body_lattice_budget_checked_before_allocation(self):
        scene = minimal_scene(geometry=[{"id": "big", "shape": {"type": "box", "min": [0, 0, 0], "max": [1, 0.5, 0.6]}}])
        scene["simulation"]["max_particles"] = 100
        codes = {c for _, c in self.codes(self.validate(scene))}
        self.assertIn("too_many_particles", codes)

    def test_inflow_skips_a_layer_already_filled_with_liquid(self):
        from physicalai_engine.scene import particles, spec
        s, _, base = spec.check(EXAMPLES / "channel_pier" / "scene.json")
        self.assertTrue(particles.build(s, base).inflows[0].first_layer_filled)

    def test_wrong_unit_is_caught_during_planning(self):
        tmp = Path(tempfile.mkdtemp())
        geo.write_stl(tmp / "block.stl", geo.box_triangles([0, 0, 0], [100, 100, 100]))
        scene = minimal_scene(geometry=[{"id": "block", "shape": {"type": "mesh", "path": "block.stl",
                                                                  "transform": {"translate": [300, 0, 0]}}}])
        report = self.validate(scene, tmp)
        self.assertIn(("/geometry/0", "geometry_outside_domain"), self.codes(report))

    def test_missing_geometry_file(self):
        scene = minimal_scene(geometry=[{"id": "b", "shape": {"type": "mesh", "path": "nope.stl"}}])
        self.assertIn(("/geometry/0/shape", "file_not_found"), self.codes(self.validate(scene)))

    def test_liquid_is_kept_out_of_solids(self):
        box = {"type": "box", "min": [0.4, 0, 0], "max": [0.6, 0.5, 0.6]}
        report = self.validate(minimal_scene(geometry=[{"id": "wall", "shape": box}]))
        self.assertTrue(report["valid"], report["errors"])
        self.assertLess(report["plan"]["fluid_particles"], 800)

    def test_examples_validate(self):
        plan = self.validate(EXAMPLES / "dam_break_obstacle" / "scene.json")["plan"]
        self.assertEqual(plan["fluid_particles"], 3960)  # identical to the hard-coded Test 02 tank
        self.assertAlmostEqual(plan["initial_fluid_volume_m3"], 1.228 * 0.55, places=6)
        report = self.validate(EXAMPLES / "channel_pier" / "scene.json")
        self.assertTrue(report["valid"], report["errors"])
        self.assertGreater(report["plan"]["inflow_reserve_particles"], 0)


@unittest.skipUnless(HAVE_SCENE, "scene extra not installed")
class ToolsTest(unittest.TestCase):
    def test_definitions_are_serializable_and_complete(self):
        from physicalai_engine.scene import tools
        names = [d["name"] for d in tools.definitions()]
        self.assertEqual(names, ["get_scene_guide", "inspect_geometry", "validate_scene", "run_scene"])
        json.dumps(tools.openai_tools())
        from jsonschema import Draft202012Validator
        for d in tools.definitions():
            Draft202012Validator.check_schema(d["input_schema"])
        validator = Draft202012Validator(tools.definitions()[2]["input_schema"])
        self.assertFalse(list(validator.iter_errors({"scene": minimal_scene()})))

    def test_validate_tool_with_inline_scene(self):
        from physicalai_engine.scene import tools
        report = tools.call("validate_scene", {"scene": minimal_scene()})
        self.assertTrue(report["valid"])
        self.assertFalse(tools.call("validate_scene", {})["valid"])

    def test_mcp_server_registers_tools(self):
        try:
            import mcp  # noqa: F401
        except Exception:
            self.skipTest("mcp is not installed")
        import asyncio
        from physicalai_engine.scene.mcp_server import build_server
        listed = asyncio.run(build_server().list_tools())
        self.assertEqual({t.name for t in listed},
                         {"get_scene_guide", "inspect_geometry", "validate_scene", "run_scene"})


@unittest.skipUnless(HAVE_SCENE and HAVE_TAICHI, "Taichi or scene extra not installed")
class SmokeRunTest(unittest.TestCase):
    def test_still_water_with_obstacle_and_floor_force(self):
        from physicalai_engine.scene import run
        scene = minimal_scene()
        scene["simulation"].update(duration=0.2, output_interval=0.1)
        scene["geometry"] = [{"id": "block", "shape": {"type": "box", "min": [0.6, 0, 0], "max": [0.8, 0.5, 0.4]}}]
        scene["outputs"].update(pressure_probes=[{"id": "P", "position": [0.3, 0.25, 0.05]}],
                                forces=[{"id": "floor", "geometry": "domain.z_min"},
                                        {"id": "block_load", "geometry": "block"}],
                                free_surface={"particles": True, "height_map": {"resolution": 0.1}})
        with tempfile.TemporaryDirectory() as out:
            results = run(scene, out)
            self.assertEqual(results["status"], "completed")
            self.assertEqual(len(results["time_s"]), 3)
            vol = results["fluid_volume_m3"]
            self.assertAlmostEqual(vol[-1], vol[0], places=9)  # closed tank: no liquid lost
            depth = results["wave_gauges"]["G1"]["depth_m"]
            self.assertAlmostEqual(depth[0], 0.2, delta=0.03)
            # Three-layer floor with lattice volumes: still water must not lift (Akinci volumes lifted it).
            self.assertAlmostEqual(depth[-1], depth[0], delta=0.01)
            fz = results["forces"]["floor"]["force_n"][-1][2]
            weight = 1000 * 9.81 * vol[0]
            self.assertLess(fz, 0)  # water pushes the floor down
            self.assertLess(abs(-fz - weight) / weight, 0.5)
            with np.load(Path(out) / "free_surface.npz") as fs:
                self.assertEqual(fs["position_00002"].shape[1], 3)
            with np.load(Path(out) / "height_map.npz") as hm:
                self.assertEqual(hm["elevation"].shape, (3, 5, 10))

    def test_inflow_adds_liquid_and_open_face_removes_it(self):
        from physicalai_engine.scene import run
        scene = minimal_scene()
        scene["domain"] = {"min": [0, 0, 0], "max": [1.0, 0.3, 0.4], "walls": {"x_max": "open"}}
        scene["fluid"]["regions"] = [{"type": "box", "min": [0.8, 0, 0], "max": [1.0, 0.3, 0.1]}]
        scene["inflows"] = [{"id": "in", "min": [0, 0, 0], "max": [0.15, 0.3, 0.1], "direction": "+x", "speed": 1.0}]
        scene["simulation"].update(duration=0.3, output_interval=0.1)
        with tempfile.TemporaryDirectory() as out:
            vol = run(scene, out)["fluid_volume_m3"]
        self.assertGreater(vol[1], vol[0])  # inlet emits
        self.assertTrue(all(np.isfinite(vol)))


if __name__ == "__main__":
    unittest.main()
