import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from export_mesh import mesh_triangles_in_world
from organic import OrganicSettings, optimize_organic, thickness_metrics
from organic_validation import ShadowValidation, mesh_metrics, read_stl
from render import render_mesh_shadow
from run_pipeline import run_pipeline
from shadow_source import build_sources
from voxel_ops import make_voxel_centers


class OrganicTests(unittest.TestCase):
    def test_default_stl_unchanged_and_organic_export_validated_against_original_targets(self):
        size = 30
        span = 60.
        pitch = span / size
        y, x = np.ogrid[:size, :size]
        target = (x - 14.5)**2 + (y - 14.5)**2 < 9.5**2
        config = OrganicSettings(smoothness=1.2, silhouette_iou=.95, minimum_thickness=pitch * 2,
                                 iterations=3, strategy="shadow-aware")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "target.png"
            Image.fromarray(np.where(target, 0, 255).astype(np.uint8)).save(image)
            common = dict(view_paths=[image] * 3, grid=size, world_size=span, opt_iters=0,
                          log=lambda _: None)
            original = run_pipeline(**common, output_dir=root / "original")
            optimized = run_pipeline(**common, output_dir=root / "optimized", organic_variants={"test": config})
            self.assertNotIn("organic", original)
            self.assertEqual(Path(original["hull_stl_path"]).read_bytes(),
                             Path(optimized["hull_stl_path"]).read_bytes())
            variant = optimized["organic"]["test"]
            self.assertIsNotNone(variant["stl_path"])
            metrics = json.loads(Path(variant["metrics_path"]).read_text())
            mesh = read_stl(Path(variant["stl_path"]).read_bytes())
            measured = mesh_metrics(mesh)
            self.assertTrue(measured["manifold"])
            self.assertTrue(measured["winding_consistent"])
            self.assertEqual(measured["components"], 1)
            self.assertEqual(measured["degenerate_faces"], 0)
            self.assertLess(measured["roughness"], metrics["baseline"]["geometry"]["roughness"])
            triangles = mesh_triangles_in_world(mesh, span, pitch)
            for src, view in zip(build_sources([target] * 3, span), variant["views"]):
                actual = render_mesh_shadow(triangles, src)
                self.assertEqual(view["missing_pixels"], int((target & ~actual).sum()))
                self.assertEqual(view["extra_pixels"], int((actual & ~target).sum()))
                self.assertGreaterEqual(view["iou"], .95)

    def test_oblique_frame_and_impossible_thickness_keep_baseline(self):
        size = 18
        hull = np.zeros((size,) * 3, dtype=bool)
        hull[4:14, 4:14, 4:14] = True
        data = trimesh.voxel.ops.matrix_to_marching_cubes(hull).export(file_type="stl")
        mesh = read_stl(data)
        source, = build_sources([np.zeros((size, size), dtype=bool)], size, directions=[(1, 1, 0)])
        source.image = render_mesh_shadow(mesh_triangles_in_world(mesh, size, 1), source)
        with tempfile.TemporaryDirectory() as tmp:
            result = optimize_organic(hull, make_voxel_centers(size, size, size, size), [source], data, size, 1.,
                                      OrganicSettings(strategy="sdf", minimum_thickness=100), tmp)
            self.assertIsNone(result["stl_path"])
            self.assertFalse((Path(tmp) / "shadow_organic.stl").exists())
            report = json.loads(Path(result["metrics_path"]).read_text())
            self.assertEqual(report["axis_aligned_guides"], 0)
            self.assertEqual(report["selected"]["views"][0]["iou"], 1.)
            self.assertIn("mesh_or_thickness", report["rejections"])

    def test_rejects_an_eroded_connector_and_pinched_vertex(self):
        hull = np.zeros((20, 12, 12), dtype=bool)
        hull[2:8, 3:9, 3:9] = True
        hull[12:18, 3:9, 3:9] = True
        hull[8:12, 5, 5] = True
        self.assertEqual(thickness_metrics(hull, 1., 2.)["core_components"], 2)
        box = trimesh.creation.box()
        other = box.copy().apply_translation((1, 1, 1))
        mesh = trimesh.util.concatenate((box, other))
        stats = mesh_metrics(read_stl(mesh.export(file_type="stl")))
        self.assertTrue(stats["watertight"])
        self.assertFalse(stats["manifold"])

    def test_detail_guard_rejects_a_lost_small_island_at_high_iou(self):
        target = np.zeros((30, 30), dtype=bool)
        target[3:25, 3:25] = True
        target[27, 27] = True
        actual = target.copy()
        actual[27, 27] = False
        source, = build_sources([target], 1.)
        guard = ShadowValidation([source])
        score = dict(iou=.998, area_iou=.998, thin_recall=.99,
                     hole_preservation=None, boundary_p95_px=0., target_pixels=int(target.sum()))
        self.assertIn("lost_island_or_hole", guard.regressions(
            [score], [actual], [score], [target], .99, 0.))


if __name__ == "__main__":
    unittest.main()
