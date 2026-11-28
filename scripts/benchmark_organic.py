"""Build STL, render, shadow, and metrics comparisons for organic presets."""

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import replace
from html import escape
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from organic import ORGANIC_PRESETS, _extract
from organic_validation import read_stl
from export_mesh import mesh_triangles_in_world
from render import render_mesh_shadow
from run_pipeline import run_pipeline
from shadow_source import build_sources


WORLD_SIZE = 80.
CAMERAS = {"three-quarter": (1.4, .95, 1.55), "reverse": (-1.45, .70, 1.22),
           "low": (.85, .36, -1.7)}
LIBRARY_CASES = {"library-049": (0, 4, 9), "library-012": (0, 1, 2)}


def reference_views(root, case, size):
    """Freeze target pixels from independent high-resolution implicit solids."""
    grid = 136
    t = (np.arange(grid, dtype=np.float32) + .5) / grid - .5
    x, y, z = np.meshgrid(t, t, t, indexing="ij", sparse=True)
    if case == "rounded-control":
        field = .307 - np.sqrt(x*x + y*y + z*z)
    else:
        # Smooth union of offset, tilted lobes. Two lobes reach around a
        # shallow valley, and each contributes to the target projections.
        def lobe(cx, cy, cz, major, height, depth, tilt):
            return 1 - np.sqrt(((x - cx + tilt * (y - cy)) / major)**2
                               + ((y - cy) / height)**2
                               + ((z - cz - .4 * (x - cx)) / depth)**2)

        parts = [lobe(-.12, -.05, .04, .24, .28, .19, -.45),
                 lobe(.11, .13, -.08, .19, .25, .17, .30),
                 lobe(.14, -.15, .11, .18, .17, .21, -.38)]
        field = np.logaddexp.reduce(np.stack(parts) * 11, axis=0) / 11
    mesh = read_stl(_extract(field, np.zeros(3), WORLD_SIZE / grid))
    triangles = mesh_triangles_in_world(mesh, WORLD_SIZE, WORLD_SIZE / grid)
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, src in enumerate(build_sources([np.zeros((size, size), dtype=bool)] * 3, WORLD_SIZE)):
        path = root / f"view{i}.png"
        raster = render_mesh_shadow(triangles, src)
        Image.fromarray(np.where(raster, 0, 255).astype(np.uint8)).save(path)
        paths.append(path)
    return paths


def render_stl(stl, output, pitch, focus, parallel_scale):
    import pyvista as pv

    mesh = pv.read(stl).clean()
    mesh.translate(np.full(3, (pitch - WORLD_SIZE) / 2), inplace=True)
    plotter = pv.Plotter(off_screen=True, window_size=(530, 470), lighting="none")
    try:
        plotter.set_background("#e8e6e2")
        plotter.add_mesh(mesh, color="#bcb9b3", smooth_shading=True, ambient=.24,
                         diffuse=.78, specular=.14, specular_power=22)
        for position, intensity in [((1, 2, 1.5), .72), ((-1.6, .6, .35), .38),
                                    ((.1, 1., -2), .35)]:
            plotter.add_light(pv.Light(position=np.array(position) * WORLD_SIZE,
                                       focal_point=focus, intensity=intensity))
        plotter.enable_anti_aliasing("ssaa")
        for name, offset in CAMERAS.items():
            plotter.camera_position = [focus + np.array(offset) * WORLD_SIZE, focus, (0, 1, 0)]
            plotter.camera.parallel_projection = True
            plotter.camera.parallel_scale = parallel_scale
            plotter.render()
            plotter.screenshot(output / f"{name}.png")
    finally:
        plotter.close()


def count_intersections(mesh):
    """Count intersections between STL triangles that share no vertex."""
    import pyvista as pv
    from vtkmodules.vtkCommonCore import vtkIdList
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator, vtkTriangle

    poly = pv.PolyData(mesh.vertices, np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)))
    locator = vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    candidates = vtkIdList()
    triangles = mesh.triangles
    bounds = np.stack((triangles.min(axis=1), triangles.max(axis=1)), axis=2).reshape(-1, 6)
    count = 0
    for i, box in enumerate(bounds):
        locator.FindCellsWithinBounds(box, candidates)
        nearby = np.fromiter((candidates.GetId(j) for j in range(candidates.GetNumberOfIds())), dtype=int)
        nearby = nearby[nearby > i]
        disjoint = ~(mesh.faces[nearby, :, None] == mesh.faces[i, None, :]).any(axis=(1, 2))
        for j in nearby[disjoint]:
            count += vtkTriangle.TrianglesIntersect(*triangles[i], *triangles[j])
    return count


def run_case(root, case, grid, size, ablation, render, *, view_paths=None):
    folder = root / case
    folder.mkdir(parents=True, exist_ok=True)
    if view_paths is not None:
        paths = view_paths
    elif case in LIBRARY_CASES:
        paths = [ROOT / "inputs" / f"view{i}.png" for i in LIBRARY_CASES[case]]
    else:
        paths = reference_views(folder / "targets", case, size)
    variants = dict(ORGANIC_PRESETS)
    if ablation:
        for strategy in ("sdf", "pruned-sdf", "shadow-aware", "medial"):
            variants[f"trial-{strategy}"] = replace(variants["moderate"], strategy=strategy)
        for threshold in (.99, .98, .95):
            variants[f"iou-{int(threshold * 100)}"] = replace(variants["aggressive"], silhouette_iou=threshold)
    np.random.seed(0)
    with (folder / "pipeline.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        result = run_pipeline(paths, world_size=WORLD_SIZE, grid=grid, image_size_value=size,
                              output_dir=folder / "pipeline", organic_variants=variants)
    pitch = result["voxel_pitch"]
    original = folder / "original"
    original.mkdir(exist_ok=True)
    base_stl = original / "sculpture.stl"
    shutil.copyfile(result["hull_stl_path"], base_stl)
    for path in (folder / "pipeline" / "sim").glob("hull*.png"):
        shutil.copyfile(path, original / path.name.replace("hull_", "organic_"))
    geometry = read_stl(base_stl.read_bytes())
    focus = np.array(geometry.bounds.mean(axis=0)) + (pitch - WORLD_SIZE) / 2
    scale = WORLD_SIZE * .60
    if render:
        render_stl(base_stl, original, pitch, focus, scale)
    records, intersection_checks = [], {"original": count_intersections(geometry)}
    for name, variant in result["organic"].items():
        target = folder / name
        target.mkdir(exist_ok=True)
        source = Path(variant["metrics_path"]).parent
        settings = json.loads(Path(variant["metrics_path"]).read_text(encoding="utf-8"))
        if not records:
            settings["baseline"]["geometry"]["nonadjacent_intersections"] = intersection_checks["original"]
            (original / "metrics.json").write_text(json.dumps(settings["baseline"], indent=2), encoding="utf-8")
            records.append(("original", settings["baseline"], None, None, None))
        if not name.startswith(("trial-", "iou-")):
            stl = target / "sculpture.stl"
            shutil.copyfile(variant["stl_path"] or base_stl, stl)
            mesh = read_stl(stl.read_bytes())
            intersection_checks[name] = (count_intersections(mesh) if variant["stl_path"]
                                         else intersection_checks["original"])
            settings["selected"]["geometry"]["nonadjacent_intersections"] = intersection_checks[name]
            for image in source.glob("*.png"):
                shutil.copyfile(image, target / image.name)
            if render:
                render_stl(stl, target, pitch, focus, scale)
        (target / "metrics.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        selected = settings["selected"]
        records.append((name, selected, settings["applied"], settings["seconds"],
                        settings["settings"]["silhouette_iou"]))

    rows = []
    for name, stats, applied, seconds, goal in records:
        geometry = stats["geometry"]
        views = stats["views"]
        rows.append({
            "case": case, "variant": name, "applied": applied,
            "strategy": stats.get("strategy", "original"), "requested_iou": goal,
            **{f"view{i + 1}_{key}": view[key] for i, view in enumerate(views) for key in (
                "iou", "area_iou", "missing_pixels", "extra_pixels", "boundary_mean_px",
                "boundary_p95_px", "boundary_max_px", "thin_recall", "hole_preservation",
            )},
            **{key: value for key, value in geometry.items() if key not in ("bounds", "nonadjacent_intersections")},
            "nonadjacent_intersections": intersection_checks.get(name),
            **stats["thickness"], "seconds": seconds if seconds is not None else stats["seconds"],
        })
        print(case, name, f"{min(v['iou'] for v in views):.2%}",
              f"({stats.get('strategy', 'original')}, {rows[-1]['seconds']:.2f}s)", flush=True)
    return rows


def write_contact_sheet(root, case, results):
    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 23)
        detail_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        try:
            title_font = ImageFont.truetype("arial.ttf", 23)
            detail_font = ImageFont.truetype("arial.ttf", 15)
        except OSError:
            title_font = detail_font = ImageFont.load_default()
    width, gap = 270, 12
    panel = Image.new("RGB", (4 * width + 5 * gap, 606), "#f4f1eb")
    draw = ImageDraw.Draw(panel)
    draw.text((gap, gap), case.replace("-", " ").capitalize(), font=title_font, fill="#22211f")
    for column, name in enumerate(("original", *ORGANIC_PRESETS)):
        left = gap + column * (width + gap)
        result = results[name]
        label = name.capitalize()
        if result["applied"] is False:
            label += " · Original retained"
        scores = " / ".join(f"{result[f'view{i}_iou']:.2%}" for i in (1, 2, 3))
        draw.text((left, 53), label, font=title_font, fill="#22211f")
        draw.text((left, 83), scores, font=detail_font, fill="#54514e")
        for row, view in enumerate(("three-quarter", "reverse")):
            with Image.open(root / case / name / f"{view}.png") as image:
                panel.paste(image.resize((width, 239), Image.Resampling.LANCZOS), (left, 112 + row * 245))
    panel.save(root / case / "comparison.png")


def write_report(root, rows, renders):
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sections = []
    variants = ("original", *ORGANIC_PRESETS)
    for case in dict.fromkeys(row["case"] for row in rows):
        results = {row["variant"]: row for row in rows if row["case"] == case}
        if renders:
            write_contact_sheet(root, case, results)
        columns = []
        for name in variants:
            row = results[name]
            folder = f"{case}/{name}"
            applied = "Original STL retained" if row["applied"] is False else row["strategy"].replace("-", " ").capitalize()
            scores = " / ".join(f"{row[f'view{i}_iou']:.2%}" for i in (1, 2, 3))
            render_html = "".join(f'<img loading="lazy" src="{folder}/{camera}.png" alt="{camera} camera">'
                                  for camera in CAMERAS) if renders else ""
            shadows = "".join(f'<a href="{folder}/organic_view{i}_actual.png">'
                              f'<img src="{folder}/organic_view{i}_comparison.png" alt="View {i+1} error"></a>'
                              for i in range(3))
            metrics = f' · <a href="{folder}/metrics.json">Metrics</a>'
            columns.append(f'<article><h3>{name.capitalize()}</h3><p>{applied}<br>{scores}</p>'
                           f'<p><a href="{folder}/sculpture.stl">STL</a>{metrics}</p>{render_html}'
                           f'<div class="shadows">{shadows}</div></article>')
        trials = "".join(f'<li><a href="{case}/{name}/metrics.json">{name}</a></li>'
                         for name in results if name not in variants)
        sections.append(f"<section><h2>{escape(case.replace('-', ' ').title())}</h2>"
                        f'<div class="models">{"".join(columns)}</div><ul>{trials}</ul></section>')
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Organic shadow sculpture experiment</title><style>
body{background:#f4f1eb;color:#22211f;font:16px system-ui;max-width:1320px;margin:0 auto;padding:24px}
h1,h2,h3{font-family:Georgia,serif} h1{font-size:2.4rem}
.models{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:12px;overflow:auto}
article{background:white;padding:12px}img{display:block;width:100%;margin:4px 0}
.shadows{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}.shadows img{image-rendering:pixelated}
a{color:#185254}section{margin:36px 0}
</style><h1>Organic shadow sculpture experiment</h1>
<p>Each column uses the same three cameras, scale, and lighting. The three view scores compare the exported STL to
the original targets. Shadow errors mark missing coverage in red and extra shadow in blue. Select any error map
to see its actual projection.</p><p><a href="comparison.csv">Download comparison CSV</a></p>"""
    (root / "report.html").write_text(page + "".join(sections) + "</html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    choices = ("rounded-control", "offset-lobes", *LIBRARY_CASES)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--cases", nargs="+", choices=choices)
    inputs.add_argument("--views", nargs=3, type=Path, metavar=("X", "Z", "Y"),
                        help="Compare four versions using three of your own input images")
    parser.add_argument("--grid", type=int, default=80)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--ablation", action="store_true", help="Also try standalone methods and fixed thresholds")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    rows = []
    for case in (("custom",) if args.views else (args.cases or choices)):
        rows.extend(run_case(root, case, args.grid, args.image_size or args.grid, args.ablation,
                             not args.no_render, view_paths=args.views))
    write_report(root, rows, not args.no_render)


if __name__ == "__main__":
    main()
