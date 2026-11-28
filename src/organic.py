"""Experimental, shadow-constrained implicit sculpture generation."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import trimesh

from organic_medial import medial_blend
from organic_validation import ShadowValidation, mesh_metrics, read_stl
from postprocess_prune import fast_projection_prune
from projections import pixel_indices, project_points_orthographic, projected_mask
from simulate import make_comparison_image, save_bool_mask, save_grayscale


STRATEGIES = ("hybrid", "sdf", "pruned-sdf", "shadow-aware", "medial")


@dataclass(frozen=True)
class OrganicSettings:
    strength: float = .60
    smoothness: float = 1.8
    material_reduction: float = .45
    silhouette_iou: float = .99
    baseline_slack: float = .002
    minimum_thickness: float | None = None
    iterations: int = 5
    strategy: str = "hybrid"

    def __post_init__(self):
        ranges = {
            "strength": (0, 1), "smoothness": (.1, 8), "material_reduction": (0, 1),
            "silhouette_iou": (.5, 1), "baseline_slack": (0, .02), "iterations": (1, 20),
        }
        for name, (low, high) in ranges.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if self.minimum_thickness is not None and not (np.isfinite(self.minimum_thickness)
                                                        and self.minimum_thickness >= 0):
            raise ValueError("minimum_thickness must be finite and nonnegative")
        if not isinstance(self.iterations, int):
            raise ValueError("iterations must be an integer")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Organic strategy must be one of {STRATEGIES}")


ORGANIC_PRESETS = {
    "light": OrganicSettings(.35, 1.25, .20, .99, .002),
    "moderate": OrganicSettings(.65, 2.10, .50, .98, .005),
    "aggressive": OrganicSettings(.95, 3.20, .80, .95, .010, iterations=7),
}


def signed_distance(inside):
    return (ndi.distance_transform_edt(inside) - ndi.distance_transform_edt(~inside)
            - np.where(inside, .5, -.5)).astype(np.float32)


def rolling_ball_field(field, radius):
    """An implicit union of equal balls seeded in the material's deeper core."""
    core = field >= radius
    if not core.any():
        return field
    envelope = radius - ndi.distance_transform_edt(~core)
    envelope[core] = field[core]
    return envelope.astype(np.float32)


def thickness_metrics(inside, pitch, diameter):
    """Grid-resolved neck and thin-region indicators, in the solver's units."""
    clearance = ndi.distance_transform_edt(inside) - .5
    if diameter <= 0:
        return {"diameter_checked": 0., "core_components": None, "thin_fraction": None}
    radius = diameter / (2 * pitch)
    core = clearance >= radius - 1e-6
    components = ndi.label(core)[1]
    thin = inside.sum()
    if components:
        thin = np.count_nonzero(inside & (ndi.distance_transform_edt(~core) > radius + .75))
    return {"diameter_checked": float(diameter), "core_components": components,
            "thin_fraction": float(thin / max(1, inside.sum()))}


def _ray_guides(sources, start, shape, world_size, pitch):
    guides = []
    origin = (pitch - world_size) / 2
    for src in sources:
        axis = int(np.argmax(np.abs(src.direction)))
        if not np.isclose(abs(src.direction[axis]), 1., atol=1e-9, rtol=0):
            continue
        # The field's two transverse grid coordinates in the calibrated image frame.
        columns = [np.arange(lo, lo + length) * pitch + origin for lo, length in zip(start, shape)]
        columns[axis] = columns[axis][:1]
        points = np.stack(np.meshgrid(*columns, indexing="ij"), axis=-1).reshape(-1, 3)
        x, y, _, _ = project_points_orthographic(
            points, src.direction, src.up, src.world_center, src.world_size, src.image.shape,
        )
        # A one-cell background border handles targets that touch the image edge.
        target = signed_distance(np.pad(src.image, 1))
        reach = ndi.map_coordinates(target, [y + 1, x + 1], order=1, mode="constant", cval=-2.)
        spacing = src.world_size / max(1, max(src.image.shape) - 1)
        transverse = tuple(length for i, length in enumerate(shape) if i != axis)
        guides.append((axis, (reach.reshape(transverse) * spacing / pitch).astype(np.float32)))
    return guides


def restore_shadow_extrema(seed, guides, iterations, weight, bound):
    """Shape corrections act around tangencies, leaving hidden surfaces free."""
    field = seed.copy()
    for _ in range(iterations):
        update = np.zeros_like(field)
        for axis, target in guides:
            peak = field.max(axis=axis)
            desired = np.clip(target, -1.75, 1.75)
            error = np.clip(desired - peak, -1.15, 1.15)
            # Keep support for foreground already close to the seed, and avoid
            # flattening deep interior rays onto an arbitrary positive level.
            relevant = ((target < .95) & (peak > -.9) & (error < 0)
                        | (target > -.35) & (peak < .55) & (peak > -2.25) & (error > 0))
            correction = np.expand_dims(ndi.gaussian_filter(error * relevant, .45), axis)
            depth_from_peak = np.expand_dims(peak, axis) - field
            update += correction * np.exp(-.55 * depth_from_peak**2)
        field += (weight / max(1., len(guides) * .72)) * update
        np.clip(field, seed - 2.75, seed + 2.75, out=field)
        np.minimum(field, bound, out=field)
    return field


def _calibrate_medial_level(field, guides):
    offsets = []
    for axis, target in guides:
        residual = target - field.max(axis=axis)
        band = (np.abs(target) < 1.25) & (np.abs(residual) < 2.5)
        offsets.extend(residual[band])
    if not offsets:
        return field
    # Compensate broad shrinkage before making local tangency corrections.
    # The robust center keeps a single incompatible region from moving the
    # entire surface.
    return field + np.clip(np.median(offsets), -.85, 1.40)


def _extract(field, start, pitch):
    vertices, faces, _, _ = marching_cubes(field, level=0., gradient_direction="ascent", allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=(vertices.astype(float) + start) * pitch, faces=faces, process=False)
    return mesh.export(file_type="stl")


def _structurally_valid(metrics, thickness):
    return (metrics["volume"] > 0 and metrics["components"] == 1
            and metrics["manifold"] and metrics["winding_consistent"]
            and metrics["degenerate_faces"] == 0 and metrics["duplicate_faces"] == 0
            and (thickness["core_components"] is None
                 or thickness["core_components"] == 1 and thickness["thin_fraction"] <= .03))


def _aesthetic_gain(before, after, reduction):
    smooth = 1 - after["roughness"] / max(before["roughness"], 1e-8)
    volume = 1 - after["volume"] / max(before["volume"], 1e-8)
    area = 1 - after["surface_area"] / max(before["surface_area"], 1e-8)
    # Reward a bounded amount of material removal. Beyond it the optimizer
    # has no incentive to replace broad surfaces with spindly structures.
    target = .35 * reduction
    material = min(volume, target) - .25 * max(0., volume - target)
    return float(.52 * smooth + .34 * material + .14 * area)


def supported_seed(hull, centers, sources, layers):
    """Start broad smoothing from a thicker seed inside the available shadow."""
    new = ndi.binary_dilation(hull, iterations=layers) & ~hull
    locations = centers[new]
    keep = np.ones(len(locations), dtype=bool)
    if not len(locations):
        return hull
    for src in sources:
        present = projected_mask(pixel_indices(centers[hull], src), src.image.shape) | src.image
        ids = pixel_indices(locations, src)
        keep &= (ids >= 0) & present.ravel()[np.maximum(0, ids)]
    reinforced = hull.copy()
    reinforced.ravel()[np.flatnonzero(new)[keep]] = True
    return reinforced


def _proposals(original, pruned, reinforced, guide, settings, bound):
    methods = ("medial", "shadow-aware", "pruned-sdf", "sdf") if settings.strategy == "hybrid" else (settings.strategy,)
    if "medial" in methods:
        broad = medial_blend(original, guide, settings.strength, settings.iterations)
        if broad is not None:
            broad = _calibrate_medial_level(broad, guide)
            for mixture in (1., .82, .55):
                smooth = original + mixture * (broad - original)
                yield "medial-blend", 0., mixture, smooth
                corrected = restore_shadow_extrema(smooth, guide, settings.iterations, .85, bound)
                yield "medial-blend-shadow-aware", 0., mixture, corrected
    for method in methods:
        for scale in (1., .65, .36):
            sigma = settings.smoothness * scale * (.60 + .40 * settings.strength)
            seed = pruned if method in ("medial", "pruned-sdf") else original
            smooth = ndi.gaussian_filter(seed, sigma)
            if method == "medial":
                radius = max(1.2, settings.smoothness * (1 + 1.4 * settings.strength))
                core = rolling_ball_field(seed, radius)
                core = ndi.gaussian_filter(core, sigma)
                weight = .25 + .65 * settings.strength
                smooth += weight * np.clip(core - smooth, -2.5 * sigma, 0.)
            if method in ("medial", "shadow-aware"):
                smooth = restore_shadow_extrema(smooth, guide, settings.iterations,
                                                .60 + .38 * settings.strength, bound)
            yield method, sigma, 1., smooth
            # Backtrack toward the shape that already supports the original
            # shadows. The mixture still permits sub-voxel surface movement.
            retain = .55 if scale > .36 else .25
            yield method, sigma, retain, original + retain * (smooth - original)
    if reinforced is not None:
        for sigma in (.60, .95, 1.35):
            smooth = ndi.gaussian_filter(reinforced, sigma)
            corrected = restore_shadow_extrema(smooth, guide, settings.iterations, .70, bound)
            yield "reinforced-shadow-aware", sigma, 1., corrected
            yield "reinforced-shadow-aware", sigma, .60, original + .60 * (corrected - original)
            yield "reinforced-sdf", sigma, 1., smooth


def optimize_organic(hull, centers, sources, baseline_data, world_size, pitch, settings,
                     output_dir, *, baseline_seconds=None):
    tick = perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    diameter = 2 * pitch if settings.minimum_thickness is None else settings.minimum_thickness
    validator = ShadowValidation(sources)
    base_mesh = read_stl(baseline_data)
    base_info = mesh_metrics(base_mesh)
    base_views, base_masks = validator.measure(base_mesh, world_size, pitch)
    baseline = {"geometry": base_info, "views": base_views, "seconds": baseline_seconds,
                "thickness": thickness_metrics(np.pad(hull, 1), pitch, diameter)}

    halo = int(np.ceil(4 * settings.smoothness)) + 3
    limits, = ndi.find_objects(hull.astype(np.uint8))
    start = np.maximum([part.start - halo for part in limits], -2)
    stop = np.minimum([part.stop + halo for part in limits], np.array(hull.shape) + 2)
    slices = tuple(slice(a + 2, b + 2) for a, b in zip(start, stop))
    occupied = np.pad(hull, 2)[slices]
    original = signed_distance(occupied)
    guides = _ray_guides(sources, start, occupied.shape, world_size, pitch)
    bound = np.full(occupied.shape, np.inf, dtype=np.float32)
    for axis, (low, high, size) in enumerate(zip(start, stop, hull.shape)):
        coords = np.arange(low, high, dtype=np.float32)
        clearance = np.minimum(coords + .5, size - .5 - coords)
        np.minimum(bound, clearance.reshape(tuple(-1 if i == axis else 1 for i in range(3))), out=bound)

    pruned = original
    removed = 0
    if settings.strategy in ("hybrid", "medial", "pruned-sdf") and settings.material_reduction > 0:
        # Give shallow, redundant faces priority over deep load-bearing material.
        priority = np.zeros(hull.shape, dtype=np.float32)
        inner = tuple(slice(max(a, 0), min(b, n)) for a, b, n in zip(start, stop, hull.shape))
        outer = tuple(slice(max(a, 0) - a, min(b, n) - a) for a, b, n in zip(start, stop, hull.shape))
        deep = ndi.gaussian_filter(original, max(1., settings.smoothness))
        priority[inner] = np.clip(-deep[outer], -5., 3.)
        thinned, stats = fast_projection_prune(
            hull, centers, sources, max_passes=settings.iterations, verbose=False,
            max_remove_fraction_per_pass=.12 * settings.material_reduction,
            redundancy_threshold=4., removal_priority=priority,
        )
        removed = stats["bulk_removed"]
        pruned = signed_distance(np.pad(thinned, 2)[slices])

    reinforced = None
    if (settings.strategy == "hybrid" and diameter > 0
            and (baseline["thickness"]["core_components"] != 1 or baseline["thickness"]["thin_fraction"] > .03)):
        support = supported_seed(hull, centers, sources, layers=min(2, max(1, int(np.ceil(diameter / (2 * pitch))))))
        reinforced = signed_distance(np.pad(support, 2)[slices])
    trials, counts = [], Counter()
    winner = None
    if settings.strength > 0:
        for strategy, sigma, mixture, field in _proposals(original, pruned, reinforced, guides, settings, bound):
            field = np.minimum(field, bound)
            inside = field > 0
            reasons = []
            entry = {"strategy": strategy, "sigma_voxels": sigma,
                     "transformation_mix": mixture, "rejected": reasons}
            trials.append(entry)
            if ndi.label(inside)[1] != 1:
                reasons.append("field_connectivity")
            else:
                thickness = thickness_metrics(inside, pitch, diameter)
                data = _extract(field, start, pitch)
                mesh = read_stl(data)
                geometry = mesh_metrics(mesh)
                views, masks = validator.measure(mesh, world_size, pitch)
                entry.update(geometry=geometry, views=views, thickness=thickness)
                reasons.extend(validator.regressions(views, masks, base_views, base_masks,
                                                    settings.silhouette_iou, settings.baseline_slack))
                if not _structurally_valid(geometry, thickness):
                    reasons.append("mesh_or_thickness")
                score = _aesthetic_gain(base_info, geometry, settings.material_reduction)
                entry["aesthetic_score"] = score
                if score <= 0 or data == baseline_data:
                    reasons.append("no_measured_improvement")
                if not reasons and (winner is None or score > winner[0]):
                    winner = score, entry, data, masks
            counts.update(reasons)

    elapsed = perf_counter() - tick
    result = {
        "settings": asdict(settings), "baseline": baseline, "applied": winner is not None,
        "world_size": world_size, "voxel_pitch": pitch, "axis_aligned_guides": len(guides),
        "pruned_seed_voxels_removed": removed, "seconds": elapsed,
        "trials": trials, "rejections": dict(counts),
    }
    path = output / "shadow_organic.stl"
    if winner is not None:
        _, selected, data, masks = winner
        path.write_bytes(data)
    else:
        # No organic STL is offered as a validated replacement in this case.
        selected, masks = baseline, base_masks
        path.unlink(missing_ok=True)
    result["selected"] = selected
    result["meets_absolute_goal"] = all(view["iou"] >= settings.silhouette_iou for view in selected["views"])
    result["meets_absolute_area_goal"] = all(view["area_iou"] >= settings.silhouette_iou for view in selected["views"])
    for i, (src, actual) in enumerate(zip(sources, masks)):
        save_bool_mask(src.image, str(output / f"organic_view{i}_target.png"))
        save_bool_mask(actual, str(output / f"organic_view{i}_actual.png"))
        save_grayscale(make_comparison_image(src.image, actual), str(output / f"organic_view{i}_comparison.png"))
    (output / "organic_quality.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"stl_path": str(path) if winner is not None else None,
            "metrics_path": str(output / "organic_quality.json"), "views": selected["views"]}
