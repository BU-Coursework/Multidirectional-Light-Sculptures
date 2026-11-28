"""Score serialized STL geometry in the solver's fixed orthographic frames."""

from io import BytesIO

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from export_mesh import mesh_triangles_in_world
from render import doubled_shadow_source, render_mesh_shadow
from simulate import evaluate_view


def read_stl(data):
    # Weld exactly coincident STL vertices without dropping defective faces.
    raw = trimesh.load_mesh(BytesIO(data), file_type="stl", process=False)
    vertices, inverse = np.unique(raw.vertices, axis=0, return_inverse=True)
    return trimesh.Trimesh(vertices=vertices, faces=inverse[raw.faces], process=False)


def mesh_metrics(mesh):
    faces = mesh.faces
    adjacency = mesh.face_adjacency
    watertight = bool(mesh.is_watertight)
    vertex_manifold = False
    if watertight:
        # Each vertex link must be one cycle. The graph joins corners across
        # shared edges, keeping separate fans at a pinched vertex distinct.
        ends = mesh.face_adjacency_edges
        corners = [
            3 * adjacent[:, None] + (faces[adjacent, :, None] == ends[:, None, :]).argmax(axis=1)
            for adjacent in adjacency.T
        ]
        graph = coo_matrix((np.ones(corners[0].size, dtype=bool),
                            (corners[0].ravel(), corners[1].ravel())),
                           shape=(faces.size, faces.size))
        vertex_manifold = connected_components(graph, directed=False, return_labels=False) == len(mesh.vertices)
    area = float(mesh.area)
    lengths = np.linalg.norm(np.diff(mesh.vertices[mesh.face_adjacency_edges], axis=1)[:, 0, :], axis=1)
    roughness = float(lengths @ mesh.face_adjacency_angles**2 / np.sqrt(max(area, 1e-30)))
    return {
        "volume": float(mesh.volume), "surface_area": area, "triangles": len(faces),
        "components": int(mesh.body_count), "watertight": watertight,
        "manifold": bool(watertight and vertex_manifold),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "degenerate_faces": int((mesh.area_faces <= 0).sum()),
        "duplicate_faces": int(len(faces) - mesh.unique_faces().sum()),
        "roughness": roughness, "bounds": mesh.bounds.tolist(),
    }


class ShadowValidation:
    def __init__(self, sources):
        self.sources = sources
        self.fine_sources = [doubled_shadow_source(src) for src in sources]
        self.thin = [src.image & (ndi.distance_transform_edt(src.image) <= 1.5) for src in sources]
        self.holes = [ndi.binary_fill_holes(src.image, structure=np.ones((3, 3))) & ~src.image for src in sources]
        self.islands = [ndi.label(src.image, structure=np.ones((3, 3)))[0] for src in sources]
        self.hole_labels = [ndi.label(mask)[0] for mask in self.holes]
        self.edges = [src.image & ~ndi.binary_erosion(src.image) for src in sources]
        self.edge_distances = [ndi.distance_transform_edt(~edge) for edge in self.edges]

    def measure(self, mesh, world_size, pitch):
        triangles = mesh_triangles_in_world(mesh, world_size, pitch)
        views, masks = [], []
        for i, (src, fine) in enumerate(zip(self.sources, self.fine_sources)):
            actual = render_mesh_shadow(triangles, src)
            fine_actual = render_mesh_shadow(triangles, fine, cell_centers=True)
            actual_edge = actual & ~ndi.binary_erosion(actual)
            edge = self.edges[i]
            scores = evaluate_view(src.image, actual)
            deviation = None
            if actual_edge.any() and edge.any():
                deviation = np.concatenate((self.edge_distances[i][actual_edge],
                                            ndi.distance_transform_edt(~actual_edge)[edge]))
            scores.update(
                area_iou=evaluate_view(fine.image, fine_actual)["iou"],
                boundary_mean_px=float(deviation.mean()) if deviation is not None else None,
                boundary_p95_px=float(np.percentile(deviation, 95)) if deviation is not None else None,
                boundary_max_px=float(deviation.max()) if deviation is not None else None,
                thin_recall=float(actual[self.thin[i]].mean()) if self.thin[i].any() else None,
                hole_preservation=float((~actual[self.holes[i]]).mean()) if self.holes[i].any() else None,
            )
            views.append(scores)
            masks.append(actual)
        return views, masks

    def regressions(self, views, masks, baseline, baseline_masks, goal, slack):
        failures = set()
        for i, (view, actual, old, previous) in enumerate(zip(views, masks, baseline, baseline_masks)):
            for key in ("iou", "area_iou"):
                if view[key] + 1e-9 < min(goal, old[key] - slack):
                    failures.add(key)
            for key in ("thin_recall", "hole_preservation"):
                if old[key] is not None and view[key] < old[key] - (0.012 + 0.65 * (1 - goal)):
                    failures.add(key)
            if old["boundary_p95_px"] is not None and (
                view["boundary_p95_px"] is None or view["boundary_p95_px"] > old["boundary_p95_px"] + 1
            ):
                failures.add("boundary_p95")
            if any(lost_region(labels, before, after) for labels, before, after in (
                (self.islands[i], previous, actual), (self.hole_labels[i], ~previous, ~actual)
            )):
                failures.add("lost_island_or_hole")
            missing = self.sources[i].image & previous & ~actual
            labels, _ = ndi.label(missing, structure=np.ones((3, 3)))
            largest_patch = np.bincount(labels[missing]).max(initial=0)
            if largest_patch > max(3, (.004 + .16 * (1 - goal)) * view["target_pixels"]):
                failures.add("localized_loss")
        return sorted(failures)


def lost_region(labels, before, after):
    prior = np.bincount(labels[before], minlength=labels.max() + 1)[1:]
    current = np.bincount(labels[after], minlength=labels.max() + 1)[1:]
    return bool(((prior > 0) & (current == 0)).any())
