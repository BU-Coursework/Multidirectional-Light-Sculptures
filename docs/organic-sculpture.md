# Experimental organic sculptures

The organic optimizer runs after the existing solid has been selected and exported. It generates a separate STL in the same coordinate system and leaves the default and hollowing workflows available. The Streamlit sidebar offers **Organic solid (experimental)**. The CLI exposes the same three presets and their settings.

```bash
python src/run_pipeline.py inputs/view0.png inputs/view4.png inputs/view9.png --grid 80 --world-size 80 --organic moderate
python src/run_pipeline.py inputs/view0.png inputs/view4.png inputs/view9.png --grid 80 --world-size 80 --organic aggressive --organic-iou .98 --organic-minimum-thickness 2
```

Each enabled preset creates `organic/<preset>/organic_quality.json`, three sets of target, actual, and error images when three views are supplied, and a `shadow_organic.stl` when a proposal passes. The report records which trial won, why other trials failed, and whether all views reached the absolute IoU goal. If every trial fails, use the original solid in `meshes/shadow_hull.stl`. That original remains subject to the legacy pipeline's checks.

## Settings

| CLI argument | Light | Moderate | Aggressive | Role |
| --- | ---: | ---: | ---: | --- |
| `--organic-strength` | .35 | .65 | .95 | Controls the reach of smoothing and the blend between broad forms. Zero skips proposals. |
| `--organic-smoothness` | 1.25 | 2.10 | 3.20 | Upper Gaussian scale in voxels before the optimizer tries lower values. |
| `--organic-material-reduction` | .20 | .50 | .80 | Controls the removal batch size and the bounded preference for lower volume. |
| `--organic-iou` | .99 | .98 | .95 | Requested minimum IoU for each view on both sampling grids. |
| `--organic-baseline-slack` | .002 | .005 | .010 | Permits this much loss relative to an original STL that's already below the absolute goal, or so close that the relative floor is lower. Set it to zero to forbid losses below the original when the goal is unattainable. |
| `--organic-minimum-thickness` | 2 voxel pitches | 2 voxel pitches | 2 voxel pitches | Diameter in the same units as world size, in mm for the CLI. Zero disables the grid thickness guard. |
| `--organic-iterations` | 5 | 5 | 7 | Upper bound for pruning passes and tangency corrections. Also bounds the number of interior volumes tried. |
| `--organic-strategy` | hybrid | hybrid | hybrid | Tries all strategies by default. Use `sdf`, `pruned-sdf`, `shadow-aware`, or `medial` to isolate an approach. |

The acceptance floor on each raster and each view is the smaller of the requested IoU and the original STL IoU minus the allowed slack. An 80% baseline therefore cannot be upgraded to a guaranteed 99% by choosing the Light preset. The JSON flags absolute attainment separately for the target raster and the four-samples-per-pixel raster. Presets search different ranges and budgets. Their winners can overlap or occur in a different order of visual change on a specific set of images.

## Approaches

1. **Signed-distance smoothing.** Convert occupancy to a continuous, signed distance approximation on a padded grid. Blur it and extract the zero level with Lewiner marching cubes. Blend back toward the original field when a larger edit loses a silhouette feature or breaks a connection.
2. **Shadow-constrained removal.** Reuse the existing batched pruning. Counts protect the last voxel center serving covered target pixels and each accepted batch remains face connected. Give shallow material with many redundant rays priority. The optional reinforced proposals add nearby material only where the original targets or existing shadow cover it. This gives a narrow connector a chance to survive smoothing.
3. **Shadow-aware field correction.** Convert each cardinal-axis input to a signed 2D distance map. Compare it to the maximum value of the 3D field along each ray. Apply bounded corrections near those maxima, where the surface is tangent to the ray. This concentrates corrections around silhouette contact and leaves hidden areas freer to change.
4. **Medial reconstruction.** Test rolling-ball opening and a reconstruction from overlapping interior balls. The second method favors broad, connected volumes and picks additional balls by the target pixels they cover on each axis. A compact smooth maximum rounds the joins. A robust global level adjustment corrects broad shrinkage before optional local shadow correction. This can change the shape across its entire depth.

The optimizer rejects proposals that fail the hard geometry and shadow checks before ranking by changes in adjacent face angle weighted by edge length, surface area, and bounded volume reduction. This is a repeatable proxy for surface continuity and material use. Camera renders are necessary to judge the result as sculpture.

## Reproducing the comparison

```bash
python scripts/benchmark_organic.py --output outputs/organic-sculpture --ablation
python scripts/benchmark_organic.py --output outputs/my-sculpture --views inputs/view0.png inputs/view4.png inputs/view9.png
python -m unittest discover -s tests
```

The benchmark uses an 80 mm frame with 80 voxels and 80 input pixels across by default. It seeds the existing mask optimizer, generates two controls from independent high-resolution implicit models, and uses the repository's `view0/view4/view9` and `view0/view1/view2` input trios. The independent controls contain a rounded form and offset lobes. Standalone strategy trials use the same Moderate settings, and the 99%, 98%, and 95% threshold trials use the same Aggressive proposal settings.

Open `report.html` to inspect each model with three identical orthographic cameras and neutral shading. Each case also has a `comparison.png` showing two of the angles side by side. The four main columns include STLs, all three target and actual shadows, and metrics. A preset marked **Original STL retained** supplies an explicitly labeled copy of the original for side-by-side comparison. The summary CSV and per-model JSON include native and supersampled IoU, missing and extra pixels, symmetric boundary distances, thin-feature recall, hole preservation, timing, volume, surface area, triangle count, connectivity, watertightness, orientation, and thickness indicators.

## Measured results

| Case and preset | Worst original IoU | Worst organic IoU | Worst organic fine-raster IoU | Volume change | Roughness change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rounded control, Light | 100.00% | 100.00% | 99.02% | +2.5% | −69.0% |
| Offset lobes, Light | 99.24% | 99.91% | 99.19% | −0.3% | −33.5% |
| Offset lobes, Aggressive | 99.24% | 100.00% | 97.65% | −14.0% | −70.1% |
| Repository views 0, 4, 9, Aggressive | 97.75% | 99.30% | 96.86% | +1.8% | −45.0% |

Signed-distance smoothing with and without extra pruning failed the Moderate guards in the two controls and the repository trio shown above. Tangency correction recovered enough shadow coverage to pass, and blending interior volumes changed the broad shape most visibly on the offset lobes. In that case, an otherwise identical Aggressive search at the 99% goal found a 3.3% volume reduction with 99.17% worst fine-raster IoU. The 95% goal let the larger reconstruction through with 14.0% less volume and some remaining surface ripples visible from oblique angles. The 98% trial selected the same compromise as the 99% trial.

Repository views 0, 4, and 9 kept several broad extrusions even after the Aggressive treatment rounded their transitions. A wider search using strength 1, smoothness 5.6, material reduction .95, and 11 iterations at the 95% goal accepted a gentler shadow-aware compromise. Its worst native and fine-raster IoUs were 98.46% and 97.58%, and its roughness fell 37.7%. The standalone medial search under the same settings failed the guards. For repository views 0, 1, and 2, the original STL reached 98.92%, 93.09%, and 93.82% on the target raster. All three presets retained it after trials lost silhouette details, weakened connections, or failed both checks.

## Validation and fabrication limits

- Geometry and shadow metrics use the exported STL encoding, reloaded and welded by exact vertex coordinates. A viable proposal is one oriented, positive-volume component with manifold edges and vertex fans, with no duplicate or degenerate faces. The benchmark also tests intersections between triangle pairs that share no vertex on the four delivered models for each case.
- The thickness guard requires one connected grid core at the chosen diameter and limits occupied centers outside that core's reach to 3%. The core is estimated from the implicit field at voxel centers. This indicates neck risk and unresolved thin material. Minimum printed wall thickness, loads, fatigue, print direction, and support removal require separate checks.
- Detail guards check thin foreground and enclosed background retention, completely erased islands or holes, and concentrated new missing coverage. Pixel-level IoU can stay high while edges shift between samples. Use the fine-raster metrics and error maps when recognizable detail matters.
- Direct tangency correction and the disk-based medial reconstruction require grid-aligned light directions. Other calibrated lights still participate in all exported STL acceptance checks. The optimizer falls back to approaches compatible with those checks and may retain the original.
- At large grid settings, the distance transforms and repeated mesh projections require additional memory and time. The grid sets the smallest surface or thickness feature the optimizer can resolve. Check the exported STL in a slicer at the intended scale, including wall thickness, actual overhangs, supports, and risk of breakage. Verify a physical prototype with the intended lighting.

The next R&D step is to include projected error and printable neck width in the reconstruction itself, so it can create better connections in compatible hidden regions of difficult silhouettes. Continuous feedback along oblique rays, conservative mesh simplification with renewed shadow checks, and reviews of prototypes from multiple angles would extend the experiment.
