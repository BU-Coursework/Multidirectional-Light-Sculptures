"""Reconstruct broad forms by smoothly blending selected inscribed balls."""

import numpy as np
from scipy import ndimage as ndi


def medial_blend(field, guides, strength, iterations):
    if len(guides) < 2:
        return None

    # A regularly sampled pool keeps the search bounded. Include the deepest
    # point even when it falls between sample locations.
    deep = ndi.gaussian_filter(field, .75)
    step = max(2, int(round(min(field.shape) / 24)))
    pool = np.argwhere(deep[::step, ::step, ::step] >= 1.7) * step
    peak = np.array(np.unravel_index(np.argmax(deep), deep.shape))
    pool = np.unique(np.vstack([peak, pool]), axis=0)
    radii = np.maximum(0, field[tuple(pool.T)] + .22)
    order = np.argsort(-radii, kind="stable")[:3000]
    pool, radii = pool[order], radii[order]
    targets = [(axis, image > 0) for axis, image in guides]
    covered = [np.zeros_like(target) for _, target in targets]

    # A ball projects to a disk in each grid-aligned light chart. Score only
    # new covered target pixels and penalize new background pixels.
    disks = []
    for center, radius in zip(pool, radii):
        footprints = []
        for axis, target in targets:
            transverse = np.delete(center, axis)
            lower = np.maximum(0, np.floor(transverse - radius).astype(int))
            upper = np.minimum(target.shape, np.ceil(transverse + radius).astype(int) + 1)
            patch = tuple(slice(a, b) for a, b in zip(lower, upper))
            u, v = np.ogrid[patch]
            disk = (u - transverse[0])**2 + (v - transverse[1])**2 <= radius**2
            footprints.append((patch, disk))
        disks.append(footprints)

    union = None
    chosen = []
    eligible = radii >= max(1.5, radii.max() * (.15 - .05 * strength))
    blend = 1. + 1.5 * strength
    for _ in range(3 * iterations + 3):
        if chosen:
            touching = np.linalg.norm(pool - pool[chosen[-1]], axis=1) <= radii + radii[chosen[-1]] - 1.25
            connected |= touching
        else:
            connected = np.ones(len(pool), dtype=bool)
        scores = np.full(len(pool), -np.inf)
        for i in np.flatnonzero(eligible & connected):
            reward = 0.
            for (_, target), past, (patch, disk) in zip(targets, covered, disks[i]):
                added = disk & ~past[patch]
                reward += (added & target[patch]).sum() - 4. * (added & ~target[patch]).sum()
            scores[i] = reward + .06 * radii[i]
        best = int(scores.argmax())
        if scores[best] < max(3., .55 * radii[best]):
            break
        for past, (patch, disk) in zip(covered, disks[best]):
            past[patch] |= disk
        center = pool[best]
        axes = np.ogrid[tuple(slice(-at, dim - at) for at, dim in zip(center, field.shape))]
        ball = (radii[best] - np.sqrt(sum(axis.astype(np.float32)**2 for axis in axes))).astype(np.float32)
        if union is None:
            union = ball
            connected[:] = False
        else:
            # Compact smooth maximum creates a continuous fillet where the
            # balls meet and leaves the field unchanged away from the join.
            fillet = np.maximum(0, blend - np.abs(union - ball))
            union = np.maximum(union, ball) + fillet**2 / (4 * blend)
        chosen.append(best)
        eligible[best] = False
    return union
