"""Planar support-layer sampling adapted from OverhangTower's random generator.

The original y=0, yaw=0 constraints permit exact rectangle subtraction without
Shapely. Physics decisions belong to the shared MuJoCo collector.
"""
import numpy as np

from .geometry import Block, EPS, bottom, top, validate_scene, yaw_quat
from .sampling import sample
from .stack import PlacementRejected


def rectangle(b):
    return (b.pos[0] - b.size[0]/2, b.pos[0] + b.size[0]/2,
            b.pos[1] - b.size[1]/2, b.pos[1] + b.size[1]/2)


def intersection(a, b):
    x0, x1, y0, y1 = max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])
    return (x0, x1, y0, y1) if x1 - x0 > EPS and y1 - y0 > EPS else None


def area(r):
    return (r[1] - r[0]) * (r[3] - r[2])


def subtract(rect, cutter):
    hit = intersection(rect, cutter)
    if hit is None:
        return [rect]
    x0, x1, y0, y1 = rect
    a, b, c, d = hit
    pieces = [(x0, a, y0, y1), (b, x1, y0, y1), (a, b, y0, c), (a, b, d, y1)]
    return [r for r in pieces if r[1]-r[0] > EPS and r[3]-r[2] > EPS]


def support_regions(prefix, height):
    regions = [rectangle(b) for b in prefix if abs(top(b) - height) < EPS]
    for b in prefix:
        if bottom(b) <= height + EPS and top(b) > height + EPS:
            regions = [piece for r in regions for piece in subtract(r, rectangle(b))]
    return regions


def available_layers(prefix, block_height, max_height):
    # Match the source's minimum exposed support area of 0.01 m².
    return [z for z in sorted({round(top(b), 10) for b in prefix})
            if z + block_height <= max_height + EPS
            and sum(area(r) for r in support_regions(prefix, z)) > .01]


def legal_placement(prefix, candidate):
    z = bottom(candidate)
    r = rectangle(candidate)
    for b in prefix:
        other = rectangle(b)
        # Source uses closed polygon intersections for occupied/ceiling layers.
        touches_xy = (r[0] <= other[1] + EPS and r[1] >= other[0] - EPS
                      and r[2] <= other[3] + EPS and r[3] >= other[2] - EPS)
        penetrates_height = min(top(candidate), top(b)) - max(z, bottom(b)) > EPS
        touches_ceiling = abs(top(candidate) - bottom(b)) < EPS
        if touches_xy and (penetrates_height or touches_ceiling):
            return False
    contact_area = sum(area(hit) for s in support_regions(prefix, z) if (hit := intersection(r, s)) is not None)
    return contact_area > .0001


def propose_overhang(rng, prefix, type_id, cfg):
    s = cfg["sampling"]
    size = np.array(s["sizes"][type_id], dtype=float)
    if size[2] > s["max_height"] + EPS:
        raise PlacementRejected("overhang: block exceeds max_height")
    if not prefix:
        b = Block(np.array([0., 0., size[2]/2]), yaw_quat(0), size, type_id)
        validate_scene([b], cfg)
        return b
    layers = available_layers(prefix, size[2], s["max_height"])
    if not layers:
        raise PlacementRejected("overhang: no exposed support layer")
    # Center before multiplication to keep extreme layer preferences finite.
    heights = np.array(layers) / s["layer_height"]
    center = heights.max() if s["layer_bias"] >= 0 else heights.min()
    with np.errstate(over="ignore"):
        weights = np.exp(s["layer_bias"] * (heights - center))
    for _ in range(s["placement_attempts"]):
        z = float(rng.choice(layers, p=weights / weights.sum()))
        regions = support_regions(prefix, z)
        lo = min(r[0] for r in regions) - size[0]/2
        hi = max(r[1] for r in regions) + size[0]/2
        x = lo + sample(rng, s["position_u"]) * (hi - lo)
        b = Block(np.array([x, 0., z + size[2]/2]), yaw_quat(0), size.copy(), type_id)
        if legal_placement(prefix, b):
            return b
    raise PlacementRejected("overhang: no legal placement within placement_attempts")
