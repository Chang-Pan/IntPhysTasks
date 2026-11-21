"""Sequential stacking adapted from blocktower/mujoco_dataset/asymmetric/gen.py."""
import numpy as np

from .geometry import Block, footprint_overlap, top, yaw_quat
from .sampling import sample


class PlacementRejected(ValueError):
    """A bounded geometric proposal could not be placed."""


def sample_stack(rng, count, cfg):
    s = cfg["sampling"]
    size = np.array(s["size"], dtype=float)
    base = np.array([sample(rng, s["base_x"]), sample(rng, s["base_y"])])
    blocks = []
    for i in range(count):
        quat = yaw_quat(sample(rng, s["yaw"]))
        if not blocks:
            blocks.append(Block(np.r_[base, size[2] / 2], quat, size.copy()))
            continue
        prev = blocks[-1]
        for _ in range(s["placement_attempts"]):
            xy = prev.pos[:2] + [sample(rng, s["offset_x"]), sample(rng, s["offset_y"])]
            candidate = Block(np.r_[xy, top(prev) + size[2] / 2], quat, size.copy())
            if footprint_overlap(prev, candidate, eps=1e-5):
                blocks.append(candidate)
                break
        else:
            # Unlike the old fallback, do not silently replace a failed draw with zero offset.
            raise PlacementRejected("stack: no overlapping footprint within placement_attempts")
    return blocks
