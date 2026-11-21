"""Initial yaw-only box geometry; all stored dimensions are full lengths."""
from dataclasses import dataclass

import numpy as np


EPS = 1e-8


class SceneRejected(ValueError):
    """A candidate violates initial scene geometry."""


@dataclass(frozen=True)
class Block:
    pos: np.ndarray
    quat: np.ndarray
    size: np.ndarray
    type_id: int = 0

    def metadata(self):
        return {"pos": self.pos.tolist(), "quat": self.quat.tolist(),
                "size": self.size.tolist(), "type_id": self.type_id}


def yaw_quat(angle):
    return np.array([0., 0., np.sin(angle / 2), np.cos(angle / 2)])


def rotation_xy(block):
    x, y, z, w = block.quat
    return np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w)],
                     [2 * (x*y + z*w), 1 - 2 * (x*x + z*z)]])


def footprint_overlap(a, b, eps=EPS):
    ra, rb = rotation_xy(a), rotation_xy(b)
    delta = b.pos[:2] - a.pos[:2]
    for axis in (*ra.T, *rb.T):
        radius_a = np.abs(axis @ ra) @ (a.size[:2] / 2)
        radius_b = np.abs(axis @ rb) @ (b.size[:2] / 2)
        if abs(delta @ axis) >= radius_a + radius_b - eps:
            return False
    return True


def bottom(block):
    return float(block.pos[2] - block.size[2] / 2)


def top(block):
    return float(block.pos[2] + block.size[2] / 2)


def validate_scene(blocks, cfg):
    if not blocks:
        raise SceneRejected("scene has no blocks")
    ground_half = np.array(cfg["physics"]["ground_size"][:2]) / 2
    for i, b in enumerate(blocks):
        if (b.pos.shape != (3,) or b.quat.shape != (4,) or b.size.shape != (3,)
                or not all(np.isfinite(v).all() for v in (b.pos, b.quat, b.size))
                or np.any(b.size <= 0) or abs(np.linalg.norm(b.quat) - 1) > 1e-8):
            raise SceneRejected("invalid block position, dimensions or quaternion")
        if np.any(np.abs(b.quat[:2]) > EPS):
            raise SceneRejected("initial roll/pitch is not supported")
        extent = np.abs(rotation_xy(b)) @ (b.size[:2] / 2)
        if np.any(np.abs(b.pos[:2]) + extent > ground_half + EPS):
            raise SceneRejected("block extends outside ground footprint")
        if bottom(b) < -EPS:
            raise SceneRejected("block penetrates ground")
        if bottom(b) > EPS and not any(abs(top(a) - bottom(b)) < EPS and footprint_overlap(a, b) for a in blocks[:i]):
            raise SceneRejected("block has no supporting contact in placement order")
        for a in blocks[:i]:
            if min(top(a), top(b)) - max(bottom(a), bottom(b)) > EPS and footprint_overlap(a, b):
                raise SceneRejected("blocks penetrate")
