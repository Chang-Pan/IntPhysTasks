"""Strict JSON configuration shared by both sampling algorithms."""
import copy
import json
import math
from pathlib import Path

from .sampling import bounds, finite, validate_distribution


def uniform(low, high):
    return {"type": "uniform", "low": low, "high": high}


COMMON = {
    "sampler": "stack", "seed": 42, "output_root": "outputs", "dataset_name": "stack",
    "block_counts": [1, 2, 3], "scenes_per_count": 40, "max_attempts": 10000,
    "physics": {"timestep": 0.0005, "gravity": -9.81, "mass": 1.0,
                "friction": 0.5, "solref": [0.02, 1.0], "condim": 3,
                "ground_size": [100.0, 100.0, 1.0]},
    "export": {"duration": 6.0, "fps": 1000, "aligned_fps": 25},
    "labels": {"allow": ["stable", "unstable"], "position_threshold": 0.01,
               "rotation_threshold_deg": 3.0},
}
STACK = {"size": [0.5, 1.0, 1.5], "base_x": uniform(-1, 1), "base_y": uniform(-1, 1),
         "offset_x": uniform(-0.35, 0.35), "offset_y": uniform(-0.35, 0.35),
         "yaw": uniform(0, 2 * math.pi), "placement_attempts": 256}
OVERHANG = {"sizes": [STACK["size"].copy()],
            "type_weights": [1], "type_sequence": None, "layer_height": STACK["size"][2],
            "layer_bias": 0.0, "position_u": uniform(0, 1), "max_height": 100.0,
            "placement_attempts": 200}


def positive(value, name, integer=False, allow_zero=False):
    if (not finite(value) or (integer and not isinstance(value, int))
            or (value < 0 if allow_zero else value <= 0)):
        raise ValueError(f"{name} must be {'a nonnegative' if allow_zero else 'a positive'} {'integer' if integer else 'number'}")


def vector(value, name, length=3):
    if not isinstance(value, list) or len(value) != length or not all(finite(v) and v > 0 for v in value):
        raise ValueError(f"{name} must have {length} positive finite values")


def merge(default, user, name):
    if not isinstance(user, dict) or set(user) - set(default):
        raise ValueError(f"unknown fields or invalid object in {name}")
    return {**copy.deepcopy(default), **copy.deepcopy(user)}


def integer_ratio(value, name):
    if not math.isfinite(value) or value < 1 or not math.isclose(value, round(value), rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"{name} must be a positive integer (no interpolation)")
    return round(value)


def resolve_config(raw):
    allowed = set(COMMON) | {"sampling"}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError("unknown top-level configuration fields")
    c = {**copy.deepcopy(COMMON), **copy.deepcopy(raw)}
    if c["sampler"] not in ("stack", "overhang"):
        raise ValueError("sampler must be stack or overhang")
    if "dataset_name" not in raw:
        c["dataset_name"] = c["sampler"]
    name = c["dataset_name"]
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("dataset_name must be a single directory name")
    if not isinstance(c["output_root"], str) or not c["output_root"]:
        raise ValueError("output_root must be a nonempty path string")
    positive(c["seed"], "seed", integer=True, allow_zero=True)
    counts = c["block_counts"]
    if not isinstance(counts, list) or not counts:
        raise ValueError("block_counts must be a nonempty list")
    for n in counts:
        positive(n, "block count", integer=True)
    if len(set(counts)) != len(counts):
        raise ValueError("block_counts must not contain duplicates")
    c["block_counts"] = sorted(counts)
    for key in ("scenes_per_count", "max_attempts"):
        positive(c[key], key, integer=True)
    for section in ("physics", "export", "labels"):
        c[section] = merge(COMMON[section], raw.get(section, {}), section)
    p, e, labels = c["physics"], c["export"], c["labels"]
    for key in ("timestep", "mass"):
        positive(p[key], key)
    positive(p["friction"], "friction", allow_zero=True)
    if not finite(p["gravity"]) or p["gravity"] >= 0:
        raise ValueError("gravity must be finite and negative")
    vector(p["ground_size"], "ground_size")
    vector(p["solref"], "solref", 2)
    if not isinstance(p["condim"], int) or p["condim"] not in (1, 3, 4, 6) or isinstance(p["condim"], bool):
        raise ValueError("condim must be 1, 3, 4 or 6")
    for key in ("duration", "fps", "aligned_fps"):
        positive(e[key], key, integer=key != "duration")
    integer_ratio(1 / (e["fps"] * p["timestep"]), "steps per frame")
    integer_ratio(e["fps"] / e["aligned_fps"], "alignment stride")
    integer_ratio(e["duration"] * e["fps"], "master frame count")
    integer_ratio(e["duration"] * e["aligned_fps"], "aligned frame count")
    if round(e["duration"] * e["fps"]) < 2:
        raise ValueError("at least two master frames are required for labeling")
    if (not isinstance(labels["allow"], list) or not labels["allow"]
            or any(v not in ("stable", "unstable") for v in labels["allow"])):
        raise ValueError("labels.allow must contain stable and/or unstable")
    for key in ("position_threshold", "rotation_threshold_deg"):
        positive(labels[key], key)
    default = STACK if c["sampler"] == "stack" else OVERHANG
    s = merge(default, raw.get("sampling", {}), "sampling")
    c["sampling"] = s
    positive(s["placement_attempts"], "placement_attempts", integer=True)
    if c["sampler"] == "stack":
        vector(s["size"], "size")
        for key in ("base_x", "base_y", "offset_x", "offset_y", "yaw"):
            validate_distribution(s[key])
    else:
        if not isinstance(s["sizes"], list) or not s["sizes"]:
            raise ValueError("sizes must be a nonempty list")
        positive(s["layer_height"], "layer_height")
        positive(s["max_height"], "max_height")
        if not finite(s["layer_bias"]):
            raise ValueError("layer_bias must be finite")
        for size in s["sizes"]:
            vector(size, "block size")
            integer_ratio(size[2] / s["layer_height"], "block height / layer_height")
        validate_distribution({"type": "choice", "values": list(range(len(s["sizes"]))), "weights": s["type_weights"]})
        seq = s["type_sequence"]
        if seq is not None and (not isinstance(seq, list) or len(seq) < max(counts)
                                or any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < len(s["sizes"]) for v in seq)):
            raise ValueError("type_sequence must contain valid type indices for every block")
        validate_distribution(s["position_u"])
        low, high = bounds(s["position_u"])
        if low < 0 or high > 1:
            raise ValueError("position_u must stay in [0,1]")
    return c


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return resolve_config(json.load(f))
