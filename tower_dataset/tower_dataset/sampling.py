"""Bounded scalar sampling. Normal distributions are truncated, never clipped."""
import math

import numpy as np


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_distribution(spec):
    if not isinstance(spec, dict):
        raise ValueError("distribution must be an object")
    kind = spec.get("type")
    fields = {"constant": {"value"}, "uniform": {"low", "high"},
              "normal": {"mean", "std", "low", "high"}, "choice": {"values", "weights"}}
    if not isinstance(kind, str) or kind not in fields or set(spec) - fields[kind] - {"type"}:
        raise ValueError(f"unknown distribution or field: {spec}")
    required = fields[kind] - ({"weights"} if kind == "choice" else set())
    if not required <= set(spec):
        raise ValueError(f"missing distribution fields: {required - set(spec)}")
    if kind == "choice":
        values = spec["values"]
        if not isinstance(values, list) or not values or not all(finite(v) for v in values):
            raise ValueError("choice.values must be a nonempty finite numeric list")
        weights = spec.get("weights", [1] * len(values))
        if (not isinstance(weights, list) or len(weights) != len(values)
                or not all(finite(w) and w >= 0 for w in weights) or not 0 < sum(weights) < math.inf):
            raise ValueError("choice.weights must be nonnegative with a finite positive sum")
    else:
        if not all(finite(spec[k]) for k in required):
            raise ValueError("distribution parameters must be finite numbers")
        if kind in {"uniform", "normal"} and spec["low"] >= spec["high"]:
            raise ValueError("distribution requires low < high")
        if kind == "normal" and spec["std"] <= 0:
            raise ValueError("normal.std must be positive")


def bounds(spec):
    if spec["type"] == "constant":
        return spec["value"], spec["value"]
    if spec["type"] == "choice":
        return min(spec["values"]), max(spec["values"])
    return spec["low"], spec["high"]


def sample(rng, spec):
    validate_distribution(spec)
    kind = spec["type"]
    if kind == "constant":
        return float(spec["value"])
    if kind == "uniform":
        return float(rng.uniform(spec["low"], spec["high"]))
    if kind == "choice":
        w = np.asarray(spec.get("weights", np.ones(len(spec["values"]))), dtype=float)
        return float(rng.choice(spec["values"], p=w / w.sum()))
    for _ in range(10000):
        value = float(rng.normal(spec["mean"], spec["std"]))
        if spec["low"] <= value <= spec["high"]:
            return value
    raise ValueError("truncated normal acceptance too low after 10000 draws; adjust parameters")
