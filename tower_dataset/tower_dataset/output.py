"""Trajectory files and inspectable metadata for completed or partial runs."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np


FIELDS = ["scene_name", "sampler", "n_blocks", "label", "seed", "path_index", "path_seed",
          "candidate_index", "xml_hash", "first_contact_frame", "ncon_frame0", "ncon_max", "blocks"]


def write_scene(path, cfg, blocks, trajectory, ncon, label, xml_hash, provenance, scene_id):
    name = f'{cfg["sampler"]}_blocks_{len(blocks)}_{label}_{scene_id:06d}'
    stride = cfg["export"]["fps"] // cfg["export"]["aligned_fps"]
    np.save(path / f"{name}.npy", trajectory, allow_pickle=False)
    np.save(path / f"{name}_aligned.npy", trajectory[::stride], allow_pickle=False)
    np.save(path / "ncon" / f"{name}.npy", ncon, allow_pickle=False)
    return {"scene_name": name, "sampler": cfg["sampler"], "n_blocks": len(blocks), "label": label,
            "seed": cfg["seed"], **provenance, "xml_hash": xml_hash,
            "first_contact_frame": int(np.flatnonzero(ncon > 0)[0]) if np.any(ncon > 0) else -1,
            "ncon_frame0": int(ncon[0]), "ncon_max": int(ncon.max()),
            "blocks": json.dumps([b.metadata() for b in blocks], separators=(",", ":"))}


def save_metadata(path, cfg, rows, status):
    with (path / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    # JSON strings keep the cache readable without allow_pickle=True.
    np.save(path / "_rows.npy", np.array([json.dumps(r) for r in rows], dtype=str), allow_pickle=False)
    (path / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    e = cfg["export"]
    (path / "readme.md").write_text(f'''# MuJoCo tower dataset

Sampler: {cfg['sampler']}. Run state: {status['state']}. Saved scenes: {len(rows)}.
Actual settings and sampling distributions: config.json. Per-scene initial state and seeds: manifest.csv.
Versions: MuJoCo {mujoco.__version__}, NumPy {np.__version__}.

Trajectories: float64 [T, N, 17], index 0 ground; remaining objects in placement order.
Columns: position 0:3, quaternion xyzw 3:7, full size 7:10, dynamic_mask 10,
world linear velocity 11:14, world angular velocity 14:17.
Units: m, kg, s; angles in sampling config are radians; label rotation threshold is degrees.
Initial velocity is zero. No quaternion hemisphere normalization.

Master: {e['fps']} fps, {round(e['duration'] * e['fps'])} frames.
Aligned: {e['aligned_fps']} fps, exact stride {e['fps'] // e['aligned_fps']}; no interpolation.
Frame zero is t=0, final master timestamp is duration - 1/fps.
ncon/<scene>.npy: per-master-frame contact count.
_rows.npy: JSON string rows, no pickle required.

Candidate distributions change after geometry rejection, stable-prefix selection and label filtering.
They are not guarantees about final marginal distributions. Stable/unstable quotas are not balanced
unless separately generated with label filters. See status.json for counts and rejection reasons.
All physics uses MuJoCo; original Bullet trajectories and labels are not reproduced exactly.
''', encoding="utf-8")


def create_output(cfg):
    path = Path(cfg["output_root"]).expanduser() / cfg["dataset_name"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # Exclusive: also reject existing empty directories and symlinks.
    (path / "ncon").mkdir()
    (path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path
