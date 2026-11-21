"""Bounded collection: both samplers share physics, quotas, labels and output."""
from collections import Counter

import numpy as np

from .config import resolve_config
from .geometry import SceneRejected
from .output import create_output, save_metadata, write_scene
from .overhang import propose_overhang
from .simulation import label_scene, simulate
from .stack import PlacementRejected, sample_stack


def generate(config, progress=False):
    cfg = resolve_config(config)
    path = create_output(cfg)
    counts = {n: 0 for n in cfg["block_counts"]}
    rejections = Counter()
    rows = []
    status = {"state": "running", "paths": 0, "simulations": 0, "counts": counts,
              "rejections": rejections, "error": None}
    target, budget = cfg["scenes_per_count"], cfg["max_attempts"]

    def pending():
        return [n for n, count in counts.items() if count < target]

    def evaluate(blocks, path_index, path_seed, candidate_index):
        status["simulations"] += 1
        traj, ncon, xml_hash = simulate(blocks, cfg)
        label = label_scene(traj, cfg)
        n = len(blocks)
        if n in counts and counts[n] < target:
            if label in cfg["labels"]["allow"]:
                row = write_scene(path, cfg, blocks, traj, ncon, label, xml_hash,
                                  {"path_index": path_index, "path_seed": path_seed,
                                   "candidate_index": candidate_index}, len(rows))
                rows.append(row)
                counts[n] += 1
                save_metadata(path, cfg, rows, status)
                if progress:
                    print(f'{row["scene_name"]}: {counts[n]}/{target} for {n} blocks', flush=True)
            else:
                rejections["label_filter"] += 1
        return label

    save_metadata(path, cfg, rows, status)
    try:
        for path_index in range(budget):
            if not pending() or status["simulations"] >= budget:
                break
            status["paths"] += 1
            path_seed = int(np.random.SeedSequence([cfg["seed"], path_index]).generate_state(1)[0])
            rng = np.random.default_rng(path_seed)
            if cfg["sampler"] == "stack":
                n = pending()[path_index % len(pending())]
                try:
                    blocks = sample_stack(rng, n, cfg)
                    evaluate(blocks, path_index, path_seed, 0)
                except (PlacementRejected, SceneRejected) as exc:
                    key = "placement" if isinstance(exc, PlacementRejected) else "initial_geometry"
                    rejections[key] += 1
                continue

            s = cfg["sampling"]
            max_blocks = max(pending())
            seq = s["type_sequence"]
            if seq is None:
                weights = np.array(s["type_weights"], dtype=float)
                seq = rng.choice(len(s["sizes"]), size=max_blocks, p=weights / weights.sum()).tolist()
            prefix = []
            candidate_index = 0
            for i in range(max_blocks):
                # Same type is retried until a stable placement is found, as in OverhangTower.
                for _ in range(s["placement_attempts"]):
                    if not pending() or status["simulations"] >= budget:
                        break
                    candidate_index += 1
                    try:
                        b = propose_overhang(rng, prefix, int(seq[i]), cfg)
                        blocks = [*prefix, b]
                        label = evaluate(blocks, path_index, path_seed, candidate_index)
                    except (PlacementRejected, SceneRejected) as exc:
                        key = "placement" if isinstance(exc, PlacementRejected) else "initial_geometry"
                        rejections[key] += 1
                        break
                    if label == "stable":
                        prefix = blocks
                        break
                    rejections["unstable_prefix"] += 1
                else:
                    rejections["dead_end"] += 1
                if len(prefix) != i + 1:
                    break

        if pending():
            raise RuntimeError(f"scene quota not reached within max_attempts={budget}: "
                               f"saved={counts}, target={target} per block count; see {path}/status.json")
        status["state"] = "complete"
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_metadata(path, cfg, rows, status)
    return path
