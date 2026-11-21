# Unified MuJoCo Tower Generation Implementation Plan

> Execute inline using superpowers:executing-plans, with test-driven implementation and a fresh final code review.

**Goal:** Two samplers, one config interface and MuJoCo trajectory exporter, in `/home/chang/tower_dataset`.
**Architecture:** Separate validated configuration, sampling and geometry, simulation, and collection/export.
**Tech stack:** Python 3.10+, NumPy, MuJoCo, standard library unittest.
**Spec:** [design.md](design.md). User approved all details except changing destination to a standalone directory under /home/chang.

## Global constraints

- Both modes use MuJoCo; defaults 0.0005s timestep, 1000fps, 6s, 25fps aligned.
- float64 [T,N,17], ground row 0, xyzw, full lengths, world velocities.
- Do not modify original generators, install packages, commit, or run large generation jobs.
- Candidate distributions may change after physical/label rejection; record this explicitly.

## Review focus

- Invalid configs and impossible truncation must fail with bounded attempts.
- Gaps in support unions must not count as support; real overhang contact is allowed.
- Export time grid and derived MuJoCo quantities must refer to the same state.
- Counts refer to actual blocks; stable prefixes continue even if their quota is full.
- Existing output must never be overwritten; partial failures keep metadata.

## Tasks

### 1 Configuration and distributions

Files: tower_dataset/config.py, sampling.py; tests/test_config.py.
Interfaces: resolve_config(dict)->dict; sample(rng, spec)->float.
- [x] Write tests for defaults, invalid/unknown fields, weights, finite ranges, time-grid divisibility, bounded normal, deterministic weighted choices.
- [x] Run unittest and confirm missing implementation fails.
- [x] Implement strict validation and shared defaults.
- [x] Run tests and confirm pass.

### 2 Geometry, samplers, and simulation

Files: geometry.py, stack.py, overhang.py, simulation.py; tests/test_physics.py.
Interfaces: Block(pos, quat, size, type_id); sample_stack(rng,n,cfg)->list[Block]; propose_overhang(rng,prefix,type_id,cfg)->Block; simulate(blocks,cfg)->(trajectory,ncon,xml_hash); label_scene(traj,cfg)->str.
- [x] Write hand-checked contact/gap/penetration and real MuJoCo export/time-grid tests.
- [x] Observe failures; implement the interfaces using first-frame geometry and shared MuJoCo export.
- [x] Verify geometry, stable and falling trajectories, aligned slicing and finite normalized quaternions.

### 3 Collection and delivery

Files: generate.py, __main__.py, configs/*.json, README.md; tests/test_generate.py.
Interface: generate(config)->Path; CLI python -m tower_dataset --config FILE.
- [x] Write tests for both real generation modes, reproducibility, no-overwrite, labels and exhausted quotas/partial metadata.
- [x] Observe failures; implement finite collection, per-candidate provenance and export.
- [x] Run full unittest suite and CLI smoke for both example configs.
- [x] Request fresh review, fix material issues, rerun affected/full checks.
- [x] Deliver directory, exact verification results and usage; no commits.
