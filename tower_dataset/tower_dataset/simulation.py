"""One MuJoCo model/export contract for all scene samplers."""
import hashlib

import mujoco
import numpy as np

from .geometry import validate_scene


def numbers(values):
    return " ".join(format(float(v), ".17g") for v in values)


def build_xml(blocks, cfg):
    p = cfg["physics"]
    ground = np.array(p["ground_size"], dtype=float)
    bodies = []
    for i, b in enumerate(blocks):
        q = b.quat
        bodies.append(f'<body name="b{i}" pos="{numbers(b.pos)}" quat="{numbers([q[3], *q[:3]])}">'
                      f'<freejoint/><geom type="box" size="{numbers(b.size/2)}" mass="{p["mass"]}"/></body>')
    return f'''<mujoco model="unified_tower">
<option timestep="{p['timestep']}" gravity="0 0 {p['gravity']}" integrator="implicitfast" density="0" viscosity="0"/>
<default><geom solref="{numbers(p['solref'])}" friction="{p['friction']}" condim="{p['condim']}"/></default>
<worldbody><body name="ground" pos="0 0 {-ground[2]/2}"><geom type="box" size="{numbers(ground/2)}"/></body>
{''.join(bodies)}</worldbody></mujoco>'''


def simulate(blocks, cfg):
    validate_scene(blocks, cfg)
    xml = build_xml(blocks, cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    e, p = cfg["export"], cfg["physics"]
    frames = round(e["duration"] * e["fps"])
    steps = round(1 / (e["fps"] * p["timestep"]))
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
           for name in ["ground", *(f"b{i}" for i in range(len(blocks)))]]
    out = np.zeros((frames, len(ids), 17), dtype=np.float64)
    out[:, :, 7:10] = np.vstack([p["ground_size"], *(b.size for b in blocks)])
    out[:, 1:, 10] = 1
    ncon = np.zeros(frames, dtype=np.int32)
    six = np.zeros(6)
    for frame in range(frames):
        # mj_step leaves derived quantities at the pre-integration state.
        mujoco.mj_forward(model, data)
        for j, bid in enumerate(ids):
            out[frame, j, :3] = data.xipos[bid]
            q = data.xquat[bid]
            out[frame, j, 3:7] = [q[1], q[2], q[3], q[0]]
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, six, 0)
            out[frame, j, 11:14] = six[3:]
            out[frame, j, 14:17] = six[:3]
        ncon[frame] = data.ncon
        if frame + 1 < frames:
            mujoco.mj_step(model, data, nstep=steps)
    if not np.isfinite(out).all() or np.any(data.warning.number):
        raise RuntimeError("MuJoCo produced nonfinite states or a simulation warning")
    return out, ncon, hashlib.sha256(xml.encode()).hexdigest()[:16]


def label_scene(traj, cfg):
    first, last = traj[0, 1:], traj[-1, 1:]
    positions = np.linalg.norm(last[:, :3] - first[:, :3], axis=1)
    qa, qb = first[:, 3:7], last[:, 3:7]
    dots = np.abs(np.sum(qa * qb, axis=1) / (np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1)))
    rotations = np.rad2deg(2 * np.arccos(np.clip(dots, 0, 1)))
    labels = cfg["labels"]
    return "unstable" if ((positions > labels["position_threshold"]).any()
                          or (rotations > labels["rotation_threshold_deg"]).any()) else "stable"
