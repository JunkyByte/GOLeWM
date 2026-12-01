"""Privileged state to the image frame used by slot centroids.

Coordinates are (cx, cy) in [-1, 1], origin at the image center, y down.
That is the frame of `slot_spatial_descriptor`. PushT, OGBench cube,
reacher, and two-room are the only datasets.
"""

from __future__ import annotations

import numpy as np

_BOARD = 512.0
_ROOM = 224.0
_LINK = 0.12
_FINGER_Z = 0.01
_FOVY = 45.0

# Default PushT tee (add_tee scale 30). body.position is this local origin.
_TEE_BAR = ((-60.0, 30.0), (60.0, 30.0), (60.0, 0.0), (-60.0, 0.0))
_TEE_STEM = ((-15.0, 30.0), (-15.0, 120.0), (15.0, 120.0), (15.0, 30.0))

_CUBE_CAM = ((1.053, -0.014, 0.639), (0.0, 1.0, 0.0, -0.628, 0.001, 0.778))
_REACHER_CAM = ((0.0, 0.0, 0.75), (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))


def _polygon_centroid(vertices):
    v = np.asarray(vertices, dtype=np.float64)
    v = np.vstack([v, v[:1]])
    cross = v[:-1, 0] * v[1:, 1] - v[1:, 0] * v[:-1, 1]
    area = cross.sum() / 2.0
    center = ((v[:-1] + v[1:]) * cross[:, None]).sum(axis=0) / (6.0 * area)
    return center, abs(area)


def _tee_local():
    bar, bar_area = _polygon_centroid(_TEE_BAR)
    stem, stem_area = _polygon_centroid(_TEE_STEM)
    return (bar * bar_area + stem * stem_area) / (bar_area + stem_area)


_TEE_LOCAL = _tee_local()


def kind_of(dataset_name: str) -> str:
    n = dataset_name.lower()
    if "pusht" in n:
        return "pusht"
    if "reacher" in n:
        return "reacher"
    if "tworoom" in n or "two_room" in n or "two-room" in n:
        return "tworoom"
    if "cube" in n or "ogbench" in n:
        return "cube"
    raise SystemExit(f"no state-to-pixel map for {dataset_name}")


def _columns(names):
    return {name: i for i, name in enumerate(names)}


def _take(states, columns, *keys):
    missing = [key for key in keys if key not in columns]
    if missing:
        raise SystemExit(f"state is missing {missing}")
    return [states[:, columns[key]] for key in keys]


def _uv_to_center(u, v):
    return np.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], axis=1)


def _camera(points, cam):
    pos, xyaxes = cam
    x_axis = np.asarray(xyaxes[:3], dtype=np.float64)
    y_axis = np.asarray(xyaxes[3:], dtype=np.float64)
    z_axis = np.cross(x_axis, y_axis)
    rot = np.stack([x_axis, y_axis, z_axis], axis=1)
    local = (np.asarray(points, dtype=np.float64) - np.asarray(pos, dtype=np.float64)) @ rot
    half = 0.5 / np.tan(np.radians(_FOVY) / 2.0)
    u = 0.5 + half * (local[:, 0] / -local[:, 2])
    v = 0.5 - half * (local[:, 1] / -local[:, 2])
    return _uv_to_center(u, v)


def _xyz(states, columns, stem):
    x, y, z = _take(states, columns, f"{stem}_x", f"{stem}_y", f"{stem}_z")
    return np.stack([x, y, z], axis=1)


def _pusht(states, columns):
    ax, ay, bx, by, ang = _take(
        states, columns, "agent_x", "agent_y", "block_x", "block_y", "block_angle"
    )
    agent = _uv_to_center(ax / _BOARD, ay / _BOARD)
    cos, sin = np.cos(ang), np.sin(ang)
    lx, ly = _TEE_LOCAL
    wx = bx + cos * lx - sin * ly
    wy = by + sin * lx + cos * ly
    block = _uv_to_center(wx / _BOARD, wy / _BOARD)
    return {"agent": agent, "block": block}


def _room(states, columns):
    ax, ay = _take(states, columns, "agent_x", "agent_y")
    return {"agent": _uv_to_center(ax / _ROOM, ay / _ROOM)}


def _mujoco(states, columns, cam, stems):
    present = [
        stem
        for stem in stems
        if f"{stem}_x" in columns and f"{stem}_y" in columns and f"{stem}_z" in columns
    ]
    if not present:
        raise SystemExit(f"state is missing xyz for {list(stems)}")
    return {stem: _camera(_xyz(states, columns, stem), cam) for stem in present}


def _reacher(states, columns):
    shoulder, wrist, tx, ty = _take(
        states, columns, "shoulder", "wrist", "to_target_x", "to_target_y"
    )
    cos_s, sin_s = np.cos(shoulder), np.sin(shoulder)
    cos_w, sin_w = np.cos(shoulder + wrist), np.sin(shoulder + wrist)
    fx = _LINK * cos_s + _LINK * cos_w
    fy = _LINK * sin_s + _LINK * sin_w
    z = np.full(states.shape[0], _FINGER_Z)
    finger = np.stack([fx, fy, z], axis=1)
    target = np.stack([fx + tx, fy + ty, z], axis=1)
    return {"finger": _camera(finger, _REACHER_CAM), "to_target": _camera(target, _REACHER_CAM)}


def project_state(dataset_name: str, names, states) -> dict[str, np.ndarray]:
    """states (N, D) aligned with `names`. Each value is (N, 2) in [-1, 1]."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim == 1:
        states = states[None]
    columns = _columns(names)
    kind = kind_of(dataset_name)
    if kind == "pusht":
        return _pusht(states, columns)
    if kind == "tworoom":
        return _room(states, columns)
    if kind == "cube":
        return _mujoco(states, columns, _CUBE_CAM, ("ee", "block"))
    return _reacher(states, columns)


def project_cells(dataset_name, names, state, height: int, width: int):
    """One state vector to feature-cell (row, col) for each rendered entity."""
    projected = project_state(dataset_name, names, np.asarray(state, dtype=np.float64)[None])
    points = {}
    for stem, xy in projected.items():
        cx, cy = xy[0]
        col = (cx + 1.0) * 0.5 * width - 0.5
        row = (cy + 1.0) * 0.5 * height - 0.5
        points[stem] = (float(row), float(col))
    return points
