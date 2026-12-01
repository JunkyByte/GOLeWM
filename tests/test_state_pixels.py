
import numpy as np
import pymunk
import pytest


from probe import score_spatial_alignment
from golewm.state_pixels import kind_of, project_cells, project_state

PUSHT = ["agent_x", "agent_y", "block_x", "block_y", "block_angle"]
CUBE = ["ee_x", "ee_y", "ee_z", "block_x", "block_y", "block_z"]
ROOM = ["agent_x", "agent_y"]
REACHER = ["shoulder", "wrist", "to_target_x", "to_target_y"]

_TEE_BAR = ((-60.0, 30.0), (60.0, 30.0), (60.0, 0.0), (-60.0, 0.0))
_TEE_STEM = ((-15.0, 30.0), (-15.0, 120.0), (15.0, 120.0), (15.0, 30.0))


def _centroid(vertices):
    v = np.asarray(vertices, dtype=np.float64)
    v = np.vstack([v, v[:1]])
    cross = v[:-1, 0] * v[1:, 1] - v[1:, 0] * v[:-1, 1]
    area = cross.sum() / 2.0
    center = ((v[:-1] + v[1:]) * cross[:, None]).sum(axis=0) / (6.0 * area)
    return center, abs(area)


def _tee_local():
    bar, bar_area = _centroid(_TEE_BAR)
    stem, stem_area = _centroid(_TEE_STEM)
    return (bar * bar_area + stem * stem_area) / (bar_area + stem_area)


def _pinhole(points, pos, xyaxes, fovy=45.0):
    x_axis = np.asarray(xyaxes[:3], dtype=np.float64)
    y_axis = np.asarray(xyaxes[3:], dtype=np.float64)
    local = (np.asarray(points, dtype=np.float64) - np.asarray(pos)) @ np.stack(
        [x_axis, y_axis, np.cross(x_axis, y_axis)], axis=1
    )
    half = 0.5 / np.tan(np.radians(fovy) / 2.0)
    u = 0.5 + half * (local[:, 0] / -local[:, 2])
    v = 0.5 - half * (local[:, 1] / -local[:, 2])
    return np.stack([u * 2 - 1, v * 2 - 1], axis=1)


def _tee_body(position, angle):
    scale = 30
    length = 4
    vertices1 = [
        (-length * scale / 2, scale),
        (length * scale / 2, scale),
        (length * scale / 2, 0),
        (-length * scale / 2, 0),
    ]
    vertices2 = [
        (-scale / 2, scale),
        (-scale / 2, length * scale),
        (scale / 2, length * scale),
        (scale / 2, scale),
    ]
    mass = 1.0
    inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
    inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
    body = pymunk.Body(mass, inertia1 + inertia2)
    shape1 = pymunk.Poly(body, vertices1)
    shape2 = pymunk.Poly(body, vertices2)
    body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2
    body.angle = angle
    body.position = position
    return body


def test_unknown_dataset_crashes():
    with pytest.raises(SystemExit):
        kind_of("cartpole")
    with pytest.raises(SystemExit):
        project_state("pusht", ["agent_x", "agent_y"], [[0.0, 0.0]])



def test_pusht_agent_uses_the_board_with_y_down():
    state = [0.0, 0.0, 256.0, 256.0, 0.0]
    got = project_state("pusht_expert_train", PUSHT, state)
    assert got["agent"][0] == pytest.approx([-1.0, -1.0])
    state = [0.0, 512.0, 256.0, 256.0, 0.0]
    assert project_state("pusht", PUSHT, state)["agent"][0] == pytest.approx([-1.0, 1.0])
    state = [256.0, 256.0, 256.0, 256.0, 0.0]
    assert project_state("pusht", PUSHT, state)["agent"][0] == pytest.approx([0.0, 0.0])
    row, col = project_cells("pusht", PUSHT, state, 8, 8)["agent"]
    assert (row, col) == pytest.approx((3.5, 3.5))


def test_pusht_block_is_the_tee_visual_center():
    local = _tee_local()
    assert local == pytest.approx([0.0, 285.0 / 7.0])
    body = _tee_body((180.0, 320.0), 0.4)
    body.angle = 1.1
    world = np.asarray(body.local_to_world(tuple(local)), dtype=np.float64)
    state = [10.0, 20.0, float(body.position.x), float(body.position.y), float(body.angle)]
    got = project_state("pusht", PUSHT, state)["block"][0]
    u = world[0] / 512.0
    v = world[1] / 512.0
    assert got == pytest.approx([u * 2 - 1, v * 2 - 1])


def test_tworoom_agent_is_a_pixel_on_the_224_frame():
    got = project_state("tworoom", ROOM, [10.0, 20.0])["agent"][0]
    assert got == pytest.approx([10.0 / 224.0 * 2 - 1, 20.0 / 224.0 * 2 - 1])
    assert project_state("tworoom", ROOM, [112.0, 112.0])["agent"][0] == pytest.approx([0.0, 0.0])


def test_cube_uses_its_front_camera():
    point = np.array([[0.4, 0.1, 0.02, 0.5, -0.2, 0.04]])
    cube_cam = ((1.053, -0.014, 0.639), (0.0, 1.0, 0.0, -0.628, 0.001, 0.778))
    cube = project_state("ogbench/cube_single_expert", CUBE, point)
    assert cube["ee"][0] == pytest.approx(_pinhole(point[:, :3], *cube_cam)[0])
    assert cube["block"][0] == pytest.approx(_pinhole(point[:, 3:], *cube_cam)[0])


def test_reacher_finger_and_target():
    straight = project_state("reacher", REACHER, [0.0, 0.0, 0.05, -0.02])
    finger = np.array([[0.24, 0.0, 0.01]])
    target = np.array([[0.29, -0.02, 0.01]])
    cam = ((0.0, 0.0, 0.75), (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    assert straight["finger"][0] == pytest.approx(_pinhole(finger, *cam)[0])
    assert straight["to_target"][0] == pytest.approx(_pinhole(target, *cam)[0])
    assert straight["finger"][0, 0] > 0.0
    bent = project_state("reacher", REACHER, [0.0, np.pi / 2, 0.0, 0.0])
    elbow = np.array([[0.12, 0.12, 0.01]])
    assert bent["finger"][0] == pytest.approx(_pinhole(elbow, *cam)[0])
    assert bent["to_target"][0] == pytest.approx(bent["finger"][0])
    assert bent["finger"][0, 1] < straight["finger"][0, 1]


def test_alignment_scores_a_slot_sitting_on_the_projection():
    rng = np.random.default_rng(0)
    n = 40
    projected = rng.uniform(-0.8, 0.8, size=(n, 2, 2))
    centroids = rng.normal(size=(n, 3, 2))
    centroids[:, 1] = projected[:, 0]
    centroids[:, 2] = projected[:, 1]
    mass = np.ones((n, 3))
    tr, te = np.arange(28), np.arange(28, 40)
    out = score_spatial_alignment(
        centroids, mass, projected, ["agent", "block"], tr, te, np.random.default_rng(1), "mask"
    )
    assert out["fixed_slot"]["agent"] == 1
    assert out["fixed_slot"]["block"] == 2
    assert out["fixed_r2"]["agent"] == pytest.approx(1.0)
    assert out["oracle_r2"]["block"] == pytest.approx(1.0)
    assert out["per_slot"][1]["r2"]["agent"] == pytest.approx(1.0)
    assert out["per_slot"][1]["r2_xy"]["agent"]["x"] == pytest.approx(1.0)
    assert out["per_slot"][0]["r2"]["agent"] < 0.5
    assert out["n_shuffle"] == 100
    assert out["shuffle_r2"]["agent"] < 0.5
    assert out["shuffle_r2_std"]["agent"] >= 0.0
