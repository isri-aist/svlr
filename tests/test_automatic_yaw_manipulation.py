import math
from types import SimpleNamespace

import numpy as np
import pytest

from actions.RMBENCH_actions import RMBENCHActions
from src.action import ActionManager
from src.entity import Entity
from src.world_memory import WorldMemory
from tools.robot_tool import RobotCamera


def _wrap(angle, period=2.0 * math.pi):
    return (float(angle) + 0.5 * period) % period - 0.5 * period


def _synthetic_asymmetric_observation(yaw_rad):
    coordinates = np.linspace(-0.12, 0.12, 241)
    world_x, world_y = np.meshgrid(coordinates, coordinates)
    longitudinal = world_x * math.cos(yaw_rad) + world_y * math.sin(yaw_rad)
    transverse = -world_x * math.sin(yaw_rad) + world_y * math.cos(yaw_rad)
    narrow = (
        (longitudinal >= -0.065)
        & (longitudinal <= 0.035)
        & (np.abs(transverse) <= 0.014)
    )
    broad = (
        (longitudinal >= 0.025)
        & (longitudinal <= 0.065)
        & (np.abs(transverse) <= 0.050)
    )
    mask = narrow | broad
    world = np.stack(
        [world_x, world_y, np.full_like(world_x, 0.05)],
        axis=-1,
    ).astype(np.float32)
    camera = object.__new__(RobotCamera)
    camera.args = SimpleNamespace(camera_world_xyz_image_m=world)
    camera.robot_info = {"init_pose": {"pos_end_effector": [0, 0, 0, 0, 0, 0, 1]}}
    rows, columns = np.nonzero(mask)
    pixel = [float(np.median(columns)), float(np.median(rows))]
    return camera, pixel, mask.astype(np.uint8)


@pytest.mark.parametrize(
    "yaw_rad",
    [0.0, math.radians(30.0), math.pi / 2.0, math.radians(170.0)],
)
def test_directed_yaw_comes_from_aligned_mask_and_world_points(yaw_rad):
    camera, pixel, mask = _synthetic_asymmetric_observation(yaw_rad)

    orientation = camera.sim_world_robot_stats(pixel, mask=mask)["planar_orientation"]

    assert abs(_wrap(orientation["yaw_world_rad"] - yaw_rad)) < math.radians(3.0)
    assert orientation["directional"] is True
    assert orientation["period_rad"] == pytest.approx(2.0 * math.pi)
    assert orientation["source"] == "mask_horizontal_surfaces"


def test_pre_depth_cleaning_mask_drives_yaw_without_changing_position_stats():
    yaw_rad = math.radians(55.0)
    camera, pixel, geometry_mask = _synthetic_asymmetric_observation(yaw_rad)
    world = camera.args.camera_world_xyz_image_m
    longitudinal = world[..., 0] * math.cos(yaw_rad) + world[..., 1] * math.sin(yaw_rad)
    cleaned_mask = geometry_mask.astype(bool) & (longitudinal <= 0.02)

    stats = camera.sim_world_robot_stats(
        pixel,
        mask=cleaned_mask,
        affordance_mask=geometry_mask,
    )

    assert stats["count"] == int(np.count_nonzero(cleaned_mask))
    assert stats["planar_orientation"]["source"] == (
        "pre_depth_cleaning_horizontal_surfaces"
    )
    assert abs(
        _wrap(stats["planar_orientation"]["yaw_world_rad"] - yaw_rad)
    ) < math.radians(3.0)


def test_weak_planar_axis_is_rejected():
    coordinates = np.linspace(-0.06, 0.06, 161)
    world_x, world_y = np.meshgrid(coordinates, coordinates)
    mask = (world_x / 0.05) ** 2 + (world_y / 0.046) ** 2 <= 1.0
    world = np.stack(
        [world_x, world_y, np.full_like(world_x, 0.05)],
        axis=-1,
    ).astype(np.float32)
    camera = object.__new__(RobotCamera)
    camera.args = SimpleNamespace(camera_world_xyz_image_m=world)
    camera.robot_info = {"init_pose": {"pos_end_effector": [0, 0, 0, 0, 0, 0, 1]}}

    stats = camera.sim_world_robot_stats([80.0, 80.0], mask=mask)

    assert "planar_orientation" not in stats


def _entity(name, position, yaw=None, period=2.0 * math.pi):
    entity = Entity(name)
    entity.robot_frame_pos = list(position)
    entity.camera_frame_pos = list(position)
    entity.found = True
    entity.orientation_yaw_rad = yaw
    entity.orientation_period_rad = period if yaw is not None else None
    entity.orientation_confidence = 0.8 if yaw is not None else None
    return entity


def test_entity_and_memory_keep_initial_yaw_private_and_immutable():
    expected_yaw = math.radians(-40.0)
    camera, pixel, mask = _synthetic_asymmetric_observation(expected_yaw)
    entity = Entity("asymmetric object", robot_camera=camera)
    entity.update_position(pixel, mask=mask)
    memory = WorldMemory()
    memory.update_from_observation([entity])

    entity.robot_frame_pos = [0.2, -0.05, 0.8]
    entity.orientation_yaw_rad = 1.1
    entity.orientation_period_rad = math.pi
    memory.update_from_observation([entity])
    record = memory.objects[entity.name]

    assert abs(_wrap(record.initial_yaw_robot_rad - expected_yaw)) < math.radians(3.0)
    assert record.initial_yaw_period_rad == pytest.approx(2.0 * math.pi)
    assert record.current_yaw_robot_rad == pytest.approx(1.1)
    assert record.current_yaw_period_rad == pytest.approx(math.pi)
    assert "yaw" not in memory.to_prompt().lower()
    assert "orientation" not in memory.to_prompt().lower()


def test_missing_initial_yaw_is_never_backfilled():
    memory = WorldMemory()
    entity = _entity("movable object", [0.0, 0.0, 0.8])
    memory.update_from_observation([entity])
    entity.orientation_yaw_rad = 0.7
    entity.orientation_period_rad = 2.0 * math.pi
    memory.update_from_observation([entity])

    assert memory.objects[entity.name].initial_yaw_robot_rad is None
    assert memory.objects[entity.name].current_yaw_robot_rad == pytest.approx(0.7)


def test_lost_observation_clears_every_private_orientation_field():
    entity = _entity("movable object", [0.0, 0.0, 0.8], yaw=0.7)
    entity.orientation_source = "reliable geometry"
    entity.target_orientation_yaw_rad = 1.2
    entity.orientation_manipulation_relevant = True

    entity.update_position(None)

    assert entity.orientation_yaw_rad is None
    assert entity.orientation_period_rad is None
    assert entity.orientation_confidence is None
    assert entity.orientation_source is None
    assert entity.target_orientation_yaw_rad is None
    assert entity.orientation_manipulation_relevant is False


def _manager(memory):
    manager = ActionManager.__new__(ActionManager)
    manager.world_memory = memory
    manager.pending_memory_updates = []
    manager.robot_action_class = RMBENCHActions()
    return manager


def test_symbolic_pose_carries_target_yaw_but_physical_support_does_not():
    memory = WorldMemory()
    base = _entity("object 1", [0.1, -0.1, 0.8], yaw=0.35)
    memory.update_from_observation([base])
    base.robot_frame_pos = [0.25, 0.0, 0.8]
    base.orientation_yaw_rad = 1.2
    memory.update_from_observation([base])
    manager = _manager(memory)

    symbolic = manager._match_symbolic_position_parameter(
        "object 1 initial position",
        [base],
    )
    physical_support = _entity("physical support", [0.0, 0.0, 0.75], yaw=-0.9)

    assert symbolic.target_orientation_yaw_rad == pytest.approx(0.35)
    assert symbolic.orientation_period_rad == pytest.approx(2.0 * math.pi)
    assert physical_support.target_orientation_yaw_rad is None
    assert manager._planned_destination_yaw(base, physical_support) == pytest.approx(
        1.2
    )


def test_three_step_exchange_swaps_private_initial_yaws():
    memory = WorldMemory()
    first = _entity("first object", [-0.1, -0.1, 0.8], yaw=0.1)
    second = _entity("second object", [0.1, -0.1, 0.8], yaw=1.0)
    memory.update_from_observation([first, second])
    manager = _manager(memory)
    planning = manager._planning_entities_from_environment([first, second])
    free = _entity("free workspace position", [0.0, 0.0, 0.8])

    steps = [
        ("first object", free),
        (
            "second object",
            manager._match_symbolic_position_parameter(
                "first object initial position", list(planning.values())
            ),
        ),
    ]
    for picked_name, destination in steps:
        picked = planning[picked_name]
        manager._remember_pending_action("pick_and_place", [picked, destination])
        manager._apply_planned_action_effect(
            "pick_and_place", [picked, destination], planning
        )
    destination = manager._match_symbolic_position_parameter(
        "second object initial position", list(planning.values())
    )
    picked = planning["first object"]
    manager._remember_pending_action("pick_and_place", [picked, destination])
    manager._apply_planned_action_effect(
        "pick_and_place", [picked, destination], planning
    )
    manager.commit_completed_actions()

    assert memory.objects["first object"].current_yaw_robot_rad == pytest.approx(1.0)
    assert memory.objects["second object"].current_yaw_robot_rad == pytest.approx(0.1)


def test_oriented_target_marks_every_pick_of_the_same_object_in_one_batch():
    manager = _manager(WorldMemory())
    first_pick = _entity("first object", [0.0, 0.0, 0.8], yaw=0.1)
    later_pick = _entity("first object", [0.2, 0.0, 0.8], yaw=0.1)
    buffer = _entity("free workspace position", [0.2, -0.2, 0.8])
    target = _entity("remembered pose", [-0.1, 0.0, 0.8])
    target.target_orientation_yaw_rad = 1.0
    target.orientation_period_rad = 2.0 * math.pi
    actions = [
        {"action": "pick_and_place", "param": [first_pick, buffer]},
        {"action": "pick_and_place", "param": [later_pick, target]},
    ]

    manager._mark_orientation_relevant_pickups(actions)

    assert first_pick.orientation_manipulation_relevant is True
    assert later_pick.orientation_manipulation_relevant is True


def _materialize(robot, sequence):
    return [
        robot.call_low_level_action(step["function"], *step["params"])
        for step in sequence
    ]


def _motion_poses(robot, sequence, prefix):
    poses = []
    for step in sequence:
        if not step["function"].startswith(prefix):
            continue
        command = robot.call_low_level_action(step["function"], *step["params"])
        poses.append(command[0]["pos_end_effector"])
    return poses


def test_yaw_without_explicit_target_keeps_legacy_payload_byte_for_byte():
    plain_robot = RMBENCHActions()
    yaw_robot = RMBENCHActions()
    plain_pick = _entity("object", [-0.1, -0.1, 0.8])
    plain_destination = _entity("support", [0.1, -0.1, 0.8])
    yaw_pick = _entity("object", [-0.1, -0.1, 0.8], yaw=0.4)
    yaw_destination = _entity("support", [0.1, -0.1, 0.8], yaw=-0.7)

    expected = _materialize(
        plain_robot, plain_robot.pick_and_place(plain_pick, plain_destination)
    )
    observed = _materialize(
        yaw_robot, yaw_robot.pick_and_place(yaw_pick, yaw_destination)
    )

    assert observed == expected


def test_oriented_target_rotates_only_place_waypoints_in_wxyz():
    robot = RMBENCHActions()
    picked = _entity("held object", [-0.1, -0.1, 0.8], yaw=0.0)
    destination = _entity("remembered pose", [0.1, -0.1, 0.8])
    destination.target_orientation_yaw_rad = math.pi / 2.0
    destination.orientation_period_rad = 2.0 * math.pi

    sequence = robot.pick_and_place(picked, destination)
    pick_poses = [
        robot.call_low_level_action(step["function"], *step["params"])[0][
            "pos_end_effector"
        ]
        for step in sequence
        if step["function"] in {"go_high", "go_mid", "go_low"}
    ]
    place_poses = _motion_poses(robot, sequence, "go_place")
    expected_rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    ) @ robot._quat_wxyz_to_matrix(robot.init_quaternion)

    assert all(pose[3:] == robot.init_quaternion for pose in pick_poses)
    for pose in place_poses:
        assert robot._quat_wxyz_to_matrix(pose[3:]) == pytest.approx(
            expected_rotation, abs=1e-9
        )


def test_relevant_yaw_aligns_pick_and_composes_place_from_pick_quaternion():
    robot = RMBENCHActions()
    picked = _entity("held object", [-0.1, -0.1, 0.8], yaw=0.2)
    picked.orientation_manipulation_relevant = True
    destination = _entity("remembered pose", [0.1, -0.1, 0.8])
    destination.target_orientation_yaw_rad = 1.0
    destination.orientation_period_rad = 2.0 * math.pi

    pick_quaternion, _ = robot._resolve_pick_orientation(picked)
    target_quaternion, delta = robot._resolve_place_orientation(
        picked,
        destination,
        pick_quaternion_wxyz=pick_quaternion,
    )
    sequence = robot.pick_and_place(picked, destination)

    for pose in _motion_poses(robot, sequence, "go_"):
        # Filtered precisely below; this loop only validates finite quaternions.
        assert np.isfinite(pose[3:]).all()
    pick_poses = [
        robot.call_low_level_action(step["function"], *step["params"])[0][
            "pos_end_effector"
        ]
        for step in sequence
        if step["function"] in {"go_high", "go_mid", "go_low"}
    ]
    place_poses = _motion_poses(robot, sequence, "go_place")

    assert all(pose[3:] == pytest.approx(pick_quaternion) for pose in pick_poses)
    assert target_quaternion == pytest.approx(
        robot._world_yaw_rotated_quaternion(pick_quaternion, delta)
    )
    assert all(pose[3:] == pytest.approx(target_quaternion) for pose in place_poses)


def test_relevant_pick_keeps_its_alignment_when_destination_has_no_yaw():
    robot = RMBENCHActions()
    picked = _entity("held object", [-0.1, -0.1, 0.8], yaw=0.4)
    picked.orientation_manipulation_relevant = True
    buffer = _entity("free workspace position", [0.1, -0.2, 0.8])

    sequence = robot.pick_and_place(picked, buffer)
    pick_quaternion, _ = robot._resolve_pick_orientation(picked)

    pick_poses = [
        robot.call_low_level_action(step["function"], *step["params"])[0][
            "pos_end_effector"
        ]
        for step in sequence
        if step["function"] in {"go_high", "go_mid", "go_low"}
    ]
    place_poses = _motion_poses(robot, sequence, "go_place")
    assert all(pose[3:] == pytest.approx(pick_quaternion) for pose in pick_poses)
    assert all(pose[3:] == pytest.approx(pick_quaternion) for pose in place_poses)


def test_incompatible_periods_fail_open_to_exact_legacy_payload():
    robot = RMBENCHActions()
    picked = _entity("held object", [0.0, 0.0, 0.8], yaw=0.0, period=math.pi)
    destination = _entity("remembered pose", [0.2, 0.0, 0.8])
    destination.target_orientation_yaw_rad = math.pi / 2.0
    destination.orientation_period_rad = 2.0 * math.pi

    sequence = robot.pick_and_place(picked, destination)

    assert all(
        len(step["params"]) == 2
        for step in sequence
        if step["function"].startswith("go_place")
    )
    assert all(
        pose[3:] == robot.init_quaternion
        for pose in _motion_poses(robot, sequence, "go_place")
    )


def test_rotated_quaternion_is_used_for_tcp_calibration():
    robot = RMBENCHActions()
    robot._command_to_tcp_local_m = lambda: np.array([0.10, 0.02, 0.0])
    picked = _entity("held object", [0.0, 0.0, 0.8], yaw=0.0)
    destination = _entity("remembered pose", [0.2, 0.0, 0.8])
    destination.target_orientation_yaw_rad = math.pi / 2.0
    destination.orientation_period_rad = 2.0 * math.pi
    quaternion, _ = robot._resolve_place_orientation(picked, destination)
    tcp_target = np.array([0.3, -0.1, 0.9])

    command = robot._command_xyz_for_tcp_target(tcp_target, quaternion_wxyz=quaternion)
    expected = tcp_target - (
        robot._quat_wxyz_to_matrix(quaternion) @ robot._command_to_tcp_local_m()
    )

    assert command == pytest.approx(expected)


def test_rotated_grasp_offset_keeps_object_center_on_symbolic_pose():
    robot = RMBENCHActions()
    held = _entity("held object", [0.0, 0.0, 0.8], yaw=0.0)
    held.debug_metadata["transient_held_geometry"] = {
        "reliable": True,
        "grasp_tcp_world_m": [0.02, 0.0, 0.8],
        "object_center_world_xy_m": [0.0, 0.0],
        "tcp_from_object_center_world_xy_m": [0.02, 0.0],
        "tcp_from_object_bottom_z_m": 0.04,
        "source_support_plane_world_z_m": 0.75,
    }
    destination = _entity("remembered pose", [0.3, 0.1, 0.8])
    destination.debug_metadata["symbolic_position"] = {
        "object": "destination object",
        "symbol": "initial",
    }
    destination.world_xyz_stats = {
        "q05_m": [0.25, 0.05, 0.75],
        "q95_m": [0.35, 0.15, 0.81],
        "z_extent_m": 0.06,
    }

    target, _, _, _ = robot._place_target_tcp_xyz(
        destination,
        held_entity=held,
        yaw_delta_rad=math.pi / 2.0,
    )

    assert target[:2] == pytest.approx([0.3, 0.12])


def test_shadow_plan_uses_rotated_grasp_offset_for_object_center():
    manager = _manager(WorldMemory())
    held = _entity("held object", [0.0, 0.0, 0.8], yaw=0.0)
    held.debug_metadata["transient_held_geometry"] = {
        "reliable": True,
        "grasp_tcp_world_m": [0.02, 0.0, 0.8],
        "object_center_world_xy_m": [0.0, 0.0],
        "tcp_from_object_center_world_xy_m": [0.02, 0.0],
        "tcp_from_object_bottom_z_m": 0.04,
        "source_support_plane_world_z_m": 0.75,
    }
    destination = _entity("remembered pose", [0.3, 0.1, 0.8])
    destination.debug_metadata["symbolic_position"] = {
        "object": "destination object",
        "symbol": "initial",
    }
    destination.world_xyz_stats = {
        "q05_m": [0.25, 0.05, 0.75],
        "q95_m": [0.35, 0.15, 0.81],
        "z_extent_m": 0.06,
    }

    planned = manager._planned_destination_position(
        held,
        destination,
        yaw_delta_rad=math.pi / 2.0,
    )

    assert planned[:2] == pytest.approx([0.3, 0.1])


def test_rotated_shadow_clone_discards_stale_grasp_geometry():
    manager = _manager(WorldMemory())
    held = _entity("held object", [0.0, 0.0, 0.8], yaw=0.0)
    held.world_xyz_stats = {
        "median_m": [0.0, 0.0, 0.8],
        "grasp_affordance": {"reliable": True},
        "asymmetric_grasp_point_m": [0.02, 0.0, 0.8],
        "planar_orientation": {"yaw_world_rad": 0.0},
    }
    held.debug_metadata["transient_held_geometry"] = {"reliable": True}

    clone = manager._clone_entity_for_plan(
        held,
        position_override=[0.3, 0.1, 0.8],
        yaw_delta_rad=math.pi / 2.0,
    )

    assert clone.robot_frame_pos[:2] == pytest.approx([0.3, 0.1])
    assert clone.world_xyz_stats["median_m"][:2] == pytest.approx([0.3, 0.1])
    assert "grasp_affordance" not in clone.world_xyz_stats
    assert "asymmetric_grasp_point_m" not in clone.world_xyz_stats
    assert "planar_orientation" not in clone.world_xyz_stats
    assert "transient_held_geometry" not in clone.debug_metadata
