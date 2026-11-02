"""Robot-agnostic placement geometry for the action layer.

Everything here is a pure function of what perception observed. There is no
``self``, no robot configuration read from inside, and no reach into a live
``Perception`` -- scene-wide helpers take the entity list explicitly. That is
what lets every robot profile share one implementation while keeping its own
calibration, clearances and command frame in its own JSON.

Quaternion convention
---------------------
The action layer speaks **wxyz**. ``controller/ros_controller.py`` maps
``pos_end_effector[3]`` onto ``orientation.w``, so every quaternion that reaches
a controller is w-first, and every function here that takes or returns one is
suffixed ``_wxyz``. The *inbound* ``/robot_pose`` is xyzw and is handled by
``tools/robot_tool.py`` -- do not mix the two.

Heights
-------
Two different questions, deliberately kept apart:

``src.placement_geometry.entity_height_m``
    generic, single-entity, scene-free. Used by memory, planning, validation.
``class_median_object_height_m``
    scene-aware refinement across same-``base_name`` siblings, because a
    top-down mask may expose only one instance's lid while a sibling reveals
    its side wall. Used only to build transient held geometry.
"""

from __future__ import annotations

import numpy as np

from src.placement_geometry import entity_height_m

SYMBOLIC_OBJECT_POSE_SYMBOLS = frozenset({"initial", "previous", "current", "final"})

# A held body counts as "enclosing" a destination only when its observed
# footprint is larger in both horizontal dimensions by this factor.
ENCLOSING_FOOTPRINT_RATIO = 1.25

# Bounds on a plausible class-median body height, in metres.
MIN_CLASS_HEIGHT_M = 0.002
MAX_CLASS_HEIGHT_M = 0.5


# ---------------------------------------------------------------------------
# Quaternions (wxyz)


def quat_wxyz_to_matrix(quaternion):
    """Rotation matrix for a ``[qw, qx, qy, qz]`` quaternion."""
    q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def normalize_quat_wxyz(quaternion):
    """Unit ``[qw, qx, qy, qz]``, or ``None`` when the input is unusable."""
    try:
        q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    except (TypeError, ValueError):
        return None
    norm = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or not np.isfinite(norm) or norm <= 0.0:
        return None
    return q / norm


def quat_multiply_wxyz(left, right):
    """Hamilton product for ``[qw, qx, qy, qz]`` poses."""
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64).reshape(4)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64).reshape(4)
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def world_yaw_rotated_quaternion(quaternion_wxyz, yaw_delta_rad):
    """Premultiply an outbound wxyz pose by an active world-Z rotation."""
    base = normalize_quat_wxyz(quaternion_wxyz)
    if base is None:
        return None
    yaw_quaternion = np.array(
        [
            np.cos(0.5 * float(yaw_delta_rad)),
            0.0,
            0.0,
            np.sin(0.5 * float(yaw_delta_rad)),
        ],
        dtype=np.float64,
    )
    return normalize_quat_wxyz(quat_multiply_wxyz(yaw_quaternion, base))


# ---------------------------------------------------------------------------
# Home-view directions


def home_view_directions_xy(init_quaternion_wxyz, camera_rotation_wxyz):
    """Robot-base xy unit vectors of the home-view directions.

    The home view is the camera image at the home posture: ``init_quaternion``
    is the TCP orientation there and ``camera_rotation`` the camera optical
    frame in the TCP frame (the eye-in-hand calibration). Image right is the
    optical +x axis and image down the optical +y axis, so ``forward`` (toward
    the top of the image) is optical -y. The result does not depend on the
    current wrist pose. ``None`` when a camera axis is (nearly) vertical and
    has no direction on the table.
    """
    rotation = quat_wxyz_to_matrix(init_quaternion_wxyz) @ quat_wxyz_to_matrix(
        camera_rotation_wxyz
    )
    right = rotation[:2, 0]
    forward = -rotation[:2, 1]
    right_norm = float(np.linalg.norm(right))
    forward_norm = float(np.linalg.norm(forward))
    if right_norm < 1e-6 or forward_norm < 1e-6:
        return None
    right = right / right_norm
    forward = forward / forward_norm
    return {
        "right": right.tolist(),
        "left": (-right).tolist(),
        "forward": forward.tolist(),
        "back": (-forward).tolist(),
    }


def home_view_box(centre_xy, extent_xy, directions):
    """A base-aligned footprint box, seen along the home-view directions.

    Returns its centre and half sizes in (right, forward) coordinates, from the
    ``home_view_directions_xy`` map. The half sizes bound the box when the home
    view is turned against the base axes.
    """
    right = np.asarray(directions["right"], dtype=np.float64)
    forward = np.asarray(directions["forward"], dtype=np.float64)
    centre = np.asarray(centre_xy, dtype=np.float64)
    extent = np.asarray(extent_xy, dtype=np.float64)
    return (
        np.array([centre @ right, centre @ forward]),
        0.5 * np.array([np.abs(right) @ extent, np.abs(forward) @ extent]),
    )


def home_view_box_points(centre_xy, half_sizes, directions, spacing_m=0.01):
    """Base-frame xy points covering a home-view box, edges and corners included.

    ``half_sizes`` are along (right, forward), as ``home_view_box`` gives them.
    """
    right = np.asarray(directions["right"], dtype=np.float64)
    forward = np.asarray(directions["forward"], dtype=np.float64)
    centre = np.asarray(centre_xy, dtype=np.float64)

    def steps(half):
        if half <= 0.0:
            return np.zeros(1)
        return np.linspace(-half, half, int(np.ceil(2.0 * half / spacing_m)) + 1)

    return [
        (centre + along_right * right + along_forward * forward).tolist()
        for along_right in steps(float(half_sizes[0]))
        for along_forward in steps(float(half_sizes[1]))
    ]


# ---------------------------------------------------------------------------
# Single-entity observation readers


def entity_stats(entity):
    """The dense world-XYZ statistics for an entity, from either carrier."""
    if entity is None:
        return None
    stats = getattr(entity, "world_xyz_stats", None)
    if not isinstance(stats, dict):
        stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
    return stats if isinstance(stats, dict) else None


def entity_yaw_rad(entity):
    if entity is None:
        return None
    try:
        yaw_rad = float(getattr(entity, "orientation_yaw_rad", None))
    except (TypeError, ValueError):
        return None
    return yaw_rad if np.isfinite(yaw_rad) else None


def entity_yaw_period_rad(entity):
    if entity is None:
        return None
    try:
        period_rad = float(getattr(entity, "orientation_period_rad", None))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(period_rad) or period_rad <= 0.0:
        return None
    return period_rad


def entity_height_m_or_zero(entity):
    """``entity_height_m`` with the sentinel the action layer expects.

    The action layer treats "no reliable height" as ``0.0`` because several
    waypoints add the value unconditionally; ``entity_height_m`` returns
    ``None`` so its other callers can tell the two apart.
    """
    return entity_height_m(entity) or 0.0


def reliable_grasp_affordance(entity):
    """The selected grasp, only when the observation vouched for it."""
    if entity is None:
        return None
    stats = entity_stats(entity)
    affordance = stats.get("grasp_affordance") if isinstance(stats, dict) else None
    if not isinstance(affordance, dict) or not affordance.get(
        "affordance_reliable", False
    ):
        return None
    selected = affordance.get("selected")
    if not isinstance(selected, dict) or not selected.get("reliable", False):
        return None
    try:
        tcp = np.asarray(
            selected["proposed_grasp_pose"]["tcp_position_world_m"],
            dtype=np.float64,
        ).reshape(3)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(tcp).all():
        return None
    return selected


def transient_held_geometry(entity):
    """Geometry recorded at grasp time, describing what the gripper now holds."""
    if entity is None:
        return None
    value = getattr(entity, "debug_metadata", {}).get("transient_held_geometry")
    return value if isinstance(value, dict) and value.get("reliable") else None


def xy_footprint_extent(entity):
    # Deliberately the live observation only, never the planning copy in
    # debug_metadata: a translated clone keeps its extent but not its identity.
    stats = getattr(entity, "world_xyz_stats", None)
    if not isinstance(stats, dict):
        return None
    try:
        q05 = np.asarray(stats["q05_m"], dtype=np.float64).reshape(3)
        q95 = np.asarray(stats["q95_m"], dtype=np.float64).reshape(3)
    except (KeyError, TypeError, ValueError):
        return None
    extent = q95[:2] - q05[:2]
    if not np.isfinite(extent).all() or np.any(extent <= 0.0):
        return None
    return extent


def entity_footprint_center_xy(entity):
    """Footprint midpoint, rejecting degenerate and implausibly wide masks."""
    stats = entity_stats(entity)
    if stats is None:
        return None
    try:
        q05 = np.asarray(stats.get("q05_m"), dtype=np.float64).reshape(3)
        q95 = np.asarray(stats.get("q95_m"), dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return None
    extent = q95[:2] - q05[:2]
    if (
        not np.isfinite(q05).all()
        or not np.isfinite(q95).all()
        or np.any(extent <= 0.001)
        or np.any(extent >= 1.0)
    ):
        return None
    center = (q05[:2] + q95[:2]) / 2.0
    return center.astype(float).tolist()


def observed_support_plane_z(entity):
    """The lower depth quantile the affordance model fitted under this body."""
    # Live observation only, as for xy_footprint_extent.
    stats = getattr(entity, "world_xyz_stats", None)
    if not isinstance(stats, dict):
        return None
    try:
        value = float(stats["grasp_affordance"]["surface_model"]["observation_z_q01_m"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def is_symbolic_object_pose(entity):
    """True for a remembered pose of an object, not for any symbolic position.

    Deliberately narrower than ``entity.is_symbolic_position``, which is also
    set for free-workspace and group-centre targets. Those carry no remembered
    grasp, so they must take the ordinary placement path.
    """
    if entity is None:
        return False
    symbolic = getattr(entity, "debug_metadata", {}).get("symbolic_position", {})
    return (
        isinstance(symbolic, dict)
        and symbolic.get("symbol") in SYMBOLIC_OBJECT_POSE_SYMBOLS
    )


def destination_subregion_metadata(entity):
    if entity is None:
        return None
    metadata = getattr(entity, "debug_metadata", {}).get("destination_subregion")
    return metadata if isinstance(metadata, dict) else None


def symbolic_placement_surface_z(entity):
    """The support height a remembered pose was recorded above, if any.

    Written by ``src/action.py`` for ``symbol == "initial"`` from what world
    memory recorded when the object was first seen. It is the metric answer to
    "put it back where it was" when no dense grasp affordance survives.
    """
    if entity is None:
        return None
    symbolic = getattr(entity, "debug_metadata", {}).get("symbolic_position", {})
    if not isinstance(symbolic, dict):
        return None
    try:
        surface_z = float(symbolic["placement_surface_z_m"])
    except (KeyError, TypeError, ValueError):
        return None
    return surface_z if np.isfinite(surface_z) else None


def tcp_xyz_from_entity(entity, offset=None):
    target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
    if offset is not None:
        target_pos[0] += float(offset[0])
        target_pos[1] += float(offset[1])
        target_pos[2] += float(offset[2])
    return target_pos


def pick_tcp_xyz_from_entity(entity, offset=None):
    """Grasp point for a pick: the affordance TCP when one is trustworthy."""
    selected = reliable_grasp_affordance(entity)
    if selected is None:
        return tcp_xyz_from_entity(entity, offset=offset)
    target_pos = [
        float(value)
        for value in selected["proposed_grasp_pose"]["tcp_position_world_m"]
    ]
    if offset is not None:
        target_pos = [target_pos[index] + float(offset[index]) for index in range(3)]
    return target_pos


# ---------------------------------------------------------------------------
# Scene-wide helpers -- entities are passed in, never reached through a robot


def support_plane_consensus(entities):
    """A robust scene consensus support height and a data-derived inlier radius.

    A lower depth quantile is not necessarily a support plane: an occluding
    body can fill the entire mask, in which case the quantile belongs to the
    object itself. Use the agreement between independently segmented scene
    entities to identify that failure without assuming an absolute table Z.
    """
    values = []
    for entity in entities or []:
        value = observed_support_plane_z(entity)
        if value is not None:
            values.append(float(value))
    if len(values) < 3:
        return None

    samples = np.asarray(values, dtype=np.float64)
    center = float(np.median(samples))
    deviations = np.abs(samples - center)
    mad = float(np.median(deviations))
    if not np.isfinite(center) or not np.isfinite(mad):
        return None

    # Convert MAD to a robust standard-deviation estimate. The radius is
    # learned from this observation, not from a table coordinate.
    robust_sigma = 1.4826 * mad
    if robust_sigma > np.finfo(np.float64).eps:
        radius = 3.0 * robust_sigma
    else:
        nonzero = deviations[deviations > np.finfo(np.float64).eps]
        if nonzero.size == 0:
            radius = np.finfo(np.float64).eps
        else:
            radius = float(np.min(nonzero)) * 0.5

    inliers = samples[deviations <= radius]
    if inliers.size < 2:
        return None
    refined_center = float(np.median(inliers))
    refined_deviations = np.abs(inliers - refined_center)
    refined_radius = max(radius, float(np.max(refined_deviations, initial=0.0)))
    return {
        "center_world_z_m": refined_center,
        "inlier_radius_m": refined_radius,
        "sample_count": int(samples.size),
        "inlier_count": int(inliers.size),
    }


def support_plane_is_consistent(value, consensus):
    """Fails open: without a consensus every observation is accepted."""
    if consensus is None:
        return True
    try:
        value = float(value)
        center = float(consensus["center_world_z_m"])
        radius = float(consensus["inlier_radius_m"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        np.isfinite(value)
        and np.isfinite(center)
        and np.isfinite(radius)
        and abs(value - center) <= radius
    )


def class_median_object_height_m(entity, entities):
    """Full body height, taken from equivalent instances of the same object.

    A top-down mask may expose only the top of one instance while a sibling
    reveals its side wall. The median visible 1--99 % extent recovers that
    shared physical dimension.
    """
    if entity is None:
        return 0.0
    base_name = str(getattr(entity, "base_name", None) or entity.name)
    candidates = []
    seen_names = set()
    for sibling in [entity, *(entities or [])]:
        sibling_name = str(getattr(sibling, "name", ""))
        if sibling_name in seen_names:
            continue
        seen_names.add(sibling_name)
        sibling_base = str(getattr(sibling, "base_name", None) or sibling_name)
        if sibling_base != base_name:
            continue
        stats = getattr(sibling, "world_xyz_stats", None)
        try:
            affordance = stats.get("grasp_affordance", {})
            surface_model = affordance.get("surface_model", {})
            height = float(
                surface_model.get(
                    "observation_z_extent_m",
                    stats.get("z_visible_extent_m", 0.0),
                )
            )
        except (AttributeError, TypeError, ValueError):
            continue
        if np.isfinite(height) and MIN_CLASS_HEIGHT_M < height < MAX_CLASS_HEIGHT_M:
            candidates.append(height)
    if candidates:
        return float(np.median(candidates))
    return entity_height_m_or_zero(entity)


def maximum_observed_obstacle_top_z(entities, exclude_name=None):
    """Highest observed surface in the scene, ignoring the held object."""
    heights = []
    for entity in entities or []:
        if getattr(entity, "name", None) == exclude_name:
            continue
        stats = getattr(entity, "world_xyz_stats", None)
        try:
            value = float(stats.get("z_visible_q99_m", stats["q95_m"][2]))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if np.isfinite(value):
            heights.append(value)
    return max(heights) if heights else None


def transport_tcp_z(held_entity, entities, *, transport_clearance_m):
    """TCP height that clears every observed obstacle, or ``None`` if unknown."""
    geometry = transient_held_geometry(held_entity)
    obstacle_top_z = maximum_observed_obstacle_top_z(
        entities, exclude_name=getattr(held_entity, "name", None)
    )
    if geometry is None or obstacle_top_z is None:
        return None
    return (
        float(obstacle_top_z)
        + float(geometry["tcp_from_object_bottom_z_m"])
        + float(transport_clearance_m)
    )


# ---------------------------------------------------------------------------
# Held-object geometry


def prepare_transient_held_geometry(entity, entities):
    """Record where the gripper grips this body, so placement can undo it.

    Written onto the entity because the placement waypoints are computed later,
    after the object has already been lifted and no longer matches its own
    observation.
    """
    selected = reliable_grasp_affordance(entity)
    if selected is None or entity is None:
        return None
    stats = getattr(entity, "world_xyz_stats", None)
    if not isinstance(stats, dict):
        return None
    try:
        grasp_tcp = np.asarray(
            selected["proposed_grasp_pose"]["tcp_position_world_m"],
            dtype=np.float64,
        ).reshape(3)
        q05 = np.asarray(stats["q05_m"], dtype=np.float64).reshape(3)
        q95 = np.asarray(stats["q95_m"], dtype=np.float64).reshape(3)
    except (KeyError, TypeError, ValueError):
        return None
    object_height = class_median_object_height_m(entity, entities)
    if (
        not np.isfinite(grasp_tcp).all()
        or not np.isfinite(q05).all()
        or not np.isfinite(q95).all()
        or object_height <= 0.0
    ):
        return None
    object_center_xy = (q05[:2] + q95[:2]) * 0.5
    try:
        object_top_z = float(selected["top_surface_z_m"])
    except (KeyError, TypeError, ValueError):
        try:
            object_top_z = float(stats.get("z_visible_q99_m", q95[2]))
        except (TypeError, ValueError):
            object_top_z = float(q95[2])
    object_bottom_z = float(object_top_z - object_height)
    source_support_plane_z = None
    try:
        source_support_plane_z = float(
            stats["grasp_affordance"]["surface_model"]["observation_z_q01_m"]
        )
    except (KeyError, TypeError, ValueError):
        pass
    if source_support_plane_z is not None and not np.isfinite(source_support_plane_z):
        source_support_plane_z = None
    geometry = {
        "reliable": True,
        "grasp_tcp_world_m": grasp_tcp.astype(float).tolist(),
        "object_center_world_xy_m": object_center_xy.astype(float).tolist(),
        "object_bottom_world_z_m": object_bottom_z,
        "tcp_from_object_center_world_xy_m": (grasp_tcp[:2] - object_center_xy)
        .astype(float)
        .tolist(),
        "tcp_from_object_bottom_z_m": float(grasp_tcp[2] - object_bottom_z),
        "source_support_plane_world_z_m": source_support_plane_z,
    }
    entity.debug_metadata["transient_held_geometry"] = geometry
    return geometry


def enclosing_support_plane_z(destination, held_entity, entities):
    """Support-relative placement for a larger hollow or handled body.

    Deliberately category-agnostic: a placement counts as enclosing only when a
    reliably graspable body's observed footprint is larger than the destination
    in both horizontal dimensions and both observations expose a finite lower
    support plane.
    """
    transient = transient_held_geometry(held_entity)
    if transient is None:
        return None
    held_extent = xy_footprint_extent(held_entity)
    destination_extent = xy_footprint_extent(destination)
    if held_extent is None or destination_extent is None:
        return None
    scale = held_extent / destination_extent
    if np.any(scale <= ENCLOSING_FOOTPRINT_RATIO):
        return None
    source_plane = transient.get("source_support_plane_world_z_m")
    target_plane = observed_support_plane_z(destination)
    try:
        source_plane = float(source_plane)
        target_plane = float(target_plane)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(source_plane) or not np.isfinite(target_plane):
        return None
    consensus = support_plane_consensus(entities)
    if not support_plane_is_consistent(
        source_plane, consensus
    ) or not support_plane_is_consistent(target_plane, consensus):
        # An occluding body can make a quantile describe the object rather than
        # the table. Keep the observed grasp Z instead of trusting the shift.
        return source_plane, source_plane
    return source_plane, target_plane


# ---------------------------------------------------------------------------
# Orientation


def resolve_pick_orientation(
    pick_entity,
    *,
    init_quaternion_wxyz,
    axis_local=(0.0, 0.0, 1.0),
    symmetry_period_rad=np.pi,
):
    """Align the gripper only when this batch needs a reliable object yaw."""
    if not bool(getattr(pick_entity, "orientation_manipulation_relevant", False)):
        return None, 0.0
    current_yaw = entity_yaw_rad(pick_entity)
    if current_yaw is None or entity_yaw_period_rad(pick_entity) is None:
        return None, 0.0

    try:
        axis = np.asarray(axis_local, dtype=np.float64).reshape(3)
        axis_world = quat_wxyz_to_matrix(init_quaternion_wxyz) @ axis
        reference_yaw = float(np.arctan2(axis_world[1], axis_world[0]))
        symmetry_period = float(symmetry_period_rad)
    except (TypeError, ValueError):
        return None, 0.0
    if (
        not np.isfinite(axis_world).all()
        or np.linalg.norm(axis_world[:2]) <= 1e-9
        or not np.isfinite(symmetry_period)
        or symmetry_period <= 0.0
    ):
        return None, 0.0

    alignment_delta = float(
        (current_yaw - reference_yaw + 0.5 * symmetry_period) % symmetry_period
        - 0.5 * symmetry_period
    )
    pick_quaternion = world_yaw_rotated_quaternion(
        init_quaternion_wxyz,
        alignment_delta,
    )
    if pick_quaternion is None:
        return None, 0.0
    return pick_quaternion.astype(float).tolist(), alignment_delta


def resolve_place_orientation(
    pick_entity,
    place_entity,
    *,
    init_quaternion_wxyz,
    pick_quaternion_wxyz=None,
):
    """Resolve a reliable target yaw, or keep the unrotated pose.

    A visible support's own orientation is never used implicitly. Rotation is
    relevant only when the destination explicitly carries a target yaw, normally
    from a remembered symbolic pose.
    """
    source_yaw = entity_yaw_rad(pick_entity)
    source_period = entity_yaw_period_rad(pick_entity)
    if source_yaw is None or source_period is None:
        return None, 0.0

    try:
        target_yaw = float(getattr(place_entity, "target_orientation_yaw_rad", None))
    except (TypeError, ValueError):
        return pick_quaternion_wxyz, 0.0
    target_period = entity_yaw_period_rad(place_entity)

    if (
        not np.isfinite(target_yaw)
        or target_period is None
        or not np.isclose(source_period, target_period, atol=1e-6)
    ):
        return pick_quaternion_wxyz, 0.0

    delta_yaw = float(
        (target_yaw - source_yaw + 0.5 * source_period) % source_period
        - 0.5 * source_period
    )
    base_quaternion = pick_quaternion_wxyz or init_quaternion_wxyz
    target_quaternion = world_yaw_rotated_quaternion(base_quaternion, delta_yaw)
    if target_quaternion is None:
        return None, 0.0
    return target_quaternion.astype(float).tolist(), delta_yaw


# ---------------------------------------------------------------------------
# Placement target


def _rotate_xy(offset_xy, yaw_delta_rad):
    cosine = float(np.cos(yaw_delta_rad))
    sine = float(np.sin(yaw_delta_rad))
    return np.array(
        [
            cosine * offset_xy[0] - sine * offset_xy[1],
            sine * offset_xy[0] + cosine * offset_xy[1],
        ],
        dtype=np.float64,
    )


def place_target_tcp_xyz(
    place_entity,
    held_entity,
    entities,
    *,
    place_tcp_clearance_m=0.0,
    affordance_place_clearance_m=0.003,
    height_fn=None,
    use_symbolic_surface_z=True,
    yaw_delta_rad=0.0,
):
    """Where the TCP must be to release the held body onto the destination.

    Returns ``(target_xyz, held_height_m, used_enclosing, symbolic_object_pose)``.

    For a remembered object pose the strategy is a fallback chain, ordered by
    how much the observation supports:

    1. the remembered pose's own reliable grasp affordance;
    2. its footprint centre plus the grasp offset swung by the yaw delta;
    3. its recorded support surface plus the held object's height;
    4. the raw marker position.

    ``height_fn`` resolves the held object's metric height; it is injected so
    the caller decides which height contract applies.
    """
    if height_fn is None:
        height_fn = entity_height_m_or_zero

    target_pos = tcp_xyz_from_entity(place_entity)
    symbolic_object_pose = is_symbolic_object_pose(place_entity)
    held_height = 0.0
    orientation_rotated = bool(abs(float(yaw_delta_rad)) > 1e-12)

    transient = transient_held_geometry(held_entity)
    if symbolic_object_pose and transient is not None and not orientation_rotated:
        symbolic_affordance = reliable_grasp_affordance(place_entity)
        if symbolic_affordance is not None:
            target_pos = [
                float(value)
                for value in symbolic_affordance["proposed_grasp_pose"][
                    "tcp_position_world_m"
                ]
            ]
            return target_pos, height_fn(held_entity), False, symbolic_object_pose

    if symbolic_object_pose and transient is not None and orientation_rotated:
        footprint_center = entity_footprint_center_xy(place_entity)
        if footprint_center is not None:
            rotated_offset = _rotate_xy(
                np.asarray(
                    transient["tcp_from_object_center_world_xy_m"],
                    dtype=np.float64,
                ).reshape(2),
                yaw_delta_rad,
            )
            target_pos[0] = float(footprint_center[0] + rotated_offset[0])
            target_pos[1] = float(footprint_center[1] + rotated_offset[1])
            held_height = height_fn(held_entity)

    if symbolic_object_pose:
        # Rung 3. Without it the object is released at the marker's own Z,
        # which ignores how tall the thing in the gripper is.
        surface_z = (
            symbolic_placement_surface_z(place_entity)
            if use_symbolic_surface_z
            else None
        )
        if surface_z is not None:
            held_height = height_fn(held_entity)
            target_pos[2] = surface_z + held_height + float(place_tcp_clearance_m)
        return target_pos, held_height, False, symbolic_object_pose

    destination_subregion = destination_subregion_metadata(place_entity)
    if not symbolic_object_pose and destination_subregion is None:
        footprint_center = entity_footprint_center_xy(place_entity)
        if footprint_center is not None:
            target_pos[0], target_pos[1] = footprint_center

    if not symbolic_object_pose:
        if transient is not None:
            pick_offset_world = np.asarray(
                transient["tcp_from_object_center_world_xy_m"],
                dtype=np.float64,
            ).reshape(2)
            if orientation_rotated:
                pick_offset_world = _rotate_xy(pick_offset_world, yaw_delta_rad)
            target_pos[0] += float(pick_offset_world[0])
            target_pos[1] += float(pick_offset_world[1])
            enclosing_planes = enclosing_support_plane_z(
                place_entity, held_entity, entities
            )
            if enclosing_planes is not None:
                source_plane, target_plane = enclosing_planes
                target_pos[2] = float(transient["grasp_tcp_world_m"][2]) + (
                    target_plane - source_plane
                )
            else:
                target_pos[2] += float(transient["tcp_from_object_bottom_z_m"]) + float(
                    affordance_place_clearance_m
                )
            return (
                target_pos,
                height_fn(held_entity),
                enclosing_planes is not None,
                symbolic_object_pose,
            )
        held_height = height_fn(held_entity)
        if held_height <= 0.0 and held_entity is not None:
            try:
                held_height = max(
                    0.0,
                    float(held_entity.robot_frame_pos[2])
                    - float(place_entity.robot_frame_pos[2]),
                )
            except (TypeError, ValueError, IndexError):
                held_height = 0.0
        target_pos[2] += held_height + float(place_tcp_clearance_m)
    return target_pos, held_height, False, symbolic_object_pose


def planned_object_center_xyz(
    place_entity,
    held_entity,
    entities,
    *,
    place_tcp_clearance_m=0.0,
    affordance_place_clearance_m=0.003,
    height_fn=None,
    use_symbolic_surface_z=True,
    yaw_delta_rad=0.0,
):
    """The planned rigid-body centre, i.e. where the object itself will land.

    The planner needs this rather than the TCP target, because an off-centre
    grasp puts the gripper somewhere the body will not be.
    """
    target_tcp, _height, _enclosing, _symbolic = place_target_tcp_xyz(
        place_entity,
        held_entity,
        entities,
        place_tcp_clearance_m=place_tcp_clearance_m,
        affordance_place_clearance_m=affordance_place_clearance_m,
        height_fn=height_fn,
        use_symbolic_surface_z=use_symbolic_surface_z,
        yaw_delta_rad=yaw_delta_rad,
    )
    transient = transient_held_geometry(held_entity)
    if transient is not None and held_entity is not None:
        try:
            current_reference = np.asarray(
                held_entity.robot_frame_pos[:3], dtype=np.float64
            )
            current_tcp = np.asarray(transient["grasp_tcp_world_m"], dtype=np.float64)
            target_tcp_array = np.asarray(target_tcp[:3], dtype=np.float64)
        except (KeyError, TypeError, ValueError, IndexError):
            pass
        else:
            if (
                np.isfinite(current_reference).all()
                and np.isfinite(current_tcp).all()
                and np.isfinite(target_tcp_array).all()
            ):
                tcp_offset = current_tcp - current_reference
                if abs(float(yaw_delta_rad)) > 1e-12:
                    tcp_offset[:2] = _rotate_xy(tcp_offset[:2], yaw_delta_rad)
                return (target_tcp_array - tcp_offset).astype(float).tolist()
    return [float(value) for value in target_tcp[:3]]


__all__ = [
    "class_median_object_height_m",
    "destination_subregion_metadata",
    "enclosing_support_plane_z",
    "entity_footprint_center_xy",
    "entity_height_m",
    "entity_height_m_or_zero",
    "entity_stats",
    "entity_yaw_period_rad",
    "entity_yaw_rad",
    "home_view_box",
    "home_view_box_points",
    "home_view_directions_xy",
    "is_symbolic_object_pose",
    "maximum_observed_obstacle_top_z",
    "normalize_quat_wxyz",
    "observed_support_plane_z",
    "pick_tcp_xyz_from_entity",
    "place_target_tcp_xyz",
    "planned_object_center_xyz",
    "prepare_transient_held_geometry",
    "quat_multiply_wxyz",
    "quat_wxyz_to_matrix",
    "reliable_grasp_affordance",
    "resolve_pick_orientation",
    "resolve_place_orientation",
    "support_plane_consensus",
    "symbolic_placement_surface_z",
    "support_plane_is_consistent",
    "tcp_xyz_from_entity",
    "transient_held_geometry",
    "transport_tcp_z",
    "world_yaw_rotated_quaternion",
    "xy_footprint_extent",
]
