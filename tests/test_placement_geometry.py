"""Pins ``entity_height_m``, the one metric-height contract shared by robots.

The action layer, the world memory and plan validation all resolve object height
through this function. Every robot now feeds it the same way -- dense world-XYZ
extents, sent by the simulation bridge or reprojected from a depth camera -- so
the lookup order between those extents is behaviour and is pinned here.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.placement_geometry import (
    MAX_OBJECT_HEIGHT_M,
    MIN_OBJECT_HEIGHT_M,
    entity_height_m,
)


def entity(*, stats=None, metadata_stats=None):
    """An object exposing only the attributes entity_height_m reads."""
    debug_metadata = {}
    if metadata_stats is not None:
        debug_metadata["world_xyz_stats"] = metadata_stats
    return SimpleNamespace(debug_metadata=debug_metadata, world_xyz_stats=stats)


# ---------------------------------------------------------------------------
# Source priority


def test_no_entity_has_no_height():
    assert entity_height_m(None) is None


def test_entity_without_any_geometry_has_no_height():
    assert entity_height_m(entity()) is None


def test_robust_instance_extent_wins_over_the_raw_extent():
    height = entity_height_m(
        entity(stats={"robust_instance_z_extent_m": 0.05, "z_extent_m": 0.09})
    )

    assert height == pytest.approx(0.05)


def test_raw_extent_wins_over_the_visible_extent():
    height = entity_height_m(
        entity(stats={"z_extent_m": 0.09, "z_visible_extent_m": 0.03})
    )

    assert height == pytest.approx(0.09)


def test_visible_extent_is_used_when_the_others_are_absent():
    assert entity_height_m(entity(stats={"z_visible_extent_m": 0.03})) == pytest.approx(
        0.03
    )


def test_surface_model_extent_is_the_last_resort():
    height = entity_height_m(
        entity(
            stats={
                "grasp_affordance": {"surface_model": {"observation_z_extent_m": 0.021}}
            }
        )
    )

    assert height == pytest.approx(0.021)


def test_debug_metadata_stats_are_used_when_the_attribute_is_missing():
    """src/action.py mirrors planning stats into debug_metadata; both must work."""
    height = entity_height_m(entity(metadata_stats={"z_extent_m": 0.064}))

    assert height == pytest.approx(0.064)


def test_the_attribute_wins_over_the_debug_metadata_copy():
    height = entity_height_m(
        entity(stats={"z_extent_m": 0.05}, metadata_stats={"z_extent_m": 0.09})
    )

    assert height == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Validity bounds


@pytest.mark.parametrize(
    "value",
    [MIN_OBJECT_HEIGHT_M, 0.0, -0.05, MAX_OBJECT_HEIGHT_M + 1e-6, 1.5],
)
def test_out_of_range_extents_are_rejected(value):
    assert entity_height_m(entity(stats={"z_extent_m": value})) is None


@pytest.mark.parametrize("value", [MAX_OBJECT_HEIGHT_M, 0.0021, 0.25])
def test_in_range_extents_are_accepted(value):
    assert entity_height_m(entity(stats={"z_extent_m": value})) == pytest.approx(value)


@pytest.mark.parametrize("value", [math.nan, math.inf, "tall", None, [0.05]])
def test_non_numeric_extents_are_rejected(value):
    assert entity_height_m(entity(stats={"z_extent_m": value})) is None


def test_a_rejected_extent_falls_through_to_the_next_source():
    """An out-of-range robust extent must not shadow a usable raw extent."""
    height = entity_height_m(
        entity(stats={"robust_instance_z_extent_m": 12.0, "z_extent_m": 0.07})
    )

    assert height == pytest.approx(0.07)


def test_non_dict_stats_are_ignored():
    assert entity_height_m(entity(stats="not a mapping")) is None
