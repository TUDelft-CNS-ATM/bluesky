"""Tests for state-based conflict detection."""
from types import SimpleNamespace

import numpy as np
import pytest

from bluesky.tools.aero import ft, kts, nm
from bluesky.traffic.asas.statebased import StateBased

RPZ = 5 * nm
HPZ = 1000 * ft
LOOKAHEAD = 300.0


def crossing_pair(lower_ft, upper_ft, vs_upper=0.0):
    """Two aircraft on crossing tracks that pass within RPZ of each other."""
    return SimpleNamespace(
        ntraf=2,
        id=["AC1", "AC2"],
        lat=np.array([51.888804, 52.002535]),
        lon=np.array([3.54858, 3.829349]),
        trk=np.array([0.0, 270.0]),
        gs=np.array([250 * kts, 250 * kts]),
        alt=np.array([lower_ft * ft, upper_ft * ft]),
        vs=np.array([0.0, vs_upper]),
    )


def detect(traf):
    out = StateBased().detect(
        traf, traf, np.full(2, RPZ), np.full(2, HPZ), np.full(2, LOOKAHEAD)
    )
    confpairs, lospairs = out[0], out[1]
    return confpairs, lospairs


# Altitudes are entered in feet and stored in metres, so the stored difference
# between two levels 1000 ft apart is not exactly the stored 1000 ft zone
# height. Depending on the level it rounds to either side of it.
@pytest.mark.parametrize("lower_fl", range(10, 450, 10))
def test_level_pair_at_vertical_minimum_is_not_a_conflict(traffic_, lower_fl):
    traf = crossing_pair(lower_fl * 100, lower_fl * 100 + 1000)
    confpairs, lospairs = detect(traf)
    assert confpairs == []
    assert lospairs == []


def test_level_pair_inside_vertical_zone_is_a_conflict(traffic_):
    confpairs, _ = detect(crossing_pair(31000, 31999))
    assert sorted(confpairs) == [("AC1", "AC2"), ("AC2", "AC1")]


def test_level_pair_outside_vertical_zone_is_not_a_conflict(traffic_):
    confpairs, _ = detect(crossing_pair(31000, 32001))
    assert confpairs == []


def test_descent_into_the_zone_from_the_minimum_is_a_conflict(traffic_):
    confpairs, _ = detect(crossing_pair(31000, 32000, vs_upper=-5.0))
    assert sorted(confpairs) == [("AC1", "AC2"), ("AC2", "AC1")]


def test_climb_away_from_the_minimum_is_not_a_conflict(traffic_):
    confpairs, _ = detect(crossing_pair(31000, 32000, vs_upper=5.0))
    assert confpairs == []
