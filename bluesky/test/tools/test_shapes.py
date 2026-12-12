''' Shapes answer for one point the same way they answer for many. '''
import numpy as np
import pytest

from bluesky.tools import areafilter, shapes

# Each shape covers roughly lat 51..53, lon 3..5, between 1000 and 5000 m
SHAPES = [
    pytest.param(lambda: shapes.Box('TESTBOX', [51.0, 3.0, 53.0, 5.0], 5000.0, 1000.0), id='box'),
    pytest.param(lambda: shapes.Circle('TESTCIRCLE', [52.0, 4.0, 30.0], 5000.0, 1000.0), id='circle'),
    pytest.param(lambda: shapes.Poly('TESTPOLY', [51.0, 3.0, 51.0, 5.0, 53.0, 5.0, 53.0, 3.0], 5000.0, 1000.0), id='poly'),
]

# lat, lon, alt, inside
POINTS = [
    (52.0, 4.0, 3000.0, True),
    (52.0, 4.0, 6000.0, False),   # above the top
    (52.0, 4.0, 500.0, False),    # below the bottom
    (60.0, 4.0, 3000.0, False),   # outside horizontally
]


@pytest.mark.parametrize('make', SHAPES)
def test_many_points(make):
    lat, lon, alt, expected = (np.array(col) for col in zip(*POINTS))
    assert make().checkInside(lat, lon, alt).tolist() == expected.tolist()


@pytest.mark.parametrize('make', SHAPES)
@pytest.mark.parametrize('lat, lon, alt, expected', POINTS)
def test_one_point(make, lat, lon, alt, expected):
    ''' A single aircraft, as in traf.lat[idx], traf.lon[idx], traf.alt[idx]. '''
    inside = make().checkInside(np.float64(lat), np.float64(lon), np.float64(alt))
    assert np.ndim(inside) == 0
    assert bool(inside) is expected


def test_unknown_area_with_one_point():
    assert not areafilter.checkInside('NO_SUCH_AREA', 52.0, 4.0, 3000.0)


def test_unknown_area_with_many_points():
    inside = areafilter.checkInside('NO_SUCH_AREA', np.zeros(3), np.zeros(3), np.zeros(3))
    assert inside.tolist() == [False, False, False]
