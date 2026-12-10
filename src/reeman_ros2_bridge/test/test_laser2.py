"""Offline regression tests for Laser2 data validation."""

import pytest
from reeman_ros2_bridge.reeman_map_bridge import ReemanMapBridge


@pytest.mark.parametrize(
    'invalid',
    [
        None,
        123,
        {},
        [],
        [1.0],
        ['invalid', 2.0],
        [None, 2.0],
        [float('nan'), 2.0],
        [float('inf'), 2.0],
        [1.0, -float('inf')],
        [1e100, 2.0],
        [1.0, -1e100],
        [10**400, 2.0],
        '12',
    ],
)
def test_invalid_point_isolation(invalid):
    """Preserve valid points around invalid coordinates."""
    result = ReemanMapBridge.parse_laser2_points({
        'coordinates': [
            [1.0, 2.0],
            invalid,
            [-3.0, 4.0],
        ],
    })

    assert result == [
        (1.0, 2.0, 0.0),
        (-3.0, 4.0, 0.0),
    ]


@pytest.mark.parametrize(
    'payload',
    [
        None,
        [],
        123,
        'invalid',
        {},
        {'coordinates': None},
        {'coordinates': {}},
        {'coordinates': 'invalid'},
        {'coordinates': 123},
    ],
)
def test_invalid_laser2_payload(payload):
    """Reject invalid response containers."""
    with pytest.raises(ValueError):
        ReemanMapBridge.parse_laser2_points(payload)


def test_empty_laser2():
    """Accept an explicitly empty coordinate list."""
    assert ReemanMapBridge.parse_laser2_points({
        'coordinates': [],
    }) == []


def test_extra_coordinate_compatibility():
    """Preserve the existing XY projection behavior."""
    assert ReemanMapBridge.parse_laser2_points({
        'coordinates': [[1.0, 2.0, 3.0]],
    }) == [(1.0, 2.0, 0.0)]


@pytest.mark.parametrize(
    'value',
    [
        None,
        True,
        'invalid',
        0,
        -1,
        float('nan'),
        float('inf'),
        -float('inf'),
        10**400,
    ],
)
def test_invalid_period(value):
    """Reject invalid polling periods."""
    with pytest.raises(ValueError):
        ReemanMapBridge.validate_period(value)


@pytest.mark.parametrize(
    'value,expected',
    [
        (0.5, 1.0),
        (1.0, 1.0),
        (5.0, 5.0),
        (10.0, 10.0),
    ],
)
def test_valid_period(value, expected):
    """Preserve valid polling periods and minimum delay."""
    assert ReemanMapBridge.validate_period(value) == expected
