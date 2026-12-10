"""Offline regression tests for the REEMAN sensor bridge."""

import json
import math
import struct
from types import SimpleNamespace
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticStatus
import pytest
from reeman_ros2_bridge.reeman_bridge import ReemanBridge
from sensor_msgs.msg import PointField


@pytest.fixture
def stamp():
    """Return a deterministic ROS timestamp."""
    return Time(sec=123, nanosec=456)


@pytest.fixture
def bridge(stamp):
    """Provide an isolated bridge without ROS nodes or HTTP workers."""
    instance = SimpleNamespace(
        pose_pub=Mock(),
        laser_pub=Mock(),
        depth_pub=Mock(),
        speed_pub=Mock(),
        base_pub=Mock(),
        nav_pub=Mock(),
        diag_pub=Mock(),
        robot_ip='127.0.0.1',
    )

    instance.get_clock = Mock()
    instance.get_clock.return_value.now.return_value.to_msg.return_value = stamp

    instance.create_cloud = (
        ReemanBridge.create_cloud.__get__(instance)
    )

    instance.publish_json = (
        ReemanBridge.publish_json.__get__(instance)
    )

    return instance


@pytest.mark.parametrize(
    'theta',
    [0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi],
)
def test_pose_quaternion(bridge, stamp, theta):
    """Validate position, frame, timestamp and yaw quaternion."""
    ReemanBridge.publish_pose(
        bridge,
        {'x': 1.5, 'y': -2.0, 'theta': theta},
        stamp,
    )

    bridge.pose_pub.publish.assert_called_once()

    msg = bridge.pose_pub.publish.call_args.args[0]

    assert msg.header.frame_id == 'reeman_map'
    assert msg.header.stamp == stamp
    assert msg.pose.position.x == pytest.approx(1.5)
    assert msg.pose.position.y == pytest.approx(-2.0)
    assert msg.pose.position.z == 0.0

    q = msg.pose.orientation

    assert q.x == 0.0
    assert q.y == 0.0
    assert q.z == pytest.approx(math.sin(theta / 2))
    assert q.w == pytest.approx(math.cos(theta / 2))
    assert q.z**2 + q.w**2 == pytest.approx(1.0)


@pytest.mark.parametrize('field', ['x', 'y', 'theta'])
@pytest.mark.parametrize(
    'value',
    [float('nan'), float('inf'), -float('inf')],
)
def test_invalid_pose(bridge, stamp, field, value):
    """Reject non-finite poses without publishing."""
    data = {'x': 1.0, 'y': 2.0, 'theta': 0.0}
    data[field] = value

    with pytest.raises(ValueError):
        ReemanBridge.publish_pose(bridge, data, stamp)

    bridge.pose_pub.publish.assert_not_called()


@pytest.mark.parametrize('field', ['x', 'y', 'theta'])
def test_missing_pose_field(bridge, stamp, field):
    """Reject incomplete pose responses."""
    data = {'x': 1.0, 'y': 2.0, 'theta': 0.0}
    del data[field]

    with pytest.raises(KeyError):
        ReemanBridge.publish_pose(bridge, data, stamp)

    bridge.pose_pub.publish.assert_not_called()


def test_cloud_binary_layout(bridge, stamp):
    """Verify PointCloud2 metadata and binary coordinates."""
    cloud = bridge.create_cloud(
        [[1.0, 2.0], [-3.0, 4.0]],
        stamp,
    )

    assert cloud.header.frame_id == 'reeman_map'
    assert cloud.header.stamp == stamp
    assert cloud.height == 1
    assert cloud.width == 2
    assert cloud.point_step == 12
    assert cloud.row_step == 24
    assert cloud.is_dense
    assert not cloud.is_bigendian
    assert len(cloud.data) == 24

    assert [f.name for f in cloud.fields] == ['x', 'y', 'z']
    assert [f.offset for f in cloud.fields] == [0, 4, 8]

    assert all(
        f.datatype == PointField.FLOAT32
        for f in cloud.fields
    )

    assert all(f.count == 1 for f in cloud.fields)

    points = list(
        struct.iter_unpack('<fff', bytes(cloud.data))
    )

    assert points == [
        (1.0, 2.0, 0.0),
        (-3.0, 4.0, 0.0),
    ]


def test_cloud_filters_invalid_points(bridge, stamp):
    """Filter malformed and non-finite coordinates."""
    coordinates = [
        [1.0, 2.0],
        None,
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        ['invalid', 2.0],
        [float('nan'), 2.0],
        [1.0, float('inf')],
        [-3.0, 4.0],
    ]

    cloud = bridge.create_cloud(coordinates, stamp)

    assert cloud.width == 2

    assert list(
        struct.iter_unpack('<fff', bytes(cloud.data))
    ) == [
        (1.0, 2.0, 0.0),
        (-3.0, 4.0, 0.0),
    ]


def test_empty_cloud(bridge, stamp):
    """Produce a structurally valid empty cloud."""
    cloud = bridge.create_cloud([], stamp)

    assert cloud.width == 0
    assert cloud.row_step == 0
    assert len(cloud.data) == 0


@pytest.mark.parametrize('value', [None, {}, 'invalid', 123])
def test_invalid_cloud_container(bridge, stamp, value):
    """Reject unsupported coordinate containers."""
    with pytest.raises(ValueError):
        bridge.create_cloud(value, stamp)


@pytest.mark.parametrize(
    'method,publisher',
    [
        ('publish_laser', 'laser_pub'),
        ('publish_depth', 'depth_pub'),
    ],
)
def test_cloud_publication(bridge, stamp, method, publisher):
    """Validate laser and projected depth publication."""
    getattr(ReemanBridge, method)(
        bridge,
        {'coordinates': [[1.0, 2.0]]},
        stamp,
    )

    pub = getattr(bridge, publisher)
    pub.publish.assert_called_once()

    cloud = pub.publish.call_args.args[0]

    assert cloud.width == 1
    assert cloud.header.stamp == stamp


@pytest.mark.parametrize(
    'method,publisher',
    [
        ('publish_speed', 'speed_pub'),
        ('publish_base', 'base_pub'),
        ('publish_nav', 'nav_pub'),
    ],
)
def test_json_publication(bridge, stamp, method, publisher):
    """Preserve raw JSON data and reception timestamps."""
    data = {'value': 1.25, 'status': 'ready'}

    getattr(ReemanBridge, method)(
        bridge, data, stamp
    )

    pub = getattr(bridge, publisher)
    pub.publish.assert_called_once()

    msg = pub.publish.call_args.args[0]
    payload = json.loads(msg.data)

    assert payload['data'] == data

    assert payload['received_at'] == {
        'sec': 123,
        'nanosec': 456,
    }


@pytest.mark.parametrize(
    'latency,error,level',
    [
        (10.0, None, DiagnosticStatus.OK),
        (200.0, None, DiagnosticStatus.OK),
        (200.01, None, DiagnosticStatus.WARN),
        (500.0, None, DiagnosticStatus.WARN),
        (10.0, 'timeout', DiagnosticStatus.ERROR),
    ],
)
def test_diagnostics(bridge, stamp, latency, error, level):
    """Verify diagnostic severity and metadata."""
    ReemanBridge.publish_diagnostic(
        bridge, 'pose', latency, error
    )

    bridge.diag_pub.publish.assert_called_once()

    msg = bridge.diag_pub.publish.call_args.args[0]

    assert msg.header.stamp == stamp
    assert len(msg.status) == 1

    status = msg.status[0]

    assert status.level == level
    assert status.name == 'REEMAN/pose'
    assert status.hardware_id == '127.0.0.1'

    values = {item.key: item.value for item in status.values}

    assert values['endpoint'] == 'pose'
    assert values['timestamp_source'] == 'host_reception'
    assert float(values['latency_ms']) == pytest.approx(latency)


@pytest.mark.parametrize(
    'point',
    [
        [1e100, 2.0],
        [1.0, -1e100],
        [10**400, 2.0],
    ],
)
def test_cloud_float32_overflow(bridge, stamp, point):
    """Preserve valid points when another point overflows."""
    cloud = bridge.create_cloud(
        [[1.0, 2.0], point, [-3.0, 4.0]],
        stamp,
    )

    assert cloud.width == 2

    assert list(
        struct.iter_unpack('<fff', bytes(cloud.data))
    ) == [
        (1.0, 2.0, 0.0),
        (-3.0, 4.0, 0.0),
    ]
