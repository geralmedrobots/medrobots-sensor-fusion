"""Offline regression tests for the REEMAN map bridge."""

import base64
import io
import math
from types import SimpleNamespace
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from PIL import Image
import pytest
from reeman_ros2_bridge.reeman_map_bridge import ReemanMapBridge
from std_msgs.msg import Header
from visualization_msgs.msg import Marker


FREE = (229, 235, 251, 255)
OCCUPIED = (17, 24, 37, 255)
UNKNOWN = (135, 205, 206, 255)


@pytest.fixture
def bridge():
    """Create an isolated map bridge without ROS or HTTP."""
    parameters = {
        'flip_y': True,
        'origin_yaw': 0.0,
    }

    instance = SimpleNamespace(
        frame='reeman_map',
        child_frame='reeman_base_link',
        parameters=parameters,
        map_pub=Mock(),
        metadata_pub=Mock(),
        map_id_pub=Mock(),
        waypoint_pub=Mock(),
        wall_pub=Mock(),
        tf_broadcaster=Mock(),
        get_logger=Mock(),
        get_clock=Mock(),
        get_json=Mock(),
        last_digest=None,
        last_map_id=None,
        cached_map=None,
    )

    instance.get_parameter = lambda name: SimpleNamespace(
        value=parameters[name]
    )

    instance.header = lambda: Header(
        frame_id='reeman_map',
        stamp=Time(sec=123, nanosec=456),
    )

    clock = instance.get_clock.return_value
    clock.now.return_value.to_msg.return_value = Time(
        sec=123, nanosec=456
    )

    instance.decode_map = (
        ReemanMapBridge.decode_map.__get__(instance)
    )

    instance.publish_waypoints = (
        ReemanMapBridge.publish_waypoints.__get__(instance)
    )

    instance.publish_walls = (
        ReemanMapBridge.publish_walls.__get__(instance)
    )

    return instance


def make_payload(pixels=None, width=3, height=2):
    """Generate a deterministic PNG map payload."""
    if pixels is None:
        pixels = [
            UNKNOWN, FREE, OCCUPIED,
            FREE, FREE, OCCUPIED,
        ]

    image = Image.new('RGBA', (width, height))
    image.putdata(pixels)

    buffer = io.BytesIO()
    image.save(buffer, format='PNG')

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode('ascii')

    return {
        'width': width,
        'height': height,
        'resolution': 0.05,
        'origin_x': -2.0,
        'origin_y': -3.0,
        'image_url': 'data:image/png;base64,' + encoded,
    }


@pytest.mark.parametrize('flip_y', [True, False])
def test_map_conversion(bridge, flip_y):
    """Verify palette conversion and vertical orientation."""
    bridge.parameters['flip_y'] = flip_y

    msg, counts = bridge.decode_map(make_payload())

    expected = (
        [0, 0, 100, -1, 0, 100]
        if flip_y else
        [-1, 0, 100, 0, 0, 100]
    )

    assert list(msg.data) == expected
    assert msg.info.width == 3
    assert msg.info.height == 2
    assert msg.info.resolution == pytest.approx(0.05)
    assert msg.header.frame_id == 'reeman_map'
    assert msg.info.map_load_time == msg.header.stamp

    assert counts == {
        'free': 3,
        'occupied': 2,
        'unknown': 1,
    }


@pytest.mark.parametrize(
    'yaw', [0.0, math.pi / 2, -math.pi / 2, math.pi]
)
def test_map_origin(bridge, yaw):
    """Verify map origin and orientation."""
    bridge.parameters['origin_yaw'] = yaw

    msg, _ = bridge.decode_map(make_payload())

    origin = msg.info.origin

    assert origin.position.x == -2.0
    assert origin.position.y == -3.0
    assert origin.position.z == 0.0

    assert origin.orientation.z == pytest.approx(
        math.sin(yaw / 2)
    )

    assert origin.orientation.w == pytest.approx(
        math.cos(yaw / 2)
    )


def test_transparent_and_unrecognized_colors(bridge):
    """Classify transparent and unsupported colors as unknown."""
    bridge.parameters['flip_y'] = False

    payload = make_payload(
        pixels=[
            FREE,
            (229, 235, 251, 0),
            (255, 0, 255, 255),
        ],
        width=3,
        height=1,
    )

    msg, counts = bridge.decode_map(payload)

    assert list(msg.data) == [0, -1, -1]
    assert counts['unknown'] == 2


def test_all_unknown_map(bridge):
    """Reject maps containing no usable occupancy cells."""
    payload = make_payload(
        pixels=[UNKNOWN] * 6
    )

    with pytest.raises(ValueError, match='all cells'):
        bridge.decode_map(payload)


@pytest.mark.parametrize(
    'width,height',
    [(0, 2), (3, 0), (-1, 2), (100000, 100000)],
)
def test_invalid_dimensions(bridge, width, height):
    """Reject invalid or excessive map dimensions."""
    payload = make_payload()
    payload['width'] = width
    payload['height'] = height

    with pytest.raises(ValueError, match='dimensions'):
        bridge.decode_map(payload)


@pytest.mark.parametrize(
    'resolution',
    [0.0, -0.05, float('nan'), float('inf')],
)
def test_invalid_resolution(bridge, resolution):
    """Reject invalid map resolutions."""
    payload = make_payload()
    payload['resolution'] = resolution

    with pytest.raises(ValueError, match='resolution'):
        bridge.decode_map(payload)


@pytest.mark.parametrize(
    'field,value',
    [
        ('origin_x', float('nan')),
        ('origin_y', float('inf')),
    ],
)
def test_invalid_origin(bridge, field, value):
    """Reject non-finite map origins."""
    payload = make_payload()
    payload[field] = value

    with pytest.raises(ValueError, match='origin'):
        bridge.decode_map(payload)


def test_invalid_encoding(bridge):
    """Reject unsupported image encodings."""
    payload = make_payload()
    payload['image_url'] = 'data:image/jpeg;base64,AAAA'

    with pytest.raises(ValueError, match='encoding'):
        bridge.decode_map(payload)


def test_invalid_base64(bridge):
    """Reject malformed base64 data."""
    payload = make_payload()
    payload['image_url'] = 'data:image/png;base64,!!!!'

    with pytest.raises(ValueError):
        bridge.decode_map(payload)


def test_png_size_mismatch(bridge):
    """Reject inconsistent PNG and metadata dimensions."""
    payload = make_payload()
    payload['width'] = 4

    with pytest.raises(ValueError, match='dimensions'):
        bridge.decode_map(payload)


def test_pose_transform(bridge):
    """Verify the published robot transform."""
    msg = PoseStamped()
    msg.header = bridge.header()

    msg.pose.position.x = 2.0
    msg.pose.position.y = -1.0
    msg.pose.orientation.w = 1.0

    ReemanMapBridge.pose_callback(bridge, msg)

    bridge.tf_broadcaster.sendTransform.assert_called_once()

    transform = (
        bridge.tf_broadcaster.sendTransform.call_args.args[0]
    )

    assert transform.header == msg.header
    assert transform.child_frame_id == 'reeman_base_link'
    assert transform.transform.translation.x == 2.0
    assert transform.transform.translation.y == -1.0
    assert transform.transform.translation.z == 0.0
    assert transform.transform.rotation.w == 1.0


def test_pose_wrong_frame(bridge):
    """Reject poses expressed in an unexpected frame."""
    msg = PoseStamped()
    msg.header.frame_id = 'invalid_frame'

    ReemanMapBridge.pose_callback(bridge, msg)

    bridge.tf_broadcaster.sendTransform.assert_not_called()


def test_pose_nonfinite(bridge):
    """Reject poses containing non-finite positions."""
    msg = PoseStamped()
    msg.header = bridge.header()
    msg.pose.position.x = float('nan')

    ReemanMapBridge.pose_callback(bridge, msg)

    bridge.tf_broadcaster.sendTransform.assert_not_called()


def test_waypoints(bridge):
    """Verify waypoint arrows and text labels."""
    payload = {
        'waypoints': [
            {
                'name': 'Station A',
                'pose': {
                    'x': 1.0,
                    'y': 2.0,
                    'theta': 0.0,
                },
            },
            {
                'name': 'Charger',
                'type': 'charge',
                'pose': {
                    'x': 3.0,
                    'y': 4.0,
                    'theta': math.pi,
                },
            },
        ],
    }

    bridge.publish_waypoints(payload)

    msg = bridge.waypoint_pub.publish.call_args.args[0]

    assert len(msg.markers) == 5
    assert msg.markers[0].action == Marker.DELETEALL
    assert msg.markers[1].type == Marker.ARROW
    assert msg.markers[2].text == 'Station A'
    assert msg.markers[3].color.r == 1.0
    assert msg.markers[4].text == 'Charger'


def test_virtual_walls(bridge):
    """Verify wall segment geometry."""
    payload = {
        'waypoints': [
            {
                'pose': {
                    'point1': {'x': 1.0, 'y': 2.0},
                    'point2': {'x': 3.0, 'y': 4.0},
                },
            },
        ],
    }

    bridge.publish_walls(payload)

    msg = bridge.wall_pub.publish.call_args.args[0]

    assert len(msg.markers) == 2
    assert msg.markers[0].action == Marker.DELETEALL
    assert msg.markers[1].type == Marker.LINE_LIST

    points = msg.markers[1].points

    assert len(points) == 2
    assert points[0].x == 1.0
    assert points[0].y == 2.0
    assert points[1].x == 3.0
    assert points[1].y == 4.0


def test_map_changed_during_download(bridge):
    """Reject maps when the active map changes mid-download."""
    bridge.get_json.side_effect = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_b'},
    ]

    with pytest.raises(RuntimeError, match='changed'):
        ReemanMapBridge.refresh_map(bridge)

    bridge.map_pub.publish.assert_not_called()
    assert bridge.cached_map is None


def test_map_refresh(bridge):
    """Verify map metadata, identity and cache population."""
    bridge.get_json.side_effect = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    ReemanMapBridge.refresh_map(bridge)

    assert bridge.cached_map is not None
    assert bridge.last_map_id == 'map_a'
    assert bridge.last_digest is not None

    bridge.metadata_pub.publish.assert_called_once()
    bridge.map_id_pub.publish.assert_called_once()

    msg = bridge.map_id_pub.publish.call_args.args[0]

    assert msg.data == 'map_a'
    assert bridge.map_pub.publish.called


def test_unchanged_map_refresh(bridge):
    """Reuse the cached map when its content is unchanged."""
    responses = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    digest = bridge.last_digest

    bridge.metadata_pub.reset_mock()
    bridge.map_id_pub.reset_mock()
    bridge.map_pub.reset_mock()

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    assert bridge.last_digest == digest

    bridge.metadata_pub.publish.assert_not_called()
    bridge.map_id_pub.publish.assert_not_called()
    bridge.map_pub.publish.assert_called_once()


def test_negative_map_dimensions(bridge):
    """Reject two negative dimensions before PNG decoding."""
    payload = make_payload()
    payload['width'] = -3
    payload['height'] = -2
    payload['image_url'] = 'invalid'

    with pytest.raises(ValueError, match='dimensions'):
        bridge.decode_map(payload)


@pytest.mark.parametrize(
    'yaw', [float('nan'), float('inf'), -float('inf')]
)
def test_invalid_origin_yaw(bridge, yaw):
    """Reject non-finite map origin orientations."""
    bridge.parameters['origin_yaw'] = yaw

    with pytest.raises(ValueError, match='yaw'):
        bridge.decode_map(make_payload())


@pytest.mark.parametrize(
    'quaternion',
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 2.0),
        (float('nan'), 0.0, 0.0, 1.0),
        (0.0, float('inf'), 0.0, 1.0),
    ],
)
def test_invalid_pose_quaternion(bridge, quaternion):
    """Reject invalid quaternion transforms."""
    msg = PoseStamped()
    msg.header = bridge.header()

    q = msg.pose.orientation

    q.x, q.y, q.z, q.w = quaternion

    ReemanMapBridge.pose_callback(bridge, msg)

    bridge.tf_broadcaster.sendTransform.assert_not_called()


@pytest.mark.parametrize(
    'invalid',
    [
        None,
        123,
        {},
        {'pose': None},
        {'pose': {}},
        {'pose': {'x': 'invalid', 'y': 2, 'theta': 0}},
        {'pose': {'x': 10**400, 'y': 2, 'theta': 0}},
        {'pose': {'x': float('nan'), 'y': 2, 'theta': 0}},
    ],
)
def test_malformed_waypoint_isolated(bridge, invalid):
    """Preserve valid waypoints around a malformed item."""
    valid = {
        'name': 'Valid station',
        'pose': {
            'x': 1.0,
            'y': 2.0,
            'theta': 0.0,
        },
    }

    bridge.publish_waypoints({
        'waypoints': [invalid, valid],
    })

    bridge.waypoint_pub.publish.assert_called_once()

    msg = bridge.waypoint_pub.publish.call_args.args[0]

    assert len(msg.markers) == 3
    assert msg.markers[0].action == Marker.DELETEALL
    assert msg.markers[1].type == Marker.ARROW
    assert msg.markers[2].text == 'Valid station'


@pytest.mark.parametrize(
    'invalid',
    [
        None,
        123,
        {},
        {'pose': None},
        {'pose': {}},
        {'pose': {'point1': {'x': 1, 'y': 2}}},
        {
            'pose': {
                'point1': {'x': 'invalid', 'y': 2},
                'point2': {'x': 3, 'y': 4},
            },
        },
        {
            'pose': {
                'point1': {'x': 10**400, 'y': 2},
                'point2': {'x': 3, 'y': 4},
            },
        },
        {
            'pose': {
                'point1': {'x': float('inf'), 'y': 2},
                'point2': {'x': 3, 'y': 4},
            },
        },
    ],
)
def test_malformed_wall_isolated(bridge, invalid):
    """Preserve valid wall segments around malformed items."""
    valid = {
        'pose': {
            'point1': {'x': 1.0, 'y': 2.0},
            'point2': {'x': 3.0, 'y': 4.0},
        },
    }

    bridge.publish_walls({
        'waypoints': [invalid, valid],
    })

    bridge.wall_pub.publish.assert_called_once()

    msg = bridge.wall_pub.publish.call_args.args[0]

    assert len(msg.markers) == 2
    assert msg.markers[0].action == Marker.DELETEALL
    assert len(msg.markers[1].points) == 2

    points = msg.markers[1].points

    assert points[0].x == 1.0
    assert points[0].y == 2.0
    assert points[1].x == 3.0
    assert points[1].y == 4.0


@pytest.mark.parametrize(
    'payload',
    [
        None,
        [],
        'invalid',
        {'waypoints': 'invalid'},
        {'waypoints': 123},
        {'waypoints': {}},
    ],
)
@pytest.mark.parametrize(
    'method,publisher',
    [
        ('publish_waypoints', 'waypoint_pub'),
        ('publish_walls', 'wall_pub'),
    ],
)
def test_invalid_marker_payload(bridge, payload, method, publisher):
    """Reject malformed containers without clearing valid markers."""
    with pytest.raises(ValueError):
        getattr(bridge, method)(payload)

    getattr(bridge, publisher).publish.assert_not_called()


def test_new_map_single_publication(bridge):
    """Publish a new occupancy map exactly once."""
    bridge.get_json.side_effect = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    ReemanMapBridge.refresh_map(bridge)

    bridge.map_pub.publish.assert_called_once()
    bridge.metadata_pub.publish.assert_called_once()
    bridge.map_id_pub.publish.assert_called_once()


@pytest.mark.parametrize(
    'parameter,value',
    [
        ('flip_y', False),
        ('origin_yaw', math.pi / 2),
        ('origin_yaw', -math.pi / 2),
    ],
)
def test_map_cache_configuration(bridge, parameter, value):
    """Invalidate the cache when map geometry settings change."""
    responses = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    old_digest = bridge.last_digest
    old_map = bridge.cached_map

    bridge.parameters[parameter] = value

    bridge.map_pub.reset_mock()
    bridge.metadata_pub.reset_mock()
    bridge.map_id_pub.reset_mock()

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    assert bridge.last_digest != old_digest
    assert bridge.cached_map is not old_map

    bridge.map_pub.publish.assert_called_once()
    bridge.metadata_pub.publish.assert_called_once()

    if parameter == 'flip_y':
        assert list(bridge.cached_map.data) == [
            -1, 0, 100, 0, 0, 100,
        ]
    else:
        orientation = bridge.cached_map.info.origin.orientation

        assert orientation.z == pytest.approx(
            math.sin(value / 2.0)
        )
        assert orientation.w == pytest.approx(
            math.cos(value / 2.0)
        )


def test_invalid_configuration_preserves_cache(bridge):
    """Preserve the previous valid map on invalid configuration."""
    responses = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    old_digest = bridge.last_digest
    old_map = bridge.cached_map

    bridge.map_pub.reset_mock()

    bridge.parameters['origin_yaw'] = float('nan')
    bridge.get_json.side_effect = responses

    with pytest.raises(ValueError, match='yaw'):
        ReemanMapBridge.refresh_map(bridge)

    assert bridge.cached_map is old_map
    assert bridge.last_digest == old_digest

    bridge.map_pub.publish.assert_not_called()


def test_unchanged_map_reuses_object(bridge):
    """Reuse the cached map when geometry and content match."""
    responses = [
        {'name': 'map_a'},
        make_payload(),
        {'name': 'map_a'},
        {'waypoints': []},
        {'waypoints': []},
    ]

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    cached = bridge.cached_map
    digest = bridge.last_digest

    bridge.map_pub.reset_mock()
    bridge.metadata_pub.reset_mock()

    bridge.get_json.side_effect = responses

    ReemanMapBridge.refresh_map(bridge)

    assert bridge.cached_map is cached
    assert bridge.last_digest == digest

    bridge.map_pub.publish.assert_called_once()
    bridge.metadata_pub.publish.assert_not_called()
