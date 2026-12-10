#!/usr/bin/env python3

import base64
import hashlib
import io
import json
import math
import threading

from geometry_msgs.msg import Point, TransformStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import MapMetaData, OccupancyGrid
import numpy as np
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    qos_profile_sensor_data,
    QoSProfile,
    ReliabilityPolicy,
)
from reeman_ros2_bridge.worker_lifecycle import stop_workers
import requests
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


class ReemanMapBridge(Node):

    def __init__(self):
        super().__init__('reeman_map_bridge')

        self.declare_parameter(
            'host', 'http://192.168.1.156'
        )
        self.declare_parameter('map_period', 5.0)
        self.declare_parameter('occupied_thresh', 0.65)
        self.declare_parameter('free_thresh', 0.196)
        self.declare_parameter('flip_y', True)
        self.declare_parameter('origin_yaw', 0.0)

        self.host = self.get_parameter(
            'host'
        ).value.rstrip('/')

        self.frame = 'reeman_map'
        self.child_frame = 'reeman_base_link'

        self.session = requests.Session()
        self.stop_event = threading.Event()
        self.last_digest = None
        self.cached_map = None
        self.last_map_id = None

        # QoS para mapas e elementos persistentes.
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.map_pub = self.create_publisher(
            OccupancyGrid, '/reeman/map', map_qos
        )

        self.metadata_pub = self.create_publisher(
            MapMetaData, '/reeman/map_metadata', map_qos
        )

        self.map_id_pub = self.create_publisher(
            String, '/reeman/current_map', map_qos
        )

        self.waypoint_pub = self.create_publisher(
            MarkerArray, '/reeman/waypoints', map_qos
        )

        self.wall_pub = self.create_publisher(
            MarkerArray, '/reeman/virtual_walls', map_qos
        )

        self.laser2_pub = self.create_publisher(
            PointCloud2,
            '/reeman/scan2_points',
            qos_profile_sensor_data,
        )

        self.tf_broadcaster = TransformBroadcaster(self)

        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/reeman/pose',
            self.pose_callback,
            qos_profile_sensor_data,
        )

        self.workers = [
            threading.Thread(
                target=self.map_worker,
                daemon=True,
            ),
            threading.Thread(
                target=self.laser2_worker,
                daemon=True,
            ),
        ]

        for worker in self.workers:
            worker.start()

        self.get_logger().info(
            f'REEMAN Map Bridge started: {self.host}'
        )

    def get_json(self, endpoint):
        response = self.session.get(
            f'{self.host}/reeman/{endpoint}',
            timeout=(2, 8),
        )
        response.raise_for_status()
        return response.json()

    def header(self):
        header = Header()
        header.frame_id = self.frame
        header.stamp = self.get_clock().now().to_msg()
        return header

    def pose_callback(self, msg):

        if msg.header.frame_id != self.frame:
            return

        pose = msg.pose

        values = [
            pose.position.x,
            pose.position.y,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]

        if not all(math.isfinite(v) for v in values):
            return

        q = pose.orientation

        norm = math.hypot(q.x, q.y, q.z, q.w)

        if not math.isclose(
            norm, 1.0, rel_tol=0.0, abs_tol=1e-3
        ):
            return

        transform = TransformStamped()

        transform.header = msg.header
        transform.child_frame_id = self.child_frame

        transform.transform.translation.x = (
            pose.position.x
        )
        transform.transform.translation.y = (
            pose.position.y
        )
        transform.transform.translation.z = 0.0

        transform.transform.rotation = pose.orientation

        self.tf_broadcaster.sendTransform(transform)

    def decode_map(self, payload):

        width = int(payload['width'])
        height = int(payload['height'])
        resolution = float(payload['resolution'])

        ox = float(payload['origin_x'])
        oy = float(payload['origin_y'])

        if (
            width <= 0
            or height <= 0
            or width * height > 20000000
        ):
            raise ValueError('Invalid map dimensions')

        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError('Invalid map resolution')

        if not all(math.isfinite(v) for v in (ox, oy)):
            raise ValueError('Invalid map origin')

        image_url = payload['image_url']

        prefix = 'data:image/png;base64,'

        if not image_url.startswith(prefix):
            raise ValueError('Unsupported image encoding')

        png = base64.b64decode(
            image_url[len(prefix):],
            validate=True,
        )

        with Image.open(io.BytesIO(png)) as image:

            if image.size != (width, height):
                raise ValueError(
                    'PNG dimensions do not match metadata'
                )

            rgba = np.asarray(
                image.convert('RGBA'),
                dtype=np.uint8,
            )

        # REEMAN occupancy color palette

        rgb = rgba[:, :, :3].astype(np.float32)
        alpha = rgba[:, :, 3]

        # Reference colors estimated from REEMAN map.
        palette = np.array([
            [135, 205, 206],  # Unknown
            [229, 235, 251],  # Free
            [17, 24, 37],     # Occupied
        ], dtype=np.float32)

        distances = np.stack([
            np.linalg.norm(rgb - color, axis=2)
            for color in palette
        ], axis=2)

        nearest = np.argmin(distances, axis=2)
        minimum = np.min(distances, axis=2)

        grid = np.full(
            (height, width),
            -1,
            dtype=np.int8,
        )

        valid = (alpha == 255) & (minimum <= 40.0)

        grid[(nearest == 1) & valid] = 0
        grid[(nearest == 2) & valid] = 100

        if np.all(grid == -1):
            raise ValueError(
                'Invalid map: all cells are unknown'
            )

        if self.get_parameter('flip_y').value:
            grid = np.flipud(grid)

        msg = OccupancyGrid()

        msg.header = self.header()

        msg.info.map_load_time = msg.header.stamp
        msg.info.width = width
        msg.info.height = height
        msg.info.resolution = resolution

        msg.info.origin.position.x = ox
        msg.info.origin.position.y = oy
        msg.info.origin.position.z = 0.0

        yaw = float(
            self.get_parameter('origin_yaw').value
        )

        if not math.isfinite(yaw):
            raise ValueError('Invalid map origin yaw')

        msg.info.origin.orientation.z = (
            math.sin(yaw / 2.0)
        )
        msg.info.origin.orientation.w = (
            math.cos(yaw / 2.0)
        )

        msg.data = grid.ravel().tolist()

        counts = {
            'free': int(np.count_nonzero(grid == 0)),
            'occupied': int(np.count_nonzero(grid == 100)),
            'unknown': int(np.count_nonzero(grid == -1)),
        }

        return msg, counts

    def publish_waypoints(self, payload):

        if not isinstance(payload, dict):
            raise ValueError('Invalid marker payload')

        items = payload.get('waypoints')

        if items is None:
            items = []

        if not isinstance(items, list):
            raise ValueError('Invalid waypoint container')

        markers = MarkerArray()

        clear = Marker()
        clear.header = self.header()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for i, item in enumerate(items):

            try:
                pose = item['pose']

                x = float(pose['x'])
                y = float(pose['y'])
                theta = float(pose['theta'])

            except (KeyError, TypeError, ValueError, OverflowError):
                continue

            if not all(
                math.isfinite(v) for v in (x, y, theta)
            ):
                continue

            marker = Marker()
            marker.header = self.header()
            marker.ns = 'reeman_waypoints'
            marker.id = i
            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.12

            marker.pose.orientation.z = math.sin(
                theta / 2.0
            )
            marker.pose.orientation.w = math.cos(
                theta / 2.0
            )

            marker.scale.x = 0.35
            marker.scale.y = 0.08
            marker.scale.z = 0.08

            marker.color.r = 0.1
            marker.color.g = 0.7
            marker.color.b = 1.0
            marker.color.a = 1.0

            if item.get('type') == 'charge':
                marker.color.r = 1.0
                marker.color.g = 0.8
                marker.color.b = 0.0

            markers.markers.append(marker)

            text = Marker()
            text.header = marker.header
            text.ns = 'reeman_waypoint_labels'
            text.id = i
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD

            text.pose.position.x = x
            text.pose.position.y = y
            text.pose.position.z = 0.35
            text.pose.orientation.w = 1.0

            text.scale.z = 0.18
            text.color.r = 1.0
            text.color.g = 1.0
            text.color.b = 1.0
            text.color.a = 1.0

            text.text = str(item.get('name', i))

            markers.markers.append(text)

        self.waypoint_pub.publish(markers)

    def publish_walls(self, payload):

        if not isinstance(payload, dict):
            raise ValueError('Invalid marker payload')

        items = payload.get('waypoints')

        if items is None:
            items = []

        if not isinstance(items, list):
            raise ValueError('Invalid waypoint container')

        markers = MarkerArray()

        clear = Marker()
        clear.header = self.header()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        marker = Marker()

        marker.header = self.header()
        marker.ns = 'reeman_virtual_walls'
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD

        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.05

        marker.color.r = 1.0
        marker.color.g = 0.1
        marker.color.b = 0.1
        marker.color.a = 1.0

        for wall in items:

            try:
                pose = wall['pose']
            except (KeyError, TypeError):
                continue

            segment = []

            for key in ('point1', 'point2'):

                point = Point()

                try:
                    point.x = float(pose[key]['x'])
                    point.y = float(pose[key]['y'])
                except (KeyError, TypeError, ValueError, OverflowError):
                    break

                point.z = 0.10

                if not all(
                    math.isfinite(v)
                    for v in (point.x, point.y)
                ):
                    break

                segment.append(point)

            if len(segment) == 2:
                marker.points.extend(segment)

        markers.markers.append(marker)
        self.wall_pub.publish(markers)

    def refresh_map(self):

        before = self.get_json('current_map')
        map_id = before['name']

        payload = self.get_json('map')

        after = self.get_json('current_map')

        if map_id != after['name']:
            raise RuntimeError(
                'Active map changed during download'
            )

        flip_y = self.get_parameter('flip_y').value
        yaw = float(
            self.get_parameter('origin_yaw').value
        )

        if not math.isfinite(yaw):
            raise ValueError('Invalid map origin yaw')

        raw = json.dumps(
            {
                'map_id': map_id,
                'payload': payload,
                'flip_y': flip_y,
                'origin_yaw': yaw,
            },
            sort_keys=True,
        ).encode()

        digest = hashlib.sha256(raw).hexdigest()

        if digest != self.last_digest:

            msg, counts = self.decode_map(payload)

            self.cached_map = msg
            self.map_pub.publish(msg)
            self.metadata_pub.publish(msg.info)

            self.map_id_pub.publish(
                String(data=map_id)
            )

            self.last_digest = digest
            self.last_map_id = map_id

            self.get_logger().info(
                f'Map published: {map_id} | '
                f'{msg.info.width}x{msg.info.height} | '
                f'{msg.info.resolution:.3f} m | '
                f'{counts}'
            )

        elif self.cached_map is not None:
            self.cached_map.header.stamp = (
                self.get_clock().now().to_msg()
            )
            self.map_pub.publish(self.cached_map)

        try:
            self.publish_waypoints(
                self.get_json('position')
            )
        except Exception as exc:
            self.get_logger().warning(
                f'Waypoints: {exc}'
            )

        try:
            self.publish_walls(
                self.get_json('restrict_layer')
            )
        except Exception as exc:
            self.get_logger().warning(
                f'Virtual walls: {exc}'
            )

    def map_worker(self):

        while rclpy.ok() and not self.stop_event.is_set():

            try:
                self.refresh_map()

            except Exception as exc:
                self.get_logger().warning(
                    f'Map update failed: {exc}'
                )

            try:
                period = self.validate_period(
                    self.get_parameter('map_period').value
                )
            except ValueError as exc:
                self.get_logger().warning(
                    f'{exc}; using 5.0 seconds',
                    throttle_duration_sec=10.0,
                )
                period = 5.0

            self.stop_event.wait(period)

    @staticmethod
    def parse_laser2_points(data):
        """Validate Laser2 coordinates independently."""
        if not isinstance(data, dict):
            raise ValueError('Invalid Laser2 payload')

        coordinates = data.get('coordinates')

        if not isinstance(coordinates, list):
            raise ValueError('Invalid Laser2 coordinates')

        points = []
        float32_max = 3.4028234663852886e38

        for point in coordinates:
            if not isinstance(point, (list, tuple)):
                continue

            if len(point) < 2:
                continue

            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError, OverflowError):
                continue

            if not all(map(math.isfinite, (x, y))):
                continue

            if abs(x) > float32_max or abs(y) > float32_max:
                continue

            points.append((x, y, 0.0))

        return points

    @staticmethod
    def validate_period(value):
        """Validate the map polling period."""
        if isinstance(value, bool):
            raise ValueError('Invalid map period')

        try:
            period = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid map period') from exc

        if not math.isfinite(period) or period <= 0.0:
            raise ValueError('Invalid map period')

        return max(1.0, period)

    def laser2_worker(self):

        with requests.Session() as session:

            while (
                rclpy.ok()
                and not self.stop_event.is_set()
            ):

                try:
                    response = session.get(
                        f'{self.host}/reeman/laser2',
                        timeout=(2, 3),
                    )

                    response.raise_for_status()

                    points = self.parse_laser2_points(
                        response.json()
                    )

                    if self.stop_event.is_set():
                        break

                    if points:
                        msg = point_cloud2.create_cloud_xyz32(
                            self.header(), points
                        )

                        if self.stop_event.is_set():
                            break

                        self.laser2_pub.publish(msg)

                except Exception as exc:
                    self.get_logger().warning(
                        f'Laser2: {exc}',
                        throttle_duration_sec=10.0,
                    )

                self.stop_event.wait(0.33)

    def close(self):

        remaining = stop_workers(
            self.stop_event, self.workers
        )

        if remaining:
            self.get_logger().error(
                'Worker shutdown deadline exceeded: '
                + ', '.join(w.name for w in remaining)
            )
            return False

        self.session.close()

        return True


def main(args=None):

    rclpy.init(args=args)
    node = ReemanMapBridge()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if not node.close():
            raise SystemExit(1)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
