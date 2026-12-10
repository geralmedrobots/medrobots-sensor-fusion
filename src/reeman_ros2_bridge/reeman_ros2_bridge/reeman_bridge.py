
import json
import math
import struct
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from reeman_ros2_bridge.worker_lifecycle import stop_workers
import requests
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header, String


class ReemanBridge(Node):

    def __init__(self):
        super().__init__('reeman_bridge')

        self.declare_parameter('robot_ip', '192.168.1.156')
        self.declare_parameter('request_timeout', 2.0)

        self.robot_ip = self.get_parameter('robot_ip').value
        self.timeout = float(
            self.get_parameter('request_timeout').value
        )

        if not math.isfinite(self.timeout) or self.timeout <= 0.0:
            raise ValueError('Invalid request timeout')

        self.base_url = f'http://{self.robot_ip}/reeman'
        self.stop_event = threading.Event()
        self.workers = []

        self.pose_pub = self.create_publisher(
            PoseStamped, '/reeman/pose', 10
        )

        self.laser_pub = self.create_publisher(
            PointCloud2,
            '/reeman/scan_points',
            qos_profile_sensor_data
        )

        self.depth_pub = self.create_publisher(
            PointCloud2,
            '/reeman/depth_points_xy',
            qos_profile_sensor_data
        )

        self.speed_pub = self.create_publisher(
            String, '/reeman/velocity_raw', 10
        )

        self.base_pub = self.create_publisher(
            String, '/reeman/base_status', 10
        )

        self.nav_pub = self.create_publisher(
            String, '/reeman/navigation_status', 10
        )

        self.diag_pub = self.create_publisher(
            DiagnosticArray, '/reeman/diagnostics', 10
        )

        endpoints = [
            ('pose', 5.0, self.publish_pose),
            ('laser', 3.0, self.publish_laser),
            ('3d_data', 3.0, self.publish_depth),
            ('speed', 5.0, self.publish_speed),
            ('base_encode', 1.0, self.publish_base),
            ('nav_status', 1.0, self.publish_nav),
        ]

        for endpoint, rate, callback in endpoints:
            worker = threading.Thread(
                target=self.poll_endpoint,
                args=(endpoint, rate, callback),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)

        self.get_logger().info(
            f'REEMAN Bridge started: {self.base_url}'
        )

    def poll_endpoint(self, endpoint, rate, callback):

        period = 1.0 / rate

        with requests.Session() as session:

            while not self.stop_event.is_set():

                start = time.monotonic()

                try:
                    response = session.get(
                        f'{self.base_url}/{endpoint}',
                        timeout=self.timeout
                    )

                    response.raise_for_status()
                    stamp = self.get_clock().now().to_msg()

                    data = response.json()

                    if self.stop_event.is_set():
                        break

                    callback(data, stamp)

                    latency = (
                        time.monotonic() - start
                    ) * 1000.0

                    self.publish_diagnostic(
                        endpoint, latency, None
                    )

                except Exception as error:

                    if self.stop_event.is_set():
                        break

                    latency = (
                        time.monotonic() - start
                    ) * 1000.0

                    self.publish_diagnostic(
                        endpoint, latency, str(error)
                    )

                    self.get_logger().warning(
                        f'{endpoint}: {error}',
                        throttle_duration_sec=5.0
                    )

                elapsed = time.monotonic() - start

                self.stop_event.wait(
                    max(0.0, period - elapsed)
                )

    def publish_pose(self, data, stamp):

        x = float(data['x'])
        y = float(data['y'])
        theta = float(data['theta'])

        if not all(map(math.isfinite, (x, y, theta))):
            raise ValueError('Invalid pose')

        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = 'reeman_map'

        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = 0.0

        msg.pose.orientation.z = math.sin(theta / 2.0)
        msg.pose.orientation.w = math.cos(theta / 2.0)

        self.pose_pub.publish(msg)

    def create_cloud(self, coordinates, stamp):

        if not isinstance(coordinates, list):
            raise ValueError('Invalid coordinates')

        points = bytearray()

        for point in coordinates:

            if not isinstance(point, (list, tuple)):
                continue

            if len(point) != 2:
                continue

            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError, OverflowError):
                continue

            if not math.isfinite(x) or not math.isfinite(y):
                continue

            # Z is a placeholder, not measured depth.
            try:
                packed = struct.pack('<fff', x, y, 0.0)
            except OverflowError:
                continue

            points.extend(packed)

        msg = PointCloud2()

        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = 'reeman_map'

        msg.height = 1
        msg.width = len(points) // 12

        msg.fields = [
            PointField(
                name='x', offset=0,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name='y', offset=4,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name='z', offset=8,
                datatype=PointField.FLOAT32, count=1
            ),
        ]

        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * msg.width
        msg.is_dense = True
        msg.data = bytes(points)

        return msg

    def publish_laser(self, data, stamp):

        cloud = self.create_cloud(
            data['coordinates'], stamp
        )

        self.laser_pub.publish(cloud)

    def publish_depth(self, data, stamp):

        cloud = self.create_cloud(
            data['coordinates'], stamp
        )

        self.depth_pub.publish(cloud)

    def publish_json(self, publisher, data, stamp):

        msg = String()

        msg.data = json.dumps({
            'received_at': {
                'sec': stamp.sec,
                'nanosec': stamp.nanosec
            },
            'data': data
        }, ensure_ascii=False)

        publisher.publish(msg)

    def publish_speed(self, data, stamp):
        self.publish_json(self.speed_pub, data, stamp)

    def publish_base(self, data, stamp):
        self.publish_json(self.base_pub, data, stamp)

    def publish_nav(self, data, stamp):
        self.publish_json(self.nav_pub, data, stamp)

    def publish_diagnostic(self, endpoint, latency, error):

        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()

        status = DiagnosticStatus()
        status.name = f'REEMAN/{endpoint}'
        status.hardware_id = self.robot_ip

        if error is not None:
            status.level = DiagnosticStatus.ERROR
            status.message = error

        elif latency > 200.0:
            status.level = DiagnosticStatus.WARN
            status.message = 'High latency'

        else:
            status.level = DiagnosticStatus.OK
            status.message = 'OK'

        status.values = [
            KeyValue(
                key='latency_ms',
                value=f'{latency:.2f}'
            ),
            KeyValue(
                key='endpoint',
                value=endpoint
            ),
            KeyValue(
                key='timestamp_source',
                value='host_reception'
            ),
        ]

        msg.status = [status]

        self.diag_pub.publish(msg)

    def stop(self):

        remaining = stop_workers(
            self.stop_event, self.workers
        )

        if remaining:
            self.get_logger().error(
                'Worker shutdown deadline exceeded: '
                + ', '.join(w.name for w in remaining)
            )
            return False

        return True


def main(args=None):

    rclpy.init(args=args)
    node = ReemanBridge()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if not node.stop():
            raise SystemExit(1)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
