import time
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

TOPICS = {
    "OUSTER": "/ouster/points",
    "CAMERA_1": "/camera_1/camera_1/depth/color/points",
    "CAMERA_2": "/camera_2/camera_2/depth/color/points"
}

TARGET = "reeman_base_link"
SAMPLES = 5


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])


class Diagnostic(Node):

    def __init__(self):
        super().__init__("height_diagnostic_v4_2")

        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        self.clouds = {
            name: [] for name in TOPICS
        }

        self.last = {
            name: 0.0 for name in TOPICS
        }

        self.subs = []

        for name, topic in TOPICS.items():

            self.subs.append(
                self.create_subscription(
                    PointCloud2,
                    topic,
                    lambda msg, n=name:
                        self.receive(msg, n),
                    qos_profile_sensor_data
                )
            )

    def receive(self, msg, name):

        if len(self.clouds[name]) >= SAMPLES:
            return

        now = time.monotonic()

        if now-self.last[name] < 0.5:
            return

        try:
            tf = self.buffer.lookup_transform(
                TARGET,
                msg.header.frame_id,
                Time()
            )
        except Exception:
            return

        self.last[name] = now

        xyz = point_cloud2.read_points_numpy(
            msg,
            field_names=("x", "y", "z"),
            skip_nans=True
        ).reshape(-1, 3)

        xyz = xyz[np.isfinite(xyz).all(axis=1)]

        t = tf.transform.translation

        xyz = (
            xyz @ rotation(tf.transform.rotation).T
            + np.array([t.x, t.y, t.z])
        )

        radius = np.linalg.norm(
            xyz[:, :2], axis=1
        )

        xyz = xyz[
            (radius > 0.6) &
            (radius < 4.0)
        ]

        if len(xyz) == 0:
            return

        self.clouds[name].append(xyz)

        print(
            f"{name}: "
            f"{len(self.clouds[name])}/{SAMPLES} "
            f"| points={len(xyz)}"
        )

    def report(self):

        print("\n========== HEIGHT REPORT ==========")

        for name, clouds in self.clouds.items():

            print(f"\n========== {name} ==========")

            if not clouds:
                print("NO DATA")
                continue

            points = np.concatenate(clouds)
            z = points[:, 2]

            print("Total points:", len(points))

            for p in [1, 5, 10, 25, 50, 75, 95]:
                print(
                    f"Percentile {p:2d}: "
                    f"{np.percentile(z,p):.4f} m"
                )

            print("\nVertical distribution:")

            bins = np.arange(-0.65, 0.651, 0.05)
            counts, edges = np.histogram(z, bins)

            maximum = max(counts.max(), 1)

            for i, count in enumerate(counts):

                center = (
                    edges[i]+edges[i+1]
                )/2

                bar = "#" * int(
                    40*count/maximum
                )

                print(
                    f"Z={center:+.3f} m "
                    f"| {count:7d} | {bar}"
                )

            print("\nPoints near expected floor:")

            for h in [0.0, -0.30]:

                mask = np.abs(z-h) < 0.03

                print(
                    f"Z={h:+.2f} m +/-3cm: "
                    f"{mask.sum()} points "
                    f"({100*mask.mean():.2f}%)"
                )

            print("\nRadial height analysis:")

            radius = np.linalg.norm(
                points[:, :2], axis=1
            )

            for lo, hi in [
                (0.6, 1.5),
                (1.5, 2.5),
                (2.5, 4.0)
            ]:

                values = z[
                    (radius >= lo) &
                    (radius < hi)
                ]

                if len(values) == 0:
                    continue

                print(
                    f"Range {lo}-{hi} m: "
                    f"P5={np.percentile(values,5):.3f} "
                    f"P10={np.percentile(values,10):.3f} "
                    f"P50={np.median(values):.3f}"
                )


rclpy.init()
node = Diagnostic()

deadline = time.monotonic() + 60

try:
    while time.monotonic() < deadline:

        rclpy.spin_once(node, timeout_sec=0.1)

        if all(
            len(v) >= SAMPLES
            for v in node.clouds.values()
        ):
            break

finally:
    node.report()
    node.destroy_node()
    rclpy.shutdown()

print("\nNo TF or calibration parameters modified.")
