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
    "Ouster": "/ouster/points",
    "Camera1": "/camera_1/camera_1/depth/color/points",
    "Camera2": "/camera_2/camera_2/depth/color/points"
}

TARGET = "reeman_base_link"
SAMPLES = 10

rng = np.random.default_rng(42)


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])


def fit_floor(points):

    points = points[np.isfinite(points).all(axis=1)]

    radius = np.linalg.norm(points[:, :2], axis=1)

    mask = (
        (radius > 0.6) &
        (radius < 4.0) &
        (points[:, 2] > -0.65) &
        (points[:, 2] < 0.65)
    )

    points = points[mask]

    if len(points) < 300:
        return None

    if len(points) > 8000:
        ids = rng.choice(
            len(points), 8000, replace=False
        )
        points = points[ids]

    best = None
    best_count = 0

    for _ in range(250):

        ids = rng.choice(
            len(points), 3, replace=False
        )

        a, b, c = points[ids]

        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)

        if norm < 1e-8:
            continue

        normal /= norm

        if normal[2] < 0:
            normal = -normal

        # Reject non-horizontal planes.
        if normal[2] < np.cos(np.deg2rad(15)):
            continue

        d = -np.dot(normal, a)

        distance = np.abs(points @ normal + d)

        inliers = distance < 0.025
        count = np.count_nonzero(inliers)

        if count > best_count:
            best_count = count
            best = points[inliers]

    if best is None or best_count < 300:
        return None

    center = np.mean(best, axis=0)

    _, _, vh = np.linalg.svd(
        best-center, full_matrices=False
    )

    normal = vh[-1]

    if normal[2] < 0:
        normal = -normal

    if normal[2] < np.cos(np.deg2rad(15)):
        return None

    d = -np.dot(normal, center)

    floor_z = -d / normal[2]

    rms = np.sqrt(
        np.mean((best @ normal + d)**2)
    )

    tilt = np.degrees(
        np.arccos(np.clip(normal[2], -1, 1))
    )

    return {
        "floor_z": floor_z,
        "correction_z": -floor_z,
        "normal": normal,
        "tilt": tilt,
        "rms": rms,
        "inliers": best_count,
        "ratio": best_count / len(points)
    }


class Calibration(Node):

    def __init__(self):
        super().__init__("floor_calibration_v4")

        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        self.results = {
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

        if len(self.results[name]) >= SAMPLES:
            return

        now = time.monotonic()

        if now-self.last[name] < 0.7:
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

        if len(xyz) > 40000:
            ids = rng.choice(
                len(xyz), 40000, replace=False
            )
            xyz = xyz[ids]

        r = rotation_matrix(
            tf.transform.rotation
        )

        t = tf.transform.translation

        translation = np.array([
            t.x, t.y, t.z
        ])

        xyz_base = xyz @ r.T + translation

        result = fit_floor(xyz_base)

        if result is None:
            print(f"{name}: no valid plane")
            return

        self.results[name].append(result)

        print(
            f"{name} "
            f"[{len(self.results[name])}/{SAMPLES}] "
            f"Z={result['floor_z']:.4f} m | "
            f"Tilt={result['tilt']:.3f} deg | "
            f"RMS={result['rms']*1000:.2f} mm | "
            f"Inliers={result['inliers']} | "
            f"Ratio={result['ratio']*100:.1f}%"
        )

    def report(self):

        print("\n========== CALIBRATION REPORT ==========")

        for name, results in self.results.items():

            print(f"\n{name}")

            if not results:
                print("NO VALID FLOOR PLANE")
                continue

            for key in [
                "floor_z",
                "correction_z",
                "tilt",
                "rms",
                "ratio"
            ]:
                values = [
                    r[key] for r in results
                ]

                print(
                    f"{key}: "
                    f"{np.median(values):.5f} "
                    f"(std={np.std(values):.5f})"
                )

            normals = np.array([
                r["normal"] for r in results
            ])

            normal = np.median(normals, axis=0)
            normal /= np.linalg.norm(normal)

            print("Plane normal:", normal)
            print("Valid samples:", len(results))

            if len(results) < SAMPLES:
                print("WARNING: incomplete samples")


rclpy.init()
node = Calibration()

print("Keep robot stationary.")
print("Collecting floor measurements...")

deadline = time.monotonic() + 90

try:
    while time.monotonic() < deadline:

        rclpy.spin_once(node, timeout_sec=0.1)

        if all(
            len(v) >= SAMPLES
            for v in node.results.values()
        ):
            break

finally:
    node.report()
    node.destroy_node()
    rclpy.try_shutdown()

print("\nNo calibration parameters were modified.")
