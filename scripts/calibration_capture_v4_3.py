#!/usr/bin/env python3

import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener


TOPICS = {
    "ouster": "/ouster/points",
    "camera_1": "/camera_1/camera_1/depth/color/points",
    "camera_2": "/camera_2/camera_2/depth/color/points"
}

TARGET = "reeman_base_link"
SAMPLES = 20
MAX_POINTS = 100000

OUTPUT = (
    Path.home()
    / "sensor_fusion_ws"
    / "calibration_data"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])


class CalibrationCapture(Node):

    def __init__(self):
        super().__init__("calibration_capture_v4_3")

        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        self.counts = {
            name: 0 for name in TOPICS
        }

        self.last = {
            name: 0.0 for name in TOPICS
        }

        self.metadata = []
        self.subs = []

        self.rng = np.random.default_rng(42)

        for name, topic in TOPICS.items():

            (OUTPUT / name).mkdir(exist_ok=True)

            self.subs.append(
                self.create_subscription(
                    PointCloud2,
                    topic,
                    lambda msg, n=name:
                        self.capture(msg, n),
                    qos_profile_sensor_data
                )
            )

    def capture(self, msg, name):

        if self.counts[name] >= SAMPLES:
            return

        now = time.monotonic()

        if now - self.last[name] < 0.7:
            return

        try:
            tf = self.buffer.lookup_transform(
                TARGET,
                msg.header.frame_id,
                Time()
            )
        except Exception:
            return

        try:
            xyz = point_cloud2.read_points_numpy(
                msg,
                field_names=("x", "y", "z"),
                skip_nans=True
            ).reshape(-1, 3)

            xyz = xyz[
                np.isfinite(xyz).all(axis=1)
            ]

            xyz = xyz[
                np.linalg.norm(xyz, axis=1) > 0.15
            ]

            if len(xyz) == 0:
                return

            original_count = len(xyz)

            if len(xyz) > MAX_POINTS:
                indices = self.rng.choice(
                    len(xyz),
                    MAX_POINTS,
                    replace=False
                )

                xyz = xyz[indices]

            t = tf.transform.translation
            q = tf.transform.rotation

            translation = np.array([
                t.x, t.y, t.z
            ])

            rotation = rotation_matrix(q)

            transformed = (
                xyz @ rotation.T + translation
            )

            index = self.counts[name]

            filename = (
                OUTPUT / name
                / f"frame_{index:03d}.npz"
            )

            np.savez(
                filename,
                raw=xyz.astype(np.float32),
                transformed=transformed.astype(np.float32),
                translation=translation,
                rotation=rotation
            )

            stamp = (
                msg.header.stamp.sec
                + msg.header.stamp.nanosec * 1e-9
            )

            self.metadata.append({
                "sensor": name,
                "frame": msg.header.frame_id,
                "target": TARGET,
                "stamp": stamp,
                "points_original": original_count,
                "points_saved": len(xyz),
                "file": str(filename.relative_to(OUTPUT)),
                "translation": translation.tolist(),
                "quaternion": [
                    q.x, q.y, q.z, q.w
                ]
            })

            self.counts[name] += 1
            self.last[name] = now

            print(
                f"{name:10s} "
                f"[{self.counts[name]:02d}/{SAMPLES}] "
                f"points={len(xyz):6d}",
                flush=True
            )

        except Exception as exc:
            self.get_logger().error(str(exc))

    def report(self):

        report = {
            "version": "4.3",
            "target_frame": TARGET,
            "samples": self.counts,
            "complete": all(
                n >= SAMPLES
                for n in self.counts.values()
            ),
            "frames": self.metadata
        }

        (OUTPUT / "metadata.json").write_text(
            json.dumps(report, indent=2)
        )

        print("\n========== CAPTURE REPORT ==========")

        for name, count in self.counts.items():
            print(f"{name}: {count}/{SAMPLES}")

        print("Complete:", report["complete"])
        print("Dataset:", OUTPUT)
        print("No calibration parameters modified.")


rclpy.init()
node = CalibrationCapture()

deadline = time.monotonic() + 120

print("Keep robot stationary.")
print("Collecting calibration dataset...")

try:
    while time.monotonic() < deadline:

        rclpy.spin_once(
            node, timeout_sec=0.1
        )

        if all(
            n >= SAMPLES
            for n in node.counts.values()
        ):
            break

except KeyboardInterrupt:
    pass

finally:
    node.report()
    node.destroy_node()
    rclpy.shutdown()
