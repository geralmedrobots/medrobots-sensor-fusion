#!/usr/bin/env python3

import argparse
import time
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

parser = argparse.ArgumentParser()

parser.add_argument(
    "--camera",
    choices=["1", "2"],
    required=True
)

parser.add_argument(
    "--distance",
    type=float,
    required=True
)

args = parser.parse_args()

if args.distance <= 0:
    parser.error("Distance must be positive")

class DepthValidator(Node):

    def __init__(self):
        super().__init__("depth_validator_v4_6_4")

        self.bridge = CvBridge()
        self.samples = []
        self.spatial_std = []

        camera = f"camera_{args.camera}"

        self.topic = (
            f"/{camera}/{camera}/depth/image_rect_raw"
        )

        self.sub = self.create_subscription(
            Image,
            self.topic,
            self.callback,
            qos_profile_sensor_data
        )

    def callback(self, msg):

        if len(self.samples) >= 60:
            return

        image = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="passthrough"
        )

        if msg.encoding == "16UC1":
            depth = image.astype(np.float32) / 1000.0

        elif msg.encoding == "32FC1":
            depth = image.astype(np.float32)

        else:
            self.get_logger().error(
                f"Unsupported encoding: {msg.encoding}"
            )
            return

        h, w = depth.shape

        # Central 40x40 pixel region
        roi = depth[
            h//2-20:h//2+20,
            w//2-20:w//2+20
        ]

        valid = roi[
            np.isfinite(roi) &
            (roi > 0.2) &
            (roi < 10.0)
        ]

        if valid.size < 0.8 * roi.size:
            return

        self.samples.append(
            float(np.median(valid))
        )

        self.spatial_std.append(
            float(np.std(valid))
        )

        if len(self.samples) % 10 == 0:

            print(
                f"Samples: {len(self.samples)}/60 | "
                f"Depth: {self.samples[-1]:.4f} m"
            )


rclpy.init()
node = DepthValidator()

print("Camera:", args.camera)
print("Topic:", node.topic)
print("Physical distance:", args.distance, "m")
print("Keep robot stationary.")

try:

    deadline = time.monotonic() + 30

    while (
        rclpy.ok() and
        len(node.samples) < 60 and
        time.monotonic() < deadline
    ):
        rclpy.spin_once(node, timeout_sec=0.1)

    if len(node.samples) < 60:
        print("ERROR: insufficient valid samples")
        raise SystemExit(1)

    samples = np.asarray(node.samples)

    measured = float(np.median(samples))
    error = measured - args.distance
    scale = args.distance / measured

    print("\n========== DEPTH VALIDATION ==========")

    print("Camera:", args.camera)
    print("Samples:", len(samples))
    print("Physical distance m:", args.distance)
    print("Measured depth m:", round(measured, 5))
    print("Error mm:", round(error * 1000, 3))

    print(
        "Relative error %:",
        round(error / args.distance * 100, 4)
    )

    print("Candidate scale:", round(scale, 6))

    print(
        "Temporal STD mm:",
        round(np.std(samples) * 1000, 3)
    )

    print(
        "Spatial STD mm:",
        round(np.median(node.spatial_std) * 1000, 3)
    )

    print("No parameters modified.")

finally:
    node.destroy_node()
    rclpy.try_shutdown()
