#!/usr/bin/env python3

import json
import time
import shutil
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

root = Path.home() / "sensor_fusion_ws"

source = root / "calibration_data/20261207_065328"
target = root / "calibration_data/20261207_065328_v4_4"

if target.exists():
    raise RuntimeError(f"Dataset already exists: {target}")

metadata = json.loads(
    (source / "metadata.json").read_text()
)

rclpy.init()

node = Node("reproject_calibration_v4_4")
buffer = Buffer()
listener = TransformListener(buffer, node)

transforms = {}

try:
    deadline = time.monotonic() + 30

    frames = {
        item["frame"]
        for item in metadata["frames"]
    }

    while time.monotonic() < deadline:

        rclpy.spin_once(node, timeout_sec=0.1)

        for frame in frames:

            if frame in transforms:
                continue

            try:
                transforms[frame] = buffer.lookup_transform(
                    "reeman_base_link",
                    frame,
                    Time()
                )
            except Exception:
                pass

        if len(transforms) == len(frames):
            break

    if len(transforms) != len(frames):
        raise RuntimeError(
            f"Missing TFs: {frames - transforms.keys()}"
        )

    shutil.copytree(source, target)

    print("\n========== REPROJECTION V4.4 ==========")

    for item in metadata["frames"]:

        tf = transforms[item["frame"]]

        t = tf.transform.translation
        q = tf.transform.rotation

        x, y, z, w = q.x, q.y, q.z, q.w

        rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
        ])

        translation = np.array([t.x, t.y, t.z])

        file = target / item["file"]

        with np.load(file) as data:
            raw = data["raw"].copy()

        transformed = raw @ rotation.T + translation

        np.savez(
            file,
            raw=raw,
            transformed=transformed.astype(np.float32),
            translation=translation,
            rotation=rotation
        )

        item["translation"] = translation.tolist()
        item["quaternion"] = [x, y, z, w]

    metadata["version"] = "4.4"
    metadata["reprojected"] = True
    metadata["original_dataset"] = str(source)

    (target / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    (target / "plane_analysis.json").unlink(
        missing_ok=True
    )

    for frame, tf in transforms.items():

        t = tf.transform.translation

        print(
            f"{frame}: "
            f"X={t.x:.4f} "
            f"Y={t.y:.4f} "
            f"Z={t.z:.4f}"
        )

    print("Frames:", len(metadata["frames"]))
    print("New dataset:", target)
    print("Original dataset preserved.")
    print("No TF parameters modified.")

finally:
    node.destroy_node()
    rclpy.shutdown()
