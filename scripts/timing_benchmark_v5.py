#!/usr/bin/env python3

import json
import time
import numpy as np
import rclpy

from pathlib import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

DURATION = 60.0

TOPICS = {
    "ouster": "/ouster/points",
    "camera_1": "/camera_1/camera_1/depth/color/points",
    "camera_2": "/camera_2/camera_2/depth/color/points",
    "fusion": "/fusion/points",
}

class TimingBenchmark(Node):

    def __init__(self):
        super().__init__("timing_benchmark_v5")

        self.records = {k: [] for k in TOPICS}
        self.subs = []

        for name, topic in TOPICS.items():

            sub = self.create_subscription(
                PointCloud2,
                topic,
                lambda msg, n=name: self.callback(msg, n),
                qos_profile_sensor_data
            )

            self.subs.append(sub)

    def callback(self, msg, name):

        arrival = time.monotonic_ns()
        ros_now = self.get_clock().now().nanoseconds

        stamp = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        self.records[name].append({
            "stamp_ns": stamp,
            "arrival_ns": arrival,
            "age_ms": (ros_now - stamp) / 1e6,
            "points": msg.width * msg.height,
            "bytes": len(msg.data),
        })


def stats(values):

    x = np.asarray(values, dtype=float)

    if len(x) == 0:
        return {}

    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def analyze_stream(records):

    if len(records) < 2:
        return {"error": "Insufficient frames"}

    stamps = np.array(
        [r["stamp_ns"] for r in records],
        dtype=np.int64
    )

    arrivals = np.array(
        [r["arrival_ns"] for r in records],
        dtype=np.int64
    )

    intervals = np.diff(stamps) / 1e6
    arrival_intervals = np.diff(arrivals) / 1e6

    elapsed = (arrivals[-1] - arrivals[0]) / 1e9

    return {
        "frames": len(records),
        "received_hz": (len(records)-1) / elapsed,
        "header_interval_ms": stats(intervals),
        "arrival_interval_ms": stats(arrival_intervals),
        "header_age_ms": stats([
            r["age_ms"] for r in records
        ]),
        "duplicate_timestamps": int(
            np.sum(np.diff(stamps) == 0)
        ),
        "backward_timestamps": int(
            np.sum(np.diff(stamps) < 0)
        ),
        "mean_points": float(np.mean([
            r["points"] for r in records
        ])),
        "bandwidth_MB_s": sum(
            r["bytes"] for r in records[1:]
        ) / elapsed / 1e6,
    }


def nearest_index(stamps, target):

    i = np.searchsorted(stamps, target)

    candidates = [
        j for j in (i-1, i)
        if 0 <= j < len(stamps)
    ]

    return min(
        candidates,
        key=lambda j: abs(int(stamps[j])-int(target))
    )


def analyze_sync(records):

    stamps = {}

    for name in ("ouster", "camera_1", "camera_2"):

        stamps[name] = np.unique(np.array([
            r["stamp_ns"]
            for r in records[name]
            if r["stamp_ns"] > 0
        ], dtype=np.int64))

    if any(len(x) == 0 for x in stamps.values()):
        return {"error": "Missing sensor data"}

    lidar = stamps["ouster"]
    c1 = stamps["camera_1"]
    c2 = stamps["camera_2"]

    start = max(x[0] for x in stamps.values())
    end = min(x[-1] for x in stamps.values())

    lidar = lidar[
        (lidar >= start) & (lidar <= end)
    ]

    if len(lidar) == 0:
        return {"error": "No common timestamp interval"}

    offsets1 = []
    offsets2 = []
    spreads = []
    matches = []

    for t in lidar:

        i = nearest_index(c1, t)
        j = nearest_index(c2, t)

        d1 = (int(c1[i])-int(t))/1e6
        d2 = (int(c2[j])-int(t))/1e6

        spread = max(0, d1, d2)-min(0, d1, d2)

        offsets1.append(d1)
        offsets2.append(d2)
        spreads.append(spread)

        matches.append((i, j, spread))

    tolerances = {}

    for limit in [10, 20, 30, 40, 50, 60, 80, 100]:

        used1 = set()
        used2 = set()
        accepted = 0

        for i, j, spread in matches:

            if (
                spread <= limit
                and i not in used1
                and j not in used2
            ):

                accepted += 1
                used1.add(i)
                used2.add(j)

        tolerances[str(limit)] = {
            "matched": accepted,
            "total": len(lidar),
            "match_percent": (
                100.0 * accepted / len(lidar)
            ),
        }

    return {
        "camera_1_signed_offset_ms": stats(offsets1),
        "camera_2_signed_offset_ms": stats(offsets2),
        "camera_1_absolute_offset_ms": stats(
            np.abs(offsets1)
        ),
        "camera_2_absolute_offset_ms": stats(
            np.abs(offsets2)
        ),
        "three_sensor_spread_ms": stats(spreads),
        "tolerance_simulation": tolerances,
    }


def main():

    rclpy.init()
    node = TimingBenchmark()

    print("=" * 60)
    print("MEDROBOTS - TIMING BENCHMARK V5.0.1")
    print("Duration: 60 seconds")
    print("=" * 60)

    print("Waiting for all sensors...")

    deadline = time.monotonic() + 20

    while (
        rclpy.ok()
        and time.monotonic() < deadline
        and not all(node.records.values())
    ):
        rclpy.spin_once(node, timeout_sec=0.1)

    missing = [
        k for k, v in node.records.items() if not v
    ]

    if missing:
        print("WARNING: Missing streams:", missing)

    node.records = {k: [] for k in TOPICS}

    start = time.monotonic()
    next_report = 10

    try:

        while rclpy.ok():

            elapsed = time.monotonic() - start

            if elapsed >= DURATION:
                break

            rclpy.spin_once(node, timeout_sec=0.05)

            if elapsed >= next_report:

                counts = {
                    k: len(v)
                    for k, v in node.records.items()
                }

                print(
                    f"{elapsed:.0f}s:",
                    counts,
                    flush=True
                )

                next_report += 10

    finally:

        records = node.records
        node.destroy_node()
        rclpy.try_shutdown()

    result = {
        "duration_seconds": DURATION,
        "streams": {
            name: analyze_stream(data)
            for name, data in records.items()
        },
        "synchronization": analyze_sync(records),
    }

    print("\n===== STREAM STATISTICS =====")

    for name, data in result["streams"].items():

        print(f"\n--- {name.upper()} ---")
        print(json.dumps(data, indent=2))

    print("\n===== SYNCHRONIZATION =====")

    print(json.dumps(
        result["synchronization"],
        indent=2
    ))

    stamp = time.strftime("%Y%m%d_%H%M%S")

    folder = Path("calibration_data") / (
        "timing_v5_" + stamp
    )

    folder.mkdir(parents=True, exist_ok=True)

    (folder / "report.json").write_text(
        json.dumps(result, indent=2)
    )

    (folder / "raw_timestamps.json").write_text(
        json.dumps(records)
    )

    print("\n===== COMPLETE =====")
    print("Results:", folder)
    print("No configuration modified.")


if __name__ == "__main__":
    main()

