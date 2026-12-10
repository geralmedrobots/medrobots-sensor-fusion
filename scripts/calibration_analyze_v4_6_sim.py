#!/usr/bin/env python3

import json
import numpy as np
from pathlib import Path

ROOT = Path.home() / "sensor_fusion_ws"

DATASET = (
    ROOT / "calibration_data" / "v4_6_simulation_20261207_071734"
)

RNG = np.random.default_rng(42)

THRESHOLD = 0.025
ITERATIONS = 400
MAX_PLANES = 8
MIN_INLIERS = 250

SENSORS = ["ouster", "camera_1", "camera_2"]


def extract_plane(points):

    best = None
    best_count = 0

    for _ in range(ITERATIONS):

        ids = RNG.choice(
            len(points), 3, replace=False
        )

        a, b, c = points[ids]

        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)

        if norm < 1e-8:
            continue

        normal /= norm
        d = -np.dot(normal, a)

        distance = np.abs(points @ normal + d)
        mask = distance < THRESHOLD
        count = int(mask.sum())

        if count > best_count:
            best_count = count
            best = mask

    if best is None or best_count < MIN_INLIERS:
        return None

    inliers = points[best]
    center = inliers.mean(axis=0)

    _, _, vh = np.linalg.svd(
        inliers-center,
        full_matrices=False
    )

    normal = vh[-1]

    if normal[2] < 0:
        normal = -normal

    d = -np.dot(normal, center)

    residual = points @ normal + d
    mask = np.abs(residual) < THRESHOLD

    if mask.sum() < MIN_INLIERS:
        return None

    rms = np.sqrt(
        np.mean(residual[mask]**2)
    )

    tilt = np.degrees(
        np.arccos(
            np.clip(abs(normal[2]), 0, 1)
        )
    )

    if tilt < 15:
        kind = "HORIZONTAL"
        height = float(-d / normal[2])
    elif tilt > 75:
        kind = "VERTICAL"
        height = None
    else:
        kind = "INCLINED"
        height = None

    result = {
        "type": kind,
        "normal": normal.tolist(),
        "d": float(d),
        "center": center.tolist(),
        "height_at_origin": height,
        "tilt_deg": float(tilt),
        "distance_to_origin": float(abs(d)),
        "rms_mm": float(rms*1000),
        "inliers": int(mask.sum())
    }

    return result, mask


report = {}

for sensor in SENSORS:

    print(f"\n========== {sensor.upper()} ==========")

    files = sorted(
        (DATASET / sensor).glob("frame_*.npz")
    )

    if not files:
        print("NO DATA")
        continue

    clouds = []

    for file in files:

        with np.load(file) as data:

            xyz = data["transformed"]

            xyz = xyz[
                np.isfinite(xyz).all(axis=1)
            ]

            radius = np.linalg.norm(
                xyz[:, :2], axis=1
            )

            xyz = xyz[
                (radius > 0.6) &
                (radius < 4.0)
            ]

            if len(xyz) > 4000:

                ids = RNG.choice(
                    len(xyz),
                    4000,
                    replace=False
                )

                xyz = xyz[ids]

            clouds.append(xyz)

    points = np.concatenate(clouds)

    # Spatial voxel sampling: 2 cm
    keys = np.floor(points / 0.02).astype(
        np.int32
    )

    _, ids = np.unique(
        keys,
        axis=0,
        return_index=True
    )

    points = points[ids]

    if len(points) > 16000:

        ids = RNG.choice(
            len(points),
            16000,
            replace=False
        )

        points = points[ids]

    initial_count = len(points)

    print("Frames:", len(files))
    print("Analysis points:", initial_count)

    planes = []

    for i in range(MAX_PLANES):

        if len(points) < MIN_INLIERS:
            break

        result = extract_plane(points)

        if result is None:
            break

        plane, mask = result

        plane["id"] = i + 1

        plane["ratio"] = (
            plane["inliers"] / initial_count
        )

        planes.append(plane)

        print(f"\nPlane {i+1}: {plane['type']}")

        print(
            "Normal:",
            np.round(plane["normal"], 5)
        )

        print(
            "Center:",
            np.round(plane["center"], 4)
        )

        print(
            f"Tilt: {plane['tilt_deg']:.3f} deg"
        )

        print(
            f"Distance: "
            f"{plane['distance_to_origin']:.4f} m"
        )

        if plane["height_at_origin"] is not None:

            print(
                f"Height Z: "
                f"{plane['height_at_origin']:.4f} m"
            )

        print(
            f"RMS: {plane['rms_mm']:.2f} mm"
        )

        print(
            f"Inliers: {plane['inliers']} "
            f"({100*plane['ratio']:.1f}%)"
        )

        points = points[~mask]

    report[sensor] = {
        "frames": len(files),
        "analysis_points": initial_count,
        "planes": planes
    }

output = DATASET / "plane_analysis.json"

output.write_text(
    json.dumps(report, indent=2)
)

print("\n========== ANALYSIS COMPLETE ==========")
print("Report:", output)
print("No calibration parameters modified.")
