#!/usr/bin/env python3

import json
import shutil
import numpy as np

from pathlib import Path
from datetime import datetime
from scipy.spatial.transform import Rotation

root = Path.home() / "sensor_fusion_ws"

source = root / "calibration_data/20261207_071618"

target = root / "calibration_data" / (
    "v4_6_simulation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

report = json.loads(
    (source / "plane_analysis.json").read_text()
)

metadata = json.loads(
    (source / "metadata.json").read_text()
)

# Candidate plane correspondences
matches = {
    "camera_1": (1, 1),
    "camera_2": (5, 1)
}


def get_plane(sensor, plane_id):

    plane = next(
        p for p in report[sensor]["planes"]
        if p["id"] == plane_id
    )

    n = np.array(plane["normal"], dtype=float)
    d = float(plane["d"])

    length = np.linalg.norm(n)

    return n / length, d / length


def align_normals(a, b):

    v = np.cross(a, b)
    c = np.clip(np.dot(a, b), -1, 1)
    s = np.linalg.norm(v)

    if s < 1e-10:

        if c > 0:
            return np.eye(3)

        raise RuntimeError("Opposite normals")

    K = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

    return np.eye(3) + K + K @ K * (
        (1-c)/(s*s)
    )


shutil.copytree(source, target)

corrections = {}

for sensor, (lidar_id, camera_id) in matches.items():

    n_ref, d_ref = get_plane(
        "ouster", lidar_id
    )

    n_cam, d_cam = get_plane(
        sensor, camera_id
    )

    if np.dot(n_ref, n_cam) < 0:
        n_cam = -n_cam
        d_cam = -d_cam

    C = align_normals(n_cam, n_ref)

    frames = [
        item for item in metadata["frames"]
        if item["sensor"] == sensor
    ]

    first_file = target / frames[0]["file"]

    with np.load(first_file) as data:
        pivot = data["translation"].copy()

    # Rotate around the camera origin
    b = pivot - C @ pivot

    d_rotated = d_cam - np.dot(n_ref, b)

    # Translation along the reference plane normal
    delta = (d_rotated - d_ref) * n_ref

    angle = np.degrees(
        np.arccos(
            np.clip(
                np.dot(n_cam, n_ref), -1, 1
            )
        )
    )

    print(f"\n========== {sensor.upper()} ==========")

    print("Ouster plane:", lidar_id)
    print("Camera plane:", camera_id)

    print("Angular difference:", angle, "deg")

    print(
        "Correction RPY deg:",
        Rotation.from_matrix(C).as_euler(
            "xyz", degrees=True
        )
    )

    print("Translation correction m:", delta)

    print(
        "Translation magnitude cm:",
        np.linalg.norm(delta)*100
    )

    print("Old sensor position:", pivot)
    print("New sensor position:", pivot + delta)

    for item in frames:

        file = target / item["file"]

        with np.load(file) as data:

            raw = data["raw"].copy()
            R = data["rotation"].copy()
            t = data["translation"].copy()

        new_R = C @ R
        new_t = t + delta

        transformed = raw @ new_R.T + new_t

        np.savez(
            file,
            raw=raw,
            transformed=transformed.astype(
                np.float32
            ),
            rotation=new_R,
            translation=new_t
        )

        item["translation"] = new_t.tolist()

        item["quaternion"] = (
            Rotation.from_matrix(new_R)
            .as_quat()
            .tolist()
        )

    corrections[sensor] = {
        "rotation": C.tolist(),
        "translation_delta": delta.tolist(),
        "reference_plane": lidar_id,
        "camera_plane": camera_id,
        "angular_difference_deg": float(angle)
    }

    print("Frames corrected:", len(frames))


metadata["version"] = "4.6_simulation"
metadata["simulation_only"] = True
metadata["corrections"] = corrections

(target / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

(target / "plane_analysis.json").unlink(
    missing_ok=True
)

analysis = (
    root / "scripts/calibration_analyze_v4_3.py"
).read_text()

analysis = analysis.replace(
    '"20261207_065328"',
    f'"{target.name}"'
)

(root / "scripts/calibration_analyze_v4_6_sim.py").write_text(
    analysis
)

print("\n========== SIMULATION COMPLETE ==========")
print("Dataset:", target)
print("Ouster: unchanged")
print("Live TFs: unchanged")
print("Original dataset preserved.")
