#!/usr/bin/env python3

import json
import shutil
import numpy as np
from pathlib import Path
from datetime import datetime

root = Path.home() / "sensor_fusion_ws"

source = root / "calibration_data/20261207_065328_v4_4"

target = root / "calibration_data" / (
    "v4_5_simulation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

report = json.loads(
    (source / "plane_analysis.json").read_text()
)

# Candidate floor plane
plane = next(
    p for p in report["ouster"]["planes"]
    if p["id"] == 5
    and p["type"] == "HORIZONTAL"
)

normal = np.array(plane["normal"])
normal /= np.linalg.norm(normal)

vertical = np.array([0., 0., 1.])

# Rodrigues rotation: normal -> vertical
v = np.cross(normal, vertical)
c = np.dot(normal, vertical)
s = np.linalg.norm(v)

K = np.array([
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0]
])

if s < 1e-10:
    correction = np.eye(3)
else:
    correction = (
        np.eye(3) + K +
        K @ K * ((1-c)/(s*s))
    )

shutil.copytree(source, target)

metadata = json.loads(
    (target / "metadata.json").read_text()
)

# Rotation matrix to quaternion (xyzw)
def matrix_to_quaternion(R):
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2

    if w < 1e-8:
        # Robust conversion for rotations near 180 deg
        i = int(np.argmax(np.diag(R)))
        j = (i + 1) % 3
        k = (i + 2) % 3

        q = np.zeros(4)
        q[i] = np.sqrt(max(
            0, 1 + R[i,i] - R[j,j] - R[k,k]
        )) / 2

        q[j] = (R[j,i] + R[i,j]) / (4*q[i])
        q[k] = (R[k,i] + R[i,k]) / (4*q[i])
        q[3] = (R[k,j] - R[j,k]) / (4*q[i])
    else:
        q = np.array([
            (R[2,1]-R[1,2])/(4*w),
            (R[0,2]-R[2,0])/(4*w),
            (R[1,0]-R[0,1])/(4*w),
            w
        ])

    return (q / np.linalg.norm(q)).tolist()

count = 0

for item in metadata["frames"]:

    if item["sensor"] != "ouster":
        continue

    file = target / item["file"]

    with np.load(file) as data:
        raw = data["raw"].copy()
        rotation = data["rotation"].copy()
        translation = data["translation"].copy()

    new_rotation = correction @ rotation

    transformed = (
        raw @ new_rotation.T + translation
    )

    np.savez(
        file,
        raw=raw,
        transformed=transformed.astype(np.float32),
        translation=translation,
        rotation=new_rotation
    )

    item["quaternion"] = matrix_to_quaternion(
        new_rotation
    )

    count += 1

metadata["version"] = "4.5_simulation"
metadata["angular_correction"] = correction.tolist()
metadata["simulation_only"] = True

(target / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

(target / "plane_analysis.json").unlink(
    missing_ok=True
)

print("\n========== V4.5 SIMULATION ==========")
print("Original normal:", normal)
print("Corrected normal:", correction @ normal)

print("Correction matrix:")
print(correction)

print("Ouster frames corrected:", count)
print("Camera 1: unchanged")
print("Camera 2: unchanged")
print("Translation: unchanged")
print("Live TFs: unchanged")
print("Dataset:", target)

# Create analysis script for simulation
analysis = (
    root / "scripts/calibration_analyze_v4_3.py"
).read_text()

analysis = analysis.replace(
    '"20261207_065328"',
    f'"{target.name}"'
)

(root / "scripts/calibration_analyze_v4_5.py").write_text(
    analysis
)
