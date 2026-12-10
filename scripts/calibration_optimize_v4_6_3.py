#!/usr/bin/env python3

import json
import numpy as np

from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path.home() / "sensor_fusion_ws"

DATASETS = {
    "A": "20261207_071618",
    "B": "20261207_071905"
}

reports = {
    name: json.loads(
        (ROOT / "calibration_data" / folder /
         "plane_analysis.json").read_text()
    )
    for name, folder in DATASETS.items()
}

# Dataset, Ouster plane, camera plane
MATCHES = {
    "camera_1": [
        ("A", 1, 1),
        ("B", 1, 1),
        ("B", 2, 2)
    ],
    "camera_2": [
        ("A", 5, 1),
        ("B", 3, 1),
        ("B", 4, 2)
    ]
}

PIVOTS = {
    "camera_1": np.array([0.105, 0., 1.220]),
    "camera_2": np.array([-0.105, 0., 1.220])
}

MODELS = {
    "A_rotation": [0, 1, 2],
    "B_rotation_translation": [0, 1, 2, 3, 4],
    "C_rotation_scale": [0, 1, 2, 5],
    "D_full_diagnostic": [0, 1, 2, 3, 4, 5]
}

# Parameters:
# rotation vector (rad), dx, dy (m), log(scale)
LOWER = np.array([
    -0.15, -0.15, -0.15,
    -0.15, -0.15, -0.15
])

UPPER = -LOWER


def get_plane(dataset, sensor, plane_id):

    plane = next(
        p for p in reports[dataset][sensor]["planes"]
        if p["id"] == plane_id
    )

    n = np.asarray(plane["normal"], dtype=float)
    length = np.linalg.norm(n)

    return n / length, float(plane["d"]) / length


def build_pairs(sensor):

    pairs = []

    for dataset, lidar_id, camera_id in MATCHES[sensor]:

        nr, dr = get_plane(
            dataset, "ouster", lidar_id
        )

        nc, dc = get_plane(
            dataset, sensor, camera_id
        )

        if np.dot(nr, nc) < 0:
            nc = -nc
            dc = -dc

        pairs.append({
            "name": f"{dataset}: L{lidar_id}/C{camera_id}",
            "nr": nr,
            "dr": dr,
            "nc": nc,
            "dc": dc
        })

    return pairs


def unpack(x, active):

    p = np.zeros(6)
    p[active] = x

    R = Rotation.from_rotvec(p[:3]).as_matrix()

    delta = np.array([p[3], p[4], 0.])

    scale = np.exp(p[5])

    return R, delta, scale


def transform_plane(pair, pivot, R, delta, scale):

    # p_new = pivot + delta
    #         + scale * R @ (p_old - pivot)

    n = R @ pair["nc"]

    b = pivot + delta - scale * R @ pivot

    d = scale * pair["dc"] - np.dot(n, b)

    return n, d


def residual(x, active, pairs, pivot):

    R, delta, scale = unpack(x, active)

    result = []

    for pair in pairs:

        n, d = transform_plane(
            pair, pivot, R, delta, scale
        )

        # Equal nominal weighting:
        # 1 degree angular error / 2 cm distance
        result.extend(
            (n - pair["nr"]) / np.radians(1.)
        )

        result.append(
            (d - pair["dr"]) / 0.02
        )

    return np.array(result)


def metrics(R, delta, scale, pairs, pivot):

    rows = []

    for pair in pairs:

        n, d = transform_plane(
            pair, pivot, R, delta, scale
        )

        angle = np.degrees(
            np.arccos(
                np.clip(np.dot(n, pair["nr"]), -1., 1.)
            )
        )

        distance = (d - pair["dr"]) * 1000

        rows.append({
            "pair": pair["name"],
            "angle_deg": float(angle),
            "offset_mm": float(distance)
        })

    return rows


def fit(active, pairs, pivot):

    return least_squares(
        residual,
        np.zeros(len(active)),
        bounds=(LOWER[active], UPPER[active]),
        args=(active, pairs, pivot),
        loss="soft_l1",
        max_nfev=1000
    )


output = {}

for sensor in MATCHES:

    pivot = PIVOTS[sensor]
    pairs = build_pairs(sensor)

    print("\n" + "=" * 60)
    print(sensor.upper())
    print("=" * 60)

    print("\nBASELINE")

    for row in metrics(
        np.eye(3), np.zeros(3), 1., pairs, pivot
    ):
        print(row)

    output[sensor] = {}

    for name, active in MODELS.items():

        result = fit(active, pairs, pivot)

        R, delta, scale = unpack(result.x, active)

        rows = metrics(
            R, delta, scale, pairs, pivot
        )

        angles = [r["angle_deg"] for r in rows]
        distances = [r["offset_mm"] for r in rows]

        angle_rms = np.sqrt(
            np.mean(np.square(angles))
        )

        distance_rms = np.sqrt(
            np.mean(np.square(distances))
        )

        rpy = Rotation.from_matrix(R).as_euler(
            "xyz", degrees=True
        )

        singular = np.linalg.svd(
            result.jac, compute_uv=False
        )

        condition = (
            singular[0] / singular[-1]
            if singular[-1] > 1e-10
            else float("inf")
        )

        print(f"\n========== {name} ==========")

        print("Success:", result.success)
        print("Correction RPY deg:", rpy)
        print("Translation mm:", delta * 1000)
        print("New camera position:", pivot + delta)
        print("Depth scale:", scale)
        print("Depth correction %:", (scale-1)*100)
        print("Angular RMS deg:", angle_rms)
        print("Plane offset RMS mm:", distance_rms)
        print("Jacobian rank:", np.linalg.matrix_rank(
            result.jac
        ), "/", len(active))
        print("Condition number:", condition)

        for row in rows:
            print(row)

        # Leave-one-correspondence-out diagnostic
        held_out = []

        for i in range(len(pairs)):

            training = [
                p for j, p in enumerate(pairs)
                if j != i
            ]

            test = [pairs[i]]

            trial = fit(active, training, pivot)

            Rt, dt, st = unpack(trial.x, active)

            row = metrics(
                Rt, dt, st, test, pivot
            )[0]

            row["training_rank"] = int(
                np.linalg.matrix_rank(trial.jac)
            )

            held_out.append(row)

        print("Held-out plane diagnostics:")

        for row in held_out:
            print(row)

        output[sensor][name] = {
            "success": bool(result.success),
            "rotation": R.tolist(),
            "rpy_deg": rpy.tolist(),
            "translation_delta": delta.tolist(),
            "depth_scale": float(scale),
            "angle_rms_deg": float(angle_rms),
            "distance_rms_mm": float(distance_rms),
            "rank": int(np.linalg.matrix_rank(
                result.jac
            )),
            "parameters": len(active),
            "condition": (
                float(condition)
                if np.isfinite(condition) else None
            ),
            "planes": rows,
            "held_out": held_out
        }

destination = (
    ROOT / "calibration_data" /
    "optimization_v4_6_3.json"
)

destination.write_text(
    json.dumps(output, indent=2)
)

print("\n========== OPTIMIZATION COMPLETE ==========")
print("Report:", destination)
print("Live TFs: unchanged")
print("Depth parameters: unchanged")
print("Ouster: unchanged")
print("Camera heights: unchanged")
print("Diagnostic only.")
