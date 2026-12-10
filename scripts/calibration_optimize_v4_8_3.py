#!/usr/bin/env python3

import json
import numpy as np

from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path.home() / "sensor_fusion_ws"
DATA = ROOT / "calibration_data"

DATASETS = {
    "A": "20261210_015255",
    "B": "20261210_015559",
    "C": "20261210_015717",
    "D": "20261210_015836",
}

# pose, ouster_plane_id, camera_plane_id
# Correspondencias experimentais fixadas antes do ajuste.

MATCHES = {
    "camera_1": [
        ("A", 6, 1),
        ("A", 2, 2),
        ("B", 3, 1),
        ("B", 6, 2),
        ("C", 7, 1),
        ("C", 2, 3),
        ("D", 2, 1),
    ],
    "camera_2": [
        ("A", 1, 1),
        ("B", 2, 1),
        ("B", 1, 2),
        ("C", 1, 1),
        ("D", 3, 1),
    ],
}

PIVOTS = {
    "camera_1": np.array([0.105, 0.0, 1.220]),
    "camera_2": np.array([-0.105, 0.0, 1.220]),
}

ANGLE_SIGMA = np.deg2rad(1.0)
DIST_SIGMA = 0.020

ROT_LIMIT = np.deg2rad(5.0)
TRANS_LIMIT = 0.030

MODELS = {
    "BASELINE": 0,
    "A_3DOF": 3,
    "B_5DOF": 5,
    "C_6DOF": 6,
}

reports = {}

for pose, folder in DATASETS.items():
    path = DATA / folder / "plane_analysis.json"

    with path.open() as f:
        reports[pose] = json.load(f)


def get_plane(pose, sensor, plane_id):
    planes = reports[pose][sensor]["planes"]

    for plane in planes:
        if plane["id"] == plane_id:
            n = np.asarray(plane["normal"], dtype=float)
            norm = np.linalg.norm(n)

            return {
                "n": n / norm,
                "d": float(plane["d"]) / norm,
                "center": np.asarray(
                    plane["center"], dtype=float
                ),
                "id": plane_id,
                "ratio": float(plane["ratio"]),
            }

    raise ValueError(
        f"Missing plane: {pose}/{sensor}/{plane_id}"
    )


def make_pairs(camera, matches):
    pairs = []

    for pose, lid, cid in matches:

        lidar = get_plane(pose, "ouster", lid)
        cam = get_plane(pose, camera, cid)

        # Alinhar o sinal das equacoes dos planos.
        if np.dot(lidar["n"], cam["n"]) < 0:
            cam["n"] *= -1
            cam["d"] *= -1

        pairs.append({
            "pose": pose,
            "lidar": lidar,
            "camera": cam,
        })

    return pairs


def unpack(x):
    rotvec = np.zeros(3)
    delta = np.zeros(3)

    if len(x) >= 3:
        rotvec[:] = x[:3]

    if len(x) >= 5:
        delta[:2] = x[3:5]

    if len(x) == 6:
        delta[2] = x[5]

    R = Rotation.from_rotvec(rotvec).as_matrix()

    return R, delta


def transform_plane(plane, R, delta, pivot):

    # p_new = pivot + delta + R @ (p_old - pivot)
    t = pivot + delta - R @ pivot

    n_new = R @ plane["n"]
    d_new = plane["d"] - np.dot(n_new, t)

    center_new = R @ plane["center"] + t

    return n_new, d_new, center_new


def residuals(x, pairs, pivot):

    R, delta = unpack(x)
    out = []

    for pair in pairs:

        L = pair["lidar"]
        C = pair["camera"]

        n, d, center = transform_plane(
            C, R, delta, pivot
        )

        angular = (n - L["n"]) / ANGLE_SIGMA

        # Distancia do centro do plano da camera
        # ao plano correspondente do LiDAR.
        spatial = (
            np.dot(L["n"], center) + L["d"]
        ) / DIST_SIGMA

        out.extend(angular.tolist())
        out.append(spatial)

    return np.asarray(out)


def evaluate(x, pairs, pivot):

    R, delta = unpack(x)
    rows = []

    for pair in pairs:

        L = pair["lidar"]
        C = pair["camera"]

        n, d, center = transform_plane(
            C, R, delta, pivot
        )

        dot = np.clip(np.dot(n, L["n"]), -1, 1)

        angle = np.degrees(np.arccos(dot))

        distance = (
            np.dot(L["n"], center) + L["d"]
        ) * 1000.0

        rows.append({
            "pose": pair["pose"],
            "lidar_plane": L["id"],
            "camera_plane": C["id"],
            "angle_deg": float(angle),
            "center_distance_mm": float(distance),
            "plane_offset_mm": float(
                (d - L["d"]) * 1000.0
            ),
        })

    angles = np.array([
        row["angle_deg"] for row in rows
    ])

    distances = np.array([
        row["center_distance_mm"] for row in rows
    ])

    return {
        "pairs": len(rows),
        "angular_rms_deg": float(
            np.sqrt(np.mean(angles ** 2))
        ),
        "spatial_rms_mm": float(
            np.sqrt(np.mean(distances ** 2))
        ),
        "max_spatial_error_mm": float(
            np.max(np.abs(distances))
        ),
        "details": rows,
    }


def observability(x, pairs, pivot):

    # Jacobiano numerico sem ponderacao robusta.
    # Parametros normalizados pelos limites fisicos.

    scales = np.array(
        [ROT_LIMIT] * 3 +
        [TRANS_LIMIT] * (len(x) - 3)
    )

    columns = []

    for i in range(len(x)):
        step = scales[i] * 1e-5

        xp = x.copy()
        xm = x.copy()

        xp[i] += step
        xm[i] -= step

        col = (
            residuals(xp, pairs, pivot) -
            residuals(xm, pairs, pivot)
        ) / (2 * step)

        columns.append(col * scales[i])

    J = np.column_stack(columns)

    s = np.linalg.svd(J, compute_uv=False)

    threshold = s[0] * 1e-3

    rank = int(np.sum(s > threshold))

    condition = (
        float(s[0] / s[-1])
        if s[-1] > 1e-12 else None
    )

    return {
        "effective_rank": rank,
        "parameters": len(x),
        "condition_number": condition,
        "singular_values": s.tolist(),
    }


def fit_model(dof, train, pivot):

    if dof == 0:
        return np.array([]), {
            "success": True,
            "boundary_hit": False,
        }

    limits = np.array(
        [ROT_LIMIT] * 3 +
        [TRANS_LIMIT] * (dof - 3)
    )

    result = least_squares(
        residuals,
        np.zeros(dof),
        args=(train, pivot),
        bounds=(-limits, limits),
        loss="soft_l1",
        f_scale=1.0,
        x_scale=limits,
        max_nfev=2000,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )

    info = {
        "success": bool(result.success),
        "cost": float(result.cost),
        "iterations": int(result.nfev),
        "boundary_hit": bool(
            np.any(np.abs(result.x) >= 0.98 * limits)
        ),
    }

    info.update(
        observability(result.x, train, pivot)
    )

    return result.x, info


def run_camera(camera, matches):

    pivot = PIVOTS[camera]
    pairs = make_pairs(camera, matches)

    train = [
        p for p in pairs if p["pose"] != "D"
    ]

    test = [
        p for p in pairs if p["pose"] == "D"
    ]

    output = {}

    for name, dof in MODELS.items():

        x, info = fit_model(dof, train, pivot)

        R, delta = unpack(x)

        rpy = Rotation.from_matrix(R).as_euler(
            "xyz", degrees=True
        )

        output[name] = {
            "correction_rpy_deg": rpy.tolist(),
            "translation_delta_mm": (
                delta * 1000
            ).tolist(),
            "candidate_position_m": (
                pivot + delta
            ).tolist(),
            "rotation_matrix": R.tolist(),
            "optimizer": info,
            "training": evaluate(x, train, pivot),
            "validation_D": evaluate(x, test, pivot),
        }

    return output


def print_results(camera, results):

    print("\n" + "=" * 70)
    print(camera.upper())
    print("=" * 70)

    for name, result in results.items():

        tr = result["training"]
        va = result["validation_D"]
        opt = result["optimizer"]

        print(f"\n--- {name} ---")

        print(
            "RPY correction (deg):",
            np.round(result["correction_rpy_deg"], 4)
        )

        print(
            "XYZ correction (mm):",
            np.round(result["translation_delta_mm"], 3)
        )

        print(
            f"TRAIN: {tr['spatial_rms_mm']:.3f} mm"
            f" | {tr['angular_rms_deg']:.3f} deg"
        )

        print(
            f"VALIDATION D: "
            f"{va['spatial_rms_mm']:.3f} mm"
            f" | {va['angular_rms_deg']:.3f} deg"
        )

        print("Optimizer success:", opt["success"])
        print("Boundary hit:", opt["boundary_hit"])

        if "effective_rank" in opt:

            print(
                "Effective rank:",
                opt["effective_rank"],
                "/",
                opt["parameters"]
            )

            print(
                "Condition number:",
                opt["condition_number"]
            )

        print("Training details:")

        for row in tr["details"]:
            print(
                f"  {row['pose']} "
                f"L{row['lidar_plane']}/"
                f"C{row['camera_plane']}: "
                f"{row['center_distance_mm']:+.2f} mm, "
                f"{row['angle_deg']:.3f} deg"
            )

        print("Validation details:")

        for row in va["details"]:
            print(
                f"  {row['pose']} "
                f"L{row['lidar_plane']}/"
                f"C{row['camera_plane']}: "
                f"{row['center_distance_mm']:+.2f} mm, "
                f"{row['angle_deg']:.3f} deg"
            )


print("=" * 70)
print("MEDROBOTS - EXTRINSIC OPTIMIZATION V4.8.3")
print("OFFLINE SIMULATION ONLY")
print("=" * 70)

results = {}

for camera in ("camera_1", "camera_2"):

    results[camera] = run_camera(
        camera, MATCHES[camera]
    )

    print_results(camera, results[camera])


# Sensibilidade a correspondencias ambiguas da camera 2.
# Nao selecionar automaticamente a melhor alternativa.

print("\n===== CAMERA 2 MATCH SENSITIVITY =====")

alternative = [
    ("C", 8, 1) if p == "C" else (p, l, c)
    for p, l, c in MATCHES["camera_2"]
]

sensitivity = run_camera("camera_2", alternative)

for name, result in sensitivity.items():

    print(
        name,
        "TRAIN:",
        round(result["training"]["spatial_rms_mm"], 3),
        "mm | VALIDATION:",
        round(
            result["validation_D"]["spatial_rms_mm"], 3
        ),
        "mm"
    )

results["camera_2_alternative_C"] = sensitivity


print("\n===== PHYSICAL GEOMETRY =====")

for name in MODELS:

    p1 = np.array(
        results["camera_1"][name]["candidate_position_m"]
    )

    p2 = np.array(
        results["camera_2"][name]["candidate_position_m"]
    )

    separation = np.linalg.norm(p1 - p2) * 1000

    print(
        name,
        "Camera separation:",
        round(separation, 3),
        "mm"
    )


out = DATA / "optimization_v4_8_3.json"

with out.open("w") as f:
    json.dump(results, f, indent=2, allow_nan=False)

print("\n===== COMPLETE =====")
print("Results:", out)
print("No TF, driver or calibration changes applied.")

