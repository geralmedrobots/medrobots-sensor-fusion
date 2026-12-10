from pathlib import Path
import numpy as np

root = Path.home() / "sensor_fusion_ws"

dataset = root / "calibration_data/20261210_015255"

output = root / "calibration_data/voxel_benchmark"

output.mkdir(parents=True, exist_ok=True)

clouds = []

sensors = [
    ("ouster",   (255, 170, 0), 30.0),
    ("camera_1", (0, 130, 255), 5.0),
    ("camera_2", (0, 255, 80), 5.0),
]

for sensor, color, max_range in sensors:

    files = sorted(
        p for p in dataset.rglob("*.npz")
        if sensor in str(p.relative_to(dataset))
    )

    if not files:
        raise RuntimeError(
            f"No dataset files for {sensor}"
        )

    with np.load(files[0]) as data:

        raw = data["raw"]
        xyz = data["transformed"]

        distance = np.linalg.norm(raw, axis=1)

        valid = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(distance)
            & (distance >= 0.25)
            & (distance <= max_range)
        )

        xyz = xyz[valid]

        points = np.empty(
            (len(xyz), 6),
            dtype=np.float32
        )

        points[:, :3] = xyz
        points[:, 3:] = color

        clouds.append(points)

        print(
            f"{sensor}: {len(points):,} points"
        )

combined = np.concatenate(clouds)

combined.tofile(output / "points.bin")

print(f"TOTAL: {len(combined):,} points")
print(f"OUTPUT: {output / 'points.bin'}")
