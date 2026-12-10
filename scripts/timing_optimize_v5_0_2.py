#!/usr/bin/env python3

import json
import numpy as np

from pathlib import Path
from itertools import product

ROOT = Path("calibration_data")

datasets = sorted(
    ROOT.glob("timing_v5_*"),
    key=lambda p: p.stat().st_mtime
)

if not datasets:
    raise SystemExit("No timing datasets found.")

DATA = datasets[-1]

raw = json.loads(
    (DATA / "raw_timestamps.json").read_text()
)

print("=" * 65)
print("MEDROBOTS - TIMING OPTIMIZATION V5.0.2")
print("OFFLINE SIMULATION")
print("=" * 65)
print("Dataset:", DATA)

streams = {}

for name in ["ouster", "camera_1", "camera_2"]:

    records = sorted(
        raw[name],
        key=lambda r: r["stamp_ns"]
    )

    streams[name] = {
        "stamp": np.array(
            [r["stamp_ns"] for r in records],
            dtype=np.int64
        ),
        "arrival": np.array(
            [r["arrival_ns"] for r in records],
            dtype=np.int64
        )
    }

L = streams["ouster"]
C1 = streams["camera_1"]
C2 = streams["camera_2"]

start = max(
    x["stamp"][0] for x in streams.values()
)

end = min(
    x["stamp"][-1] for x in streams.values()
)

lidar_indices = np.where(
    (L["stamp"] >= start) &
    (L["stamp"] <= end)
)[0]

print("LiDAR frames:", len(lidar_indices))


def candidates(stream, target, limit):

    stamps = stream["stamp"]

    lo = np.searchsorted(
        stamps,
        target - limit,
        side="left"
    )

    hi = np.searchsorted(
        stamps,
        target + limit,
        side="right"
    )

    return range(lo, hi)


def simulate(mode, tolerance, wait_ms=0):

    limit = int(tolerance * 1e6)
    wait_ns = int(wait_ms * 1e6)

    used1 = set()
    used2 = set()

    spreads = []
    waits = []

    for k in lidar_indices:

        t = int(L["stamp"][k])
        arrival = int(L["arrival"][k])

        a = list(candidates(C1, t, limit))
        b = list(candidates(C2, t, limit))

        if not a or not b:
            continue

        if mode == "nearest":

            a = [min(
                a,
                key=lambda i:
                abs(int(C1["stamp"][i])-t)
            )]

            b = [min(
                b,
                key=lambda j:
                abs(int(C2["stamp"][j])-t)
            )]

        best = None

        for i, j in product(a, b):

            if i in used1 or j in used2:
                continue

            t1 = int(C1["stamp"][i])
            t2 = int(C2["stamp"][j])

            spread = (
                max(t, t1, t2)
                - min(t, t1, t2)
            )

            if spread > limit:
                continue

            ready = max(
                arrival,
                int(C1["arrival"][i]),
                int(C2["arrival"][j])
            )

            delay = ready - arrival

            if mode == "causal":

                if delay > wait_ns:
                    continue

            score = (
                spread,
                abs(t1-t) + abs(t2-t),
                delay
            )

            if best is None or score < best[0]:

                best = (
                    score,
                    i,
                    j,
                    spread,
                    delay
                )

        if best is None:
            continue

        _, i, j, spread, delay = best

        used1.add(i)
        used2.add(j)

        spreads.append(spread / 1e6)
        waits.append(delay / 1e6)

    matched = len(spreads)

    return {
        "mode": mode,
        "tolerance_ms": tolerance,
        "wait_budget_ms": wait_ms,
        "matched": matched,
        "total": len(lidar_indices),
        "match_percent":
            100 * matched / len(lidar_indices),
        "spread_mean_ms":
            float(np.mean(spreads))
            if matched else None,
        "spread_p95_ms":
            float(np.percentile(spreads, 95))
            if matched else None,
        "wait_mean_ms":
            float(np.mean(waits))
            if matched else None,
        "wait_p95_ms":
            float(np.percentile(waits, 95))
            if matched else None,
    }


results = []

print("\n===== ALGORITHM COMPARISON =====")

for tolerance in [20, 30, 40, 50, 60, 80, 100]:

    print(f"\nTolerance: {tolerance} ms")

    for mode in ["nearest", "joint"]:

        r = simulate(mode, tolerance)

        results.append(r)

        print(
            f"{mode:10s} | "
            f"Match: {r['match_percent']:6.2f}% | "
            f"Frames: {r['matched']}"
        )


print("\n===== CAUSAL SYNCHRONIZATION =====")

for tolerance in [30, 40, 50, 60, 80]:

    for wait in [0, 5, 10, 20, 40, 80]:

        r = simulate(
            "causal",
            tolerance,
            wait
        )

        results.append(r)

        p95 = r["spread_p95_ms"]

        p95_text = (
            f"{p95:.2f}"
            if p95 is not None else "N/A"
        )

        print(
            f"Tolerance={tolerance:3d} ms | "
            f"Wait={wait:3d} ms | "
            f"Match={r['match_percent']:6.2f}% | "
            f"Spread P95={p95_text} ms"
        )


print("\n===== BEST CAUSAL CONFIGURATIONS =====")

causal = [
    r for r in results
    if r["mode"] == "causal"
    and r["matched"] > 0
]

causal.sort(
    key=lambda r: (
        -r["match_percent"],
        r["spread_p95_ms"],
        r["wait_budget_ms"]
    )
)

for r in causal[:10]:

    print(json.dumps(r))


output = DATA / "optimization_v5_0_2.json"

output.write_text(
    json.dumps(results, indent=2)
)

print("\n===== COMPLETE =====")
print("Results:", output)
print("No robot configuration modified.")

