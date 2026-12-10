#!/usr/bin/env python3

import json
import time
from pathlib import Path
from datetime import datetime
import requests

HOST = "http://192.168.1.156"

OUT = (
    Path.home()
    / "sensor_fusion_ws"
    / "logs"
    / f"reeman_inspection_{datetime.now():%Y%m%d_%H%M%S}"
)

OUT.mkdir(parents=True, exist_ok=True)

ENDPOINTS = [
    "current_version",
    "hostname",
    "current_map",
    "map",
    "history_map",
    "pose",
    "position",
    "global_plan",
    "navi_routes",
    "path_model",
    "restrict_layer",
    "special_polygon",
    "get_mode",
    "speed",
    "imu",
    "laser",
    "laser2",
    "3d_data",
    "base_encode",
    "nav_status",
    "system_info",
]

results = {}


def describe(value, depth=0):
    if depth > 3:
        return type(value).__name__

    if isinstance(value, dict):
        return {
            k: describe(v, depth + 1)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return {
            "type": "list",
            "length": len(value),
            "sample": [
                describe(v, depth + 1)
                for v in value[:3]
            ],
        }

    if isinstance(value, str) and len(value) > 200:
        return {
            "type": "string",
            "length": len(value),
            "preview": value[:100],
        }

    return value


with requests.Session() as session:

    print("=" * 60)
    print("MEDROBOTS - REEMAN API INSPECTION")
    print("Host:", HOST)
    print("=" * 60)

    for endpoint in ENDPOINTS:

        print(f"\n===== {endpoint.upper()} =====")

        try:
            start = time.monotonic()

            response = session.get(
                f"{HOST}/reeman/{endpoint}",
                timeout=(3, 10),
            )

            elapsed = (
                time.monotonic() - start
            ) * 1000

            print("HTTP:", response.status_code)
            print("Latency:", round(elapsed, 2), "ms")
            print("Bytes:", len(response.content))

            response.raise_for_status()

            data = response.json()

            (OUT / f"{endpoint}.json").write_text(
                json.dumps(
                    data,
                    indent=2,
                    ensure_ascii=False
                ),
                encoding="utf-8",
            )

            summary = describe(data)

            print(
                json.dumps(
                    summary,
                    indent=2,
                    ensure_ascii=False
                )
            )

            results[endpoint] = {
                "status": response.status_code,
                "latency_ms": round(elapsed, 2),
                "bytes": len(response.content),
                "structure": summary,
            }

        except Exception as exc:

            print("ERROR:", str(exc))

            results[endpoint] = {
                "error": str(exc)
            }

    # Exportar o mapa original, sem alterar a navegação.

    print("\n===== MAP EXPORT =====")

    try:
        current_map = json.loads(
            (OUT / "current_map.json").read_text()
        )

        map_name = current_map["name"]

        if not isinstance(map_name, str) or not map_name:
            raise ValueError("Invalid map name")

        response = session.post(
            f"{HOST}/download/export_map",
            json={"name": map_name},
            timeout=(3, 30),
        )

        response.raise_for_status()

        export_path = OUT / "reeman_map_export.bin"
        export_path.write_bytes(response.content)

        results["map_export"] = {
            "map_name": map_name,
            "status": response.status_code,
            "content_type": response.headers.get(
                "Content-Type"
            ),
            "content_disposition": response.headers.get(
                "Content-Disposition"
            ),
            "size": len(response.content),
            "signature": response.content[:32].hex(),
        }

        print(
            json.dumps(
                results["map_export"],
                indent=2
            )
        )

    except Exception as exc:
        print("EXPORT ERROR:", str(exc))
        results["map_export"] = {
            "error": str(exc)
        }

report = OUT / "inspection_summary.json"

report.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n" + "=" * 60)
print("INSPECTION FINISHED")
print("Output:", OUT)
print("Report:", report)
print("=" * 60)
