#!/usr/bin/env python3

import os
import sys
import time
import json
import signal
import shutil
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

WS = Path.home() / "sensor_fusion_ws"
DISK = Path("/mnt/external")
UUID = "B09E6DC89E6D87A4"

ROOT = DISK / "MedRobots"
ACTIVE = ROOT / "recording_in_progress"
FINAL = ROOT / "ROS2_Bags"
LOCAL = WS / "recordings"

RESERVE = 20 * 1024**3

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"

def run(args, **kwargs):
    return subprocess.run(args, **kwargs)

def output(args):
    return subprocess.check_output(
        args, text=True, timeout=30
    ).strip()

def clear():
    os.system("clear")

# MEDROBOTS_TTY_FIX_V1_0_1
def terminal_input(prompt=""):
    with open("/dev/tty", "r") as tty:
        print(prompt, end="", flush=True)
        line = tty.readline()

        if not line:
            raise EOFError("SSH terminal disconnected")

        return line.rstrip("\r\n")


def pause():
    terminal_input("\nPress ENTER to continue...")

def disk_ok():
    if not os.path.ismount(DISK):
        return False

    try:
        source = output([
            "findmnt", "-n", "-o", "SOURCE",
            "--mountpoint", str(DISK)
        ])

        expected = Path(
            "/dev/disk/by-uuid"
        ) / UUID

        return (
            expected.exists()
            and Path(source).resolve() == expected.resolve()
            and os.access(DISK, os.W_OK)
        )

    except Exception:
        return False

def require_disk():
    if not disk_ok():
        raise RuntimeError(
            "External disk missing or incorrect. "
            "Recording blocked."
        )

    for path in (ACTIVE, FINAL):
        path.mkdir(parents=True, exist_ok=True)

def gib(value):
    return value / 1024**3

def size_bytes(path):
    return sum(
        p.stat().st_size
        for p in path.rglob("*")
        if p.is_file()
    )

def stop_process(process, timeout=90):
    if process is None:
        return

    if process.poll() is not None:
        return

    os.killpg(process.pid, signal.SIGINT)

    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=20)

def topic_list():
    return output([
        "ros2", "topic", "list"
    ]).splitlines()

def required_topics():
    topics = [
        "/ouster/points",
        "/ouster/imu",
        "/tf",
        "/tf_static",
        "/reeman/pose",
        "/fusion/points"
    ]

    for cam in (1, 2):
        prefix = f"/camera_{cam}/camera_{cam}"

        topics.extend([
            prefix + "/color/image_raw",
            prefix + "/depth/image_rect_raw",
            prefix + "/color/camera_info",
            prefix + "/depth/camera_info"
        ])

    return set(topics)

def start_sensors():
    existing = run(
        ["pgrep", "-x", "fusion_node"],
        stdout=subprocess.DEVNULL
    )

    if existing.returncode == 0:
        print("Existing sensor system detected.")
        return None

    print("Starting robot sensors...")

    log = WS / "logs" / "manager_start.log"
    log.parent.mkdir(exist_ok=True)

    with log.open("a") as stream:
        return subprocess.Popen(
            ["bash", str(WS / "scripts/start_robot.sh")],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=WS
        )

def wait_sensors(process):
    deadline = time.monotonic() + 120

    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            raise RuntimeError("Sensor startup failed.")

        try:
            available = set(topic_list())
            missing = required_topics() - available

            if not missing:
                return sorted(available)

            print(
                f"Waiting for {len(missing)} topics...",
                flush=True
            )

        except subprocess.SubprocessError:
            pass

        time.sleep(3)

    raise RuntimeError("Required topics unavailable.")

def select_topics(available, full=False):
    selected = []

    for topic in available:
        if topic.startswith("/camera_"):
            if not full and topic.endswith("/points"):
                continue

            selected.append(topic)

        elif topic.startswith(("/ouster/", "/reeman/")):
            selected.append(topic)

        elif topic in (
            "/tf",
            "/tf_static",
            "/fusion/points",
            "/fusion/visualization"
        ):
            selected.append(topic)

    return sorted(set(selected))

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024**2), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def checksum_manifest(folder):
    lines = []

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            print(f"Checking: {path.name}", flush=True)

            lines.append(
                f"{sha256(path)}  "
                f"{path.relative_to(folder)}"
            )

    (folder / "checksums.sha256").write_text(
        "\n".join(lines) + "\n"
    )

def finalize_bag(folder):
    require_disk()

    metadata = folder / "metadata.yaml"

    if not metadata.is_file():
        raise RuntimeError(
            "Bag metadata missing. "
            "Session preserved for recovery."
        )

    info = output([
        "ros2", "bag", "info", str(folder)
    ])

    (folder / "bag_info.txt").write_text(info)

    print(info)

    print("\nGenerating SHA-256 checksums...")
    checksum_manifest(folder)

    require_disk()

    destination = FINAL / folder.name

    if destination.exists():
        raise RuntimeError("Destination already exists.")

    folder.rename(destination)

    print(f"\n{GREEN}Recording finalized.{RESET}")
    print(f"Location: {destination}")

def record():
    require_disk()

    if shutil.disk_usage(DISK).free < RESERVE + 5 * 1024**3:
        raise RuntimeError("Insufficient recording space.")

    clear()

    print("MEDROBOTS - RECORDING PROFILE\n")
    print("[1] Research - RGB, Depth, LiDAR, Fusion")
    print("[2] Full - Include camera pointclouds")
    print("[0] Back")

    choice = terminal_input("\nProfile: ").strip()

    if choice not in ("1", "2"):
        return

    full = choice == "2"

    if full:
        print(
            f"{YELLOW}WARNING: HDD speed may be "
            f"insufficient for Full Recording.{RESET}"
        )

        if terminal_input("Continue experimental test? [y/N]: ").lower() != "y":
            return

    sensors = None
    recorder = None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"Robot_{stamp}"
    folder = ACTIVE / name

    duration = terminal_input(
        "Duration in seconds [60, 0=unlimited]: "
    ).strip() or "60"

    duration = int(duration)

    if duration < 0:
        raise ValueError("Invalid duration.")

    try:
        sensors = start_sensors()
        available = wait_sensors(sensors)
        topics = select_topics(available, full)

        require_disk()

        print("\nSelected topics:")

        for topic in topics:
            print("  " + topic)

        print(f"\nTotal: {len(topics)} topics")

        if terminal_input("Start recording? [Y/n]: ").lower() == "n":
            return

        config = WS / "scripts" / "recorder_mcap.yaml"

        config.write_text(
            "compression: Zstd\n"
            "compressionLevel: Fast\n"
        )

        qos = WS / "scripts" / "recorder_qos.yaml"

        qos.write_text(
            "/tf_static:\n"
            "  reliability: reliable\n"
            "  durability: transient_local\n"
            "  history: keep_last\n"
            "  depth: 100\n"
            "/reeman/map:\n"
            "  reliability: reliable\n"
            "  durability: transient_local\n"
            "  history: keep_last\n"
            "  depth: 1\n"
        )

        cmd = [
            "ros2", "bag", "record",
            "-s", "mcap",
            "-o", str(folder),
            "--max-bag-size", "4294967296",
            "--max-cache-size", "536870912",
            "--storage-config-file", str(config),
            "--qos-profile-overrides-path", str(qos),
            "--topics", *topics
        ]

        log = WS / "logs" / f"{name}_recorder.log"

        with log.open("w") as stream:
            recorder = subprocess.Popen(
                cmd,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True
            )

        started = time.monotonic()
        previous_size = 0
        previous_time = started

        try:
            while recorder.poll() is None:
                if not disk_ok():
                    print("External disk disconnected!")
                    break

                now = time.monotonic()
                elapsed = now - started

                free = shutil.disk_usage(DISK).free
                total = shutil.disk_usage(DISK).total

                current_size = size_bytes(folder)

                rate = max(
                    0, current_size - previous_size
                ) / max(0.01, now - previous_time)

                clear()

                print(
                    f"{RED}MEDROBOTS - RECORDING{RESET}"
                )

                print("=" * 65)
                print(f"Session: {name}")
                print(f"Profile: {'FULL' if full else 'RESEARCH'}")
                print(f"Elapsed: {int(elapsed)} seconds")
                print(f"Bag size: {gib(current_size):.2f} GiB")
                print(f"Write rate: {rate/1e6:.2f} MB/s")
                print(f"Disk free: {gib(free):.2f} GiB")

                if rate > 0:
                    remaining = max(0, free - RESERVE) / rate
                    print(
                        f"Estimated remaining: "
                        f"{remaining/3600:.2f} hours"
                    )

                if free / total < 0.20:
                    print(
                        f"{YELLOW}WARNING: "
                        f"Less than 20% free space.{RESET}"
                    )

                print("\nSelected recording topics:")

                for topic in topics:
                    print(f"  {topic}")

                print(f"\nTotal: {len(topics)}")
                print(f"Recorder log: {log}")
                print("\nCtrl+C to finish recording.")

                if free < RESERVE:
                    print("Safety storage limit reached.")
                    break

                if duration and elapsed >= duration:
                    print("Recording duration completed.")
                    break

                previous_size = current_size
                previous_time = now

                time.sleep(2)

        except KeyboardInterrupt:
            print("\nFinishing recording...")

        finally:
            stop_process(recorder)

        if recorder.returncode not in (0, -signal.SIGINT):
            raise RuntimeError(
                f"Recorder failed: {recorder.returncode}. "
                f"Check {log}"
            )

        require_disk()

        if not folder.exists():
            raise RuntimeError("Recording directory missing.")

        (folder / "topics.txt").write_text(
            "\n".join(topics) + "\n"
        )

        calibration = (
            WS / "src/sensor_fusion/config/calibration.yaml"
        )

        if calibration.exists():
            shutil.copy2(
                calibration,
                folder / "calibration.yaml"
            )

        report = {
            "session": name,
            "profile": "full" if full else "research",
            "elapsed_seconds": time.monotonic() - started,
            "selected_topics": topics,
            "bag_bytes": size_bytes(folder),
            "disk_uuid": UUID
        }

        (folder / "session_report.json").write_text(
            json.dumps(report, indent=2)
        )

        finalize_bag(folder)

    finally:
        stop_process(recorder)
        stop_process(sensors)

def transfer():
    require_disk()

    LOCAL.mkdir(exist_ok=True)

    bags = sorted(
        p for p in LOCAL.iterdir()
        if p.is_dir()
        and (p / "metadata.yaml").is_file()
    )

    clear()
    print("MEDROBOTS - TRANSFER ROS BAGS\n")

    if not bags:
        print("No finalized local recordings found.")
        print(f"Local folder: {LOCAL}")
        return

    for index, bag in enumerate(bags, 1):
        print(
            f"[{index}] {bag.name} "
            f"({gib(size_bytes(bag)):.2f} GiB)"
        )

    print("[A] Transfer all")
    print("[0] Back")

    choice = terminal_input("\nSelect: ").strip().lower()

    if choice == "0":
        return

    if choice == "a":
        selected = bags
    else:
        index = int(choice) - 1

        if not 0 <= index < len(bags):
            raise ValueError("Invalid selection.")

        selected = [bags[index]]

    for bag in selected:
        require_disk()

        if shutil.disk_usage(DISK).free < size_bytes(bag) + RESERVE:
            print("Insufficient external disk space.")
            break

        destination = FINAL / bag.name
        temporary = ACTIVE / f"{bag.name}.transfer"

        if destination.exists():
            print(f"Already exists: {destination}")
            continue

        temporary.mkdir(exist_ok=True)

        run([
            "rsync", "-rt",
            "--partial",
            "--info=progress2",
            str(bag) + "/",
            str(temporary) + "/"
        ], check=True)

        require_disk()

        print("Verifying copied files...")

        for source in bag.rglob("*"):
            if source.is_file():
                target = temporary / source.relative_to(bag)

                if not target.is_file():
                    raise RuntimeError("Missing copied file.")

                if sha256(source) != sha256(target):
                    raise RuntimeError("Checksum mismatch.")

        require_disk()
        temporary.rename(destination)

        print(f"{GREEN}Transfer verified.{RESET}")
        print(f"Destination: {destination}")
        print("Local original preserved.")

def visualization():
    sensors = None

    try:
        sensors = start_sensors()
        available = wait_sensors(sensors)

        clear()

        print("MEDROBOTS - LIVE VISUALIZATION")
        print("=" * 65)

        print(f"\n{GREEN}Robot sensors online.{RESET}")
        print("Recording: DISABLED")
        print("\nJetson network addresses:")

        run(["hostname", "-I"])

        print("\nAvailable topics:")

        for topic in available:
            print("  " + topic)

        print("\nRecommended RViz settings:")
        print("Fixed Frame: reeman_map")
        print("PointCloud2: /fusion/visualization")
        print("Reliability: Best Effort")
        print("Durability: Volatile")
        print("Map: /reeman/map")

        print("\nCtrl+C to return to menu.")

        while True:
            if sensors and sensors.poll() is not None:
                raise RuntimeError("Sensor process stopped.")

            time.sleep(2)

    except KeyboardInterrupt:
        pass

    finally:
        stop_process(sensors)

def menu():
    while True:
        clear()

        print(
            f"{GREEN}"
            "==========================================\n"
            " MEDROBOTS SENSOR MANAGER V1.0\n"
            " Jetson AGX Orin | ROS 2 Jazzy\n"
            "=========================================="
            f"{RESET}"
        )

        if disk_ok():
            usage = shutil.disk_usage(DISK)

            print(f"{GREEN}External disk: CONNECTED{RESET}")
            print(f"Available: {gib(usage.free):.2f} GiB")
        else:
            print(f"{RED}External disk: NOT AVAILABLE{RESET}")

        print("\n[1] Record robot sensors")
        print("[2] Transfer ROS 2 Bags")
        print("[3] Live remote visualization")
        print("[4] Exit")

        try:
            choice = terminal_input("\nSelect option: ").strip()

            if choice == "1":
                record()
            elif choice == "2":
                transfer()
            elif choice == "3":
                visualization()
            elif choice == "4":
                return
            else:
                continue

        except KeyboardInterrupt:
            print("\nOperation interrupted.")

        except Exception as error:
            print(f"\n{RED}ERROR: {error}{RESET}")

        pause()

if __name__ == "__main__":
    menu()

