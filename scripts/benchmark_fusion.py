import time
import statistics
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

TOPICS = {
    "Ouster": "/ouster/points",
    "Camera 1": "/camera_1/camera_1/depth/color/points",
    "Camera 2": "/camera_2/camera_2/depth/color/points",
    "Fusion": "/fusion/points",
}

class Benchmark(Node):

    def __init__(self):
        super().__init__("fusion_benchmark")

        self.samples = {
            name: [] for name in TOPICS
        }

        self.subs = []

        for name, topic in TOPICS.items():

            sub = self.create_subscription(
                PointCloud2,
                topic,
                lambda msg, n=name: self.receive(n),
                qos_profile_sensor_data,
                raw=True
            )

            self.subs.append(sub)

    def receive(self, name):
        self.samples[name].append(
            time.monotonic()
        )

    def report(self):

        print("\n" + "=" * 65)
        print(" SENSOR FUSION BENCHMARK")
        print("=" * 65)

        for name, timestamps in self.samples.items():

            if len(timestamps) < 2:
                print(f"{name}: NO DATA")
                continue

            intervals = [
                (b - a) * 1000
                for a, b in zip(
                    timestamps,
                    timestamps[1:]
                )
            ]

            ordered = sorted(intervals)

            p95 = ordered[
                int(0.95 * (len(ordered) - 1))
            ]

            fps = (
                (len(timestamps) - 1) /
                (timestamps[-1] - timestamps[0])
            )

            print(f"\n{name}")
            print(f"  Frames: {len(timestamps)}")
            print(f"  FPS: {fps:.3f}")
            print(f"  Mean: {statistics.mean(intervals):.2f} ms")
            print(f"  P95: {p95:.2f} ms")
            print(f"  Max: {max(intervals):.2f} ms")
            print(f"  Jitter: {statistics.pstdev(intervals):.2f} ms")


rclpy.init()
node = Benchmark()

print("A aguardar discovery DDS...")

end = time.monotonic() + 5

while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)

for samples in node.samples.values():
    samples.clear()

print("Benchmark simultaneo: 30 segundos")

end = time.monotonic() + 30

try:
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
finally:
    node.report()
    node.destroy_node()
    rclpy.shutdown()
