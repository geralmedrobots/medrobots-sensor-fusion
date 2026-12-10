#!/usr/bin/env python3

import math
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time


class FloorCalibration(Node):

    def __init__(self):
        super().__init__('floor_calibration')

        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        self.results = []
        self.rng = np.random.default_rng(42)

        self.sub = self.create_subscription(
            PointCloud2,
            '/ouster/points',
            self.callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'Waiting for Ouster pointcloud...'
        )

    def callback(self, msg):

        try:
            tf = self.buffer.lookup_transform(
                'os_sensor',
                msg.header.frame_id,
                Time()
            )
        except Exception:
            return

        raw = point_cloud2.read_points(
            msg,
            field_names=('x', 'y', 'z'),
            skip_nans=True
        )

        points = np.column_stack([
            raw['x'], raw['y'], raw['z']
        ]).astype(np.float64)

        points = points[
            np.isfinite(points).all(axis=1)
        ]

        if len(points) < 500:
            return

        q = tf.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w

        R = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
        ])

        t = tf.transform.translation

        points = points @ R.T + np.array([
            t.x, t.y, t.z
        ])

        # Selecionar pontos candidatos ao chao.
        distance = np.linalg.norm(
            points[:, :2], axis=1
        )

        mask = (
            (distance > 0.6) &
            (distance < 4.0) &
            (points[:, 2] < -0.5) &
            (points[:, 2] > -1.6)
        )

        candidates = points[mask]

        if len(candidates) < 200:
            self.get_logger().warning(
                'Insufficient floor points'
            )
            return

        if len(candidates) > 4000:
            candidates = candidates[
                self.rng.choice(
                    len(candidates),
                    4000,
                    replace=False
                )
            ]

        best_mask = None
        best_count = 0

        # RANSAC
        for _ in range(150):

            a, b, c = candidates[
                self.rng.choice(
                    len(candidates),
                    3,
                    replace=False
                )
            ]

            normal = np.cross(b-a, c-a)
            norm = np.linalg.norm(normal)

            if norm < 1e-8:
                continue

            normal /= norm

            if normal[2] < 0:
                normal = -normal

            # Rejeitar paredes verticais.
            if normal[2] < 0.9:
                continue

            d = -np.dot(normal, a)

            residual = np.abs(
                candidates @ normal + d
            )

            inliers = residual < 0.025
            count = np.count_nonzero(inliers)

            if count > best_count:
                best_count = count
                best_mask = inliers

        if best_mask is None:
            return

        if best_count < max(
            150, 0.25 * len(candidates)
        ):
            return

        floor = candidates[best_mask]

        # Refinar plano por SVD.
        center = floor.mean(axis=0)

        _, singular, vh = np.linalg.svd(
            floor-center,
            full_matrices=False
        )

        if singular[1] < 0.1:
            return

        normal = vh[-1]

        if normal[2] < 0:
            normal = -normal

        d = -np.dot(normal, center)

        roll = math.atan2(
            normal[1], normal[2]
        )

        pitch = math.atan2(
            -normal[0],
            math.hypot(normal[1], normal[2])
        )

        rms = np.sqrt(np.mean(
            (floor @ normal + d)**2
        ))

        self.results.append([
            d,
            roll,
            pitch,
            rms
        ])

        print(
            f'Sample {len(self.results):02d} | '
            f'Height={d:.4f} m | '
            f'Roll={math.degrees(roll):.3f} deg | '
            f'Pitch={math.degrees(pitch):.3f} deg | '
            f'Inliers={best_count} | '
            f'RMS={rms:.4f} m',
            flush=True
        )

        if len(self.results) >= 20:

            result = np.median(
                np.array(self.results),
                axis=0
            )

            print('\n' + '='*50)
            print('OUSTER FLOOR CALIBRATION')
            print('='*50)
            print(f'Height: {result[0]:.4f} m')
            print(f'Roll:   {result[1]:.6f} rad')
            print(f'Pitch:  {result[2]:.6f} rad')
            print(f'Roll:   {math.degrees(result[1]):.3f} deg')
            print(f'Pitch:  {math.degrees(result[2]):.3f} deg')
            print(f'RMS:    {result[3]:.4f} m')
            print('='*50, flush=True)


def main():

    rclpy.init()
    node = FloorCalibration()

    try:
        while rclpy.ok() and len(node.results) < 20:
            rclpy.spin_once(node, timeout_sec=1.0)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
