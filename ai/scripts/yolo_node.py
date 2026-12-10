#!/usr/bin/env python3

import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

from cuda.bindings import runtime as cuda

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from cv_bridge import CvBridge
from sensor_msgs.msg import Image


CLASSES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,"
    "truck,boat,traffic light,fire hydrant,stop sign,"
    "parking meter,bench,bird,cat,dog,horse,sheep,cow,"
    "elephant,bear,zebra,giraffe,backpack,umbrella,"
    "handbag,tie,suitcase,frisbee,skis,snowboard,"
    "sports ball,kite,baseball bat,baseball glove,"
    "skateboard,surfboard,tennis racket,bottle,"
    "wine glass,cup,fork,knife,spoon,bowl,banana,"
    "apple,sandwich,orange,broccoli,carrot,hot dog,"
    "pizza,donut,cake,chair,couch,potted plant,bed,"
    "dining table,toilet,tv,laptop,mouse,remote,"
    "keyboard,cell phone,microwave,oven,toaster,"
    "sink,refrigerator,book,clock,vase,scissors,"
    "teddy bear,hair drier,toothbrush"
).split(",")


def cuda_check(result):
    error = result[0]

    if int(error) != 0:
        raise RuntimeError(f"CUDA error: {error}")

    if len(result) == 2:
        return result[1]

    return result[1:]


class TensorRTYOLO:

    def __init__(self, path):

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        self.engine = self.runtime.deserialize_cuda_engine(
            Path(path).read_bytes()
        )

        if self.engine is None:
            raise RuntimeError("Cannot load TensorRT engine")

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Cannot create execution context")

        self.stream = cuda_check(cuda.cudaStreamCreate())
        self.buffers = {}

        for i in range(self.engine.num_io_tensors):

            name = self.engine.get_tensor_name(i)

            shape = tuple(
                self.context.get_tensor_shape(name)
            )

            dtype = trt.nptype(
                self.engine.get_tensor_dtype(name)
            )

            if any(d < 0 for d in shape):
                raise RuntimeError(
                    f"Unexpected dynamic shape: {shape}"
                )

            host = np.empty(shape, dtype=dtype)

            device = cuda_check(
                cuda.cudaMalloc(host.nbytes)
            )

            self.buffers[name] = (host, device)

            if not self.context.set_tensor_address(
                name, int(device)
            ):
                raise RuntimeError(
                    f"Cannot bind tensor {name}"
                )

            mode = self.engine.get_tensor_mode(name)

            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

            print(
                f"Tensor: {name} | "
                f"Shape: {shape} | "
                f"Dtype: {dtype}",
                flush=True
            )

        input_shape = self.buffers[
            self.input_name
        ][0].shape

        output_shape = self.buffers[
            self.output_name
        ][0].shape

        if input_shape != (1, 3, 640, 640):
            raise RuntimeError(
                f"Unexpected input: {input_shape}"
            )

        if output_shape != (1, 300, 6):
            raise RuntimeError(
                f"Unexpected output: {output_shape}"
            )

    def infer(self, tensor):

        host_input, device_input = self.buffers[
            self.input_name
        ]

        host_output, device_output = self.buffers[
            self.output_name
        ]

        np.copyto(host_input, tensor)

        cuda_check(
            cuda.cudaMemcpyAsync(
                device_input,
                host_input.ctypes.data,
                host_input.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream
            )
        )

        if not self.context.execute_async_v3(
            int(self.stream)
        ):
            raise RuntimeError("TensorRT inference failed")

        cuda_check(
            cuda.cudaMemcpyAsync(
                host_output.ctypes.data,
                device_output,
                host_output.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream
            )
        )

        cuda_check(
            cuda.cudaStreamSynchronize(self.stream)
        )

        return host_output.copy()

    def close(self):

        cuda_check(
            cuda.cudaStreamSynchronize(self.stream)
        )

        for _, device in self.buffers.values():
            cuda_check(cuda.cudaFree(device))

        cuda_check(cuda.cudaStreamDestroy(self.stream))


def preprocess(image):

    h, w = image.shape[:2]

    ratio = min(640 / w, 640 / h)

    nw = round(w * ratio)
    nh = round(h * ratio)

    resized = cv2.resize(image, (nw, nh))

    left = (640 - nw) // 2
    top = (640 - nh) // 2

    canvas = np.full(
        (640, 640, 3),
        114,
        dtype=np.uint8
    )

    canvas[
        top:top + nh,
        left:left + nw
    ] = resized

    rgb = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    tensor = rgb.transpose(2, 0, 1)
    tensor = tensor[None].astype(np.float32)
    tensor /= 255.0

    return np.ascontiguousarray(tensor), ratio, left, top


class YOLONode(Node):

    def __init__(self):

        super().__init__("yolo_detector")

        self.bridge = CvBridge()

        self.declare_parameter(
            "confidence", 0.45
        )

        self.declare_parameter(
            "engine",
            str(
                Path.home() /
                "sensor_fusion_ws/ai/models/yolo26s.engine"
            )
        )

        self.conf = self.get_parameter(
            "confidence"
        ).value

        self.model = TensorRTYOLO(
            self.get_parameter("engine").value
        )

        self.latest = {1: None, 2: None}
        self.frames = {1: 0, 2: 0}
        self.latencies = {1: [], 2: []}
        self.next_camera = 1

        self.pubs = {}
        self.subs = []

        for camera in (1, 2):

            topic = (
                f"/camera_{camera}/camera_{camera}"
                "/color/image_raw"
            )

            self.subs.append(
                self.create_subscription(
                    Image,
                    topic,
                    lambda msg, c=camera: self.receive(msg, c),
                    qos_profile_sensor_data
                )
            )

            self.pubs[camera] = self.create_publisher(
                Image,
                f"/yolo/camera_{camera}/image",
                qos_profile_sensor_data
            )

            self.get_logger().info(
                f"Subscribed: {topic}"
            )

        self.last_report = time.monotonic()

        self.timer = self.create_timer(
            0.005, self.process
        )

        self.stats_timer = self.create_timer(
            5.0, self.report
        )

        self.get_logger().info(
            "YOLO26s TensorRT node ready"
        )

    def receive(self, msg, camera):

        # Keep only the most recent image.
        self.latest[camera] = msg

    def process(self):

        camera = self.next_camera

        if self.latest[camera] is None:
            camera = 3 - camera

        msg = self.latest[camera]

        if msg is None:
            return

        self.latest[camera] = None
        self.next_camera = 3 - camera

        start = time.monotonic()

        try:

            image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="bgr8"
            )

            tensor, ratio, left, top = preprocess(image)

            output = self.model.infer(tensor)[0]

            h, w = image.shape[:2]

            for row in output:

                if not np.isfinite(row).all():
                    continue

                x1, y1, x2, y2, score, cls = row

                if score < self.conf:
                    continue

                cls = int(cls)

                if not 0 <= cls < len(CLASSES):
                    continue

                x1 = int(np.clip(
                    (x1-left)/ratio, 0, w-1
                ))

                x2 = int(np.clip(
                    (x2-left)/ratio, 0, w-1
                ))

                y1 = int(np.clip(
                    (y1-top)/ratio, 0, h-1
                ))

                y2 = int(np.clip(
                    (y2-top)/ratio, 0, h-1
                ))

                if x2 <= x1 or y2 <= y1:
                    continue

                label = (
                    f"{CLASSES[cls]} "
                    f"{score:.0%}"
                )

                color = (
                    (0, 255, 0) if cls == 0
                    else (0, 165, 255)
                )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(15, y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            out_msg = self.bridge.cv2_to_imgmsg(
                image,
                encoding="bgr8"
            )

            out_msg.header = msg.header

            self.pubs[camera].publish(out_msg)

            self.frames[camera] += 1

            latency = (
                time.monotonic()-start
            ) * 1000

            self.latencies[camera].append(latency)

        except Exception as e:
            self.get_logger().error(str(e))

    def report(self):

        now = time.monotonic()
        elapsed = now-self.last_report

        for camera in (1, 2):

            fps = self.frames[camera] / elapsed

            latency = (
                np.mean(self.latencies[camera])
                if self.latencies[camera]
                else 0
            )

            self.get_logger().info(
                f"Camera {camera}: "
                f"{fps:.1f} FPS | "
                f"Processing: {latency:.1f} ms"
            )

            self.frames[camera] = 0
            self.latencies[camera].clear()

        self.last_report = now


def main():

    rclpy.init()
    node = None

    try:

        node = YOLONode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        if node is not None:
            node.model.close()
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
