"""RGB-D 相机驱动 + 标定(Readme §3.1)。

模式:
  mock — 固定分辨率合成帧,无硬件
  sim  — 由仿真/测试注入帧
  real — Intel RealSense D435i(pyrealsense2)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from common.logging import setup_logger
from .geometry import pixel_to_camera, rgbd_to_points

_log = setup_logger("rgbd_camera")


@dataclass
class CameraIntrinsics:
    """针孔内参。"""
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    width: int = 640
    height: int = 480
    depth_scale: float = 0.001  # uint16 mm → m

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


class RGBDCamera:
    """RealSense D435i 抽象(Oli 头部 + 胸部各 1 台,Readme §3.1)。"""

    def __init__(
        self,
        serial: str = "",
        mode: str = "mock",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        timeout_ms: int = 1000,
        mock_scene: str = "empty",
        name: str = "",
    ):
        self.serial = serial
        self.mode = mode
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.timeout_ms = int(timeout_ms)
        self.mock_scene = mock_scene
        self.name = name or serial or mode
        self._pipeline = None
        self._align = None
        self._pending: tuple | None = None
        self.last_timestamp_ns: int = 0
        self.stale_timeout_ns: int = int(2e9)  # 2 s 无新帧视为过期
        # D435 640x480 典型内参,无设备时也能反投影
        fx = 615.0 * self.width / 640.0
        fy = 615.0 * self.height / 480.0
        self._intrinsics = CameraIntrinsics(
            fx=fx,
            fy=fy,
            cx=self.width / 2.0,
            cy=self.height / 2.0,
            width=self.width,
            height=self.height,
            depth_scale=0.001,
        )
        if mode == "real":
            self._init_realsense()

    def _init_realsense(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError(
                "pyrealsense2 not installed; install with `pip install pyrealsense2` or set mode='mock'"
            ) from e
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(cfg)
        self._align = rs.align(rs.stream.color)
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        depth_sensor = profile.get_device().first_depth_sensor()
        scale = float(depth_sensor.get_depth_scale()) if depth_sensor else 0.001
        self._intrinsics = CameraIntrinsics(
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.ppx,
            cy=intr.ppy,
            width=intr.width,
            height=intr.height,
            depth_scale=scale,
        )
        _log.info(
            "RealSense started",
            extra={"serial": self.serial or "first", "fx": intr.fx, "fy": intr.fy},
        )

    def push_frame(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        timestamp_ns: int | None = None,
    ) -> None:
        """sim 模式注入一帧(测试 / Isaac 桥)。"""
        self._pending = (np.asarray(rgb), np.asarray(depth), int(timestamp_ns or time.time_ns()))

    def read(self) -> tuple:
        """同步读一帧 RGB + Depth。

        Returns:
            rgb: HxWx3 uint8 (BGR, 跟 OpenCV 一致)
            depth: HxW uint16(单位 mm)或 float 米
            timestamp_ns: int
        """
        if self.mode == "real":
            frame = self._read_realsense()
        elif self.mode == "sim":
            frame = self._read_sim()
        else:
            frame = self._read_mock()
        self.last_timestamp_ns = int(frame[2])
        return frame

    def _read_realsense(self) -> tuple:
        frames = self._pipeline.wait_for_frames(self.timeout_ms)
        if self._align is not None:
            frames = self._align.process(frames)
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("RealSense returned empty color or depth frame")
        rgb = np.asanyarray(color.get_data())
        d = np.asanyarray(depth.get_data())
        ts = int(frames.get_timestamp() * 1e6)
        return rgb, d, ts

    def _read_sim(self) -> tuple:
        if self._pending is None:
            return self._read_mock()
        frame = self._pending
        self._pending = None
        return frame

    def _read_mock(self) -> tuple:
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth = np.zeros((self.height, self.width), dtype=np.uint16)
        if self.mock_scene == "table":
            rgb = self._synthetic_table_rgb()
            depth = self._synthetic_table_depth()
        return rgb, depth, time.time_ns()

    def _synthetic_table_rgb(self) -> np.ndarray:
        """一张工作台 + 中央色块,便于无模型时联调。"""
        img = np.full((self.height, self.width, 3), 40, dtype=np.uint8)
        img[self.height // 2 :, :, :] = (90, 90, 110)
        y1, y2 = self.height // 3, self.height // 3 + self.height // 6
        x1, x2 = self.width // 2 - 40, self.width // 2 + 40
        img[y1:y2, x1:x2] = (40, 180, 220)
        return img

    def _synthetic_table_depth(self) -> np.ndarray:
        depth = np.full((self.height, self.width), 1800, dtype=np.uint16)
        y1, y2 = self.height // 3, self.height // 3 + self.height // 6
        x1, x2 = self.width // 2 - 40, self.width // 2 + 40
        depth[y1:y2, x1:x2] = 900
        return depth

    def is_stale(self, now_ns: int | None = None) -> bool:
        if self.last_timestamp_ns <= 0:
            return False
        now = int(now_ns if now_ns is not None else time.time_ns())
        return (now - self.last_timestamp_ns) > self.stale_timeout_ns

    def point_cloud(
        self,
        depth: np.ndarray,
        rgb: np.ndarray | None = None,
        stride: int = 4,
    ) -> np.ndarray:
        k = self._intrinsics
        return rgbd_to_points(
            depth, k.fx, k.fy, k.cx, k.cy, rgb=rgb,
            depth_scale=k.depth_scale, stride=stride,
        )

    def deproject(self, u: float, v: float, depth_raw: float) -> tuple[float, float, float]:
        """像素 + 原始深度 → 相机光学系米制 xyz。"""
        z = float(depth_raw)
        if z > 20:
            z *= self._intrinsics.depth_scale
        k = self._intrinsics
        return pixel_to_camera(u, v, z, k.fx, k.fy, k.cx, k.cy)

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception as e:  # pragma: no cover
                _log.warning(f"RealSense stop failed: {e}")
            self._pipeline = None
            self._align = None

    def __enter__(self) -> "RGBDCamera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics


__all__ = ["RGBDCamera", "CameraIntrinsics"]
