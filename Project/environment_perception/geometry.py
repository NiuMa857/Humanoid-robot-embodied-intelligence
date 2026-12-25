"""相机几何: SE(3)、像素反投影、bbox 深度位姿。"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), ROS 常用约定。"""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotation_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """从旋转矩阵提取 roll, pitch, yaw(与 rpy_to_rotation 互逆)。"""
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) < 1e-8:
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    else:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    return float(roll), float(pitch), float(yaw)


def xyzrpy_to_T(xyzrpy: Sequence[float]) -> np.ndarray:
    """xyz + rpy → 4x4 SE(3)。"""
    x, y, z, roll, pitch, yaw = (float(v) for v in xyzrpy[:6])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rotation(roll, pitch, yaw)
    T[:3, 3] = (x, y, z)
    return T


def T_to_xyzrpy(T: np.ndarray) -> tuple[float, float, float, float, float, float]:
    x, y, z = (float(v) for v in T[:3, 3])
    roll, pitch, yaw = rotation_to_rpy(T[:3, :3])
    return x, y, z, roll, pitch, yaw


def parse_transform(value) -> np.ndarray:
    """接受 4x4、16 个数、或 6 个数(xyzrpy),默认单位阵。"""
    if value is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    flat = arr.reshape(-1)
    if flat.size == 16:
        return flat.reshape(4, 4)
    if flat.size >= 6:
        return xyzrpy_to_T(flat[:6])
    raise ValueError(f"cannot parse transform of shape {arr.shape}")


def pad_xyzrpy(xyzrpy: Sequence[float] | None) -> tuple[float, float, float, float, float, float]:
    """把任意长度位姿补成 (x, y, z, roll, pitch, yaw)。"""
    vals = [float(v) for v in (xyzrpy or ())[:6]]
    vals.extend([0.0] * (6 - len(vals)))
    return vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]


def is_identity_T(T: np.ndarray, atol: float = 1e-9) -> bool:
    return np.allclose(T, np.eye(4), atol=atol)


def transform_xyzrpy(xyzrpy: Sequence[float], T: np.ndarray) -> tuple[float, ...]:
    """把相机系 6D 位姿变到 T 所表示的目标系。"""
    x, y, z, roll, pitch, yaw = pad_xyzrpy(xyzrpy)
    if T is None or is_identity_T(T):
        return x, y, z, roll, pitch, yaw
    R_obj = rpy_to_rotation(roll, pitch, yaw)
    p = T[:3, :3] @ np.array([x, y, z], dtype=np.float64) + T[:3, 3]
    R_new = T[:3, :3] @ R_obj
    nr, np_, ny = rotation_to_rpy(R_new)
    return float(p[0]), float(p[1]), float(p[2]), nr, np_, ny


def pixel_to_camera(
    u: float,
    v: float,
    z_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float]:
    """像素 + 深度(米) → 相机光学系 xyz(x 右, y 下, z 前)。"""
    if z_m <= 0 or fx == 0 or fy == 0:
        return 0.0, 0.0, 0.0
    x = (u - cx) * z_m / fx
    y = (v - cy) * z_m / fy
    return float(x), float(y), float(z_m)


def bbox_center(bbox_xyxy: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def depth_to_meters(depth: np.ndarray, scale: float = 0.001) -> np.ndarray:
    """uint16 mm 或 float 米 → float 米。"""
    if depth is None:
        return np.zeros((0, 0), dtype=np.float32)
    d = np.asarray(depth)
    if d.dtype == np.uint16 or d.max(initial=0) > 20:
        return d.astype(np.float32) * float(scale)
    return d.astype(np.float32)


def pose_from_depth_bbox(
    bbox_xyxy: Sequence[float],
    depth: np.ndarray | None,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float = 0.001,
    inner_ratio: float = 0.5,
) -> tuple[tuple[float, float, float, float, float, float], tuple[float, float, float]]:
    """用 bbox 内深度中位数估计相机系位置;朝向未知, rpy=0。

    Returns:
        pose_xyz_rpy, size_xyz(粗包络, 仅 xy 由视场角近似, z 用深度四分位距)
    """
    if depth is None or fx <= 0 or fy <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    mx, my = bbox_center((x1, y1, x2, y2))
    # 取中心 inner_ratio 区域,减少边缘飞点
    ix1 = int(np.clip(mx - 0.5 * inner_ratio * bw, 0, w - 1))
    iy1 = int(np.clip(my - 0.5 * inner_ratio * bh, 0, h - 1))
    ix2 = int(np.clip(mx + 0.5 * inner_ratio * bw, ix1 + 1, w))
    iy2 = int(np.clip(my + 0.5 * inner_ratio * bh, iy1 + 1, h))
    patch = depth_to_meters(depth[iy1:iy2, ix1:ix2], depth_scale)
    valid = patch[(patch > 0.05) & (patch < 20.0)]
    if valid.size == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    z = float(np.median(valid))
    xyz = pixel_to_camera(mx, my, z, fx, fy, cx, cy)
    q25, q75 = np.percentile(valid, [25, 75])
    size_z = float(max(0.01, q75 - q25))
    size_x = bw * z / fx
    size_y = bh * z / fy
    pose = (xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0)
    return pose, (float(size_x), float(size_y), size_z)


def rgbd_to_points(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rgb: np.ndarray | None = None,
    depth_scale: float = 0.001,
    stride: int = 4,
    z_min: float = 0.05,
    z_max: float = 8.0,
) -> np.ndarray:
    """深度图 → Nx3 或 Nx6 (xyz + bgr) 点云,相机光学系,单位米。"""
    if depth is None or fx <= 0 or fy <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_to_meters(depth, depth_scale)
    h, w = z.shape[:2]
    stride = max(1, int(stride))
    vs = np.arange(0, h, stride)
    us = np.arange(0, w, stride)
    uu, vv = np.meshgrid(us, vs)
    zz = z[vv, uu]
    valid = (zz > z_min) & (zz < z_max) & np.isfinite(zz)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)
    uu = uu[valid].astype(np.float32)
    vv = vv[valid].astype(np.float32)
    zz = zz[valid].astype(np.float32)
    xx = (uu - cx) * zz / fx
    yy = (vv - cy) * zz / fy
    xyz = np.stack([xx, yy, zz], axis=1)
    if rgb is None or rgb.ndim != 3:
        return xyz
    colors = rgb[vv.astype(int), uu.astype(int)].astype(np.float32)
    return np.concatenate([xyz, colors], axis=1)


__all__ = [
    "rpy_to_rotation",
    "rotation_to_rpy",
    "xyzrpy_to_T",
    "T_to_xyzrpy",
    "parse_transform",
    "pad_xyzrpy",
    "is_identity_T",
    "transform_xyzrpy",
    "pixel_to_camera",
    "bbox_center",
    "depth_to_meters",
    "pose_from_depth_bbox",
    "rgbd_to_points",
]
