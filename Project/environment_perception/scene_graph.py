"""场景图构建:多相机检测结果 → SceneGraph(Readme §3.3)。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from common.logging import setup_logger
from common.types import DetectedObject, SceneGraph, SceneRelation
from .geometry import parse_transform, transform_xyzrpy

_log = setup_logger("scene_graph")


class SceneGraphBuilder:
    """多相机检测融合。

    功能:
      1. 可选:相机系 → base 系(配置 T_base)
      2. 胸相机 → 头相机(chest_to_head_tf, 兼容旧接口)
      3. 按 bbox IoU 或三维距离去重
      4. 区分 objects / obstacles,补近邻关系
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.chest_to_head_tf = parse_transform(self.config.get("chest_to_head"))
        self.head_T_base = parse_transform(self.config.get("head_T_base"))
        self.chest_T_base = parse_transform(self.config.get("chest_T_base"))
        self.apply_base_frame = bool(self.config.get("apply_base_frame", False))
        self.merge_strategy = str(self.config.get("merge_strategy", "nms"))
        self.iou_threshold = float(self.config.get("iou_threshold", 0.5))
        self.world_dist_m = float(self.config.get("world_dist_m", 0.15))
        self.obstacle_height_max = float(self.config.get("obstacle_height_max", 0.3))
        self.obstacle_size_min = float(self.config.get("obstacle_size_min", 0.1))
        self.obstacle_names = {
            str(n).lower()
            for n in self.config.get(
                "obstacle_names",
                ["wall", "person", "chair", "table", "sofa", "bed", "couch"],
            )
        }
        self.near_m = float(self.config.get("near_m", 0.4))
        self.on_xy_m = float(self.config.get("on_xy_m", 0.18))
        self.on_z_min = float(self.config.get("on_z_min", 0.02))
        self.on_z_max = float(self.config.get("on_z_max", 0.45))
        self.track_dist_m = float(self.config.get("track_dist_m", 0.25))
        self._next_track = 1
        self._prev: list[DetectedObject] = []

    def set_chest_to_head_transform(self, matrix4x4: np.ndarray) -> None:
        self.chest_to_head_tf = np.asarray(matrix4x4, dtype=np.float64)

    def set_camera_extrinsics(self, head_T_base=None, chest_T_base=None) -> None:
        if head_T_base is not None:
            self.head_T_base = parse_transform(head_T_base)
        if chest_T_base is not None:
            self.chest_T_base = parse_transform(chest_T_base)
        self.apply_base_frame = True

    def build(
        self,
        head_objects: list[DetectedObject],
        chest_objects: list[DetectedObject] | None = None,
        timestamp_ns: int = 0,
        health: str = "ok",
    ) -> SceneGraph:
        """合并两视角检测结果。"""
        chest_objects = chest_objects or []
        head_tagged = [self._with_frame(o, "head") for o in head_objects]
        chest_tagged = [self._with_frame(o, "chest") for o in chest_objects]

        if self.apply_base_frame:
            head_tagged = [self._transform_object(o, self.head_T_base, "base") for o in head_tagged]
            chest_tagged = [self._transform_object(o, self.chest_T_base, "base") for o in chest_tagged]
        else:
            chest_tagged = [
                self._transform_object(o, self.chest_to_head_tf, o.frame_id)
                for o in chest_tagged
            ]

        all_objects = head_tagged + chest_tagged
        if self.merge_strategy == "world":
            merged = self._nms_world(all_objects, self.world_dist_m)
        else:
            merged = self._nms(all_objects, iou_threshold=self.iou_threshold)
        merged = self._assign_tracks(merged)

        objects, obstacles = [], []
        for obj in merged:
            if self._is_obstacle(obj):
                obstacles.append(obj)
            else:
                objects.append(obj)

        relations = self._relations(objects + obstacles)
        return SceneGraph(
            objects=objects,
            obstacles=obstacles,
            timestamp_ns=timestamp_ns,
            frame_id="base" if self.apply_base_frame else "head",
            relations=relations,
            health=health,
        )

    @staticmethod
    def _with_frame(obj: DetectedObject, frame_id: str) -> DetectedObject:
        if obj.frame_id:
            return obj
        return replace(obj, frame_id=frame_id)

    def _transform_object(
        self,
        obj: DetectedObject,
        tf4x4: np.ndarray,
        frame_id: str,
    ) -> DetectedObject:
        new_pose = transform_xyzrpy(obj.pose_xyz_rpy, tf4x4)
        return replace(obj, pose_xyz_rpy=new_pose, frame_id=frame_id)

    def _nms(self, objs: list[DetectedObject], iou_threshold: float = 0.5) -> list[DetectedObject]:
        """按 name 分组 + bbox IoU 去重,保留 conf 最高的。"""
        if not objs:
            return []
        groups: dict[str, list[DetectedObject]] = {}
        for o in objs:
            groups.setdefault(o.name, []).append(o)
        keep: list[DetectedObject] = []
        for items in groups.values():
            items_sorted = sorted(items, key=lambda x: -x.confidence)
            kept: list[DetectedObject] = []
            for item in items_sorted:
                dup = any(self._iou(item.bbox_xyxy, k.bbox_xyxy) > iou_threshold for k in kept)
                if not dup:
                    kept.append(item)
            keep.extend(kept)
        return keep

    def _nms_world(self, objs: list[DetectedObject], dist_m: float) -> list[DetectedObject]:
        """同一名称、三维距离小于阈值 → 视为同一物体。"""
        if not objs:
            return []
        groups: dict[str, list[DetectedObject]] = {}
        for o in objs:
            groups.setdefault(o.name, []).append(o)
        keep: list[DetectedObject] = []
        for items in groups.values():
            items_sorted = sorted(items, key=lambda x: -x.confidence)
            kept: list[DetectedObject] = []
            for item in items_sorted:
                p = np.array(item.pose_xyz_rpy[:3], dtype=np.float64)
                dup = False
                for k in kept:
                    q = np.array(k.pose_xyz_rpy[:3], dtype=np.float64)
                    if float(np.linalg.norm(p - q)) <= dist_m:
                        dup = True
                        break
                if not dup:
                    kept.append(item)
            keep.extend(kept)
        return keep

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _is_obstacle(self, obj: DetectedObject) -> bool:
        if obj.name.lower() in self.obstacle_names:
            return True
        # 仅在 base 系把「低矮且水平尺寸大」的当障碍;相机系 z 是深度,不能当高度。
        if obj.frame_id != "base":
            return False
        z = obj.pose_xyz_rpy[2]
        size_xy = max(float(obj.size_xyz[0]), float(obj.size_xyz[1])) if obj.size_xyz else 0.0
        if size_xy <= 0:
            bw = max(0.0, obj.bbox_xyxy[2] - obj.bbox_xyxy[0]) / 640.0
            size_xy = bw
        return (z < self.obstacle_height_max) and (size_xy > self.obstacle_size_min)

    def _relations(self, objs: list[DetectedObject]) -> list[SceneRelation]:
        rels: list[SceneRelation] = []
        for i, a in enumerate(objs):
            pa = np.array(a.pose_xyz_rpy[:3], dtype=np.float64)
            for b in objs[i + 1:]:
                pb = np.array(b.pose_xyz_rpy[:3], dtype=np.float64)
                dist = float(np.linalg.norm(pa - pb))
                if dist <= self.near_m and dist > 1e-6:
                    rels.append(
                        SceneRelation(
                            type="near",
                            subject=a.name,
                            object=b.name,
                            distance_m=dist,
                        )
                    )
                if abs(pa[2] - pb[2]) < 0.08 and dist < 0.35:
                    rels.append(
                        SceneRelation(
                            type="adjacent",
                            subject=a.name,
                            object=b.name,
                            distance_m=dist,
                        )
                    )
                dxy = float(np.linalg.norm(pa[:2] - pb[:2]))
                dz = float(pa[2] - pb[2])
                if dxy <= self.on_xy_m and self.on_z_min <= dz <= self.on_z_max:
                    rels.append(
                        SceneRelation(
                            type="on",
                            subject=a.name,
                            object=b.name,
                            distance_m=abs(dz),
                        )
                    )
                elif dxy <= self.on_xy_m and self.on_z_min <= (-dz) <= self.on_z_max:
                    rels.append(
                        SceneRelation(
                            type="on",
                            subject=b.name,
                            object=a.name,
                            distance_m=abs(dz),
                        )
                    )
        return rels

    def _assign_tracks(self, objs: list[DetectedObject]) -> list[DetectedObject]:
        assigned: list[DetectedObject] = []
        used_prev: set[int] = set()
        for obj in objs:
            best_i, best_score = -1, 0.3
            p = np.array(obj.pose_xyz_rpy[:3], dtype=np.float64)
            has_pose = float(np.linalg.norm(p)) > 1e-6
            for i, prev in enumerate(self._prev):
                if i in used_prev or prev.name != obj.name:
                    continue
                iou = self._iou(obj.bbox_xyxy, prev.bbox_xyxy)
                score = iou
                if has_pose:
                    q = np.array(prev.pose_xyz_rpy[:3], dtype=np.float64)
                    dist = float(np.linalg.norm(p - q))
                    if dist <= self.track_dist_m:
                        score = max(score, 1.0 - dist / max(self.track_dist_m, 1e-6))
                if score > best_score:
                    best_score, best_i = score, i
            if best_i >= 0:
                tid = self._prev[best_i].track_id
                used_prev.add(best_i)
            else:
                tid = self._next_track
                self._next_track += 1
            assigned.append(replace(obj, track_id=tid))
        self._prev = assigned
        return assigned

    def reset_tracks(self) -> None:
        self._prev = []
        self._next_track = 1


__all__ = ["SceneGraphBuilder"]
