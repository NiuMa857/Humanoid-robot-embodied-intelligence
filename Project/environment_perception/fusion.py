"""视觉 + 力觉的轻量融合(Readme §3.2 多模态融合)。

没有触觉/力矩时原样返回 SceneGraph;有 wrench 时给最近物体打 contact 关系。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from common.types import SceneGraph, SceneRelation


@dataclass
class WrenchSample:
    """geometry_msgs/Wrench 的最小子集,机体系。"""
    force_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timestamp_ns: int = 0


class PerceptionFusion:
    def __init__(self, force_threshold_n: float = 8.0, contact_range_m: float = 0.6):
        self.force_threshold_n = float(force_threshold_n)
        self.contact_range_m = float(contact_range_m)

    def fuse(self, scene: SceneGraph, wrench: WrenchSample | Sequence[float] | None = None) -> SceneGraph:
        if scene is None or wrench is None:
            return scene
        if isinstance(wrench, WrenchSample):
            sample = wrench
        else:
            vals = [float(v) for v in list(wrench)[:3]]
            vals.extend([0.0] * (3 - len(vals)))
            sample = WrenchSample(force_xyz=(vals[0], vals[1], vals[2]))
        mag = float(np.linalg.norm(np.array(sample.force_xyz, dtype=np.float64)))
        if mag < self.force_threshold_n:
            return scene
        objs = list(scene.objects) + list(scene.obstacles)
        if not objs:
            rels = list(scene.relations or [])
            rels.append(SceneRelation(type="contact", subject="ee", object="", distance_m=0.0))
            return replace(scene, relations=rels, health=scene.health)
        nearest = min(objs, key=lambda o: abs(float(o.pose_xyz_rpy[2])))
        dist = float(np.linalg.norm(np.array(nearest.pose_xyz_rpy[:3], dtype=np.float64)))
        if dist > self.contact_range_m:
            return scene
        rels = list(scene.relations or [])
        rels.append(
            SceneRelation(type="contact", subject="ee", object=nearest.name, distance_m=dist)
        )
        return replace(scene, relations=rels)


__all__ = ["PerceptionFusion", "WrenchSample"]
