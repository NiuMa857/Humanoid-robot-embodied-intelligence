"""环境感知节点: RGB-D → 检测 → 场景图。

订阅:head_rgbd / chest_rgbd
发布:SceneGraph / ObjectList(Readme §3.3)
频率:30 Hz

无 rclpy 时仍可 step();有 rclpy 时 run() 订阅 Image 并发布 JSON。
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Callable, Optional

import numpy as np

from common.logging import setup_logger
from common.types import FailureType, SceneGraph
from .fusion import PerceptionFusion, WrenchSample
from .object_detector import ObjectDetector, make_detector
from .rgbd_camera import RGBDCamera
from .scene_graph import SceneGraphBuilder

_log = setup_logger("perception_node")


def scene_graph_to_dict(sg: SceneGraph) -> dict:
    def _obj(o) -> dict:
        return {
            "name": o.name,
            "bbox_xyxy": list(o.bbox_xyxy),
            "pose_xyz_rpy": list(o.pose_xyz_rpy),
            "confidence": o.confidence,
            "class_id": o.class_id,
            "frame_id": o.frame_id,
            "track_id": o.track_id,
            "size_xyz": list(o.size_xyz),
        }

    return {
        "timestamp_ns": sg.timestamp_ns,
        "frame_id": sg.frame_id,
        "health": sg.health,
        "objects": [_obj(o) for o in sg.objects],
        "obstacles": [_obj(o) for o in sg.obstacles],
        "relations": [
            {
                "type": r.type,
                "subject": r.subject,
                "object": r.object,
                "distance_m": r.distance_m,
            }
            for r in (sg.relations or [])
        ],
    }


def _image_msg_to_numpy(msg) -> np.ndarray | None:
    """sensor_msgs/Image → ndarray,不依赖 cv_bridge。"""
    encoding = str(getattr(msg, "encoding", "rgb8")).lower()
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding in ("mono8", "8uc1"):
        return data.reshape(h, w)
    if encoding in ("16uc1", "mono16"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
    if encoding in ("32fc1",):
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w)
    channels = 4 if "rgba" in encoding or "bgra" in encoding else 3
    try:
        img = data.reshape(h, w, channels)
    except ValueError:
        return None
    if encoding.startswith("rgb"):
        img = img[:, :, :3][:, :, ::-1]  # RGB → BGR
    else:
        img = img[:, :, :3]
    return img


class PerceptionNode:
    """环境感知节点(mock / sim / real)。"""

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.mode = self.config.get("mode", "mock")
        self.freq_hz = int(self.config.get("freq_hz", 30))
        self.dt_s = 1.0 / max(self.freq_hz, 1)
        self.on_scene: Optional[Callable[[SceneGraph], None]] = self.config.get("on_scene")
        self.last_scene: SceneGraph | None = None
        self.last_head_pc: np.ndarray | None = None
        self._last_wrench: WrenchSample | None = None

        head_cfg = self.config.get("head_cam") or {}
        chest_cfg = self.config.get("chest_cam") or {}
        mock_scene = self.config.get("mock_scene", "empty")

        self.head_cam = RGBDCamera(
            serial=head_cfg.get("serial", ""),
            mode=self.mode,
            width=int(head_cfg.get("width", 640)),
            height=int(head_cfg.get("height", 480)),
            fps=int(head_cfg.get("fps", self.freq_hz)),
            mock_scene=head_cfg.get("mock_scene", mock_scene),
            name="head",
        )
        self.chest_cam = RGBDCamera(
            serial=chest_cfg.get("serial", ""),
            mode=self.mode,
            width=int(chest_cfg.get("width", head_cfg.get("width", 640))),
            height=int(chest_cfg.get("height", head_cfg.get("height", 480))),
            fps=int(chest_cfg.get("fps", self.freq_hz)),
            mock_scene=chest_cfg.get("mock_scene", mock_scene),
            name="chest",
        )

        det_cfg = dict(self.config.get("detector") or {})
        if self.config.get("detector_model_path") and not det_cfg.get("model_path"):
            det_cfg["model_path"] = self.config["detector_model_path"]
        self.detector: ObjectDetector = make_detector(det_cfg)

        sg_cfg = dict(self.config.get("scene_graph") or {})
        if head_cfg.get("T_base_xyzrpy") is not None:
            sg_cfg.setdefault("head_T_base", head_cfg["T_base_xyzrpy"])
        if chest_cfg.get("T_base_xyzrpy") is not None:
            sg_cfg.setdefault("chest_T_base", chest_cfg["T_base_xyzrpy"])
        if sg_cfg.get("head_T_base") is not None or sg_cfg.get("chest_T_base") is not None:
            sg_cfg.setdefault("apply_base_frame", True)
        self.graph_builder = SceneGraphBuilder(config=sg_cfg)
        fusion_cfg = self.config.get("fusion") or {}
        self.fusion = PerceptionFusion(
            force_threshold_n=float(fusion_cfg.get("force_threshold_n", 8.0)),
            contact_range_m=float(fusion_cfg.get("contact_range_m", 0.6)),
        )
        self._ros = None

    @classmethod
    def from_project_config(cls, overrides: dict | None = None) -> "PerceptionNode":
        """读取 configs/default.yaml 的 perception 段,再用 overrides 覆盖。"""
        from common.config import load_config

        perc = dict(load_config().get("perception") or {})
        if overrides:
            perc = {**perc, **overrides}
        return cls(perc)

    def set_wrench(self, wrench: WrenchSample | None) -> None:
        self._last_wrench = wrench

    def push_sim_frames(self, head, chest=None) -> None:
        """sim 模式注入 (rgb, depth[, ts])。"""
        if head is not None:
            rgb, depth, *rest = head
            ts = rest[0] if rest else None
            self.head_cam.push_frame(rgb, depth, ts)
        if chest is not None:
            rgb, depth, *rest = chest
            ts = rest[0] if rest else None
            self.chest_cam.push_frame(rgb, depth, ts)

    def step(self) -> SceneGraph | None:
        """单步:取帧 → 检测 → 构图。"""
        try:
            head_rgb, head_depth, ts = self.head_cam.read()
        except Exception as e:
            _log.warning(f"head camera read failed: {e}")
            head_rgb, head_depth, ts = None, None, time.time_ns()
        try:
            chest_rgb, chest_depth, _ = self.chest_cam.read()
        except Exception as e:
            _log.warning(f"chest camera read failed: {e}")
            chest_rgb, chest_depth = None, None

        if head_rgb is None and chest_rgb is None:
            sg = SceneGraph(
                timestamp_ns=ts or time.time_ns(),
                health=FailureType.F_PERCEPTION,
            )
            self.last_scene = sg
            return sg

        health = "ok"
        if self.head_cam.is_stale(ts) or self.chest_cam.is_stale(ts):
            health = "degraded"

        head_objs, chest_objs = [], []
        if head_rgb is not None:
            head_objs = self.detector.detect(
                head_rgb, head_depth, intrinsics=self.head_cam.intrinsics
            )
            head_objs = [replace(o, frame_id=o.frame_id or "head") for o in head_objs]
            if head_depth is not None:
                self.last_head_pc = self.head_cam.point_cloud(head_depth, head_rgb, stride=8)
        else:
            health = "degraded"
        if chest_rgb is not None:
            chest_objs = self.detector.detect(
                chest_rgb, chest_depth, intrinsics=self.chest_cam.intrinsics
            )
            chest_objs = [replace(o, frame_id=o.frame_id or "chest") for o in chest_objs]
        else:
            health = "degraded"

        sg = self.graph_builder.build(
            head_objs,
            chest_objs,
            timestamp_ns=ts or time.time_ns(),
            health=health,
        )
        sg = self.fusion.fuse(sg, self._last_wrench)
        self.last_scene = sg
        if self.on_scene is not None:
            self.on_scene(sg)
        return sg

    def run(self, max_steps: int | None = None) -> None:
        self._maybe_init_ros()
        try:
            i = 0
            while max_steps is None or i < max_steps:
                t0 = time.perf_counter()
                sg = self.step()
                if sg is not None:
                    self._publish(sg)
                if self._ros is not None:
                    try:
                        import rclpy
                        rclpy.spin_once(self._ros["node"], timeout_sec=0.0)
                    except Exception:
                        pass
                elapsed = time.perf_counter() - t0
                sleep_s = self.dt_s - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
                i += 1
        except KeyboardInterrupt:
            _log.info("perception node interrupted")

    def _maybe_init_ros(self) -> None:
        if self._ros is not None:
            return
        try:
            import rclpy
            from rclpy.node import Node
            from std_msgs.msg import String
        except ImportError:
            return
        try:
            from sensor_msgs.msg import Image
        except ImportError:
            Image = None  # type: ignore[assignment]
        if not rclpy.ok():
            rclpy.init()
        node = Node("oli_perception")
        scene_topic = self.config.get("output_scene_topic", "/oli/perception/scene")
        objects_topic = self.config.get("output_objects_topic", "/oli/perception/objects")
        rgbd = self.config.get("rgbd_topics") or {}
        head_topic = rgbd.get("head", "/oli/sensors/head_rgbd")
        chest_topic = rgbd.get("chest", "/oli/sensors/chest_rgbd")
        pubs = {
            "node": node,
            "scene_pub": node.create_publisher(String, scene_topic, 10),
            "objects_pub": node.create_publisher(String, objects_topic, 10),
            "String": String,
        }
        if Image is not None:
            def _on_head(msg):
                arr = _image_msg_to_numpy(msg)
                if arr is None:
                    return
                if arr.ndim == 2:
                    depth = arr if arr.dtype != np.uint8 else arr.astype(np.uint16)
                    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
                    self.head_cam.push_frame(rgb, depth, int(msg.header.stamp.sec * 1e9 + msg.header.stamp.nanosec))
                else:
                    dummy_d = np.zeros(arr.shape[:2], dtype=np.uint16)
                    self.head_cam.push_frame(arr, dummy_d, int(msg.header.stamp.sec * 1e9 + msg.header.stamp.nanosec))
                    self.head_cam.mode = "sim"

            def _on_chest(msg):
                arr = _image_msg_to_numpy(msg)
                if arr is None:
                    return
                self.chest_cam.mode = "sim"
                if arr.ndim == 2:
                    depth = arr if arr.dtype != np.uint8 else arr.astype(np.uint16)
                    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
                    self.chest_cam.push_frame(rgb, depth)
                else:
                    dummy_d = np.zeros(arr.shape[:2], dtype=np.uint16)
                    self.chest_cam.push_frame(arr, dummy_d)

            pubs["head_sub"] = node.create_subscription(Image, head_topic, _on_head, 10)
            pubs["chest_sub"] = node.create_subscription(Image, chest_topic, _on_chest, 10)
        self._ros = pubs
        _log.info(f"ROS 2 publishers on {scene_topic}, {objects_topic}")

    def _publish(self, sg: SceneGraph) -> None:
        if self._ros is None:
            return
        payload = json.dumps(scene_graph_to_dict(sg))
        msg = self._ros["String"]()
        msg.data = payload
        self._ros["scene_pub"].publish(msg)
        self._ros["objects_pub"].publish(msg)

    def shutdown(self) -> None:
        self.head_cam.close()
        self.chest_cam.close()
        if self._ros is not None:
            try:
                self._ros["node"].destroy_node()
            except Exception:
                pass
            self._ros = None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Oli environment perception (RGB-D → scene graph)")
    parser.add_argument("--mode", default="mock", choices=("mock", "sim", "real"))
    parser.add_argument("--mock-scene", default="table")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--from-yaml", action="store_true", help="load Project/configs/default.yaml")
    args = parser.parse_args(argv)
    overrides = {"mode": args.mode, "mock_scene": args.mock_scene}
    node = PerceptionNode.from_project_config(overrides) if args.from_yaml else PerceptionNode(
        config={
            "mode": args.mode,
            "mock_scene": args.mock_scene,
            "detector": {"synthetic": args.mode == "mock"},
            "scene_graph": {"apply_base_frame": False},
        }
    )
    try:
        for i in range(max(1, args.steps)):
            sg = node.step()
            n = len(sg.objects) + len(sg.obstacles) if sg else 0
            print(f"step={i} health={getattr(sg, 'health', None)} objects={n}")
        return 0
    finally:
        node.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["PerceptionNode", "scene_graph_to_dict", "main"]
