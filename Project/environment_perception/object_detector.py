"""目标检测器:抽象接口 + ONNX YOLO 后处理 + Mock。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.logging import setup_logger
from common.types import DetectedObject
from .geometry import pose_from_depth_bbox
from .rgbd_camera import CameraIntrinsics

_log = setup_logger("object_detector")

# COCO-80,与 YOLOv5/v8 默认类别对齐
COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def letterbox(
    rgb: np.ndarray,
    new_hw: tuple[int, int],
    fill: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """等比缩放 + 灰边,返回 (image, gain, (pad_w, pad_h))。"""
    h, w = rgb.shape[:2]
    nh, nw = int(new_hw[0]), int(new_hw[1])
    gain = min(nh / max(h, 1), nw / max(w, 1))
    rw, rh = int(round(w * gain)), int(round(h * gain))
    try:
        import cv2
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        ys = (np.linspace(0, h - 1, rh)).astype(int)
        xs = (np.linspace(0, w - 1, rw)).astype(int)
        resized = rgb[ys][:, xs]
    canvas = np.full((nh, nw, 3), fill, dtype=np.uint8)
    dw, dh = (nw - rw) / 2.0, (nh - rh) / 2.0
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas[top:top + rh, left:left + rw] = resized
    return canvas, gain, (dw, dh)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """纯 numpy NMS,返回保留下标。"""
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    x, y, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def decode_yolo_output(
    raw: Any,
    conf_threshold: float,
    iou_threshold: float,
    class_names: Sequence[str],
) -> list[tuple[np.ndarray, float, int, str]]:
    """把常见 YOLO ONNX 输出解码成 (xyxy, conf, cls, name)。

    支持:
      - list[dict] 已解析
      - (N, 6)  xyxy + conf + cls
      - (N, 4+nc) 或 (4+nc, N)  YOLOv8
      - (N, 85) YOLOv5 (xywh + obj + 80 cls)
    """
    if raw is None:
        return []
    if isinstance(raw, list) and (not raw or isinstance(raw[0], dict)):
        out = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            conf = float(item.get("confidence", 0.0))
            if conf < conf_threshold:
                continue
            bbox = np.asarray(item.get("bbox", item.get("bbox_xyxy", (0, 0, 0, 0))), dtype=np.float32)
            name = str(item.get("name", "object"))
            cid = int(item.get("class_id", -1))
            out.append((bbox, conf, cid, name))
        return out

    arr = np.asarray(raw)
    if arr.size == 0:
        return []
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        _log.warning(f"unsupported detector output ndim={arr.ndim} shape={arr.shape}")
        return []
    # (C, N) → (N, C). YOLOv8 常见 (84, 8400); 不要把少量检测 (N, 4+nc) 如 (4, 7) 误转置。
    n0, n1 = int(arr.shape[0]), int(arr.shape[1])
    channels_first = n0 in (84, 85) or (n0 <= 144 and n1 >= 300)
    if channels_first:
        arr = arr.T

    n_col = arr.shape[1]
    names = list(class_names) if class_names else list(COCO_NAMES)

    if n_col == 6:
        boxes = arr[:, :4]
        conf = arr[:, 4]
        cls_ids = arr[:, 5].astype(int)
    elif n_col == 85:
        boxes = xywh_to_xyxy(arr[:, :4])
        obj = arr[:, 4]
        cls_scores = arr[:, 5:]
        cls_ids = cls_scores.argmax(axis=1)
        conf = obj * cls_scores.max(axis=1)
    else:
        boxes = xywh_to_xyxy(arr[:, :4])
        cls_scores = arr[:, 4:]
        if cls_scores.size == 0:
            return []
        cls_ids = cls_scores.argmax(axis=1)
        conf = cls_scores.max(axis=1)

    mask = conf >= conf_threshold
    boxes, conf, cls_ids = boxes[mask], conf[mask], cls_ids[mask]
    if boxes.size == 0:
        return []
    keep = nms_xyxy(boxes, conf, iou_threshold)
    results = []
    for i in keep:
        cid = int(cls_ids[i])
        name = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        results.append((boxes[i].astype(np.float32), float(conf[i]), cid, name))
    return results


class ObjectDetector(ABC):
    """目标检测器抽象接口。"""

    @abstractmethod
    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        **kwargs,
    ) -> list[DetectedObject]:
        """从 RGB(+可选 Depth)输出物体列表。"""
        ...

    @property
    @abstractmethod
    def input_size(self) -> tuple[int, int]:
        """(H, W)"""
        ...

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """默认预处理:resize + normalize + NCHW。子类可覆盖。"""
        h, w = self.input_size
        if rgb.shape[:2] != (h, w):
            try:
                import cv2
                rgb = cv2.resize(rgb, (w, h))
            except ImportError:
                ys = (np.linspace(0, rgb.shape[0] - 1, h)).astype(int)
                xs = (np.linspace(0, rgb.shape[1] - 1, w)).astype(int)
                rgb = rgb[ys][:, xs]
        x = rgb[:, :, ::-1].astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, axis=0)
        return x


class OnnxObjectDetector(ObjectDetector):
    """ONNX Runtime 检测器,带 YOLO 后处理与深度回投。"""

    def __init__(
        self,
        model_path: str,
        input_size: tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        providers: list[str] | None = None,
        class_names: Sequence[str] | None = None,
        letterbox_input: bool = True,
    ):
        self.model_path = model_path
        self._input_size = (int(input_size[0]), int(input_size[1]))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_names = list(class_names) if class_names else list(COCO_NAMES)
        self.letterbox_input = letterbox_input
        self._gain = 1.0
        self._pad = (0.0, 0.0)
        self._orig_hw = (0, 0)
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError("onnxruntime not installed: `pip install onnxruntime`") from e
        self._session = ort.InferenceSession(
            model_path,
            providers=providers or ort.get_available_providers(),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]
        _log.info(f"loaded ONNX detector {model_path}")

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        self._orig_hw = (int(rgb.shape[0]), int(rgb.shape[1]))
        h, w = self._input_size
        if self.letterbox_input:
            img, self._gain, self._pad = letterbox(rgb, (h, w))
        else:
            self._gain, self._pad = 1.0, (0.0, 0.0)
            if rgb.shape[:2] != (h, w):
                try:
                    import cv2
                    img = cv2.resize(rgb, (w, h))
                except ImportError:
                    img = rgb
            else:
                img = rgb
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        return np.expand_dims(np.transpose(x, (2, 0, 1)), axis=0)

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        **kwargs,
    ) -> list[DetectedObject]:
        if rgb is None:
            return []
        x = self.preprocess(rgb)
        outputs = self._session.run(self._output_names, {self._input_name: x})
        return self.postprocess(outputs, depth, intrinsics=kwargs.get("intrinsics"))

    def postprocess(
        self,
        model_outputs: list,
        depth: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
    ) -> list[DetectedObject]:
        if not model_outputs:
            return []
        decoded = decode_yolo_output(
            model_outputs[0],
            self.conf_threshold,
            self.iou_threshold,
            self.class_names,
        )
        orig_h, orig_w = self._orig_hw if self._orig_hw[0] else (None, None)
        results: list[DetectedObject] = []
        pad_w, pad_h = self._pad
        gain = self._gain if self._gain else 1.0
        for bbox, conf, cid, name in decoded:
            xyxy = bbox.astype(np.float32).copy()
            if self.letterbox_input and orig_w:
                xyxy[0] = (xyxy[0] - pad_w) / gain
                xyxy[2] = (xyxy[2] - pad_w) / gain
                xyxy[1] = (xyxy[1] - pad_h) / gain
                xyxy[3] = (xyxy[3] - pad_h) / gain
            elif orig_w and not self.letterbox_input:
                ih, iw = self._input_size
                xyxy[0] *= orig_w / iw
                xyxy[2] *= orig_w / iw
                xyxy[1] *= orig_h / ih
                xyxy[3] *= orig_h / ih
            if orig_w:
                xyxy[0] = float(np.clip(xyxy[0], 0, orig_w - 1))
                xyxy[2] = float(np.clip(xyxy[2], 0, orig_w - 1))
                xyxy[1] = float(np.clip(xyxy[1], 0, orig_h - 1))
                xyxy[3] = float(np.clip(xyxy[3], 0, orig_h - 1))
            pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            size = (0.0, 0.0, 0.0)
            if depth is not None and intrinsics is not None:
                pose, size = pose_from_depth_bbox(
                    xyxy, depth,
                    intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy,
                    depth_scale=intrinsics.depth_scale,
                )
            results.append(
                DetectedObject(
                    name=name,
                    bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    pose_xyz_rpy=pose,
                    confidence=conf,
                    class_id=cid,
                    size_xyz=size,
                )
            )
        return results

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size


class MockObjectDetector(ObjectDetector):
    """无 ONNX 时使用。可返回固定结果,或从合成色块估一个物体。"""

    def __init__(
        self,
        fixed_results: list[DetectedObject] | None = None,
        synthetic: bool = False,
        name: str = "box",
    ):
        self._results = list(fixed_results) if fixed_results else []
        self._synthetic = synthetic
        self._name = name
        self._input_size = (480, 640)

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        **kwargs,
    ) -> list[DetectedObject]:
        if self._results:
            return [replace(o) for o in self._results]
        if not self._synthetic or rgb is None:
            return []
        return self._from_color_blob(rgb, depth, kwargs.get("intrinsics"))

    def _from_color_blob(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None,
        intrinsics: CameraIntrinsics | None,
    ) -> list[DetectedObject]:
        """找最饱和的色块当目标(仅 mock_scene=table 联调用)。"""
        bgr = rgb.astype(np.int16)
        sat = np.max(bgr, axis=2) - np.min(bgr, axis=2)
        if int(sat.max()) < 40:
            return []
        mask = sat > max(40, int(sat.max()) * 0.5)
        ys, xs = np.where(mask)
        if xs.size < 20:
            return []
        bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        size = (0.0, 0.0, 0.0)
        if depth is not None and intrinsics is not None:
            pose, size = pose_from_depth_bbox(
                bbox, depth,
                intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy,
                depth_scale=intrinsics.depth_scale,
            )
        return [
            DetectedObject(
                name=self._name,
                bbox_xyxy=bbox,
                pose_xyz_rpy=pose,
                confidence=0.9,
                class_id=0,
                size_xyz=size,
            )
        ]

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size


def make_detector(config: dict | None = None) -> ObjectDetector:
    """按配置构造检测器。无 model_path 时返回 Mock。"""
    cfg = config or {}
    backend = str(cfg.get("backend", "mock")).lower()
    path = cfg.get("model_path") or ""
    names = cfg.get("class_names") or None
    if backend == "onnx" or path:
        if not path or not Path(str(path)).is_file():
            _log.warning(
                "ONNX model_path missing or not found (%s); falling back to mock detector",
                path or "<empty>",
            )
            return MockObjectDetector(
                fixed_results=cfg.get("fixed_results"),
                synthetic=bool(cfg.get("synthetic", False)),
                name=str(cfg.get("mock_name", "box")),
            )
        size = cfg.get("input_size", (640, 640))
        return OnnxObjectDetector(
            model_path=path,
            input_size=(int(size[0]), int(size[1])),
            conf_threshold=float(cfg.get("conf_threshold", 0.5)),
            iou_threshold=float(cfg.get("iou_threshold", 0.45)),
            class_names=names,
        )
    return MockObjectDetector(
        fixed_results=cfg.get("fixed_results"),
        synthetic=bool(cfg.get("synthetic", False)),
        name=str(cfg.get("mock_name", "box")),
    )


__all__ = [
    "ObjectDetector",
    "OnnxObjectDetector",
    "MockObjectDetector",
    "make_detector",
    "COCO_NAMES",
    "decode_yolo_output",
    "nms_xyxy",
    "letterbox",
]
