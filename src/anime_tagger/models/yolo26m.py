"""Class-aware decoding for the static v2.1 anime body-part graph."""

from __future__ import annotations

from collections.abc import Sequence
import json

import numpy as np

from .detectors import _box, _corners
from ..image import ImageView
from ..preprocess import yolo26m_body, yolo_geometry
from ..runtime import OnnxSession, get_model_spec
from ..types import DetectionBox, ModelSpec


class YOLO26mBody:
    model_id = family = "yolo26m_body"
    preprocess = staticmethod(yolo26m_body)

    def __init__(self, model: ModelSpec | str | None = None, *, provider="auto", threads=None):
        self.spec = model if isinstance(model, ModelSpec) else get_model_spec(model or self.model_id)
        path = self.spec.vocab_path
        names = json.loads(path.read_text(encoding="utf-8"))
        metadata = json.loads(path.with_name("label.json").read_text(encoding="utf-8"))
        self.labels = tuple(names[str(i)] for i in range(16))
        if self.labels != tuple(item["name"] for item in metadata["labels"]):
            raise ValueError("YOLO class order disagrees with label.json")
        settings = metadata["recommended"]
        self.thresholds = np.array([settings["class_thresholds"].get(t, settings["threshold"])
                                    for t in self.labels], np.float32)
        self.iou = settings["iou_threshold"]
        self.max_det = settings["max_det"]
        self.runtime = OnnxSession(self.spec.onnx_path, provider, threads=threads)

    def decode(self, raw: np.ndarray, size: tuple[int, int]) -> list[DetectionBox]:
        """Decode 4 center-xywh channels + 16 class scores, with no objectness term."""
        import cv2

        if raw.shape != (4 + len(self.labels), 8400):
            raise ValueError(f"Unexpected YOLO output: {raw.shape}")
        classes = raw[4:].argmax(axis=0)
        scores = raw[4:].max(axis=0)
        keep = scores >= self.thresholds[classes]
        rows, scores, classes = raw[:4, keep].T, scores[keep], classes[keep]
        corners = _corners(rows)
        xywh = np.column_stack((corners[:, :2], rows[:, 2:]))
        selected = []
        for label in np.unique(classes):
            ids = np.flatnonzero(classes == label)
            indices = cv2.dnn.NMSBoxes(xywh[ids].tolist(), scores[ids].tolist(), 0., self.iou)
            selected.extend(ids[np.asarray(indices, dtype=int).ravel()])
        gain, _, pad = yolo_geometry(size)
        boxes = []
        for i in sorted(selected, key=scores.__getitem__, reverse=True)[:self.max_det]:
            coords = (corners[i] - pad * 2) / gain
            box = _box(self.labels[classes[i]], scores[i], coords, size)
            if box is not None:
                boxes.append(box)
        return boxes

    def predict_batch(self, images: Sequence[ImageView]) -> list[list[DetectionBox]]:
        raw = self.runtime.run_batch(self.preprocess(images))["output0"]
        return [self.decode(row, image.size) for row, image in zip(raw, images, strict=True)]
