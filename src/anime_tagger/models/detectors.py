"""Offline auxiliary models. Missing assets and inference errors propagate to the caller."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import json
from math import sqrt

import numpy as np
from PIL import Image

from ..image import ImageView, white_rgb
from ..runtime import DEFAULT_ROOTS, CacheRoots, OnnxSession, find_snapshot
from ..types import DetectionBox, FloatArray

_QUALITY = ("worst", "low", "normal", "good", "great", "best", "masterpiece")
_CUTS = (.10, .25, .50, .75, .85, .95)
_CLIP_MEAN = np.array((.48145466, .4578275, .40821073), np.float32)
_CLIP_STD = np.array((.26862954, .26130258, .27577711), np.float32)


def score_to_percentile(score, x, y):
    """Interpolate in the bracketing interval, clamping to the reference endpoints."""
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 1 or x.size == 0 or x.shape != y.shape or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.any(x[1:] < x[:-1]) or np.any(y[1:] < y[:-1])):
        raise ValueError("Expected two finite, nondecreasing sample vectors of equal length")
    return np.interp(score, x, y)


def _batch(images: Sequence[Image.Image], mean=0., std=1.) -> FloatArray:
    data = np.stack([np.asarray(im) for im in images], dtype=np.float32)
    data /= 255
    data -= mean
    data /= std
    return np.ascontiguousarray(data.transpose(0, 3, 1, 2))


@dataclass(frozen=True, slots=True)
class Classification:
    label: str
    score: float
    scores: dict[str, float]


@dataclass(frozen=True, slots=True)
class Aesthetic:
    label: str
    score: float
    percentile: float
    probs: dict[str, float]


class _Classifier:
    repo: str
    version: str
    files = ("model.onnx", "meta.json")

    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        snapshot = find_snapshot(f"deepghs/{self.repo}", *(f"{self.version}/{f}" for f in self.files),
                                 roots=roots)
        self.folder = snapshot / self.version
        self.labels = json.loads((self.folder / "meta.json").read_text())["labels"]
        self.runtime = OnnxSession(self.folder / "model.onnx", provider, parity_outputs=("output",))
        h, w = self.runtime.inputs[0].shape[-2:]
        self.size = (w, h) if isinstance(w, int) and isinstance(h, int) else (384, 384)

    def _scores(self, images: Sequence[ImageView]) -> list[dict[str, float]]:
        resized = [white_rgb(im).resize(self.size, Image.Resampling.BILINEAR) for im in images]
        probs = self.runtime.run_batch(_batch(resized, .5, .5))["output"]
        return [dict(zip(self.labels, row.tolist(), strict=True)) for row in probs]


class _Categorical(_Classifier):
    def predict_batch(self, images: Sequence[ImageView]) -> list[Classification]:
        # Winner and all class scores come from the same forward pass.
        result = []
        for scores in self._scores(images):
            label = max(scores, key=scores.get)
            result.append(Classification(label, scores[label], scores))
        return result


class AnimeTeen(_Categorical):
    repo = "anime_teen"
    version = "mobilenetv3_v0_dist"


class AnimeCompleteness(_Categorical):
    repo = "anime_completeness"
    version = "mobilenetv3_v2.2_dist"


class DBAesthetic(_Classifier):
    repo = "anime_aesthetic"
    version = "swinv2pv3_v0_448_ls0.2_x"
    files = (*_Classifier.files, "samples.npz")

    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        super().__init__(provider, roots=roots)
        with np.load(self.folder / "samples.npz", allow_pickle=False) as samples:
            self.x, self.y = samples["arr_0"]
        score_to_percentile(0., self.x, self.y)  # validate the reference once, not per image

    def predict_batch(self, images: Sequence[ImageView]) -> list[Aesthetic]:
        probs = self._scores(images)
        scores = [sum(i * p[label] for i, label in enumerate(_QUALITY)) for p in probs]
        percentiles = np.interp(scores, self.x, self.y)
        return [Aesthetic(_QUALITY[np.searchsorted(_CUTS, pct, side="right")], score, float(pct), p)
                for score, pct, p in zip(scores, percentiles, probs, strict=True)]


class CCIP:
    """Extract raw CCIP features. One reference is retained until explicitly replaced."""

    version = "ccip-caformer-24-randaug-pruned"

    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        folder = find_snapshot("deepghs/ccip_onnx", f"{self.version}/model_feat.onnx", roots=roots)
        self.folder = folder / self.version
        self.runtime = OnnxSession(self.folder / "model_feat.onnx", provider)
        self.provider = provider
        self.reference: FloatArray | None = None
        self.metric: OnnxSession | None = None

    def extract_batch(self, images: Sequence[ImageView]) -> FloatArray:
        resized = [white_rgb(im).resize((384, 384), Image.Resampling.BILINEAR) for im in images]
        return self.runtime.run_batch(_batch(resized, _CLIP_MEAN, _CLIP_STD))["output"]

    def set_reference(self, image: ImageView) -> FloatArray:
        self.reference = self.extract_batch([image])[0]
        return self.reference

    def differences(self, images: Sequence[ImageView], *, block_size: int = 32) -> FloatArray:
        if self.reference is None or block_size < 1:
            raise ValueError("Set a reference first and choose a positive block size")
        if self.metric is None:
            self.metric = OnnxSession(self.folder / "model_metrics.onnx", self.provider)
        distances = []
        for start in range(0, len(images), block_size):
            features = self.extract_batch(images[start:start + block_size])
            pairs = np.vstack((self.reference, features))
            row = self.metric.run({"input": pairs})["output"][0, 1:]
            distances.append(row.copy())
        return np.concatenate(distances)


_YOLO = {
    "face": ("face_detect_v1.4_s", .25, .70),
    "head": ("head_detect_v2.0_s", .40, .70),
    "hand": ("hand_detect_v1.0_s", .35, .70),
    "eye": ("eye_detect_v1.0_s", .30, .30),
    "person": ("person_detect_v1.1_m", .30, .50),
}


def _box(label: str, score: float, coords, size: tuple[int, int]) -> DetectionBox | None:
    w, h = size
    bounds = np.clip(coords, 0, (w, h, w, h))
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return DetectionBox(label, tuple(map(float, bounds)), float(score),
                        truncated=bool(np.any(bounds != coords)))


def _corners(xywh: np.ndarray) -> np.ndarray:
    center, half = xywh[..., :2], xywh[..., 2:4] / 2
    return np.concatenate((center - half, center + half), axis=-1)


class YOLODetector:
    """DeepGHS single-class YOLOv8 detectors, in canonical image coordinates."""

    def __init__(self, kind: str, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        self.kind = kind
        version, self.confidence, self.iou = _YOLO[kind]
        path = f"{version}/model.onnx"
        folder = find_snapshot(f"deepghs/anime_{kind}_detection", path, roots=roots)
        self.runtime = OnnxSession(folder / path, provider)

    def predict_batch(self, images: Sequence[ImageView], *, confidence: float | None = None,
                      iou: float | None = None) -> list[list[DetectionBox]]:
        import cv2

        threshold = self.confidence if confidence is None else confidence
        nms = self.iou if iou is None else iou
        resized = [white_rgb(im).resize((640, 640), Image.Resampling.BICUBIC) for im in images]
        predictions = self.runtime.run_batch(_batch(resized))["output0"]
        result = []
        for raw, image in zip(predictions, images, strict=True):
            if raw.shape[0] != 5:
                raise ValueError(f"{self.kind}: expected [5,N], got {raw.shape}")
            rows = raw[:, raw[4] > threshold].T
            boxes = []
            if len(rows):
                xyxy = _corners(rows)
                xywh = xyxy.copy()
                xywh[:, 2:] = rows[:, 2:4]
                selected = cv2.dnn.NMSBoxes(xywh.tolist(), rows[:, 4].tolist(), threshold, nms)
                scale = np.array(image.size * 2) / 640
                for i in np.asarray(selected).ravel():
                    box = _box(self.kind, rows[i, 4], xyxy[i] * scale, image.size)
                    if box:
                        boxes.append(box)
            result.append(boxes)
        return result


class NudeNet:
    """Run the batched 320n graph and its fixed-batch NMS companion."""

    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        folder = find_snapshot("deepghs/nudenet_onnx", "320n.onnx", "nms-yolov8.onnx", roots=roots)
        self.runtime = OnnxSession(folder / "320n.onnx", provider)
        self.nms = OnnxSession(folder / "nms-yolov8.onnx", "cpu")
        meta = self.runtime.session.get_modelmeta().custom_metadata_map
        self.labels = ast.literal_eval(meta["names"])

    def predict_batch(self, images: Sequence[ImageView], *, confidence: float = .25,
                      iou: float = .45, topk: int = 100) -> list[list[DetectionBox]]:
        inputs = []
        for image in images:
            side = max(image.size)
            padded = Image.new("RGB", (side, side))
            padded.paste(white_rgb(image))
            inputs.append(padded.resize((320, 320), Image.Resampling.BILINEAR))
        outputs = self.runtime.run_batch(_batch(inputs))["output0"]
        config = np.asarray([topk, iou, confidence], np.float32)
        result = []
        for raw, image in zip(outputs, images, strict=True):
            selected = self.nms.run({"detection": raw[None], "config": config})["selected"][0]
            boxes = []
            for row in selected:
                idx = int(row[4:].argmax())
                coords = _corners(row) * (max(image.size) / 320)
                box = _box(self.labels[idx], row[4 + idx], coords, image.size)
                if box:
                    boxes.append(box)
            result.append(boxes)
        return result


class TextDetector:
    """The cached text model is DBNet++, not YOLO. It returns heatmaps, not OCR."""

    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        path = "dbnetpp_resnet50_fpnc_1200e_icdar2015/end2end.onnx"
        folder = find_snapshot("deepghs/text_detection", path, roots=roots)
        self.runtime = OnnxSession(folder / path, provider)

    def predict_batch(self, images: Sequence[ImageView], *, confidence: float = .05
                      ) -> list[list[DetectionBox]]:
        import cv2

        # Group equal 32-aligned shapes; avoid stretching the heatmaps.
        groups: dict[tuple[int, int], list] = {}
        result: list[list[DetectionBox]] = [[] for _ in images]
        for i, image in enumerate(images):
            rgb = white_rgb(image)
            ratio = max(1., sqrt(rgb.width * rgb.height) / 640)
            w, h = (max(1, int(axis / ratio)) for axis in rgb.size)
            size = ((w + 31) // 32 * 32, (h + 31) // 32 * 32)
            padded = Image.new("RGB", size)
            padded.paste(rgb.resize((w, h), Image.Resampling.BICUBIC))
            groups.setdefault(size, []).append((i, padded, w, h))
        for group in groups.values():
            batch = _batch([row[1] for row in group], _CLIP_MEAN, _CLIP_STD)
            maps = self.runtime.run_batch(batch)["output"]
            for (i, _, w, h), heat in zip(group, maps, strict=True):
                heat = heat[:h, :w]
                mask = (heat * 255).astype(np.uint8)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                scale = np.array(images[i].size * 2) / (w, h, w, h)
                for contour in contours:
                    x, y, dx, dy = cv2.boundingRect(contour)
                    score = heat[y:y + dy, x:x + dx].mean()
                    if score >= confidence:
                        coords = (x, y, x + dx, y + dy) * scale
                        box = _box("text", score, coords, images[i].size)
                        if box:
                            result[i].append(box)
                result[i].sort(key=lambda box: -box.score)
        return result
