"""Plan views in native, half-open pixel coordinates before model preprocessing."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from PIL import ImageOps

from .image import ImageView, load_canonical_image
from .types import CanonicalImage

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    xyxy: Box
    score: float
    ocr_confidence: float | None = None
    truncated: bool = False

    def __post_init__(self):
        x, y, r, b = self.xyxy
        if not all(map(math.isfinite, self.xyxy)) or r <= x or b <= y:
            raise ValueError("expected a finite positive-area box")
        if not 0 <= self.score <= 1:
            raise ValueError("invalid detection confidence")


@dataclass(frozen=True)
class View:
    kind: str
    box: tuple[int, int, int, int]
    score: float = 1.

    def extract(self, image: ImageView) -> ImageView:
        if self.kind == "global":
            return image
        pixels = image.image if isinstance(image, CanonicalImage) else image
        crop = ImageOps.mirror(pixels) if self.kind == "hflip" else pixels.crop(self.box)
        if isinstance(image, CanonicalImage):
            if image.has_real_alpha and self.kind != "hflip":
                # The transparent fraction may differ from the full canvas.
                return load_canonical_image(crop)
            return CanonicalImage(crop, image.is_alpha_cutout)
        return crop


def horizontal_flip(image: ImageView) -> ImageView:
    return View("hflip", (0, 0, *image.size)).extract(image)


@dataclass(frozen=True)
class BatchROIViews:
    """Plans include global; crops and index share the flattened non-global order."""

    plans: tuple[tuple[View, ...], ...]
    crops: list[ImageView]
    index: list[tuple[int, str, float]]


def default_view_budget(hflip):
    # Reserve the flip slot even in mixed ensembles: removing it must leave
    # exactly the crops that a non-flipping backbone cached independently.
    return 7 + int(hflip)


def build_batch_roi_views(images, detections_per_image, *, hflip=False, tiles=True,
                          regions=True, max_views=None) -> BatchROIViews:
    """Reuse native boxes. Pass crops directly to the model's batched preprocessor."""
    plans, crops, index = [], [], []
    for i, (image, boxes) in enumerate(zip(images, detections_per_image, strict=True)):
        plan = plan_views(image.size, boxes, hflip=hflip, tiles=tiles, regions=regions,
                          max_views=max_views)
        plans.append(plan)
        for view in plan[1:]:
            crops.append(view.extract(image))
            index.append((i, view.kind, view.score))
    return BatchROIViews(tuple(plans), crops, index)


def area(b: Box):
    return (b[2] - b[0]) * (b[3] - b[1])


def intersection(a: Box, b: Box):
    return (max(0., min(a[2], b[2]) - max(a[0], b[0]))
            * max(0., min(a[3], b[3]) - max(a[1], b[1])))


def iou(a: Box, b: Box):
    overlap = intersection(a, b)
    return overlap / (area(a) + area(b) - overlap)


def plan_views(size: tuple[int, int], detections: Iterable[Detection] = (), *,
               hflip=True, tiles=True, regions=True, max_views=None) -> tuple[View, ...]:
    """Plan global, flip, long-axis tiles and confidence/size-ranked ROIs.

    Three squares cannot cover aspect > 3. The global view retains the gaps.
    """
    w, h = size
    short, long = min(size), max(size)
    if max_views is None:
        max_views = default_view_budget(hflip)
    if short <= 0 or not 1 <= max_views <= 8:
        raise ValueError("expected positive image size and 1..8 views")
    frame = (0, 0, w, h)
    views = [View("global", frame)]
    if hflip:
        views.append(View("hflip", frame))
    if tiles and long / short > 1.35:
        # Switch to three before a pair would lose its 25% overlap.
        span = long - short
        offsets = (0, span) if long / short <= 1.75 else (0, span // 2, span)
        for offset in offsets:
            x, y = (offset, 0) if w > h else (0, offset)
            views.append(View("tile", (x, y, x + short, y + short)))
    if not regions or len(views) >= max_views:
        return tuple(views[:max_views])

    expansion = {"head": 1.45, "hand": 1.60, "foot": 1.35}
    candidates, heads = [], []
    for det in detections:
        if det.score < .45:
            continue
        x, y, r, b = det.xyxy
        x, y, r, b = max(x, 0), max(y, 0), min(w, r), min(h, b)
        if r <= x or b <= y:
            continue
        label = kind = det.label.lower()
        if kind == "face":
            kind = "head"
        elif kind == "person" and b > .82 * h and b - y > .55 * h:
            kind, y = "foot", b - .25 * (b - y)
        length = max(r - x, b - y)
        if kind not in expansion or not 96 <= length < .38 * long or short < 96:
            continue
        side = min(short, round(expansion[kind] * length))
        left = min(w - side, max(0, round((x + r - side) / 2)))
        top = min(h - side, max(0, round((y + b - side) / 2)))
        view = View(kind, (left, top, left + side, top + side), det.score)
        box = (x, y, r, b)
        if label == "head":
            heads.append(box)
        candidates.append((det.score * math.sqrt(area(box)), view, box if label == "face" else None))
    for _, view, face in sorted(candidates, key=lambda item: -item[0]):
        # Class-wise NMS retains a small face nested in its own head. IoU
        # alone misses this, double-counting evidence and disabling solo debleed.
        if face and any(intersection(face, head) >= .8 * area(face) for head in heads):
            continue
        if any(iou(view.box, v.box) > .70 for v in views):
            continue
        views.append(view)
        if len(views) == max_views:
            break
    return tuple(views)
