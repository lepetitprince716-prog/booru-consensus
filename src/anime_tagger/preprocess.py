"""Model-native geometry and pixel contracts. Batch dimension is always present."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from .image import ImageView, load_canonical_image, white_rgb
from .types import CanonicalImage, FloatArray, RGB

_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_IMAGENET_PAD = (124, 116, 104)
_MEAN = np.array((0.485, 0.456, 0.406), np.float32)
_STD = np.array((0.229, 0.224, 0.225), np.float32)


def _center(image: Image.Image, side: int, fill: RGB) -> Image.Image:
    if image.size == (side, side):
        return image
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def _wd_image(image: Image.Image, interpolation: str) -> Image.Image:
    scale = 448 / max(image.size)
    size = tuple(max(1, round(axis * scale)) for axis in image.size)
    method = interpolation.upper()
    if method == "INTER_AREA":
        import cv2

        resized = Image.fromarray(cv2.resize(np.asarray(image), size, interpolation=cv2.INTER_AREA))
    elif method in ("BICUBIC", "LANCZOS"):
        resized = image.resize(size, Image.Resampling[method])
    else:
        raise ValueError(f"Unknown WD interpolation: {interpolation}")
    return _center(resized, 448, _WHITE)


def wd14(images: Sequence[ImageView], *, interpolation: str = "bicubic") -> FloatArray:
    """Resize content first, then white-pad; WD normalizes inside the graph."""
    batch = np.stack([np.asarray(_wd_image(white_rgb(im), interpolation)) for im in images])
    return np.ascontiguousarray(batch[..., ::-1], dtype=np.float32)


def wd14_norm(images: Sequence[ImageView], *, interpolation: str = "bicubic") -> FloatArray:
    """WD14 NHWC BGR scaled to [-1, 1] for exports without in-graph normalization."""
    return np.ascontiguousarray(wd14(images, interpolation=interpolation) / 127.5 - 1.0, dtype=np.float32)


def _camie_image(image: Image.Image) -> Image.Image:
    # Camais03's ONNX app truncates (rather than rounds) the shorter dimension.
    ratio = image.width / image.height
    size = (512, max(1, int(512 / ratio))) if ratio > 1 else (max(1, int(512 * ratio)), 512)
    return _center(image.resize(size, Image.Resampling.LANCZOS), 512, _IMAGENET_PAD)


def camie_v2(images: Sequence[ImageView]) -> FloatArray:
    batch = np.stack([np.asarray(_camie_image(white_rgb(im))) for im in images], dtype=np.float32)
    batch /= 255
    batch -= _MEAN
    batch /= _STD
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))


def pixai_v09(images: Sequence[ImageView]) -> FloatArray:
    # preprocess.json specifies a direct bilinear warp, not a letterbox.
    batch = np.stack([
        np.asarray(white_rgb(im).resize((448, 448), Image.Resampling.BILINEAR))
        for im in images
    ], dtype=np.float32)
    return np.ascontiguousarray((batch / 127.5 - 1).transpose(0, 3, 1, 2))


def cl_tagger_1_02(images: Sequence[ImageView]) -> FloatArray:
    # celll1/tagutl onnx_predict.py: unlike WD, pad at source size, then resize.
    def prepare(view: ImageView) -> np.ndarray:
        rgb = white_rgb(view)
        square = _center(rgb, max(rgb.size), _WHITE)
        return np.asarray(square.resize((448, 448), Image.Resampling.BICUBIC))[..., ::-1]

    batch = np.stack([prepare(im) for im in images], dtype=np.float32)
    return np.ascontiguousarray((batch / 127.5 - 1).transpose(0, 3, 1, 2))


def _rgb_channels(view: ImageView):
    # The Kagami, DTQ and PixAI 1.0 references use PIL convert("RGB"), not
    # an alpha composite onto the padding color.
    image = view if isinstance(view, CanonicalImage) else load_canonical_image(view)
    return image.image.convert("RGB") if image.has_real_alpha else image.image


def _letterbox_batch(images, side, pad, *, resize=Image.Resampling.BICUBIC,
                     rounding=round, mean=.5, std=.5, bgr=False, rgb=_rgb_channels,
                     final_side=None):
    pixels = []
    for view in images:
        image = rgb(view)
        scale = side / max(image.size)
        size = tuple(max(1, rounding(axis * scale)) for axis in image.size)
        square = _center(image.resize(size, resize), side, pad)
        if final_side is not None:
            square = square.resize((final_side, final_side), Image.Resampling.BICUBIC)
        pixels.append(np.asarray(square))
    x = np.stack(pixels, dtype=np.float32)
    x /= 255
    x -= mean
    x /= std
    if bgr:
        x = x[..., ::-1]
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def haruka_tagger(images: Sequence[ImageView]) -> FloatArray:
    return _letterbox_batch(images, 448, _WHITE, rounding=int, mean=_MEAN, std=_STD, rgb=white_rgb)


def kagami_24k(images: Sequence[ImageView]) -> FloatArray:
    return _letterbox_batch(images, 448, _WHITE, bgr=True)


def dtq_b16(images: Sequence[ImageView]) -> FloatArray:
    # DanbooruTagQuery src/transforms.py: val_transforms uses torchvision F.resize.
    return _letterbox_batch(images, 448, _BLACK, rounding=int, resize=Image.Resampling.BILINEAR,
                            mean=_MEAN, std=_STD)


def pixai_v10(images: Sequence[ImageView]) -> FloatArray:
    return _letterbox_batch(images, 1008, _BLACK)


def animetimm(images: Sequence[ImageView], *, side: int, mean, std) -> FloatArray:
    """dbv4-full test pipeline: bilinear PadToSize, then bicubic resize of the square."""
    return _letterbox_batch(images, 512, _WHITE, resize=Image.Resampling.BILINEAR,
                            rgb=white_rgb, final_side=side, mean=mean, std=std)


def cl_tagger_v2(images: Sequence[ImageView]) -> FloatArray:
    """SigLIP2 v2_00 uses a direct RGB warp, unlike CL 1.02's BGR square."""
    batch = np.stack([
        np.asarray(_rgb_channels(im).resize((384, 384), Image.Resampling.BICUBIC))
        for im in images
    ], dtype=np.float32)
    return np.ascontiguousarray((batch / 127.5 - 1).transpose(0, 3, 1, 2))


def yolo_geometry(size: tuple[int, int]):
    """Ultralytics' letterbox gain, unpadded shape and integer left/top border."""
    gain = 640 / max(size)
    w, h = (max(1, round(n * gain)) for n in size)
    return gain, (w, h), ((640 - w) // 2, (640 - h) // 2)


def yolo26m_body(images: Sequence[ImageView]) -> FloatArray:
    import cv2

    batch = np.full((len(images), 3, 640, 640), 114, np.float32)
    for row, view in zip(batch, images, strict=True):
        rgb = white_rgb(view)
        _, (w, h), (x, y) = yolo_geometry(rgb.size)
        resized = cv2.resize(np.asarray(rgb), (w, h), interpolation=cv2.INTER_LINEAR)
        row[:, y:y + h, x:x + w] = resized.transpose(2, 0, 1)
    batch /= 255
    return batch
