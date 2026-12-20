"""Decode once, orient, and color-manage before making any model-specific view."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from os import PathLike
from typing import BinaryIO
import warnings

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .types import CanonicalImage

ImageSource = str | PathLike[str] | bytes | BinaryIO | Image.Image
ImageView = CanonicalImage | Image.Image


@lru_cache(maxsize=16)
def _to_srgb(profile: bytes, mode: str) -> ImageCms.ImageCmsTransform:
    src = ImageCms.ImageCmsProfile(BytesIO(profile))
    return ImageCms.buildTransform(src, ImageCms.createProfile("sRGB"), mode, "RGB")


def _canonicalize(source: Image.Image) -> CanonicalImage:
    img = ImageOps.exif_transpose(source)
    profile = img.info.get("icc_profile")
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode in ("P", "RGB") and "transparency" in img.info
    )
    alpha = None
    if has_alpha:
        if img.mode in ("P", "RGB"):
            img = img.convert("RGBA")  # expand tRNS before color conversion
        alpha = img.getchannel("A")
        img = img.getchannel("L") if img.mode == "LA" else img.convert("RGB")
    elif img.mode.startswith("I;16"):
        # Pillow's convert("L") clips instead of scaling 16-bit luminance.
        img = Image.fromarray(((np.asarray(img, np.uint32) + 128) // 257).astype(np.uint8))
    elif img.mode not in ("RGB", "CMYK", "L", "LAB"):
        img = img.convert("L" if img.mode == "1" else "RGB")

    if profile:
        try:
            img = ImageCms.applyTransform(img, _to_srgb(profile, img.mode))
        except (ImageCms.PyCMSError, OSError, ValueError, TypeError) as exc:
            warnings.warn(f"Ignoring invalid ICC profile: {exc}", RuntimeWarning, stacklevel=2)
    if img.mode != "RGB":
        img = img.convert("RGB")
    # A crop of this image must not reapply the source ICC profile or tRNS.
    img.info.pop("icc_profile", None)
    img.info.pop("transparency", None)
    cutout = False
    if alpha is not None:
        img.putalpha(alpha)
        cutout = sum(alpha.histogram()[:6]) * 20 >= img.width * img.height
    return CanonicalImage(img, cutout)


def load_canonical_image(source: ImageSource) -> CanonicalImage:
    """Accept an encoded buffer, file, path or PIL image; never close a caller's PIL image."""
    if isinstance(source, Image.Image):
        return _canonicalize(source)
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
        return _canonicalize(image)


def white_rgb(view: ImageView) -> Image.Image:
    image = view if isinstance(view, CanonicalImage) else load_canonical_image(view)
    return image.composite_on()
