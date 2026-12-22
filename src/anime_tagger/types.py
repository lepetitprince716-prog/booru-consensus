"""Data shared between the decoder, model adapters, fusion and region layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray = NDArray[np.float32]
RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class CanonicalImage:
    """Oriented, native-resolution sRGB pixels, with straight alpha if present."""

    image: Image.Image
    is_alpha_cutout: bool

    @property
    def has_real_alpha(self) -> bool:
        return self.image.mode == "RGBA"

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def composite_on(self, rgb_bg: RGB = (255, 255, 255)) -> Image.Image:
        """Return RGB at original size. Treat the returned pixels as read-only."""
        if not self.has_real_alpha:
            return self.image
        rgb = Image.new("RGB", self.size, rgb_bg)
        rgb.paste(self.image, mask=self.image.getchannel("A"))
        return rgb


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    onnx_path: Path
    vocab_path: Path
    preprocess: str
    output_kind: str  # sigmoid, logits, or two_stage


@dataclass(slots=True)
class RawPrediction:
    """Dense model-local columns. latency_ms measures all forward calls, not setup."""

    model_id: str
    logits: FloatArray
    probs: FloatArray
    embeddings: FloatArray | None = None
    aux_logits: dict[str, FloatArray] = field(default_factory=dict)
    selected_candidates: NDArray[np.int64] | None = None
    latency_ms: float = 0.0
    provider_used: str = ""
    logit_source: str = "native"


@dataclass(slots=True)
class UnifiedVocabulary:
    """index_map[m][j] is the canonical column for local output j of model m."""

    canonical_tags: tuple[str, ...]
    categories: tuple[str, ...]
    model_ids: tuple[str, ...]
    index_map: dict[str, NDArray[np.int32]]
    support_mask: NDArray[np.bool_]

    def align(self, model_id: str, values: FloatArray) -> FloatArray:
        """Project [B,T] to [B,V]; aliases get one vote, unsupported cells stay NaN."""
        ids = self.index_map[model_id]
        if values.ndim != 2 or values.shape[1] != len(ids):
            raise ValueError(f"{model_id}: expected [B,{len(ids)}], got {values.shape}")
        result = np.full((len(values), len(self.canonical_tags)), -np.inf, np.float32)
        np.maximum.at(result, (slice(None), ids), values)
        result[:, ~self.support_mask[self.model_ids.index(model_id)]] = np.nan
        return result


@dataclass(frozen=True, slots=True)
class DetectionBox:
    """Pixel coordinates in the oriented image, right/bottom exclusive."""

    label: str
    xyxy: tuple[float, float, float, float]
    score: float
    ocr_confidence: float | None = None
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class Style:
    """artist is None when no listed artist is a credible match; closest is always filled.

    confidence is the estimated chance that the first of closest is right. The cosine of two
    embeddings compares two images directly, including by artists the model has never seen.
    """

    artist: str | None
    confidence: float
    closest: dict[str, float]
    embedding: list[float]


@dataclass(slots=True)
class AuxiliarySignals:
    aesthetic_score: float | None = None
    aesthetic_percentile: float | None = None
    aesthetic_probs: dict[str, float] = field(default_factory=dict)
    teen: dict[str, float] = field(default_factory=dict)
    completeness: dict[str, float] = field(default_factory=dict)
    ccip: FloatArray | None = None
    detections: list[DetectionBox] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    style: Style | None = None


@dataclass(slots=True)
class TagResult:
    general: dict[str, float] = field(default_factory=dict)
    character: dict[str, float] = field(default_factory=dict)
    copyright: dict[str, float] = field(default_factory=dict)
    meta: dict[str, float] = field(default_factory=dict)
    rating: dict[str, float] = field(default_factory=dict)
    regions: list[DetectionBox] = field(default_factory=list)
    auxiliary: AuxiliarySignals = field(default_factory=AuxiliarySignals)
    provenance: dict[str, str] = field(default_factory=dict)
