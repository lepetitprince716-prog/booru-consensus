"""WD14 v3 SwinV2, EVA02 Large and ConvNeXt, including DeepGHS embedding graphs."""

from collections.abc import Sequence

import numpy as np

from . import Tagger
from ..image import ImageView
from ..preprocess import wd14, wd14_norm
from ..runtime import probability_logits
from ..types import FloatArray, ModelSpec, RawPrediction


class WD14(Tagger):
    model_id = "wd14_swinv2_v3"
    family = "wd14"

    def __init__(self, model: ModelSpec | str | None = None, *,
                 interpolation: str = "bicubic", **options):
        self.interpolation = interpolation
        super().__init__(model, **options)

    def preprocess(self, images: Sequence[ImageView]) -> FloatArray:
        return wd14(images, interpolation=self.interpolation)

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        # Embedding node names differ across architectures; the exported order is fixed.
        primary, *rest = outputs.values()
        embedding = rest[0] if rest else None
        if self.logit_source == "inverse_sigmoid":
            return self._prediction(probability_logits(primary), probs=primary, embeddings=embedding)
        return self._prediction(primary, embeddings=embedding)


class WD14Normalized(WD14):
    model_id = "wd_eva02_2026_canary"
    family = "wd14_norm"

    def preprocess(self, images: Sequence[ImageView]) -> FloatArray:
        return wd14_norm(images, interpolation=self.interpolation)
