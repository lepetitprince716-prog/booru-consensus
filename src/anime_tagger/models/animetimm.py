"""AnimeTIMM dbv4-full ONNX exports with checkpoint-specific test transforms."""

from collections.abc import Sequence
import json

import numpy as np

from . import LogitTagger
from ..image import ImageView
from ..preprocess import animetimm
from ..types import FloatArray, ModelSpec


class AnimeTIMM(LogitTagger):
    model_id = "animetimm_caformer_b36"
    family = "animetimm"

    def __init__(self, model: ModelSpec | str | None = None, **options):
        super().__init__(model, **options)
        path = self.spec.vocab_path.with_name("preprocess.json")
        pad, resize, crop, tensor, norm = json.loads(path.read_text(encoding="utf-8"))["test"]
        # The square resize makes the same-size center crop a no-op.
        self.side = crop["size"][0]
        square = [self.side, self.side]
        if (pad != {"type": "pad_to_size", "size": [512, 512],
                    "background_color": "white", "interpolation": "bilinear"}
                or resize["type"] != "resize" or resize["interpolation"] != "bicubic"
                or resize["size"] not in (self.side, square)
                or crop != {"type": "center_crop", "size": square}
                or tensor["type"] != "maybe_to_tensor" or norm["type"] != "normalize"):
            raise ValueError(f"Unsupported AnimeTIMM test pipeline: {path}")
        self.mean = np.asarray(norm["mean"], np.float32)
        self.std = np.asarray(norm["std"], np.float32)

    def preprocess(self, images: Sequence[ImageView]) -> FloatArray:
        return animetimm(images, side=self.side, mean=self.mean, std=self.std)
