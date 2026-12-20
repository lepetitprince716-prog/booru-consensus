"""Mexes SAM3 INT8 and FP16 exports. Read the pre-Sigmoid head by default."""

import numpy as np

from . import Tagger
from ..preprocess import pixai_v10
from ..runtime import probability_logits
from ..types import RawPrediction


class PixAIV10(Tagger):
    model_id = family = "pixai_v10"
    preprocess = staticmethod(pixai_v10)
    # DynamicQuantizeLinear computes one activation scale for the whole tensor.
    # Do not let unrelated batch neighbors change a tag's score.
    max_batch_size = 1

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        if self.logit_source == "inverse_sigmoid":
            probs = outputs["prediction"]
            return self._prediction(probability_logits(probs), probs=probs)
        return self._prediction(outputs[self.runtime.output_names[0]])


class PixAIV10FP16(PixAIV10):
    model_id = family = "pixai_v10_fp16"
    # No DynamicQuantizeLinear across the batch on CUDA; cap CPU to B=1 because
    # 1008x1008 FP16 batching degrades severely on CPU (>95s/img at B=4 vs ~20s/img at B=1).
    max_batch_size = 4
    cpu_max_batch_size = 1
