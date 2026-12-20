"""Kagami's onnx/model.onnx is the logit export, not model_prob.onnx."""

from . import LogitTagger
from ..preprocess import kagami_24k


class Kagami24k(LogitTagger):
    model_id = family = "kagami_24k"
    preprocess = staticmethod(kagami_24k)
    # Native B=2 changes FP16 rounding (observed max |delta logit| = 0.015625).
    # Keep outputs invariant to batch size, including global vs. TTA requests.
    max_batch_size = 1
