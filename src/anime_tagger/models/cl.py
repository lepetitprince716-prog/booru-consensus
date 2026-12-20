"""CL Tagger 1.02 (not the SigLIP-based v2 model)."""

import numpy as np

from . import Tagger
from ..preprocess import cl_tagger_1_02
from ..types import RawPrediction


class CLTagger(Tagger):
    model_id = family = "cl_tagger_1_02"
    preprocess = staticmethod(cl_tagger_1_02)
    parity_outputs = ("output0",)

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        return self._prediction(outputs["output0"])
