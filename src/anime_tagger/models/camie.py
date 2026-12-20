"""Camie v2: keep both complete stages and the indices actually refined."""

import numpy as np

from . import Tagger
from ..preprocess import camie_v2
from ..types import RawPrediction


class CamieV2(Tagger):
    model_id = family = "camie_v2"
    preprocess = staticmethod(camie_v2)
    parity_outputs = ("initial_predictions", "refined_predictions")

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        initial = outputs["initial_predictions"]
        refined = outputs["refined_predictions"]
        return self._prediction(
            refined, embeddings=outputs.get("embedding"),
            aux_logits={"initial_logits": initial, "refined_logits": refined},
            selected_candidates=outputs["selected_candidates"],
        )
