"""Dense tagger interface. Create once, then pass batches of images or crops."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..image import ImageView
from ..runtime import SURGERY_DIR, OnnxSession, ensure_logit_onnx, get_model_spec
from ..types import FloatArray, ModelSpec, RawPrediction
from ..vocab import load_model_vocab


class Tagger:
    model_id: str
    family: str
    parity_outputs: tuple[str, ...] = ()
    max_batch_size: int | None = None
    cpu_max_batch_size: int | None = None

    def __init__(self, model: ModelSpec | str | None = None, *, provider: str = "auto",
                 threads: int | None = None, surgery: bool = True,
                 surgery_dir: str | Path = SURGERY_DIR):
        self.spec = model if isinstance(model, ModelSpec) else get_model_spec(model or self.model_id)
        if self.spec.preprocess != self.family:
            raise ValueError(f"Wrong driver for {self.spec.model_id}: {self.family}")
        self.model_id = self.spec.model_id
        self.tags, self.categories = load_model_vocab(self.spec)
        path = self.spec.onnx_path
        self.logit_source = "native"
        if self.spec.output_kind == "sigmoid":
            if surgery:
                path = ensure_logit_onnx(path, surgery_dir)
                if path == self.spec.onnx_path:
                    raise ValueError(f"No terminal Sigmoid found: {path}")
                self.logit_source = "pre_sigmoid"
            else:
                self.logit_source = "inverse_sigmoid"
        self.runtime = OnnxSession(path, provider, threads=threads, parity_outputs=self.parity_outputs)
        if not self.parity_outputs:
            self.runtime.parity_outputs = self.runtime.output_names[:1]
        if self.logit_source == "inverse_sigmoid":
            self.runtime.probability_output = self.runtime.output_names[0]

    def predict_batch(self, images: Sequence[ImageView]) -> RawPrediction:
        batch_limit = self.max_batch_size
        if (self.cpu_max_batch_size is not None
                and self.runtime.provider_used == "CPUExecutionProvider"):
            batch_limit = (self.cpu_max_batch_size if batch_limit is None
                           else min(batch_limit, self.cpu_max_batch_size))
        outputs = self.runtime.run_batch(self.preprocess(images), max_batch_size=batch_limit)
        prediction = self.decode(outputs)
        if prediction.logits.shape != (len(images), len(self.tags)):
            raise ValueError(f"{self.model_id}: {prediction.logits.shape} does not match "
                             f"{len(images)} images and {len(self.tags)} tags")
        return prediction

    def _prediction(self, logits: FloatArray, *, probs: FloatArray | None = None,
                    embeddings: FloatArray | None = None, **extra) -> RawPrediction:
        return RawPrediction(
            model_id=self.model_id, logits=logits, probs=expit(logits) if probs is None else probs,
            embeddings=embeddings, latency_ms=self.runtime.latency_ms,
            provider_used=self.runtime.provider_used, logit_source=self.logit_source, **extra,
        )

    def preprocess(self, images: Sequence[ImageView]) -> FloatArray:
        raise NotImplementedError

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        raise NotImplementedError


class LogitTagger(Tagger):
    """Native logits, optionally accompanied by DeepGHS probabilities and features."""

    parity_outputs = ("logits",)

    def decode(self, outputs: dict[str, np.ndarray]) -> RawPrediction:
        return self._prediction(outputs["logits"], probs=outputs.get("prediction"),
                                embeddings=outputs.get("embedding"))


def load_model(model: ModelSpec | str, **options):
    from .animetimm import AnimeTIMM
    from .camie import CamieV2
    from .cl import CLTagger
    from .cl_v2 import CLTaggerV2
    from .dtq import DanbooruTagQuery, DanbooruTagQueryL16
    from .haruka import HarukaTagger
    from .kagami import Kagami24k
    from .pixai import PixAI
    from .pixai_v10 import PixAIV10, PixAIV10FP16
    from .wd import WD14, WD14Normalized
    from .yolo26m import YOLO26mBody

    spec = get_model_spec(model) if isinstance(model, str) else model
    drivers = {driver.family: driver for driver in (
        WD14, WD14Normalized, CamieV2, PixAI, CLTagger, HarukaTagger, Kagami24k, DanbooruTagQuery,
        PixAIV10, PixAIV10FP16, AnimeTIMM, DanbooruTagQueryL16, CLTaggerV2, YOLO26mBody,
    )}
    return drivers[spec.preprocess](spec, **options)
