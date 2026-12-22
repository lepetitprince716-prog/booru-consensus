"""Drawing-style identity: whose hand an illustration looks like, whatever it shows."""

from __future__ import annotations

from collections.abc import Sequence
import json

import numpy as np
from PIL import Image
from scipy.special import expit, logsumexp, softmax

from .image import ImageSource, load_canonical_image
from .runtime import DEFAULT_ROOTS, CacheRoots, OnnxSession, find_snapshot
from .types import CanonicalImage, FloatArray, Style

REPO = "Mooshie/kaloscope-web"  # 8-bit ONNX copy of heathcliff01/Kaloscope3.0-preview
GRAPH = "kaloscope3_v1_artist_web.onnx"
LABELS = "labels_v3.json"
SIZE = 512
_MEAN = np.array((.485, .456, .406), np.float32)
_STD = np.array((.229, .224, .225), np.float32)

# Printed by research/fit_style_gate.py.
GATE_WEIGHTS = np.array((.20793338, .86621105, .49212734, -.91452274))
GATE_BIAS = 4.91327375
GATE_CUT = .53272519


def prepare(source: ImageSource | CanonicalImage) -> np.ndarray:
    """Short side to 512, centre crop, ImageNet normalisation: [3,512,512]."""
    image = source if isinstance(source, CanonicalImage) else load_canonical_image(source)
    rgb = image.composite_on().convert("RGB")
    w, h = rgb.size
    if w <= h:
        size = SIZE, int(SIZE * h / w)
    else:
        size = int(SIZE * w / h), SIZE
    rgb = rgb.resize(size, Image.Resampling.BILINEAR)
    left, top = (round((side - SIZE) / 2) for side in size)
    crop = np.asarray(rgb.crop((left, top, left + SIZE, top + SIZE)), np.float32) / 255
    return ((crop - _MEAN) / _STD).transpose(2, 0, 1)


def gate_features(logits: FloatArray) -> np.ndarray:
    """[N,4]: top logit, log share of the top artist, lead over the second, log evidence."""
    top = np.sort(np.partition(logits, -2, axis=1)[:, -2:], axis=1).astype(float)
    evidence = logsumexp(logits.astype(float), axis=1)
    return np.column_stack((top[:, 1], top[:, 1] - evidence, top[:, 1] - top[:, 0], evidence))


class StyleReader:
    def __init__(self, provider: str = "auto", *, roots: CacheRoots = DEFAULT_ROOTS):
        folder = find_snapshot(REPO, GRAPH, LABELS, roots=roots)
        self.artists = tuple(json.loads((folder / LABELS).read_text("utf-8")))
        self.runtime = OnnxSession(folder / GRAPH, provider, parity_outputs=("style",))

    def predict_batch(self, images: Sequence[ImageSource | CanonicalImage]) -> list[Style]:
        out = self.runtime.run_batch(np.stack([prepare(im) for im in images]))
        confidence = expit(gate_features(out["logits"]) @ GATE_WEIGHTS + GATE_BIAS)
        results = []
        for vector, p, share in zip(out["style"], confidence, softmax(out["logits"], axis=1),
                                    strict=True):
            order = np.argsort(-share)[:5]
            artist = self.artists[order[0]] if p >= GATE_CUT else None
            results.append(Style(artist, float(p), {self.artists[i]: float(share[i]) for i in order},
                                 vector.tolist()))
        return results
