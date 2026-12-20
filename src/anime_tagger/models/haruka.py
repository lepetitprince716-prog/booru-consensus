"""The Haruka ONNX export has only a logits head, not the PyTorch heatmaps."""

from . import LogitTagger
from ..preprocess import haruka_tagger


class HarukaTagger(LogitTagger):
    model_id = family = "haruka_tagger"
    preprocess = staticmethod(haruka_tagger)
