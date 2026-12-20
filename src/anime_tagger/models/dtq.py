"""DINOv3 ViT-B/16 and L/16 with per-tag cross-attention query heads."""

from . import LogitTagger
from ..preprocess import dtq_b16


class DanbooruTagQuery(LogitTagger):
    model_id = family = "dtq_b16"
    preprocess = staticmethod(dtq_b16)
    # 11,424 queries attend to all patches; bound activation memory for TTA.
    max_batch_size = 2


class DanbooruTagQueryL16(DanbooruTagQuery):
    model_id = family = "dtq_l16"
