"""DeepGHS PixAI v0.9 exports all three heads, so no graph rewrite is needed."""

from . import LogitTagger
from ..preprocess import pixai_v09


class PixAI(LogitTagger):
    model_id = family = "pixai_v09"
    preprocess = staticmethod(pixai_v09)
