"""CL Tagger v2.00: the external-data graph already exports logits."""

from . import LogitTagger
from ..preprocess import cl_tagger_v2


class CLTaggerV2(LogitTagger):
    model_id = family = "cl_tagger_v2"
    preprocess = staticmethod(cl_tagger_v2)
