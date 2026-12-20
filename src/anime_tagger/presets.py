"""Deployment policies. Measure a frontier on the target hardware before choosing."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class PresetSpec:
    name: Literal["fast", "balanced", "ultra"]
    models: tuple[str, ...]
    use_chirality_tta: bool
    use_roi_tta: bool
    use_meta_fusion: bool
    use_neural_refiner: bool
    use_ordinal: bool
    use_ontology_decoder: bool
    default_profile: str
    fallback_order: tuple[str, ...]

    def resolve(self, available):
        cached = set(available)
        if "pixai_v10_fp16" in cached:
            cached.discard("pixai_v10")  # same backbone, different quantization
        ranked = dict.fromkeys((*self.models, *self.fallback_order))
        chosen = tuple(m for m in ranked if m in cached)
        if not chosen:
            raise ValueError("no compatible cached model for " + self.name)
        return chosen if self.name == "ultra" else chosen[:len(self.models)]


_FAST = ("haruka_tagger", "animetimm_caformer_b36")
_BALANCED = ("haruka_tagger", "pixai_v10_fp16", "animetimm_caformer_b36", "cl_tagger_v2")
_FULL = (*_BALANCED, "dtq_l16", "animetimm_eva02_large", "wd_eva02_2026_canary",
         "kagami_24k", "camie_v2", "wd14_swinv2_v3", "dtq_b16", "pixai_v09",
         "cl_tagger_1_02", "wd14_eva02_large", "wd14_vit_large_v3", "wd14_convnext_v3")
_FALLBACK = tuple(dict.fromkeys(("wd14_swinv2_v3", "wd14_convnext_v3", "pixai_v09",
                                 "dtq_b16", "cl_tagger_1_02", "pixai_v10", *_FULL)))

PRESETS = {
    "fast": PresetSpec("fast", _FAST, False, False, False, False, False, True,
                       "balanced_f1", _FALLBACK),
    "balanced": PresetSpec("balanced", _BALANCED, True, False, True, True, False, True,
                           "balanced_f1", _FALLBACK),
    "ultra": PresetSpec("ultra", _FULL, True, True, True, True, True, True,
                        "balanced_f1", ("pixai_v10",)),
}


def compute_pareto_frontier(eval_records, *, accuracy="accuracy", latency="latency_ms"):
    """Maximize accuracy and minimize latency, preserving exact ties and input metadata."""
    records = sorted(eval_records, key=lambda r: (r[latency], -r[accuracy]))
    frontier, best = [], -float("inf")
    for ms, same_cost in groupby(records, key=lambda r: r[latency]):
        group = list(same_cost)
        if not isfinite(ms) or ms < 0 or not all(isfinite(r[accuracy]) for r in group):
            raise ValueError("expected finite accuracy and nonnegative finite latency")
        score = group[0][accuracy]
        if score > best:
            frontier.extend(r for r in group if r[accuracy] == score)
            best = score
    return frontier
