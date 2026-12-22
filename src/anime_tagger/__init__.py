"""Offline anime image tagging. ONNX dependencies are loaded only on demand."""

import sys

from .api import AnimeTagger, AnimeTaggerEngine, TaggingPipeline, TagResult
from .calibration import debias_asl_logits
from .consensus_net import CrossModelConsensusNet
from .dynamic_threshold import DynamicImageThreshold
from .image import load_canonical_image
from .meta_fusion import HierarchicalTagFusion
from .neural_refiner import VisualGatedGraphRefiner
from .ordinal import OrdinalCalibrator
from .presets import PRESETS, PresetSpec, compute_pareto_frontier
from .runtime import TAGGER_IDS, V2_SOTA_MODEL_IDS
from .types import (
    AuxiliarySignals,
    CanonicalImage,
    DetectionBox,
    ModelSpec,
    RawPrediction,
    Style,
    UnifiedVocabulary,
)

__all__ = [
    "AnimeTagger", "AnimeTaggerEngine", "TaggingPipeline", "TagResult", "AuxiliarySignals",
    "CanonicalImage", "DetectionBox", "ModelSpec", "RawPrediction", "Style",
    "UnifiedVocabulary",
    "TAGGER_IDS", "V2_SOTA_MODEL_IDS", "PRESETS", "PresetSpec", "HierarchicalTagFusion",
    "VisualGatedGraphRefiner", "OrdinalCalibrator", "DynamicImageThreshold", "compute_pareto_frontier",
    "CrossModelConsensusNet", "debias_asl_logits", "load_canonical_image",
]

# During CPython's -m resolution argv[0] is still "-m"; the corresponding
# original argument is the requested module, not a subcommand or an importer.
if sys.argv[:1] == ["-m"] and sys.orig_argv[-len(sys.argv)] == __name__:
    from .cli import main

    raise SystemExit(main())
