"""Reusable offline inference. Fit artifacts separately; never learn from a tag request."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cached_property
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit, softmax

from .auxiliary import (RATINGS, ConformalRiskControl, LexicalBuckets, RatingStacker,
                        analyze_scene, rating_risk)
from .calibration import LogOddsCalibrator, debias_asl_logits
from .compiler import TagCompiler, _QUALITY
from .consensus_net import CrossModelConsensusNet
from .context_graph import ContextualRefiner
from .decoder import Decoded, OntologyDecoder
from .dynamic_threshold import DynamicImageThreshold
from .fusion import FusionPooler
from .image import ImageSource, load_canonical_image
from .meta_fusion import HierarchicalTagFusion, disagreement
from .models import load_model
from .models.detectors import (CCIP, AnimeCompleteness, AnimeTeen, DBAesthetic, NudeNet,
                               TextDetector, YOLODetector)
from .neural_refiner import VisualGatedGraphRefiner, evidence_clamp
from .ordinal import OrdinalCalibrator
from .presets import PRESETS, PresetSpec
from .residual import PCAWhitening, ResidualCorrector
from .runtime import (DEFAULT_ROOTS, SURGERY_DIR, TAGGER_IDS, CacheRoots, discover_models,
                      get_model_spec)
from .spatial import SpatialRouter
from .style import StyleReader
from .thresholds import PROFILES, Thresholds
from .types import AuxiliarySignals, CanonicalImage, DetectionBox, ModelSpec, Style
from .types import TagResult as _TagResult
from .views import Detection, default_view_budget, plan_views
from .vocab import build_unified_vocabulary

CAPTION_PROFILES = ("danbooru_closed", "minimal_pruned", "anima_s4")
FIXED_STAGES = ("B3", "B3+", "B3++", "B4-chirality", "B4", "B4+")
DETECTOR_IDS = ("yolo26m_body", "person", "head", "face", "eye", "hand", "nudenet", "text")
AUXILIARY = {"teen": AnimeTeen, "completeness": AnimeCompleteness,
             "aesthetic": DBAesthetic, "ccip": CCIP, "style": StyleReader}


def _detector(name, roots, provider, threads):
    if name == "yolo26m_body":
        return load_model(get_model_spec(name, roots), provider=provider, threads=threads)
    if name == "nudenet":
        return NudeNet(provider, roots=roots)
    if name == "text":
        return TextDetector(provider, roots=roots)
    return YOLODetector(name, provider, roots=roots)


def _checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_files(folder, files, names=None):
    for name in (files if names is None else names):
        if (Path(name).name != name or name not in files
                or _checksum(folder / name) != files[name]):
            raise ValueError(f"artifact checksum failed: {name}")


def _cooccurrence_sha256(source):
    """Hash the source NPZ, or a deterministic archive for an in-memory graph."""
    if isinstance(source, Mapping):
        with BytesIO() as stream:
            np.savez(stream, **dict(sorted(source.items())))
            return hashlib.sha256(stream.getbuffer()).hexdigest()
    return _checksum(Path(source))


def _load_residual(data):
    """Older v1 heads used raw disagreement and an unbounded linear step."""
    if ("d_mean" in data) != ("d_std" in data):
        raise ValueError("incomplete residual standardization")
    return ResidualCorrector(PCAWhitening(data["center"], data["projection"]),
                             data["tag_ids"], data["v"], data["b"],
                             data.get("d_mean"), data.get("d_std"),
                             float(data["max_delta"]) if "max_delta" in data else None)


def _context_for_vocab(source, vocab):
    model = source if isinstance(source, ContextualRefiner) else ContextualRefiner.load(source)
    if model.canonical_tags != vocab.canonical_tags or model.vocab_categories != vocab.categories:
        raise ValueError("context vocabulary order mismatch")
    return model


def _load_context(folder, meta, vocab, cooccurrence=None):
    files = meta["files"]
    names = ("context_refiner.npz", "context_refiner.json")
    if not any(name in files for name in names):
        if cooccurrence is not None:
            raise ValueError("bundle has no fitted context refiner")
        return None
    _verify_files(folder, files, names)
    if cooccurrence is not None and _cooccurrence_sha256(cooccurrence) != meta.get("cooccurrence_sha256"):
        raise ValueError("artifact cooccurrence checksum mismatch")
    return _context_for_vocab(folder / "context_refiner", vocab)


def _check_layout(meta, vocab, ontology):
    columns = json.dumps([vocab.canonical_tags, vocab.categories], sort_keys=True).encode()
    if (tuple(meta["models"]) != vocab.model_ids or
            hashlib.sha256(columns).hexdigest() != meta["vocab_hash"]):
        raise ValueError("artifact model or vocabulary order mismatch")
    if ontology is not None and "ontology_sha256" in meta:
        if _checksum(Path(ontology)) != meta["ontology_sha256"]:
            raise ValueError("artifact ontology mismatch")


def _load_ensemble(folder, meta, vocab, decision, use_residual, use_context, cooccurrence):
    """Read the v1 tournament export without importing training code or its datasets."""
    files = ["ensemble.npz"]
    for stem in (*vocab.model_ids, decision):
        files.extend((stem + ".json", stem + ".npz"))
    _verify_files(folder, meta["files"], files)
    cals = {name: LogOddsCalibrator.load(folder / name) for name in vocab.model_ids}
    thresholds = Thresholds.load(folder / decision)
    gamma = meta["gamma"]
    with np.load(folder / "ensemble.npz", allow_pickle=False) as data:
        if not np.array_equal(data["support"], vocab.support_mask):
            raise ValueError("artifact support mask mismatch")
        cat = np.searchsorted(data["categories"], vocab.categories)
        pool = FusionPooler(data["support"], data["prior"],
                            data[gamma + "_weights"][:, thresholds.strata.index],
                            data[gamma + "_R"], category_index=cat,
                            use_correlation_gain=gamma == "correlated")
        head = _load_residual(data) if use_residual else None
        stacker = RatingStacker(data["rating_w"], data["rating_b"], "logits",
                                int(data["rating_heads"]))
        risk = ConformalRiskControl(*(float(data[k]) for k in
                                      ("pass_below", "fail_above", "fn_bound", "fp_bound")))
    context = _load_context(folder, meta, vocab, cooccurrence) if use_context else None
    return cals, pool, thresholds, head, stacker, risk, meta["asl"], context


def _head_ids(heads, key, width, vocab_size):
    ids = heads.get(key)
    if (ids is None or ids.shape != (width,) or ids.dtype.kind not in "iu"
            or (ids < 0).any() or (ids >= vocab_size).any() or len(np.unique(ids)) != width):
        raise ValueError(f"invalid bundle {key}")
    return ids


def _load_consensus(folder, meta, fusion):
    """Shared manifest contract for research replay and the standalone API."""
    info = meta.get("consensus", {})
    version = info.get("feature_version", 1)
    name = CrossModelConsensusNet.filename(version)
    if info and info.get("view") not in ("B3", "B4-chirality", "B4"):
        raise ValueError("invalid consensus view")
    if not info.get("active"):
        if ({"consensus.npz", "consensus_net.npz"}.intersection(meta["files"])
                or "B3++" in (meta.get("selected"), meta.get("fusion_anchor"))):
            raise ValueError("missing or inactive consensus head")
        return None
    if name not in meta["files"] or fusion is None:
        raise ValueError("incomplete bundle checksum manifest: consensus")
    net = CrossModelConsensusNet.load(folder / name)
    cats = fusion.strata.categories[fusion.strata.index]
    if (not net.active or net.feature_version != version
            or not np.array_equal(net.support, fusion.base.support)
            or not np.array_equal(net.prior, fusion.base.prior)
            or not np.array_equal(net.general, cats == "general")
            or not np.array_equal(net.character, cats == "character")):
        raise ValueError("consensus head disagrees with fusion layout")
    return net


def _model_views(crops, plans, slices, options):
    """Match per-backbone cache coverage before inference, not after pooling."""
    if options is None or all(options):
        return crops, plans, slices
    flip, roi = options
    selected, local, spans = [], [], []
    for plan, span in zip(plans, slices, strict=True):
        start = len(selected)
        indices = [0]
        for j, view in enumerate(plan[1:], 1):
            enabled = flip if view.kind == "hflip" else roi
            if enabled:
                indices.append(j)
        selected.extend(crops[span.start + j] for j in indices)
        local.append(tuple(plan[j] for j in indices))
        spans.append(slice(start, len(selected)))
    return selected, local, spans


def _visual_features(features, extra, parts, width):
    """Reproduce the trainer's per-backbone L2 normalization in frozen order."""
    if not width:
        if extra is not None:
            raise ValueError("this neural refiner does not use extra_embeddings")
        return None
    blocks = []
    offset = 0
    legacy = parts is None
    if legacy:
        parts = [(name, x.shape[1]) for name, x in features.items()]
    for name, size in parts:
        if name in ("dino", "siglip", "embeddings", "e_vis"):
            if extra is None:
                raise ValueError(f"missing {name} visual features; supply extra_embeddings")
            x = extra[:, offset:offset + size]
            offset += size
        else:
            x = features.get(name)
        if x is None or x.shape[1] != size:
            raise ValueError(f"visual embedding layout mismatch: {name}")
        x = np.asarray(x, np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm == 0).any():
            raise ValueError(f"invalid visual descriptor: {name}")
        blocks.append(x / norm)
    if legacy and extra is not None:
        blocks.append(extra)
    if (sum(x.shape[1] for x in blocks) != width
            or (not legacy and extra is not None and extra.shape[1] != offset)):
        raise ValueError("visual embedding width mismatch; supply matching extra_embeddings")
    return np.column_stack(blocks)


def _ordered(items):
    return (items,) if isinstance(items, (str, ModelSpec)) else tuple(items)


def _preset_spec(preset, meta):
    saved = meta.get("preset_spec", meta.get("preset"))
    if preset is None:
        preset = saved.get("name") if isinstance(saved, dict) else saved
    if preset is None or isinstance(preset, PresetSpec):
        return preset
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    if isinstance(saved, dict) and saved.get("name") == preset:
        fields = dict(saved)
        for key in ("models", "fallback_order"):
            if key in fields:
                fields[key] = tuple(fields[key])
        return replace(PRESETS[preset], **fields)
    return PRESETS[preset]


def _boxes(row, box_type=Detection):
    return [box_type(d["label"], d["xyxy"], d["score"], d["ocr_confidence"], d["truncated"])
            for d in row["detections"]]


def _project_ordinal(logits, ordinal, ids, cuts):
    """Project at the actual decision boundary; keep vetoes sparse in union space."""
    logits[:, ids], rejected = ordinal.project(logits[:, ids], cuts)
    return [ids[mask] for mask in rejected]


def _neural_logits(aligned, base, fused, support, neural, ids, visual, tau, *, compound, valid=None):
    """New bundles learn directly on the selected fusion, before the decision cut."""
    out = fused.copy()
    if neural is None or not neural.active:
        return out
    rows = slice(None) if valid is None else np.flatnonzero(valid)
    if valid is not None and not len(rows):
        return out
    ix = (rows, ids) if valid is None else np.ix_(rows, ids)
    dis = None
    if neural.weights["local"].shape[1] > 3:
        dis = disagreement(aligned[:, :, ids][rows], support[:, ids])
    anchor = (fused if compound else base)[ix]
    prediction = neural.predict(anchor, dis, None if visual is None else visual[rows])
    if compound:
        # predict already clamps each bag member at its fit-time evidence floor.
        out[ix] = prediction
    else:
        out[ix] += evidence_clamp(prediction - anchor, expit(fused[ix]), expit(tau[ids]))
    return out


def _dynamic_offsets(model, logits, general, character, aspect):
    char = expit(logits[:, character].max(1, initial=-np.inf))
    offsets = model.predict(expit(logits[:, general]), log_aspect_ratio=aspect, max_char_prob=char)
    if not np.isfinite(offsets).all():
        raise ValueError("non-finite dynamic threshold")
    return offsets


def _ordinal_logits(ordinal, ids, anchor, out, aspect, tau, *, compound):
    delta = ordinal.correct(anchor[:, ids], log_aspect_ratio=aspect) - anchor[:, ids]
    floor = ordinal.tau if compound else tau[ids]
    out[:, ids] += evidence_clamp(delta, expit(out[:, ids]), expit(floor))


def _decode_decision(decoder, logits, tau, *, aligned=None, veto=None, strict=False):
    """Common replay/runtime decision. Missing backbone columns remain NaN."""
    if decoder is None:
        margins = logits - tau
        if strict:  # The undecoded B3/B4 rungs use >, not >=.
            margins[margins == 0] = -np.inf
        return Decoded(margins, None)
    if veto is not None and len(veto):
        # Smoothing or a child -> parent edge must not undo a hard mutex.
        # Only the decoder sees -inf; reported scores stay finite.
        logits = logits.copy()
        logits[veto] = -np.inf
    evidence = {"backbone_probs": expit(aligned)} if aligned is not None else None
    return decoder.decode(logits, tau, use_identity=evidence is not None, identity_evidence=evidence)


class AnimeTaggerEngine:
    """Load selected sessions once, then tag images or batches in caller order.

    `bundle` accepts a checksummed tournament directory. Its model order is
    fixed; without a bundle or explicit models a preset resolves cached models.
    Use `lazy=True` to inspect fitted parameters before opening tagger sessions.
    V1 residuals are opt-in. V2 uses the preset's heads or, without a preset,
    the frozen selection. Supply external blocks (e.g. DINO, SigLIP) as one
    `extra_embeddings` row per image in manifest order. Early v2 bundles without
    `embedding_parts` expect the external blocks already normalized separately.
    A frozen decoder requires its ontology. Set `use_ontology_decoder=False`
    only to explicitly request a different decision policy.

    B3++ carries its graph in the frozen head. The original graph is not needed. Supply
    `cooccurrence` to check its source hash, or, without a bundle, to provide a
    fitted ContextualRefiner or its saved path. Inference never fits gates.
    """

    def __init__(
        self, models: Sequence[str | ModelSpec] | str | None = None, *,
        preset: str | PresetSpec | None = None, bundle: str | Path | None = None, lazy=False,
        detectors=(), auxiliary=(), roots: CacheRoots = DEFAULT_ROOTS, provider="auto",
        threads=None, surgery_dir=SURGERY_DIR, profile="danbooru_closed", threshold=.35,
        debias_asl: bool | Mapping[str, dict] = False, calibration=None,
        fusion: FusionPooler | None = None, thresholds: Thresholds | str | Path | None = None,
        residual: ResidualCorrector | bool = False, artifacts=None,
        use_context: bool = True, cooccurrence=None,
        decision_profile=None, ontology=None, use_ontology_decoder=None, hflip=None, tiles=None,
        regions=None, max_views=None, spatial_mode="carbon", evidence=True,
    ):
        if profile not in CAPTION_PROFILES or not 0 < threshold < 1:
            raise ValueError("invalid caption profile or threshold")
        if spatial_mode not in ("carbon", "null", "off") or (max_views is not None and not 1 <= max_views <= 8):
            raise ValueError("invalid spatial mode or view budget")
        if bundle is not None and artifacts is not None:
            raise ValueError("pass either bundle or artifacts, not both")
        folder = bundle if bundle is not None else artifacts
        meta = {}
        if folder is not None:
            folder = Path(folder).expanduser().resolve()
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if meta["version"] not in (1, 2):
                raise ValueError("unsupported artifact version")
            if models is None:
                models = meta["models"]
            if (bundle is not None or meta["version"] == 2) and ontology is None:
                local = folder / "ontology.npz"
                shared = folder.parent.parent / "ontology/danbooru_2026_ontology.npz"
                if "ontology.npz" in meta["files"] or local.is_file():
                    ontology = local
                elif "ontology_sha256" in meta and shared.is_file():
                    ontology = shared
        self.bundle_version = meta.get("version")
        policy = self.preset_spec = _preset_spec(preset, meta)
        self.preset = policy.name if policy else None
        selected = meta.get("selected") if self.bundle_version == 2 and preset is None else None
        # B3/B4 are raw decisions; B5 adds closure, still at fixed cutoffs.
        raw_decisions = selected in FIXED_STAGES
        fixed = decision_profile in (None, meta.get("profile")) and (raw_decisions or selected == "B5")
        self.strict_fixed = fixed and raw_decisions
        self.use_identity = meta.get("use_identity", self.bundle_version != 2)
        if use_ontology_decoder is None:
            use_ontology_decoder = not raw_decisions and (
                policy.use_ontology_decoder if policy else meta.get("use_ontology_decoder", True))
        if (self.bundle_version == 2 and use_ontology_decoder and ontology is None
                and (policy or selected or meta.get("use_ontology_decoder"))):
            raise ValueError("frozen decoder requires ontology.npz or an explicit ontology path; "
                             "set use_ontology_decoder=False to override")
        if models is None:
            if policy:
                cached = discover_models(roots, model_ids=TAGGER_IDS)
                models = [cached[name] for name in policy.resolve(cached)]
            else:
                models = ("haruka_tagger",)
        if decision_profile is None:
            decision_profile = policy.default_profile if policy else meta.get("profile", "balanced_f1")
        views = meta.get("view_options", {})
        if hflip is None:
            hflip = policy.use_chirality_tta if policy else views.get("hflip", False)
        if max_views is None:
            max_views = default_view_budget(hflip)
        if regions is None:
            regions = policy.use_roi_tta if policy else views.get("regions", False)
        if tiles is None:
            tiles = policy.use_roi_tta if policy else views.get("tiles", False)
        self.profile, self.evidence = profile, evidence
        self.view_options = dict(hflip=hflip, tiles=tiles, regions=regions, max_views=max_views)
        self.spatial_mode = spatial_mode
        specs = {}
        detect = list(_ordered(detectors))
        for item in _ordered(models):
            if isinstance(item, str) and item in DETECTOR_IDS:
                detect.append(item)
                continue
            spec = get_model_spec(item, roots) if isinstance(item, str) else item
            if spec.model_id in specs:
                raise ValueError(f"duplicate model: {spec.model_id}")
            specs[spec.model_id] = spec
        if regions and not set(detect).intersection({"yolo26m_body", "person", "face", "head", "hand"}):
            detect.append("yolo26m_body")
        self.detectors = {k: _detector(k, roots, provider, threads) for k in dict.fromkeys(detect)}
        self.auxiliary = {k: AUXILIARY[k](provider, roots=roots) for k in _ordered(auxiliary)}
        self.specs = specs
        self._model_options = dict(provider=provider, threads=threads, surgery_dir=surgery_dir)
        if not specs:
            if not (self.detectors or self.auxiliary):
                raise ValueError("select at least one model")
            if (folder is not None or calibration or fusion or thresholds is not None or residual
                    or ontology or cooccurrence is not None):
                raise ValueError("tagging artifacts require a tagger")
            return

        v = self.vocab = build_unified_vocabulary(specs, ontology_path=ontology)
        self.stacker = self.risk = self.context_refiner = self.neural_refiner = None
        self.rating_fallback = None
        self.consensus_net = None
        self.model_views = {}
        if folder is not None:
            if (debias_asl or calibration or fusion or thresholds is not None
                    or isinstance(residual, ResidualCorrector)):
                raise ValueError("do not override the fitted transformations of a bundle")
            if decision_profile not in PROFILES:
                raise ValueError("unsupported decision profile")
            _check_layout(meta, v, ontology)
            if self.bundle_version == 1:
                (calibration, fusion, thresholds, residual, self.stacker, self.risk,
                 debias_asl, self.context_refiner) = _load_ensemble(
                    folder, meta, v, decision_profile, residual, use_context, cooccurrence)
            else:
                if (cooccurrence is not None and
                        _cooccurrence_sha256(cooccurrence) != meta.get("graph_sha256")):
                    raise ValueError("artifact cooccurrence checksum mismatch")
                calibration, fusion, thresholds = self._load_v2(
                    folder, meta, decision_profile, use_context, selected)
                debias_asl = meta.get("asl", {})
                if residual and self.neural_refiner is None:
                    raise ValueError("no neural refiner enabled for this bundle and preset")
                residual = None
        elif use_context and cooccurrence is not None:
            self.context_refiner = _context_for_vocab(cooccurrence, v)
        if residual is True:
            raise ValueError("residual=True requires a fitted artifact bundle")
        self.residual = residual or None
        if isinstance(debias_asl, bool):
            self.asl = {k: {} for k in specs if debias_asl and k in {"haruka_tagger", "camie_v2"}}
        else:
            self.asl = dict(debias_asl)
        self.calibration = {k: (LogOddsCalibrator.load(c) if isinstance(c, (str, Path)) else c)
                            for k, c in (calibration or {}).items()}
        if (self.calibration.keys() | self.asl.keys()) - specs.keys():
            raise ValueError("calibration provided for an inactive model")
        self.fusion = fusion or FusionPooler(v.support_mask, np.zeros(len(v.categories)))
        if not np.array_equal(self.fusion.support, v.support_mask):
            raise ValueError("fusion support does not match active models")
        if isinstance(thresholds, (str, Path)):
            thresholds = Thresholds.load(thresholds)
        if thresholds is not None:
            strata = thresholds.strata
            if not np.array_equal(strata.categories[strata.index], v.categories):
                raise ValueError("threshold category order does not match the unified vocabulary")
        self.thresholds = None if fixed else thresholds
        if fixed:
            character = np.asarray(v.categories) == "character"
            self.tau = np.where(character, logit(.85), logit(.35)).astype("f")
        elif thresholds is None:
            self.tau = np.full(len(v.categories), logit(threshold), np.float32)
        else:
            self.tau = thresholds.tau.astype(np.float32)
        if self.tau.shape != (len(v.categories),) or not np.isfinite(self.tau).all():
            raise ValueError("thresholds must match the unified vocabulary")

        self.decoder = None
        edges = []
        if ontology is not None and use_ontology_decoder:
            with np.load(ontology, allow_pickle=False) as graph:
                self.decoder = OntologyDecoder.from_ontology(graph, v.canonical_tags, v.categories)
            for child, parent, soft in self.decoder.graph.layers:
                edges.extend((v.canonical_tags[i], v.canonical_tags[j])
                             for i, j in zip(child[~soft], parent[~soft], strict=True))
        self.compiler = TagCompiler(edges)
        self.routers = {}
        self.rating_ids = {t: i for i, (t, c) in enumerate(zip(v.canonical_tags, v.categories))
                           if c == "rating"}
        self.lexical = LexicalBuckets([t if c == "general" else ""
                                       for t, c in zip(v.canonical_tags, v.categories)])
        if not lazy:
            _ = self.models

    def _load_v2(self, folder, meta, decision, use_context, selected):
        """Load the portable Stack export. Never import a research/training module."""
        files, v, policy = meta["files"], self.vocab, self.preset_spec
        _verify_files(folder, files)

        def load(stem, cls, *, optional=False):
            pair = (stem + ".npz", stem + ".json")
            if optional and stem not in meta and not any(k in files for k in pair):
                return None
            if not all(k in files for k in pair):
                raise ValueError(f"incomplete bundle checksum manifest: {stem}")
            return cls.load(folder / stem)

        cals = {name: load(f"cal_{i}", LogOddsCalibrator) for i, name in enumerate(v.model_ids)}
        self.compound = "fusion_anchor" in meta
        pre = self.compound and selected == "B6" and decision == meta["profile"]
        thresholds = load("pre_threshold" if pre else decision, Thresholds)
        fusion = load("fusion", HierarchicalTagFusion, optional="specialists" not in meta)
        source = meta["fusion_anchor"] if self.compound and selected not in FIXED_STAGES else selected
        use_meta = policy.use_meta_fusion if policy else source not in ("B3", "B4-chirality", "B4")
        use_neural = policy.use_neural_refiner if policy else (
            selected in (None, "B7/B9+", "B8", "B10") or self.compound and selected == "B6+")
        use_ordinal = policy.use_ordinal if policy else selected in (None, "B10")
        consensus = _load_consensus(folder, meta, fusion)
        self.model_views = meta.get("model_views", {})
        if source == "B3++" and use_meta:
            self.consensus_net = consensus
        self.meta_fusion = fusion if use_meta and self.consensus_net is None else None
        self.ordinal = self.dynamic_threshold = None
        heads = {}
        if "heads.npz" in files:
            with np.load(folder / "heads.npz", allow_pickle=False) as archive:
                heads = dict(archive)
        self.rating_fallback = meta.get("rating_fallback")
        if meta.get("use_rating_stacker", "w" in heads):
            if not {"w", "b", "n"} <= heads.keys():
                raise ValueError("incomplete bundle rating head")
            observed = (tuple(int(c) for c in heads["rating_observed"])
                        if "rating_observed" in heads else (0, 1, 2, 3))
            self.stacker = RatingStacker(heads["w"], heads["b"], "logits", int(heads["n"]),
                                         observed_classes=observed)
        if use_context and use_neural:
            self.neural_refiner = load("neural", VisualGatedGraphRefiner, optional=True)
            if self.neural_refiner is not None:
                self.neural_ids = _head_ids(heads, "neural_ids", len(self.neural_refiner.tau_star),
                                            len(v.categories))
                self.embedding_parts = meta.get("embedding_parts")
                width = len(self.neural_refiner.weights["we"])
                if meta.get("embedding_dim", width) != width:
                    raise ValueError("bundle embedding width disagrees with the neural refiner")
        if use_ordinal:
            self.ordinal = load("ordinal", OrdinalCalibrator, optional=True)
            if self.ordinal is not None:
                self.ordinal_ids = _head_ids(heads, "ordinal_ids", len(self.ordinal.tags),
                                             len(v.categories))
                if tuple(v.canonical_tags[i] for i in self.ordinal_ids) != self.ordinal.tags:
                    raise ValueError("ordinal vocabulary order mismatch")
        if selected in (None, "B6+", "B8", "B10") or (not self.compound and selected == "B7/B9+"):
            self.dynamic_threshold = load("dynamic_threshold", DynamicImageThreshold, optional=True)
        if self.dynamic_threshold is not None and self.dynamic_threshold.active:
            cats = np.asarray(v.categories)
            self.general_ids = np.flatnonzero(cats == "general")
            self.character_ids = np.flatnonzero(cats == "character")
        return cals, fusion.base if fusion is not None else None, thresholds

    @cached_property
    def models(self):
        models = {}
        for name, spec in self.specs.items():
            driver = load_model(spec, **self._model_options)
            if name in self.calibration:
                strata = self.calibration[name].strata
                if not np.array_equal(strata.categories[strata.index], driver.categories):
                    raise ValueError(f"{name}: calibration category order mismatch")
            models[name] = driver
            if any(self.view_options[k] for k in ("hflip", "tiles", "regions")):
                tags = [self.vocab.canonical_tags[i] for i in self.vocab.index_map[name]]
                self.routers[name] = SpatialRouter(tags, driver.categories)
        return models

    def _calibrate(self, name, pred):
        def convert(x):
            if name in self.asl:
                return np.clip(debias_asl_logits(x, **self.asl[name]), -40., 40.)
            return x

        final = convert(pred.logits)
        cal = self.calibration.get(name)
        if cal is None:
            return final
        if "initial_logits" in pred.aux_logits:
            return cal.transform(convert(pred.aux_logits["initial_logits"]), refined_logits=final)
        return cal.transform(final)

    def _signals(self, images):
        results = [dict(detections=[], auxiliary={}) for _ in images]
        for name, model in self.detectors.items():
            for result, boxes in zip(results, model.predict_batch(images), strict=True):
                result["detections"].extend(dict(detector=name, **asdict(box)) for box in boxes)
        for name, model in self.auxiliary.items():
            values = model.extract_batch(images) if name == "ccip" else model.predict_batch(images)
            for result, value in zip(results, values, strict=True):
                result["auxiliary"][name] = value.tolist() if name == "ccip" else asdict(value)
        return results

    def tag(self, image: ImageSource | CanonicalImage, *, extra_embeddings=None) -> dict:
        extra = None if extra_embeddings is None else np.asarray(extra_embeddings)[None]
        return self.tag_batch([image], extra_embeddings=extra)[0]

    def tag_batch(self, sources, *, extra_embeddings=None) -> list[dict]:
        start = perf_counter()
        images = [x if isinstance(x, CanonicalImage) else load_canonical_image(x) for x in sources]
        if not images:
            return []
        if extra_embeddings is not None:
            extra_embeddings = np.asarray(extra_embeddings)
            if (not self.specs or (self.residual is None and self.neural_refiner is None)
                    or extra_embeddings.ndim != 2
                    or len(extra_embeddings) != len(images) or not np.isfinite(extra_embeddings).all()):
                raise ValueError("extra_embeddings requires a residual head and one finite row per image")
        results = self._signals(images)
        plans, crops, slices = [], [], []
        for image, row in zip(images, results, strict=True):
            plan = plan_views(image.size, _boxes(row), **self.view_options) if self.models else ()
            plans.append(plan)
            slices.append(slice(len(crops), len(crops) + len(plan)))
            crops.extend(v.extract(image) for v in plan)
            row.update(size=image.size, views=[asdict(v) for v in plan], models={},
                       caption="", tags={}, rating={})
        if self.models:
            self._predict(crops, plans, slices, results, extra_embeddings)
        else:
            for row in results:
                self._scene(row, {})
        elapsed = (perf_counter() - start) * 1000 / len(results)
        for row in results:
            row.update(timing_ms=elapsed, preset=self.preset, bundle_version=self.bundle_version)
        return results

    def _predict(self, crops, plans, slices, results, extra):
        v = self.vocab
        aligned = np.empty((len(results), *v.support_mask.shape), np.float32)
        features, rating_heads = {}, []
        delta = None
        for j, (name, model) in enumerate(self.models.items()):
            inputs, views, spans = _model_views(crops, plans, slices, self.model_views.get(name))
            base = [s.start for s in spans]
            pred = model.predict_batch(inputs)
            z = self._calibrate(name, pred)
            if not np.isfinite(z).all():
                raise ValueError(f"{name}: non-finite calibrated logits")
            pooled = z[base]
            for i, (row, plan, s) in enumerate(zip(results, views, spans, strict=True)):
                if len(plan) > 1:
                    pooled[i] = self.routers[name].pool(z[s], plan, mode=self.spatial_mode)
                info = row["models"][name] = dict(
                    provider=pred.provider_used, logit_source=pred.logit_source,
                    batch_forward_ms=pred.latency_ms, batch_sizes=model.runtime.last_batch_sizes,
                    asl=self.asl.get(name), calibrated=name in self.calibration)
                if self.evidence:
                    info.update(tags=model.tags, categories=model.categories,
                                index_map=v.index_map[name].tolist(), raw_logits=pred.logits[s].tolist(),
                                calibrated_logits=z[s].tolist(), pooled_logits=pooled[i].tolist(),
                                aux_logits={k: x[s].tolist() for k, x in pred.aux_logits.items()})
                    if pred.embeddings is not None:
                        info["embeddings"] = pred.embeddings[s].tolist()
                    if pred.selected_candidates is not None:
                        info["selected_candidates"] = pred.selected_candidates[s].tolist()
            aligned[:, j] = v.align(name, pooled)
            if pred.embeddings is not None:
                features[name] = pred.embeddings[base]
            if self.residual is not None and "initial_logits" in pred.aux_logits:
                diff = pred.logits[base] - pred.aux_logits["initial_logits"][base]
                delta = v.align(name, diff)
                delta[:, ~v.support_mask[j]] = 0
            if self.stacker is not None or self.rating_fallback == "raw_mean":
                # The rating stacker (and partial-class raw_mean fallback) use native global heads.
                ids = [self.rating_ids[t] for t in RATINGS]
                if v.support_mask[j, ids].all():
                    rating_heads.append(v.align(name, pred.logits[base])[:, ids])

        fused = self.fusion.fuse(aligned)
        corrected = fused
        cuts = np.broadcast_to(self.tau, fused.shape)
        vetoes = None
        if self.bundle_version == 2:
            sizes = np.array([row["size"] for row in results], "f")
            aspect = np.log(sizes[:, 0] / sizes[:, 1])
            corrected, cuts, vetoes = self._refine_v2(aligned, fused, aspect, cuts, features, extra)
        elif self.residual is not None and len(self.residual.tag_ids):
            blocks = list(features.values())
            if extra is not None:
                blocks.append(extra)
            if not blocks or sum(x.shape[1] for x in blocks) != len(self.residual.whitening.center):
                raise ValueError("residual embedding width mismatch; supply matching extra_embeddings")
            ids = self.residual.tag_ids
            dis = self.fusion.telemetry(aligned, tag_ids=ids)
            telemetry = dis.features(0. if delta is None else delta[:, ids])
            corrected = self.residual.correct(fused, np.column_stack(blocks),
                                              selected_disagreement=telemetry)
        if self.context_refiner is not None:
            corrected = self.context_refiner.transform(corrected)
        if not np.isfinite(corrected).all():
            raise ValueError("non-finite ensemble logits")
        ratings = None
        if self.stacker is not None:
            ratings = self.stacker.predict_proba(np.stack(rating_heads, axis=1),
                                                 lexical=self.lexical.transform(fused))
        elif self.bundle_version == 2 and set(RATINGS) <= self.rating_ids.keys():
            if self.rating_fallback == "raw_mean" and rating_heads:
                ratings = softmax(np.stack(rating_heads, axis=1), axis=-1).mean(axis=1)
            else:
                ratings = softmax(fused[:, [self.rating_ids[t] for t in RATINGS]], axis=1)
        for i, row in enumerate(results):
            if ratings is not None:
                row["rating"] = dict(zip(RATINGS, ratings[i].tolist(), strict=True))
                if self.risk is not None:
                    risk = float(rating_risk(ratings[i]))
                    row["auxiliary"]["risk"] = dict(score=risk, decision=self.risk.decide(risk))
            else:
                row["rating"] = {t: float(expit(corrected[i, k])) for t, k in self.rating_ids.items()}
            self._decode(row, aligned[i], fused[i], corrected[i], cuts[i],
                         None if vetoes is None else vetoes[i])

    def _refine_v2(self, aligned, base, aspect, cuts, features, extra):
        if self.consensus_net is not None:
            fused = self.consensus_net.fuse(aligned, base, log_aspect_ratio=aspect)
        elif self.meta_fusion is not None:
            fused = self.meta_fusion.fuse(aligned, log_aspect_ratio=aspect)
        else:
            fused = base
        neural = self.neural_refiner
        visual = None
        if neural is not None and neural.active:
            visual = _visual_features(features, extra, self.embedding_parts, len(neural.weights["we"]))
        out = _neural_logits(aligned, base, fused, self.fusion.support, neural,
                             self.neural_ids if neural is not None else None, visual, self.tau,
                             compound=self.compound)
        if self.dynamic_threshold is not None and self.dynamic_threshold.active:
            offset = _dynamic_offsets(self.dynamic_threshold, out if self.compound else base,
                                      self.general_ids, self.character_ids, aspect)
            cuts = cuts.copy()
            cuts[:, self.general_ids] += offset[:, None]
        vetoes = None
        if self.ordinal is not None:
            ids = self.ordinal_ids
            _ordinal_logits(self.ordinal, ids, fused if self.compound else base, out, aspect,
                            self.tau, compound=self.compound)
            vetoes = _project_ordinal(out, self.ordinal, ids, cuts[:, ids])
        return out, cuts, vetoes

    def _decode(self, row, aligned, fused, logits, tau, veto=None):
        v = self.vocab
        decoded = _decode_decision(self.decoder, logits, tau, aligned=aligned if self.use_identity else None,
                                   veto=veto, strict=self.strict_fixed)
        scores = expit(logits)
        closed = decoded.closed_margins
        groups = row["tags"]
        for i in np.flatnonzero(closed >= 0):
            category, name = v.categories[i], v.canonical_tags[i]
            if category == "rating":
                continue
            if self.profile == "anima_s4" and (category == "quality" or _QUALITY.search(name)):
                continue
            groups.setdefault(category, {})[name] = float(scores[i])
        # Never send a quality, artist/style, era or model head to the Anima compiler.
        words = {**groups.get("general", {}), **groups.get("meta", {})}
        rating = max(row["rating"], key=row["rating"].get, default=None)
        row["caption"] = self.compiler.compile(words, mode=self.profile, rating=rating,
                                              characters=groups.get("character", {}),
                                              copyrights=groups.get("copyright", {}))
        row["profile"] = self.profile
        row["decision_profile"] = self.thresholds.profile if self.thresholds else "fixed"
        row["subjects"] = asdict(decoded.subjects) if decoded.subjects is not None else None
        if self.evidence:
            row["evidence"] = dict(
                tags=v.canonical_tags, categories=v.categories, thresholds=tau.tolist(),
                fused_logits=fused.tolist(), logits=logits.tolist(), scores=scores.tolist(),
                selected=decoded.selected.tolist(), implied=decoded.derived,
                # -inf denotes a veto, not a JSON numeric value.
                margins=[float(x) if np.isfinite(x) else None for x in closed])
        general = {t: float(p) for t, c, p in zip(v.canonical_tags, v.categories, scores)
                   if c == "general"}
        self._scene(row, general)

    @staticmethod
    def _scene(row, general):
        aux = row["auxiliary"]
        scene = analyze_scene(row["size"], _boxes(row), general,
                              finish=aux.get("completeness", {}).get("scores"),
                              aesthetic_percentile=aux.get("aesthetic", {}).get("percentile"))
        aux["scene"] = {**asdict(scene), "defects": sorted(scene.defects)}


@dataclass(slots=True)
class TagResult(_TagResult):
    """Selected probabilities and mean end-to-end batch time per image."""

    timing_ms: float = 0.
    preset: str | None = None
    bundle_version: int | None = None

    @classmethod
    def _from_row(cls, row):
        tags, aux = row["tags"], row["auxiliary"]
        boxes = _boxes(row, DetectionBox)
        aesthetic = aux.get("aesthetic", {})
        signals = AuxiliarySignals(
            detections=boxes, teen=aux.get("teen", {}).get("scores", {}),
            completeness=aux.get("completeness", {}).get("scores", {}),
            aesthetic_score=aesthetic.get("score"), aesthetic_percentile=aesthetic.get("percentile"),
            aesthetic_probs=aesthetic.get("probs", {}),
            ccip=np.asarray(aux["ccip"], np.float32) if "ccip" in aux else None,
            style=Style(**aux["style"]) if "style" in aux else None)
        return cls(
            general=tags.get("general", {}), character=tags.get("character", {}),
            copyright=tags.get("copyright", {}), meta=tags.get("meta", {}),
            rating=row["rating"], regions=boxes, auxiliary=signals,
            provenance={name: info["provider"] for name, info in row["models"].items()},
            timing_ms=row["timing_ms"], preset=row["preset"], bundle_version=row["bundle_version"])


class AnimeTagger:
    """Compact typed interface, e.g. AnimeTagger(preset="balanced", provider="cpu").

    Pass a frozen directory with `bundle=...`. Use AnimeTaggerEngine for full JSON evidence.
    """

    def __init__(self, models=None, *, preset: str | PresetSpec | None = None,
                 bundle: str | Path | None = None, provider="auto", **options):
        options.setdefault("evidence", False)
        self.engine = AnimeTaggerEngine(models, preset=preset, bundle=bundle,
                                        provider=provider, **options)

    def tag(self, image: ImageSource | CanonicalImage, *, extra_embeddings=None) -> TagResult:
        return TagResult._from_row(self.engine.tag(image, extra_embeddings=extra_embeddings))

    def tag_batch(self, sources, *, extra_embeddings=None) -> list[TagResult]:
        rows = self.engine.tag_batch(sources, extra_embeddings=extra_embeddings)
        return [TagResult._from_row(row) for row in rows]


TaggingPipeline = AnimeTagger
