"""Keep output-column order local to each checkpoint; merge only matching categories."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .runtime import discover_models
from .types import FloatArray, ModelSpec, UnifiedVocabulary

_CATEGORIES = {"0": "general", "1": "artist", "3": "copyright", "4": "character",
               "5": "meta", "9": "rating"}
_RATINGS = {"g": "general", "s": "sensitive", "q": "questionable", "e": "explicit"}


def canonicalize_tag(tag: str) -> str:
    """Preserve punctuation, qualifiers and literal underscores (including ^_^ and >_<)."""
    return "_".join(tag.lower().split())


def load_model_vocab(spec: ModelSpec) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Native, unaliased names and categories in tensor order."""
    path = spec.vocab_path
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".csv":
            kinds = _CATEGORIES
            if spec.preprocess in {"pixai_v10", "pixai_v10_fp16"}:
                kinds = {**kinds, "1": "style"}
            rows = [(row["name"], kinds[row["category"]]) for row in csv.DictReader(stream)]
            if spec.preprocess == "animetimm":
                config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
                if [tag for tag, _ in rows] != config["tags"]:
                    raise ValueError("AnimeTIMM label order disagrees with config.json")
        elif spec.preprocess in {"camie_v2", "haruka_tagger", "cl_tagger_v2"}:
            mapping = json.load(stream)
            if spec.preprocess == "camie_v2":
                mapping = mapping["dataset_info"]["tag_mapping"]
            names = mapping["idx_to_tag"]
            categories = mapping["tag_to_category"]
            ordered = (names[str(i)] for i in range(len(names)))
            rows = [(tag, categories[tag].lower()) for tag in ordered]
        elif spec.preprocess in {"dtq_b16", "dtq_l16"}:
            ids = json.load(stream)
            config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
            if config["image_size"] != 448 or sorted(ids.values()) != list(range(config["num_classes"])):
                raise ValueError("DTQ input size or tag IDs disagree with config.json")
            # tag_category includes extra (non-output) labels, not classifier columns.
            kinds = json.loads(path.with_name("tag_category.json").read_text(encoding="utf-8"))
            rows = [(tag, _CATEGORIES[str(kinds[tag])]) for tag in sorted(ids, key=ids.get)]
        else:
            mapping = json.load(stream)
            rows = [(mapping[str(i)]["tag"], mapping[str(i)]["category"].lower())
                    for i in range(len(mapping))]
    names, categories = zip(*rows, strict=True)
    return names, categories


def load_best_thresholds(spec: ModelSpec) -> FloatArray | None:
    """Per-label probability cutoffs in classifier order, not Danbooru tag_id order."""
    if spec.vocab_path.suffix != ".csv":
        return None
    with spec.vocab_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if "best_threshold" not in (rows.fieldnames or ()):
            return None
        values = np.fromiter((float(r["best_threshold"]) for r in rows), dtype=np.float32)
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError(f"Invalid best_threshold in {spec.vocab_path}")
    return values


def _load_aliases(path: Path) -> dict[str, str]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "alias_from" in data and "alias_to" in data:
                return dict(zip(data["alias_from"], data["alias_to"], strict=True))
            return dict(data["aliases"]) if "aliases" in data else {}
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return {r["antecedent_name"]: r["consequent_name"] for r in csv.DictReader(stream)
                    if r.get("status", "active") == "active"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aliases", data)


def build_unified_vocabulary(
    models: Mapping[str, ModelSpec] | None = None,
    *,
    ontology_path: str | Path | None = None,
    aliases: Mapping[str, str] | None = None,
) -> UnifiedVocabulary:
    """Align models in caller order, never merging e.g. an artist with a character.

    Supports JSON alias maps (flat or under aliases), active Danbooru alias CSV,
    and NPZ string pairs. Explicit aliases override the file.
    """
    if models is None:
        models = discover_models()
    if not models:
        raise ValueError("No complete model snapshots to align")
    raw = _load_aliases(Path(ontology_path)) if ontology_path else {}
    raw.update(aliases or {})
    links = {canonicalize_tag(k): canonicalize_tag(v) for k, v in raw.items()}

    def resolve(tag: str, category: str) -> str:
        tag = canonicalize_tag(tag)
        if category == "rating":
            tag = tag.removeprefix("rating_").removeprefix("rating:")
            return _RATINGS.get(tag, tag)
        seen = set()
        while tag in links and links[tag] != tag:
            if tag in seen:
                raise ValueError(f"Cyclic tag alias at {tag!r}")
            seen.add(tag)
            tag = links[tag]
        return tag

    columns: dict[tuple[str, str], int] = {}
    index_map = {}
    for model_id, spec in models.items():
        names, categories = load_model_vocab(spec)
        ids = np.empty(len(names), dtype=np.int32)
        for i, (name, category) in enumerate(zip(names, categories, strict=True)):
            key = (resolve(name, category), category)
            ids[i] = columns.setdefault(key, len(columns))
        index_map[model_id] = ids

    mask = np.zeros((len(models), len(columns)), dtype=bool)
    for row, ids in enumerate(index_map.values()):
        mask[row, ids] = True
    tags = []
    used = set()
    for name, category in columns:
        # Preserve the first spelling; subsequent homonyms keep their own column.
        label = name if name not in used else f"{category}:{name}"
        tags.append(label)
        used.add(label)
    return UnifiedVocabulary(tuple(tags), tuple(c for _, c in columns),
                             tuple(models), index_map, mask)
