"""Offline tagging, snapshot inventory and warm ONNX forward timings."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from .api import AUXILIARY, CAPTION_PROFILES, DETECTOR_IDS, AnimeTaggerEngine
from .image import load_canonical_image
from .models import load_model
from .presets import PRESETS
from .runtime import DEFAULT_ROOTS, TAGGER_IDS, discover_models, get_model_spec
from .thresholds import PROFILES


def _names(value):
    return tuple(s.strip() for s in value.split(",") if s.strip())


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m anime_tagger", description=__doc__,
        epilog="Example: python -m anime_tagger tag --preset balanced --bundle PATH --provider cpu image.png")
    inventory = parser.add_mutually_exclusive_group()
    inventory.add_argument("--list-models", dest="inventory", action="store_const", const="models",
                           help="list registered graphs and local availability")
    inventory.add_argument("--list-presets", dest="inventory", action="store_const", const="presets",
                           help="show model and view policies")
    commands = parser.add_subparsers(dest="command")
    models = commands.add_parser("models", help="list registered graphs and local availability")
    tag = commands.add_parser("tag", help="tag images; write one JSON object per image")
    bench = commands.add_parser("benchmark", help="measure warm CPU/GPU forwards, excluding I/O")
    for command in (parser, models, tag, bench):
        command.add_argument("--cache-root", type=Path, default=argparse.SUPPRESS,
                             help="Hugging Face hub directory")
    for command in (tag, bench):
        command.add_argument("images", type=Path, nargs="+")
        command.add_argument("--models", "--model", type=_names,
                             help="comma-separated IDs, in ensemble order")
        command.add_argument("--provider", choices=("auto", "cpu", "cuda", "coreml"), default="auto")
    bench.set_defaults(models=("haruka_tagger",))
    tag.add_argument("--preset", choices=tuple(PRESETS), help="model, TTA and refinement policy")
    tag.add_argument("--bundle", type=Path, help="frozen v1 or v2 directory, in fitted model order")
    tag.add_argument("--batch-size", type=int, default=4, help="images per batch, before TTA")
    tag.add_argument("--threads", type=int)
    tag.add_argument("--profile", choices=CAPTION_PROFILES, default="danbooru_closed")
    tag.add_argument("--threshold", type=float, default=.35, help="probability without a fitted profile")
    tag.add_argument("--detectors", type=_names, default=(), help=", ".join(DETECTOR_IDS))
    tag.add_argument("--auxiliary", type=_names, default=(), help=", ".join(AUXILIARY))
    tag.add_argument("--hflip", action="store_true", default=None, help="chirality-aware flip")
    tag.add_argument("--tiles", action="store_true", default=None, help="aspect-dependent crops")
    tag.add_argument("--regions", "--roi", action="store_true", default=None,
                     help="detector-guided crops")
    tag.add_argument("--max-views", type=int)
    tag.add_argument("--spatial-mode", choices=("carbon", "null", "off"), default="carbon")
    tag.add_argument("--debias-asl", action="store_true", help="Haruka/Camie ASL (0,2,0)")
    tag.add_argument("--ontology", type=Path, help="Danbooru ontology NPZ")
    tag.add_argument("--artifacts", type=Path, help="v1 fitted tournament directory")
    tag.add_argument("--decision-profile", choices=tuple(PROFILES))
    tag.add_argument("--calibration", action="append", default=[], metavar="MODEL=PATH")
    tag.add_argument("--thresholds", type=Path)
    tag.add_argument("--residual", action="store_true", help="apply the fitted bundle's residual head")
    tag.add_argument("--no-context", dest="use_context", action="store_false",
                     help="bypass the fitted bundle's context graph")
    tag.add_argument("--extra-embeddings", type=Path, help="NPY [images,features], e.g. DINO+SigLIP")
    tag.add_argument("--compact", action="store_true", help="omit dense per-view and ensemble arrays")
    bench.add_argument("--threads", type=int, nargs="+", default=[None])
    bench.add_argument("--repeats", type=int, default=3)
    return parser


def benchmark(model, images, repeats):
    """Use the driver's actual microbatch policy. Warm up the exact measured shape."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    model.predict_batch(images)
    samples = []
    for _ in range(repeats):
        model.predict_batch(images)
        samples.append(model.runtime.latency_ms / len(images))
    runtime = model.runtime
    return dict(model=model.model_id, provider=runtime.provider_used, threads=runtime.threads,
                batch_sizes=runtime.last_batch_sizes, forward_ms_per_image=samples,
                median_ms_per_image=median(samples))


def _emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def main(argv=None):
    parser = _parser()
    argv = sys.argv[1:] if argv is None else argv
    # Also accept the short form: --preset balanced image.png
    if (not {"models", "benchmark", "tag"}.intersection(argv)
            and any(arg.partition("=")[0] in ("--preset", "--bundle") for arg in argv)):
        argv = ["tag", *argv]
    args = parser.parse_args(argv)
    if bool(args.command) == bool(args.inventory):
        parser.error("choose one command or inventory flag")
    if args.inventory == "presets":
        _emit(dict(presets={name: asdict(spec) for name, spec in PRESETS.items()}))
        return 0
    roots = (args.cache_root,) if hasattr(args, "cache_root") else DEFAULT_ROOTS
    ids = (*TAGGER_IDS, "yolo26m_body")
    if args.command == "models" or args.inventory == "models":
        found = discover_models(roots, model_ids=ids)
        _emit(dict(models=[dict(model_id=k, cached=k in found,
                                kind="tagger" if k in TAGGER_IDS else "detector") for k in ids],
                   detectors=DETECTOR_IDS, auxiliary=list(AUXILIARY)))
        return 0
    try:
        if args.command == "benchmark":
            images = [load_canonical_image(p) for p in args.images]
            for n in args.threads:
                for name in args.models:
                    model = load_model(get_model_spec(name, roots), provider=args.provider, threads=n)
                    _emit(benchmark(model, images, args.repeats))
                    del model
            return 0
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        options = vars(args).copy()
        for key in ("command", "inventory", "cache_root", "images",
                    "extra_embeddings", "compact", "batch_size"):
            options.pop(key, None)
        options["calibration"] = dict(pair.split("=", 1) for pair in args.calibration)
        engine = AnimeTaggerEngine(**options, roots=roots, evidence=not args.compact)
        extra = None
        if args.extra_embeddings:
            extra = np.load(args.extra_embeddings, mmap_mode="r", allow_pickle=False)
            if extra.ndim != 2 or len(extra) != len(args.images):
                raise ValueError("provide one extra feature vector per input image")
        for i in range(0, len(args.images), args.batch_size):
            batch = slice(i, i + args.batch_size)
            vectors = None if extra is None else extra[batch]
            rows = engine.tag_batch(args.images[batch], extra_embeddings=vectors)
            for path, row in zip(args.images[batch], rows, strict=True):
                _emit(dict(image=str(path), **row))
        return 0
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
