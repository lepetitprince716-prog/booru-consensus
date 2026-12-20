"""Offline model discovery, ONNX surgery and checked, reusable inference sessions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import hashlib
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import numpy as np

from .types import FloatArray, ModelSpec

LAB = Path(os.environ.get("TAGGER_LAB", str(Path.home() / ".cache/anime-tagger")))
DEFAULT_ROOTS = (LAB / "hf_cache/hub", Path.home() / ".cache/huggingface/hub")
SURGERY_DIR = LAB / "onnx_surgery"
_WD_REPOS = {
    "wd14_swinv2_v3": "SmilingWolf/wd-swinv2-tagger-v3",
    "wd14_eva02_large": "SmilingWolf/wd-eva02-large-tagger-v3",
    "wd14_convnext_v3": "SmilingWolf/wd-convnext-tagger-v3",
}
_V2_WD_REPOS = {
    "wd14_vit_large_v3": "SmilingWolf/wd-vit-large-tagger-v3",
    "wd_eva02_2026_canary": "Misaka41Z/wd-eva02-tagger-2026-canary-onnx",
}
_ALL_WD_REPOS = {**_WD_REPOS, **_V2_WD_REPOS}
_BASE_MODELS = {
    "camie_v2": ("Camais03/camie-tagger-v2", "camie-tagger-v2.onnx",
                 "camie-tagger-v2-metadata.json", "two_stage"),
    "pixai_v09": ("deepghs/pixai-tagger-v0.9-onnx", "model.onnx", "selected_tags.csv", "logits"),
    "cl_tagger_1_02": ("cella110n/cl_tagger", "cl_tagger_1_02/model_optimized.onnx",
                       "cl_tagger_1_02/tag_mapping.json", "logits"),
}
# The original six-model cohort is also the column order of existing artifacts.
MODEL_IDS = (*_WD_REPOS, *_BASE_MODELS)
_DTQ = "models/DanbooruTagQuery_b16_448x448"
_DTQ_L = "models/DanbooruTagQuery_l16_448x448"
_PIXAI = "Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8"
_DTQ_REPO = "realphongha/danbooru-tag-query"
_V2_MODELS = {
    "pixai_v10_fp16": (_PIXAI, "model_fp16.onnx", "selected_tags.csv", "sigmoid"),
    "animetimm_caformer_b36": ("animetimm/caformer_b36.dbv4-full", "model.onnx",
                               "selected_tags.csv", "logits"),
    "animetimm_eva02_large": ("animetimm/eva02_large_patch14_448.dbv4-full", "model.onnx",
                              "selected_tags.csv", "logits"),
    "dtq_l16": (_DTQ_REPO, f"{_DTQ_L}/model.onnx", f"{_DTQ_L}/tag_to_id.json", "logits"),
    "cl_tagger_v2": ("cella110n/cl_tagger_v2", "v2_00/model.onnx",
                     "v2_00/model_vocabulary.json", "logits"),
}
V2_SOTA_MODEL_IDS = (*_V2_MODELS, *_V2_WD_REPOS)
_MODELS = {
    **_BASE_MODELS,
    "haruka_tagger": ("KaraKaraWitch/haruka-tagger", "haruka-tagger.onnx",
                      "haruka-tagger_metadata.json", "logits"),
    "kagami_24k": ("Redstonexs/kagami-24k", "onnx/model.onnx", "selected_tags.csv", "logits"),
    "dtq_b16": (_DTQ_REPO, f"{_DTQ}/model.onnx", f"{_DTQ}/tag_to_id.json", "logits"),
    "pixai_v10": (_PIXAI, "model_int8.onnx", "selected_tags.csv", "sigmoid"),
    **_V2_MODELS,
}
TAGGER_IDS = (*_WD_REPOS, *_MODELS, *_V2_WD_REPOS)
_DETECTORS = {
    "yolo26m_body": ("krau/anime-body-part-yolo26m", "v2.1.onnx", "class_names.json", "boxes")
}
_SIDECARS = {
    "dtq_b16": (f"{_DTQ}/tag_category.json", f"{_DTQ}/config.json"),
    "dtq_l16": (f"{_DTQ_L}/tag_category.json", f"{_DTQ_L}/config.json"),
    "cl_tagger_v2": ("v2_00/model.onnx.data",),
    "yolo26m_body": ("label.json",),
}
CacheRoots = Sequence[str | Path]


def intra_op_num_threads(threads: int | None = None) -> int:
    """Bound each ORT pool to Apple P-cores so slow E-cores never stall barriers."""
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        return threads
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import subprocess
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True, timeout=2
            ).strip()
            pcores = int(out)
            if pcores >= 1:
                return pcores
        except Exception:
            pass
        return min(os.cpu_count() or 1, 4)
    return min(os.cpu_count() or 1, 2)


def find_snapshot(repo: str, *files: str, roots: CacheRoots = DEFAULT_ROOTS) -> Path:
    """Prefer roots in order, then refs/main, then sorted complete revisions."""
    for root in roots:
        base = Path(root) / ("models--" + repo.replace("/", "--"))
        ref = base / "refs/main"
        main = ref.read_text().strip() if ref.is_file() else None
        snapshots = base / "snapshots"
        if not snapshots.is_dir():
            continue
        for folder in sorted(snapshots.iterdir(), key=lambda p: (p.name != main, p.name)):
            if all((folder / name).is_file() for name in files):
                return folder
    raise FileNotFoundError(f"No cached snapshot of {repo} with {', '.join(files)}")


def get_model_spec(model_id: str, roots: CacheRoots = DEFAULT_ROOTS) -> ModelSpec:
    if model_id in _ALL_WD_REPOS:
        repo = _ALL_WD_REPOS[model_id]
        try:
            embedded = "deepghs/wd14_tagger_with_embeddings"
            path = f"{repo}/model.onnx"
            graph = find_snapshot(embedded, path, roots=roots) / path
        except FileNotFoundError:
            folder = find_snapshot(repo, "model.onnx", "selected_tags.csv", roots=roots)
            graph = folder / "model.onnx"
        else:
            folder = find_snapshot(repo, "selected_tags.csv", roots=roots)
        preprocess = "wd14_norm" if model_id == "wd_eva02_2026_canary" else "wd14"
        return ModelSpec(model_id, graph, folder / "selected_tags.csv", preprocess, "sigmoid")
    registry = _DETECTORS if model_id in _DETECTORS else _MODELS
    repo, graph, tags, kind = registry[model_id]
    if repo.startswith("animetimm/"):
        # Keep graph, transforms and label order together, even on the mirror.
        files = (graph, tags, "preprocess.json", "config.json")
        try:
            folder = find_snapshot(repo, *files, roots=roots)
        except FileNotFoundError:
            mirror = repo.replace("animetimm/", "Mooshie/")
            folder = find_snapshot(mirror, *files, roots=roots)
        return ModelSpec(model_id, folder / graph, folder / tags, "animetimm", kind)
    folder = find_snapshot(repo, graph, tags, *_SIDECARS.get(model_id, ()), roots=roots)
    return ModelSpec(model_id, folder / graph, folder / tags, model_id, kind)


def discover_models(roots: CacheRoots = DEFAULT_ROOTS, *,
                    model_ids: Sequence[str] = MODEL_IDS) -> dict[str, ModelSpec]:
    """Discover cached models. Pass TAGGER_IDS for the full, expanded vocabulary."""
    models = {}
    for name in model_ids:
        try:
            models[name] = get_model_spec(name, roots)
        except FileNotFoundError:
            continue
    return models


def ensure_logit_onnx(src_onnx: str | Path, dst_dir: str | Path = SURGERY_DIR) -> Path:
    """Expose pre-Sigmoid tensors without modifying the source or loading external weights.

    Native logits need no write. Self-contained variants go in dst_dir; external
    variants must be siblings of the source to preserve relative data references.
    """
    import onnx

    src = Path(src_onnx)
    stat = src.stat()
    identity = f"v1:{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    key = hashlib.sha256(identity.encode()).hexdigest()[:24]
    target = Path(dst_dir) / f"{src.stem}-{key}-logits.onnx"
    if target.is_file() and target.stat().st_size:
        return target

    model = onnx.load(src, load_external_data=False)
    graph = model.graph
    producers = {name: node for node in graph.node for name in node.output}
    consumed = Counter(name for node in graph.node for name in node.input)
    exposed = {out.name for out in graph.output}
    changed = False
    for out in list(graph.output):
        node = producers.get(out.name)
        if node is None or out.name in consumed:
            continue
        cast = node if node.op_type == "Cast" else None
        if cast is not None:
            name = cast.input[0]
            if consumed[name] != 1 or name in exposed:
                continue
            node = producers.get(name)
        if node is None or node.op_type != "Sigmoid":
            continue
        raw = node.input[0]
        if raw in exposed:  # PixAI already publishes the same logits.
            graph.output.remove(out)
            if cast is not None:
                graph.node.remove(cast)
        elif cast is not None:
            # Mexes FP16: retain the output cast to float, bypassing only Sigmoid.
            cast.input[0] = raw
            cast.output[0] = out.name = f"{out.name}_logits"
        else:
            out.name = raw
            exposed.add(raw)
            # DeepGHS WD exports the Gemm input as a second [1,1024] output.
            # Its batch axis is the same as the dynamic logits; leaving 1 here
            # makes ORT infer a fixed batch for *both* outputs during optimization.
            head = producers.get(raw)
            if head is not None and head.op_type == "Gemm" and not any(
                a.name == "transA" and a.i for a in head.attribute
            ):
                dim = out.type.tensor_type.shape.dim[0]
                for other in graph.output:
                    if other.name == head.input[0] and dim.dim_param:
                        other.type.tensor_type.shape.dim[0].CopyFrom(dim)
        graph.node.remove(node)
        changed = True
    if not changed:
        return src
    # ONNX's checker rejects both symlinks and hardlinks as replacement data files.
    # Use the snapshot directory, not src.resolve().parent (the HF blob cache).
    external = onnx.external_data_helper
    if any(external.uses_external_data(t) for t in external._get_all_tensors(model)):
        target = src.with_name(target.name)
        if target.is_file() and target.stat().st_size:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".onnx", delete=False) as staged:
        onnx.save(model, staged)
    Path(staged.name).replace(target)
    return target


def probability_logits(probs: np.ndarray) -> FloatArray:
    """Approximation only: a saturated sigmoid does not encode the original logit."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1 - 1e-6)
    return (np.log(p) - np.log1p(-p)).astype(np.float32)


def check_logit_parity(cpu: np.ndarray, candidate: np.ndarray) -> float:
    if cpu.shape != candidate.shape:
        raise ValueError(f"EP output shape mismatch: {cpu.shape} vs {candidate.shape}")
    diff = float(np.max(np.abs(cpu.astype(np.float64) - candidate), initial=0))
    if not diff < 1e-2:
        raise FloatingPointError(f"CoreML vs CPU max_abs_diff={diff:g}, required < 0.01")
    return diff


_PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}


def _select_providers(provider: str, available: Sequence[str]) -> list[str]:
    if provider == "auto":
        # CoreML EP stays opt-in ("coreml"): dynamic-batch ViT/Swin taggers can fail
        # at CoreML runtime or stall compilation on macOS.
        order = [_PROVIDERS[k] for k in ("cuda", "cpu") if _PROVIDERS[k] in available]
        if not order:
            raise RuntimeError(f"No supported provider; installed: {available}")
        return order
    if provider not in _PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    ep = _PROVIDERS[provider]
    if ep not in available:
        raise RuntimeError(f"{ep} unavailable; installed: {available}")
    return [ep]


class OnnxSession:
    """One reusable session per driver. CoreML is parity-checked once per shape."""

    def __init__(self, path: str | Path, provider: str = "auto", *, threads: int | None = None,
                 parity_outputs: Sequence[str] = (), probability_output: str | None = None):
        import onnxruntime as ort
        from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, Fail, RuntimeException

        providers = _select_providers(provider, ort.get_available_providers())
        self.path = Path(path)
        self.threads = intra_op_num_threads(threads)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if providers[0] != _PROVIDERS["cpu"]:
            options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        # A registered EP can still lack CUDA libraries or a writable CoreML build dir.
        # Only auto has alternatives; explicit selections must never silently switch.
        while True:
            try:
                self.session = ort.InferenceSession(
                    str(self.path), sess_options=options, providers=providers, enable_fallback=False
                )
                break
            except (EPFail, Fail, RuntimeException, RuntimeError) as exc:
                if len(providers) == 1:
                    raise
                failed = providers.pop(0)
                warnings.warn(f"{failed} initialization failed, trying {providers[0]}: {exc}",
                              RuntimeWarning, stacklevel=2)
        self.session.disable_fallback()
        active = set(self.session.get_providers())
        if (providers[0] != _PROVIDERS["cpu"]
                and hasattr(self.session, "get_provider_graph_assignment_info")):
            assigned = self.session.get_provider_graph_assignment_info()
            if assigned:
                active.intersection_update(group.ep_name for group in assigned)
        self.provider_used = next((ep for ep in providers if ep in active), None)
        if self.provider_used is None:
            raise RuntimeError(f"{providers} received no graph nodes; active: {active}")
        self.inputs = self.session.get_inputs()
        self.input_dtypes = {x.name: np.float16 if x.type == "tensor(float16)" else np.float32
                             for x in self.inputs if x.type in ("tensor(float16)", "tensor(float)")}
        self.outputs = self.session.get_outputs()
        self.output_names = tuple(x.name for x in self.outputs)
        first = self.inputs[0].shape[0]
        self.dynamic_batch = first is None or isinstance(first, str)
        self.fixed_batch = None if self.dynamic_batch else first
        self.parity_outputs = tuple(parity_outputs)
        self.probability_output = probability_output
        self.parity_by_shape: dict[tuple, float] = {}
        self.latency_ms = 0.
        self.last_batch_sizes: tuple[int, ...] = ()

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one call, including multi-input graphs such as NudeNet NMS."""
        feeds = {name: np.asarray(value, dtype=self.input_dtypes.get(name))
                 for name, value in feeds.items()}
        start = perf_counter()
        outputs = self.session.run(None, feeds)
        self.latency_ms = (perf_counter() - start) * 1000
        result = dict(zip(self.output_names, outputs, strict=True))
        for name, value in result.items():
            if value.dtype.kind == "f":
                result[name] = value = value.astype(np.float32, copy=False)
            if not np.isfinite(value).all():
                raise FloatingPointError(f"{self.provider_used}: non-finite {name}")
        if self.provider_used == _PROVIDERS["coreml"]:
            shape = tuple((name, x.shape) for name, x in feeds.items())
            if shape not in self.parity_by_shape:
                ref = OnnxSession(self.path, "cpu", threads=self.threads).run(feeds)
                differences = []
                for name in self.parity_outputs or self.output_names:
                    cpu, candidate = ref[name], result[name]
                    if name == self.probability_output:
                        cpu, candidate = probability_logits(cpu), probability_logits(candidate)
                    differences.append(check_logit_parity(cpu, candidate))
                self.parity_by_shape[shape] = max(differences)
        return result

    def run_batch(self, batch: np.ndarray, *, max_batch_size: int | None = None
                  ) -> dict[str, np.ndarray]:
        """Honor static batches and any tighter dynamic activation-memory limit."""
        if len(self.inputs) != 1 or not len(batch):
            raise ValueError("run_batch needs a non-empty batch and a single model input")
        if max_batch_size is not None and max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        step = self.fixed_batch or max_batch_size or len(batch)
        if self.fixed_batch and len(batch) % step:
            raise ValueError(f"Expected a multiple of fixed batch size {step}")
        parts = []
        elapsed = 0.
        for i in range(0, len(batch), step):
            chunk = batch[i:i + step]
            part = self.run({self.inputs[0].name: chunk})
            if any(v.shape[0] != len(chunk) for v in part.values()):
                raise ValueError(f"Output batch dimension disagrees with input batch {len(chunk)}")
            parts.append(part)
            elapsed += self.latency_ms
        self.last_batch_sizes = tuple(len(p[self.output_names[0]]) for p in parts)
        self.latency_ms = elapsed
        if len(parts) == 1:
            return parts[0]
        return {name: np.concatenate([part[name] for part in parts]) for name in self.output_names}
