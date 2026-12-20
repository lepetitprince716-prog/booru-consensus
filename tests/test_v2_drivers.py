"""Small, executable ONNX graphs for the five v2 checkpoint contracts."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from PIL import Image
import pytest
from scipy.special import expit

from anime_tagger.models import load_model
from anime_tagger.models.pixai_v10 import PixAIV10, PixAIV10FP16
from anime_tagger.preprocess import camie_v2, dtq_b16, pixai_v09, wd14, wd14_norm
from anime_tagger.runtime import (
    MODEL_IDS, TAGGER_IDS, V2_SOTA_MODEL_IDS, OnnxSession, _select_providers,
    discover_models, ensure_logit_onnx, get_model_spec,
)
from anime_tagger.vocab import load_best_thresholds, load_model_vocab


def _snapshot(root, repo):
    path = root / ("models--" + repo.replace("/", "--")) / "snapshots" / "rev"
    path.mkdir(parents=True)
    return path


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _model(nodes, inputs, outputs, initializers=()):
    graph = helper.make_graph(nodes, "test", inputs, outputs, initializer=initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def _image_graph(path, side, *, features=False, external=False, sigmoid=False):
    """A three-label RGB projection. Two external tensors share a data file."""
    name = "input" if features else "pixel_values"
    source = helper.make_tensor_value_info(name, T.FLOAT, ["B", 3, side, side])
    nodes = [
        helper.make_node("GlobalAveragePool", [name], ["pool"]),
        helper.make_node("Flatten", ["pool"], ["embedding"]),
        helper.make_node("Gemm", ["embedding", "w", "b"], ["logits"]),
    ]
    outputs = ["logits"]
    if features or sigmoid:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["prediction"]))
        outputs = ["embedding", "logits", "prediction"] if features else ["prediction"]
    graph = _model(nodes, [source],
                   [helper.make_tensor_value_info(k, T.FLOAT, ["B", 3]) for k in outputs],
                   [numpy_helper.from_array(np.eye(3, dtype="f"), "w"),
                    numpy_helper.from_array(np.array([1., 2., 3.], "f"), "b")])
    onnx.save(graph, path, save_as_external_data=external, location="model.onnx.data",
              size_threshold=0)


def test_cohorts_and_provider_priority():
    assert MODEL_IDS == ("wd14_swinv2_v3", "wd14_eva02_large", "wd14_convnext_v3",
                         "camie_v2", "pixai_v09", "cl_tagger_1_02")
    assert V2_SOTA_MODEL_IDS == ("pixai_v10_fp16", "animetimm_caformer_b36",
                                 "animetimm_eva02_large", "dtq_l16", "cl_tagger_v2",
                                 "wd14_vit_large_v3", "wd_eva02_2026_canary")
    assert TAGGER_IDS == (*MODEL_IDS, "haruka_tagger", "kagami_24k", "dtq_b16", "pixai_v10",
                          *V2_SOTA_MODEL_IDS)
    cuda, core, cpu = "CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"
    assert _select_providers("auto", [cpu, core, cuda]) == [cuda, cpu]
    assert _select_providers("auto", [cpu, cuda]) == [cuda, cpu]
    assert _select_providers("auto", [cpu, core]) == [cpu]
    assert _select_providers("auto", [cpu]) == [cpu]
    assert _select_providers("coreml", [cpu, core]) == [core]
    assert _select_providers("cuda", [cuda, cpu]) == [cuda]
    assert _select_providers("cpu", [cuda, cpu]) == [cpu]
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider unavailable"):
        _select_providers("cuda", [cpu])
    with pytest.raises(ValueError, match="Unknown provider"):
        _select_providers("gpu", [cuda])


def test_fp16_feeds_outputs_and_integer_indices(tmp_path):
    x = helper.make_tensor_value_info("x", T.FLOAT16, ["B", 3])
    y = helper.make_tensor_value_info("logits", T.FLOAT16, ["B", 3])
    i = helper.make_tensor_value_info("ids", T.INT64, ["B", 1])
    graph = _model([helper.make_node("Neg", ["x"], ["logits"]),
                    helper.make_node("ArgMax", ["x"], ["ids"], axis=1)], [x], [y, i])
    path = tmp_path / "fp16.onnx"
    onnx.save(graph, path)
    session = OnnxSession(path, "cpu", threads=1)
    data = np.array([[.12345, -4., 1.], [2., 1., -80.]], dtype="f")
    for out in [session.run({"x": data}), session.run_batch(data, max_batch_size=1)]:
        assert out["logits"].dtype == np.float32 and out["ids"].dtype == np.int64
        np.testing.assert_array_equal(out["logits"], -data.astype("e").astype("f"))
        np.testing.assert_array_equal(out["ids"], [[2], [0]])
    assert data.dtype == np.float32


def test_pixai_fp16_pre_sigmoid_cast_and_style(tmp_path):
    root = _snapshot(tmp_path, "Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8")
    (root / "selected_tags.csv").write_text("tag_id,name,category\n5,solo,0\n8,ink,1\n")
    path = root / "model_fp16.onnx"
    x = helper.make_tensor_value_info("input", T.FLOAT, ["B", 2])
    y = helper.make_tensor_value_info("prediction", T.FLOAT, ["B", 2])
    graph = _model([helper.make_node("Cast", ["input"], ["raw"], to=T.FLOAT16),
                    helper.make_node("Sigmoid", ["raw"], ["p16"]),
                    helper.make_node("Cast", ["p16"], ["prediction"], to=T.FLOAT)], [x], [y])
    onnx.save(graph, path)
    spec = get_model_spec("pixai_v10_fp16", [tmp_path])
    assert spec.onnx_path == path and load_best_thresholds(spec) is None
    assert PixAIV10.max_batch_size == 1 and PixAIV10FP16.max_batch_size == 4
    assert PixAIV10FP16.cpu_max_batch_size == 1
    assert "pixai_v10" not in discover_models([tmp_path], model_ids=TAGGER_IDS)
    driver = load_model(spec, provider="cpu", surgery_dir=tmp_path)
    assert driver.categories == ("general", "style") and driver.logit_source == "pre_sigmoid"
    onnx.checker.check_model(str(driver.runtime.path))
    assert driver.runtime.outputs[0].type == "tensor(float)"
    data = np.array([[80., -80.], [1., -2.], [0., 0.], [4., -4.], [2., -2.]], "f")
    out = driver.decode(driver.runtime.run_batch(data, max_batch_size=driver.max_batch_size))
    assert driver.runtime.last_batch_sizes == (4, 1)
    # predict_batch enforces cpu_max_batch_size=1 on CPU while keeping max_batch_size=4 for CUDA.
    orig_pre = driver.preprocess
    driver.preprocess = lambda imgs: data[:len(imgs)]
    try:
        cpu_pred = driver.predict_batch([object(), object(), object()])
        assert driver.runtime.last_batch_sizes == (1, 1, 1)
        np.testing.assert_array_equal(cpu_pred.logits, data[:3])
        driver.runtime.provider_used = "CUDAExecutionProvider"
        cuda_pred = driver.predict_batch([object(), object(), object(), object(), object()])
        assert driver.runtime.last_batch_sizes == (4, 1)
        np.testing.assert_array_equal(cuda_pred.logits, data)
    finally:
        driver.runtime.provider_used = "CPUExecutionProvider"
        driver.preprocess = orig_pre
    np.testing.assert_array_equal(out.logits, data)
    assert out.embeddings is None and out.probs.dtype == np.float32
    native = load_model(spec, provider="cpu", surgery=False)
    np.testing.assert_allclose(out.probs, native.runtime.run_batch(data)["prediction"], atol=5e-4)
    assert path.read_bytes() == graph.SerializeToString()
    pixels = driver.preprocess([Image.new("RGB", (5, 3), (255, 128, 0))])
    assert pixels.shape == (1, 3, 1008, 1008)
    np.testing.assert_array_equal(pixels[0, :, 200, 0], [-1, -1, -1])
    np.testing.assert_allclose(pixels[0, :, 201, 0], [1, 1/255, -1], atol=1e-7)


@pytest.mark.parametrize("name,arch,side,mean,std", [
    ("animetimm_caformer_b36", "caformer_b36", 384, [.485, .456, .406], [.229, .224, .225]),
    ("animetimm_eva02_large", "eva02_large_patch14_448", 448,
     [.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711]),
])
def test_animetimm_transform_embeddings_thresholds(tmp_path, name, arch, side, mean, std):
    repo = arch + ".dbv4-full"
    primary = _snapshot(tmp_path, "animetimm/" + repo)
    mirror = _snapshot(tmp_path, "Mooshie/" + repo)
    for root in (mirror, primary):
        _image_graph(root / "model.onnx", side, features=True)
        _write(root / "config.json", {"tags": ["general", "hat", "alice"]})
        (root / "selected_tags.csv").write_text(
            "tag_id,name,category,best_threshold\n9999999,general,9,.4\n2,hat,0,.1\n1,alice,4,.8\n")
        _write(root / "preprocess.json", {"test": [
            {"type": "pad_to_size", "size": [512, 512], "interpolation": "bilinear",
             "background_color": "white"},
            {"type": "resize", "size": side if side == 384 else [side, side],
             "interpolation": "bicubic", "antialias": True, "max_size": None},
            {"type": "center_crop", "size": [side, side]}, {"type": "maybe_to_tensor"},
            {"type": "normalize", "mean": mean, "std": std},
        ]})
        spec = get_model_spec(name, [tmp_path])
        assert spec.onnx_path.parent == spec.vocab_path.parent == root
    driver = load_model(spec, provider="cpu", threads=1)
    assert driver.categories == ("rating", "general", "character")
    np.testing.assert_allclose(load_best_thresholds(spec), [.4, .1, .8])
    image = Image.fromarray(np.arange(3 * 7 * 19, dtype=np.uint8).reshape(7, 19, 3))
    square = Image.new("RGB", (512, 512), "white")
    square.paste(image.resize((512, 189), Image.Resampling.BILINEAR), (0, 161))
    rgb = np.asarray(square.resize((side, side), Image.Resampling.BICUBIC), dtype="f")
    expected = (rgb / 255 - np.float32(mean)) / np.float32(std)
    batch = driver.preprocess([image])
    np.testing.assert_array_equal(batch[0], expected.transpose(2, 0, 1))
    result = driver.predict_batch([image, Image.new("RGB", (7, 7), "red")])
    assert result.embeddings.shape == result.logits.shape == (2, 3)
    np.testing.assert_allclose(result.logits, result.embeddings + [1, 2, 3], atol=3e-7)
    np.testing.assert_allclose(result.probs, expit(result.logits), atol=2e-7)
    _write(primary / "config.json", {"tags": ["general", "alice", "hat"]})
    with pytest.raises(ValueError, match="label order"):
        load_model_vocab(spec)


def test_dtq_order_and_letterbox(tmp_path):
    root = _snapshot(tmp_path, "realphongha/danbooru-tag-query")
    path = root / "models/DanbooruTagQuery_l16_448x448"
    path.mkdir(parents=True)
    _write(path / "config.json", {"num_classes": 3, "image_size": 448})
    _write(path / "tag_to_id.json", {"bob": 2, "hat": 0, "series": 1})
    _write(path / "tag_category.json", {"hat": 0, "bob": 4, "series": 3, "extra": 0})
    _image_graph(path / "model.onnx", 448)
    spec = get_model_spec("dtq_l16", [tmp_path])
    driver = load_model(spec, provider="cpu", threads=1)
    assert driver.tags == ("hat", "series", "bob")
    assert driver.categories == ("general", "copyright", "character")
    image = Image.new("RGB", (5, 2), (23, 97, 186))
    batch = driver.preprocess([image])
    np.testing.assert_array_equal(batch, dtq_b16([image]))
    for row, pixel in [(133, (0, 0, 0)), (134, (23, 97, 186)), (313, (0, 0, 0))]:
        expected = (np.array(pixel) / 255 - (.485, .456, .406)) / (.229, .224, .225)
        np.testing.assert_allclose(batch[0, :, row, 42], expected, atol=3e-7)
    assert driver.predict_batch([image] * 3).logits.shape == (3, 3)
    assert driver.runtime.last_batch_sizes == (2, 1)
    _write(path / "tag_to_id.json", {"bob": 3, "hat": 0, "series": 1})
    with pytest.raises(ValueError, match="tag IDs"):
        load_model_vocab(spec)


def test_cl_v2_external_native_and_rgb_warp(tmp_path):
    path = _snapshot(tmp_path, "cella110n/cl_tagger_v2") / "v2_00"
    path.mkdir()
    _write(path / "model_vocabulary.json", {
        "idx_to_tag": {"1": "green eyes", "2": "best quality", "0": "alice"},
        "tag_to_category": {"green eyes": "General", "best quality": "Quality", "alice": "Character"},
    })
    graph = path / "model.onnx"
    _image_graph(graph, 384, external=True)
    spec = get_model_spec("cl_tagger_v2", [tmp_path])
    assert ensure_logit_onnx(graph, tmp_path / "surgery") == graph
    driver = load_model(spec, provider="cpu", threads=1, surgery_dir=tmp_path / "surgery")
    assert not (tmp_path / "surgery").exists() and driver.logit_source == "native"
    assert driver.tags == ("alice", "green eyes", "best quality")
    assert driver.categories == ("character", "general", "quality")
    image = Image.new("RGBA", (7, 3), (255, 0, 127, 0))
    image.putpixel((1, 1), (50, 220, 180, 255))
    rgb = image.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC)
    expected = (np.asarray(rgb, dtype="f") / 255 - .5) / .5
    np.testing.assert_allclose(driver.preprocess([image])[0], expected.transpose(2, 0, 1), atol=1e-7)
    result = driver.predict_batch([Image.new("RGB", (3, 5), "red")])
    np.testing.assert_array_equal(result.logits, [[2., 1., 2.]])
    assert result.embeddings is None
    partial = _snapshot(tmp_path / "partial", "cella110n/cl_tagger_v2") / "v2_00"
    partial.mkdir()
    for p in (graph, spec.vocab_path):
        (partial / p.name).symlink_to(p)
    with pytest.raises(FileNotFoundError, match="model.onnx.data"):
        get_model_spec("cl_tagger_v2", [tmp_path / "partial"])


def test_surgery_shares_external_file_with_offsets(tmp_path):
    graph = tmp_path / "model.onnx"
    _image_graph(graph, 2, external=True, sigmoid=True)
    data = tmp_path / "model.onnx.data"
    original = graph.read_bytes(), data.read_bytes()
    variant = ensure_logit_onnx(graph, tmp_path / "derived")
    assert variant != graph and ensure_logit_onnx(graph, variant.parent) == variant
    onnx.checker.check_model(str(variant))
    model = onnx.load(variant, load_external_data=False)
    locations = [onnx.external_data_helper.ExternalDataInfo(t) for t in model.graph.initializer]
    assert [e.offset for e in locations] == [0, 36]
    assert len({e.location for e in locations}) == 1
    link = Path(locations[0].location)
    assert link == Path("model.onnx.data") and (variant.parent / link).samefile(data)
    assert data.stat().st_nlink == 1
    sample = np.full((2, 3, 2, 2), 20, np.float32)
    result = OnnxSession(variant, "cpu", threads=1).run_batch(sample)
    np.testing.assert_array_equal(result["logits"], [[21, 22, 23]] * 2)
    assert (graph.read_bytes(), data.read_bytes()) == original


def test_round3_nonuniform_rgb_and_native_resize():
    image = Image.fromarray(np.arange(7 * 13 * 3, dtype=np.uint8).reshape(7, 13, 3))
    pix = np.asarray(image.resize((448, 448), Image.Resampling.BILINEAR), "f") / 127.5 - 1
    np.testing.assert_array_equal(pixai_v09([image])[0], pix.transpose(2, 0, 1))
    square = Image.new("RGB", (512, 512), (124, 116, 104))
    square.paste(image.resize((512, 275), Image.Resampling.LANCZOS), (0, 118))
    camie = (np.asarray(square) / 255 - (.485, .456, .406)) / (.229, .224, .225)
    np.testing.assert_allclose(camie_v2([image])[0], camie.transpose(2, 0, 1), atol=4e-7)


def test_wd14_norm_contract():
    image = Image.new("RGB", (64, 32), (255, 128, 0))
    raw = wd14([image])
    norm = wd14_norm([image])
    assert raw.shape == norm.shape == (1, 448, 448, 3)
    np.testing.assert_allclose(norm, raw / 127.5 - 1.0, atol=1e-6)
    assert float(norm.min()) >= -1.0 - 1e-6 and float(norm.max()) <= 1.0 + 1e-6
