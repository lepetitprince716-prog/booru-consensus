"""Image loading, preprocessing, vocabularies and ONNX sessions."""

from __future__ import annotations

from io import BytesIO
import json

import numpy as np
import pytest
from PIL import Image, ImageCms
from scipy.special import expit

from anime_tagger import load_canonical_image
from anime_tagger.models.detectors import score_to_percentile
from anime_tagger.preprocess import camie_v2, cl_tagger_1_02, pixai_v09, wd14
from anime_tagger.runtime import (
    OnnxSession, check_logit_parity, discover_models, ensure_logit_onnx, probability_logits,
)
from anime_tagger.types import ModelSpec
from anime_tagger.vocab import build_unified_vocabulary, canonicalize_tag


@pytest.mark.parametrize("mode,pixel,expected", [
    ("L", 0, (0, 0, 0)), ("L", 128, (128, 128, 128)), ("1", 0, (0, 0, 0)),
    ("CMYK", (0, 0, 0, 255), (0, 0, 0)), ("YCbCr", (120, 128, 128), (120, 120, 120)),
    ("I;16", 32768, (128, 128, 128)), ("LA", (0, 128), (127, 127, 127)),
])
def test_luminance_is_not_alpha(mode, pixel, expected):
    im = load_canonical_image(Image.new(mode, (1, 1), pixel))
    assert im.has_real_alpha == (mode == "LA")
    assert im.composite_on().getpixel((0, 0)) == expected
    np.testing.assert_array_equal(wd14([im])[0, 0, 0], expected[::-1])


@pytest.mark.parametrize("mode,transparent", [("P", 0), ("RGB", (255, 0, 0))])
def test_png_transparency(mode, transparent):
    im = Image.new(mode, (2, 1), transparent)
    if mode == "P":
        im.putpalette([255, 0, 0, 0, 0, 255])
        im.putpixel((1, 0), 1)
    else:
        im.putpixel((1, 0), (0, 0, 255))
    encoded = BytesIO()
    im.save(encoded, format="PNG", transparency=transparent)
    image = load_canonical_image(encoded.getvalue())
    assert image.image.mode == "RGBA" and image.is_alpha_cutout
    assert image.composite_on().getpixel((0, 0)) == (255, 255, 255)
    assert image.composite_on((12, 34, 56)).getpixel((0, 0)) == (12, 34, 56)
    assert image.composite_on().getpixel((1, 0)) == (0, 0, 255)


def test_exif_is_applied_once():
    im = Image.new("RGB", (3, 2))
    im.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    encoded = BytesIO()
    im.save(encoded, format="PNG", exif=exif)
    oriented = load_canonical_image(encoded.getvalue())
    assert oriented.size == (2, 3)
    assert oriented.image.getpixel((1, 0)) == (255, 0, 0)
    assert load_canonical_image(oriented.image).size == (2, 3)


def test_icc_transform_and_invalid_fallback():
    lab = Image.new("LAB", (2, 2), (120, 150, 168))
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB"))
    lab.info["icc_profile"] = profile.tobytes()
    expected = ImageCms.profileToProfile(lab, profile, ImageCms.createProfile("sRGB"),
                                         outputMode="RGB")
    assert load_canonical_image(lab).image.tobytes() == expected.tobytes()
    rgba = Image.new("RGBA", (2, 2), (9, 8, 7, 42))
    rgba.info["icc_profile"] = b"not a profile"
    with pytest.warns(RuntimeWarning, match="ICC"):
        image = load_canonical_image(rgba)
    assert image.image.getpixel((0, 0)) == (9, 8, 7, 42)


def test_native_composite_and_cutout_boundary():
    im = Image.new("RGBA", (20, 1), (0, 20, 70, 255))
    im.putpixel((0, 0), (255, 0, 0, 6))
    assert not load_canonical_image(im).is_alpha_cutout
    im.putpixel((0, 0), (255, 0, 0, 5))
    assert load_canonical_image(im).is_alpha_cutout
    a = np.zeros((5, 1100, 4), np.uint8)
    a[:, ::2] = (250, 60, 20, 255)
    source = Image.fromarray(a)
    reference = Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("RGB")
    for build in (wd14, camie_v2, pixai_v09, cl_tagger_1_02):
        actual = build([load_canonical_image(source), reference])
        assert actual.flags.c_contiguous and actual.dtype == np.float32
        np.testing.assert_array_equal(actual[0], actual[1])


@pytest.mark.parametrize("kernel", ["BICUBIC", "INTER_AREA", "LANCZOS"])
def test_wd_bgr_resize_before_padding(kernel):
    image = Image.new("RGB", (900, 450), (25, 50, 100))
    x = wd14([image, image.crop((0, 0, 100, 100))], interpolation=kernel)
    assert x.shape == (2, 448, 448, 3)
    np.testing.assert_array_equal(x[0, 111, 0], [255, 255, 255])
    np.testing.assert_array_equal(x[0, 112, 0], [100, 50, 25])
    np.testing.assert_array_equal(x[1, 0, 0], [100, 50, 25])


def test_model_native_geometry_channels_and_normalization():
    rgb = (21, 91, 204)
    im = Image.new("RGB", (7, 3), rgb)
    camie = camie_v2([im])
    assert camie.shape == (1, 3, 512, 512)
    for y, pixel in [(145, (124, 116, 104)), (146, rgb), (365, (124, 116, 104))]:
        expected = (np.array(pixel) / 255 - (.485, .456, .406)) / (.229, .224, .225)
        np.testing.assert_allclose(camie[0, :, y, 30], expected, atol=3e-7)
    pixai, cl = pixai_v09([im]), cl_tagger_1_02([im])
    assert pixai.shape == cl.shape == (1, 3, 448, 448)
    np.testing.assert_allclose(pixai[0, :, 0, 0], np.array(rgb) / 127.5 - 1, atol=1e-7)
    np.testing.assert_array_equal(cl[0, :, 0, 0], [1, 1, 1])
    np.testing.assert_allclose(cl[0, :, 224, 224], np.array(rgb[::-1]) / 127.5 - 1, atol=1e-7)


def test_aesthetic_interpolates_between_neighbors():
    s = [-1, 0, .5, 1, 1.01, 1.5, 2, 3]
    p = score_to_percentile(s, [0, 1, 2], [0, .2, 1])
    np.testing.assert_allclose(p, [0, 0, .1, .2, .208, .6, 1, 1], atol=1e-15)
    with pytest.raises(ValueError):
        score_to_percentile(1, [0, 2, 1], [0, .2, 1])


def test_parity_and_clipped_inverse():
    true = np.array([-20., 0., 20.], np.float32)
    approx = probability_logits(expit(true))
    assert approx.dtype == np.float32
    np.testing.assert_allclose(approx, [-13.81551, 0., 13.81551], atol=1e-5)
    assert check_logit_parity(true, true + .005) < .01
    for delta in [np.nan, np.inf, .1]:
        with pytest.raises(FloatingPointError):
            check_logit_parity(true, true + delta)
    with pytest.raises(FloatingPointError):
        check_logit_parity(np.array([0.]), np.array([.01]))


@pytest.mark.parametrize("batch_dim", [1, "batch"])
def test_static_microbatch_and_surgery(tmp_path, batch_dim):
    import onnx
    from onnx import TensorProto, helper

    # A real, executable fixed-batch graph exercises a case absent from the six taggers.
    def value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [batch_dim, 2])

    graph = helper.make_graph([helper.make_node("Neg", ["x"], ["z"]),
                               helper.make_node("Sigmoid", ["z"], ["p"])],
                              "probe", [value("x")], [value("p")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    source = tmp_path / "source.onnx"
    onnx.save(model, source)
    variant = ensure_logit_onnx(source, tmp_path / "derived")
    assert variant != source and ensure_logit_onnx(source, variant.parent) == variant
    assert ensure_logit_onnx(variant, variant.parent) == variant
    assert source.read_bytes() == model.SerializeToString()
    onnx.checker.check_model(str(variant))
    session = OnnxSession(variant, "cpu")
    data = np.array([[80., -20.], [1., 2.], [3., -4.]], np.float32)
    np.testing.assert_array_equal(session.run_batch(data)["z"], -data)
    assert session.dynamic_batch == (batch_dim == "batch")
    assert session.last_batch_sizes == ((3,) if session.dynamic_batch else (1, 1, 1))


def test_vocabulary_support_aliases_and_collisions(tmp_path):
    assert canonicalize_tag("  Bad   Hands  ") == "bad_hands"
    for name in ["^_^", ">_<", ":d", "a__(series)"]:
        assert canonicalize_tag(name) == name
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("name,category\nold name,0\nnew_name,0\nalpha,4\n")
    b.write_text("name,category\nnew_name,0\nalpha,0\n")
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps({"aliases": {"old_name": "next", "next": "new name"}}))
    models = {p.stem: ModelSpec(p.stem, p, p, "wd14", "sigmoid") for p in (a, b)}
    v = build_unified_vocabulary(models, ontology_path=aliases)
    assert v.categories == ("general", "character", "general")
    np.testing.assert_array_equal(v.support_mask, [[1, 1, 0], [1, 0, 1]])
    np.testing.assert_allclose(v.align("a", np.array([[-3., -4., 1.]], np.float32)),
                               [[-3., 1., np.nan]])
    with pytest.raises(ValueError, match="Cyclic"):
        build_unified_vocabulary(models, aliases={"old_name": "new_name", "new_name": "old_name"})


@pytest.fixture(scope="module")
def snapshots():
    models = discover_models()
    if not models:
        pytest.skip("No cached tagger checkpoints")
    return models


def test_real_vocabulary(snapshots):
    v = build_unified_vocabulary(snapshots)
    assert len(set(v.canonical_tags)) == len(v.canonical_tags)
    print("unified", v.support_mask.shape, "support", v.support_mask.sum(axis=1))
    for m, model_id in enumerate(v.model_ids):
        assert v.support_mask[m, v.index_map[model_id]].all()
        assert v.support_mask[m, v.canonical_tags.index("general")] == (model_id != "pixai_v09")
