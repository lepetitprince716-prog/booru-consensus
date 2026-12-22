"""Style reader contracts with a stub encoder; no model files are read."""

from dataclasses import asdict
import json

import numpy as np
from PIL import Image
import pytest

from anime_tagger import AnimeTagger, AnimeTaggerEngine, style
from anime_tagger.style import StyleReader, gate_features, prepare

ARTISTS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")


class Encoder:
    """Lead of the top artist over the second equals the image's mean brightness times eight."""

    def __init__(self, *args, **kwargs):
        pass

    def run_batch(self, batch):
        light = (batch * style._STD[:, None, None] + style._MEAN[:, None, None]).mean((1, 2, 3))
        logits = np.tile(np.array([0, 1, 9, 2, 3, 4], "f"), (len(batch), 1))
        logits[:, 2] = 4 + 8 * light
        return dict(style=np.eye(len(batch), 256, dtype="f"), logits=logits)


@pytest.fixture
def reader(tmp_path, monkeypatch):
    folder = tmp_path / ("models--" + style.REPO.replace("/", "--")) / "snapshots/1"
    folder.mkdir(parents=True)
    (folder / style.GRAPH).touch()
    (folder / style.LABELS).write_text(json.dumps(ARTISTS), "utf-8")
    monkeypatch.setattr(style, "GATE_WEIGHTS", np.array([0., 0., 1., 0.]))
    monkeypatch.setattr(style, "GATE_BIAS", -4.)
    monkeypatch.setattr(style, "GATE_CUT", .5)
    monkeypatch.setattr(style, "OnnxSession", Encoder)
    return dict(roots=(tmp_path,))


@pytest.mark.parametrize("size", [(300, 900), (900, 300), (512, 512), (37, 41)])
def test_prepare_keeps_proportions_and_the_centre(size):
    image = Image.new("RGB", size, "black")
    w, h = size
    image.paste("white", (w // 2 - 4, h // 2 - 4, w // 2 + 4, h // 2 + 4))
    x = prepare(image) * style._STD[:, None, None] + style._MEAN[:, None, None]
    assert x.shape == (3, 512, 512)
    rows, cols = np.nonzero(x[0] > .5)
    scale = 512 / min(size)
    assert np.ptp(rows) == pytest.approx(8 * scale, abs=scale + 2)
    assert np.ptp(cols) == pytest.approx(8 * scale, abs=scale + 2)
    assert abs(rows.mean() - 255.5) <= scale and abs(cols.mean() - 255.5) <= scale


def test_prepare_puts_transparency_on_white():
    x = prepare(Image.new("RGBA", (64, 64), (0, 0, 0, 0)))
    np.testing.assert_allclose(x[:, 0, 0], (1 - style._MEAN) / style._STD, rtol=1e-5)


def test_gate_features_against_direct_formula():
    z = np.array([[1., 4., 2.5], [-3., -9., -3.]])
    top, share, lead, evidence = gate_features(z).T
    np.testing.assert_allclose(top, [4, -3])
    np.testing.assert_allclose(lead, [1.5, 0])
    np.testing.assert_allclose(np.exp(share), [np.exp(4) / np.exp(z[0]).sum(), np.exp(-3) / np.exp(z[1]).sum()])
    np.testing.assert_allclose(evidence, np.log(np.exp(z).sum(1)))


def test_unrecognised_hand_names_nobody_but_still_lists_the_closest(reader):
    pale, dark = StyleReader(**reader).predict_batch(
        [Image.new("RGB", (64, 64), c) for c in ("white", "black")])
    assert pale.artist == "gamma" and pale.confidence > .5
    assert dark.artist is None and dark.confidence < .5
    assert len(dark.closest) == 5 and list(pale.closest)[0] == "gamma"
    assert list(pale.closest.values()) == sorted(pale.closest.values(), reverse=True)


def test_engine_reports_style_as_json(reader):
    engine = AnimeTaggerEngine((), auxiliary=("style",), **reader)
    row = engine.tag(Image.new("RGB", (80, 64), "white"))
    found = json.loads(json.dumps(row["auxiliary"]["style"], allow_nan=False))
    assert found["artist"] == "gamma" and len(found["embedding"]) == 256
    assert found == asdict(engine.auxiliary["style"].predict_batch([Image.new("RGB", (80, 64), "white")])[0])


def test_typed_result_carries_style(reader):
    image = Image.new("RGB", (80, 64), "white")
    found = AnimeTagger((), auxiliary=("style",), **reader).tag(image).auxiliary.style
    assert found == StyleReader(**reader).predict_batch([image])[0]
    assert AnimeTagger((), auxiliary=("style",), **reader).tag_batch([image])[0].auxiliary.style == found


def test_missing_model_is_reported_by_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaloscope"):
        StyleReader(roots=(tmp_path,))
