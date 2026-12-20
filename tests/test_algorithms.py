"""Exact small oracles, exhaustive states and seeded property tests, without ONNX."""

from contextlib import contextmanager
from io import BytesIO, StringIO
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
from scipy.special import expit, logit, softmax

from anime_tagger.auxiliary import (
    ConformalRiskControl, LexicalBuckets, RatingStacker, analyze_scene,
    curation_aesthetic_score, ioc, rating_risk,
)
from anime_tagger.calibration import LogOddsCalibrator, Strata
from anime_tagger.compiler import TagCompiler, compile_tags
from anime_tagger.decoder import (
    BREAST_SIZE, COUNT_INPUTS, COUNT_TAGS, FRAME_STATES, FRAMING, SUBJECT_STATES,
    FramingQUBO, ImplicationDAG, OntologyDecoder, ontology_index, solve_subjects,
)
from anime_tagger.fusion import FusionPooler, prior_log_odds
from anime_tagger.residual import (
    CSLSScorer, PCAWhitening, ResidualCorrector, newton_ridge, select_error_tags,
)
from anime_tagger.spatial import (
    HAIR_LENGTH, SpatialRouter, build_chirality, build_routing_masks, damped_logsumexp,
    fit_null_margins, null_residual, zero_anchored,
)
from anime_tagger.thresholds import PROFILES, Thresholds, estimate_propensity, pu_fbeta
from anime_tagger.views import Detection, View, iou, plan_views


def _loss(z, y):
    return np.mean(np.logaddexp(0, z) - y * z)


@pytest.fixture
def memory_files(monkeypatch):
    """Run the real NPZ/JSON codecs with the filesystem boundary kept in RAM."""
    files = {}
    real_open = Path.open

    def open_path(path, mode="r", *args, **kwargs):
        if path.parent != Path("memory"):
            return real_open(path, mode, *args, **kwargs)

        @contextmanager
        def stream():
            cls = BytesIO if "b" in mode else StringIO
            with (cls() if "w" in mode else cls(files[path])) as f:
                yield f
                if "w" in mode:
                    files[path] = f.getvalue()

        return stream()

    monkeypatch.setattr(Path, "open", open_path)
    return files


def test_strata_log_decades_and_category_identity():
    s = Strata.from_counts(["general"] * 8 + ["artist"], [0, 99, 100, 999, 1000, 10**4,
                                                         10**5, 10**6, 1000])
    assert_array_equal(s.tiers[s.index], [1, 1, 2, 2, 3, 4, 5, 6, 3])
    assert s.index[4] != s.index[-1]


def test_eb_affine_and_camie_recover_held_out_signal(memory_files):
    rng = np.random.default_rng(7)
    init = rng.normal(size=(1600, 5))
    refined = rng.normal(size=init.shape)
    # The unseen tail tag is also visually rare. Giving an always-negative tag
    # 50% raw probability shifts the whole stratum's shared intercept.
    init[:, -1] -= 10.
    refined[:, -1] -= 10.
    target_z = 2 * init + np.array([.8, -.8, 0., 0., 0.])
    target_z[:, 2:4] = 1.4 * refined[:, 2:4] - .7
    y = rng.binomial(1, expit(target_z))
    y[:, -1] = 0
    strata = Strata.from_counts(["general"] * 5, [50, 90, 500, 800, 50])
    obs = np.ones_like(y, bool)
    obs[::5, -1] = False
    z = init.copy()
    z[~obs] = np.nan
    cal = LogOddsCalibrator.fit(z[:1200], y[:1200], strata, refined_logits=refined[:1200],
                                 observed=obs[:1200])
    assert np.all(cal.temperature > 0)
    assert np.all((0 <= cal.rho) & (cal.rho <= 1.2))
    assert cal.rho[0] < .15 and cal.rho[1] > .85
    assert cal.delta[0] > 0 > cal.delta[1] and cal.delta[-1] == 0.
    output = cal.transform(init, refined_logits=refined)
    assert _loss(output[1200:], y[1200:]) < _loss(init[1200:], y[1200:])
    assert_array_equal(cal.transform(init, use_calibration=False), init)
    assert_allclose(cal.transform(init, refined_logits=refined, use_refinement=False),
                    cal.transform(init))
    cal.save("memory/affine")
    assert {k.suffix for k in memory_files} == {".json", ".npz"}
    loaded = LogOddsCalibrator.load("memory/affine.npz")
    assert_array_equal(loaded.transform(init, refined_logits=refined), output)
    with pytest.raises(ValueError):
        Thresholds.load("memory/affine")


def test_delta_stationarity_even_when_omissions_shift_shared_intercept():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(1200, 3))
    y = rng.binomial(1, expit(2 * z + [.8, -.8, 0.]))
    y[:, -1] = 0
    strata = Strata.from_counts(["general"] * 3, [50, 90, 50])
    cal = LogOddsCalibrator.fit(z, y, strata)
    # The identifiable quantity is a *difference* of tag residuals. Their
    # signs need not straddle zero with an unseen third tag pinned at delta=0.
    assert cal.delta[0] > cal.delta[1] and cal.delta[-1] == 0.
    score = (expit(cal.transform(z)) - y).sum(0) + 25 * cal.delta
    assert_allclose(score[:2], 0., atol=2e-3)


@pytest.mark.parametrize("two_stage", [False, True])
def test_sparse_calibration_matches_dense_mask_including_zero_positive_tiers(two_stage):
    rng = np.random.default_rng(625)
    z = rng.integers(-10, 4, (60, 50)).astype("f")
    refined = z.copy() if two_stage else None
    if two_stage:
        refined[::5, ::3] += 1.25
    y = np.zeros_like(z, bool)
    y[:, :5] = rng.random((60, 5)) < expit(z[:, :5])
    s = Strata.from_counts(["general"] * 50, [1000] * 30 + [0] * 20)
    fast = LogOddsCalibrator.fit(z, y, s, refined_logits=refined)
    dense = LogOddsCalibrator.fit(z, y, s, refined_logits=refined, observed=np.ones_like(y))
    assert_array_equal(fast.delta[5:], 0.)
    for field in ("temperature", "beta", "rho", "delta"):
        assert_allclose(getattr(fast, field), getattr(dense, field), atol=1e-7)


def test_density_models_annotation_not_visual_evidence():
    rng = np.random.default_rng(13)
    z = rng.normal(size=(2000, 3))
    k = rng.choice([2, 8, 40, 65], size=len(z))
    c = expit(2.2 * (np.log1p(k) - np.log(66)) + 3.)
    y = rng.binomial(1, expit(z) * c[:, None])
    s = Strata.from_counts(["general"] * 3, [500] * 3)
    cal = LogOddsCalibrator.fit(z, y, s, annotation_counts=k)
    predicted = cal.propensity([2, 65])
    assert (predicted[1] > predicted[0] + .5).all()
    assert_allclose(expit(cal.transform(np.zeros(3))), .5, atol=.12)
    assert_allclose(cal.u95, np.log(66))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fusion_all_support_subsets_and_telemetry(dtype):
    rng = np.random.default_rng(2)
    mask = np.array(list(product([False, True], repeat=5))).T
    m, v = mask.shape
    z = rng.normal(size=(4, m, v)).astype(dtype)
    prior = np.linspace(-10, -2, v, dtype=dtype)
    z[:, ~mask] = np.nan
    w = np.arange(1, m + 1, dtype=float)
    R = .55 + .45 * np.eye(m)
    pool = FusionPooler(mask, prior, w, R)
    fused = pool.fuse(z)
    plain = pool.fuse(z, use_correlation_gain=False)
    stats = pool.telemetry(z)
    assert pool.weights.shape == pool.gain_weights.shape == (v, m)
    assert stats.features().shape == (4, v, 5)
    selected = np.array([18, 3, 0, 23])
    compact = pool.telemetry(z, tag_ids=selected)
    assert_allclose(compact.features(), stats.features()[:, selected], atol=1e-6)
    for t, active in enumerate(mask.T):
        assert np.all(stats.n_support[:, t] == active.sum())
        if not active.any():
            assert_allclose(fused[:, t], prior[t])
            assert not stats.v_dis[:, t].any()
            continue
        a = w[active] / w[active].sum()
        values = z[:, active, t]
        gain = 1 / np.sqrt(a @ R[np.ix_(active, active)] @ a)
        mean = values @ a
        assert_allclose(pool.gamma[t], gain, rtol=1e-6)
        assert_allclose(fused[:, t], prior[t] + gain * (mean - prior[t]), atol=1e-6)
        assert_allclose(plain[:, t], mean, atol=1e-6)
        assert_allclose(stats.v_dis[:, t], ((values - mean[:, None])**2) @ a, atol=1e-6)
        assert_allclose(stats.min_p[:, t], expit(values.min(1)))
        assert_allclose(stats.max_p[:, t], expit(values.max(1)))
        if active.sum() == 1:
            assert pool.gamma[t] == 1.
            assert_array_equal(fused[:, t], values[:, 0])
    z[:, ~mask] = -1e8
    assert_array_equal(pool.fuse(z), fused)


def test_zero_weight_subset_and_duplicates_no_drift():
    pool = FusionPooler([[True, False], [True, True]], [-20, -30], [1, 0], np.eye(2))
    assert_array_equal(pool.fuse([[1., -1e6], [3., 4.]]), [1., 4.])
    z = np.linspace(-4, 5, 200)[:, None]
    y = (z > 0).astype(int)
    s = Strata.from_counts(["general"], [1000])
    dup = np.stack((z, z), axis=1)
    fitted = FusionPooler.fit(dup, y, [[1], [1]], [-8], s)
    assert_allclose(fitted.correlations[0], np.ones((2, 2)))
    assert fitted.gamma.item() == 1.
    assert_array_equal(fitted.fuse(dup), z)
    assert_array_equal(fitted.telemetry(dup).v_dis, np.zeros_like(z))


def test_fit_simplex_on_complementary_categories():
    rng = np.random.default_rng(41)
    y = rng.integers(0, 2, (300, 4))
    z = rng.normal(size=(300, 2, 4))
    z[:, 0, :2] += 3 * (y[:, :2] - .5)
    z[:, 1, 2:] += 3 * (y[:, 2:] - .5)
    z[:, 0, -1] = np.nan
    s = Strata.from_counts(["character"] * 2 + ["general"] * 2, [500] * 4)
    fitted = FusionPooler.fit(z, y, np.isfinite(z[0]), prior_log_odds([150] * 4, 300), s)
    assert_allclose(fitted.stratum_weights.sum(0), 1)
    assert np.all(fitted.stratum_weights >= 0)
    assert np.all(fitted.stratum_weights.diagonal() > .8)
    assert_array_equal(fitted.fuse(z)[:, -1], z[:, 1, -1])
    assert np.isfinite(fitted.fuse(z)).all()


@pytest.mark.parametrize("size, tiles", [((1350, 1000), 0), ((1351, 1000), 2),
                                         ((1000, 1600), 2), ((2500, 1000), 3)])
def test_planner_tiles_and_extraction(size, tiles):
    views = plan_views(size)
    assert [v.kind for v in views] == ["global", "hflip"] + ["tile"] * tiles
    for v in views[2:]:
        x, y, r, b = v.box
        assert 0 <= x < r <= size[0] and 0 <= y < b <= size[1]
        assert r - x == b - y == min(size)
    if tiles:
        assert all(iou(a.box, b.box) > 0 for a, b in zip(views[2:], views[3:]))
    image = Image.new("L", size)
    image.putpixel((0, 0), 90)
    assert views[1].extract(image).getpixel((size[0] - 1, 0)) == 90
    assert len(plan_views(size, hflip=False, tiles=False, regions=False)) == 1


def test_roi_boundaries_expansion_dedup_and_budget():
    detections = [Detection("head", (20, 20, 116, 100), .9),
                  Detection("face", (21, 21, 117, 101), .8),
                  Detection("foot", (300, 300, 680, 540), .9),
                  Detection("hand", (300, 300, 395, 394), .9),
                  Detection("hand", (300, 300, 490, 410), .44)]
    views = plan_views((1000, 1000), detections)
    assert len(views) == 3 and views[-1].kind == "head"
    assert views[-1].box == (0, 0, 139, 139)
    hands = [Detection("hand", (x, y, x + 110, y + 100), .95)
             for x, y in product(range(40, 800, 200), repeat=2)]
    more = plan_views((1000, 1000), hands)
    assert len(more) == 8 and all(v.kind == "hand" for v in more[2:])
    assert all(iou(a.box, b.box) <= .70 for a, b in combinations(more[2:], 2))
    assert plan_views((1000, 1000), [Detection("person", (400, 100, 610, 960), .9)])[-1].kind == "foot"


def test_chirality_is_involution_and_one_sided_tags_abstain():
    tags = ("facing_left", "facing_right", "english_text", "1girl", "left-handed",
            "bright_pupils", "clock", "playing_violin", "watermark", "hero")
    c = build_chirality(tags, ["general"] * 9 + ["character"])
    assert_array_equal(c.permutation[c.permutation], np.arange(len(tags)))
    assert_array_equal(c.permutation[:2], [1, 0])
    assert c.classes[3] == c.classes[5] == "C_inv"
    assert c.classes[-1] == "C_asym-char"
    z = np.arange(10.)
    flip = z[::-1].copy()
    flip[2] = np.nan
    out = c.blend(z, flip)
    assert_array_equal(out[[2, 4, 6, 7, 8]], z[[2, 4, 6, 7, 8]])
    assert_allclose(out[[0, 1, 3]], (z[[0, 1, 3]] + .85 * flip[[1, 0, 3]]) / 1.85)
    assert_allclose(out[-1], .78 * z[-1] + .22 * flip[-1])


def test_spatial_scope_guard_and_solo_debleed():
    tags = ("solo", "portrait", "1girl", "blue_eyes", "green_eyes", "ring", "boots",
            "white_background", "my_unknown_tag", *HAIR_LENGTH)
    router = SpatialRouter(tags)
    z = np.zeros((4, len(tags)))
    z[0, [0, 3, 4]] = [4, 3, -2]
    z[1:] = 100.
    z[1, 3:5] = [-4, 3]
    z[2, 5], z[3, 6] = 5, 2
    frame = (0, 0, 1000, 1000)
    views = tuple(View(k, frame) for k in ("global", "head", "hand", "foot"))
    pooled = router.pool(z, views)
    assert_array_equal(pooled[:3], z[0, :3])
    assert_array_equal(pooled[7:], z[0, 7:])
    assert_allclose(pooled[3:7], [-2.6, 2, 3.5, 1.4])
    assert router.pool(z, views, debleed=False)[3] == 3
    assert router.pool(z[:2], views[:2])[5] == 0
    assert router.pool(z[:2], (views[0], View("head", frame, .85)))[3] == 3
    assert router.pool(z[[0, 1, 1]], (views[0], views[1], views[1]))[3] == 3
    assert_array_equal(router.pool(z, views, mode="off"), z[0])
    z[0, 0] = logit(.89)
    assert router.pool(z, views)[3] == 3


def test_tile_route_size_permissions_and_unknown_lock():
    tags = ("short_hair", "hero", "original", "skirt", "solo", "portrait", "unknown", "artist")
    cats = ["general", "character", "copyright"] + ["general"] * 4 + ["artist"]
    mask = build_routing_masks(tags, cats, tile_tags={"solo", "portrait"})
    assert_array_equal(mask["tile"], [1, 1, 1, 1, 0, 0, 0, 0])
    router = SpatialRouter(tags, cats)
    views = plan_views((1000, 2800), hflip=False)
    z = np.ones((len(views), len(tags))) * 5
    z[0] = 0
    assert_array_equal(router.pool(z, views) > 0, [0, 0, 0, 1, 0, 0, 0, 0])


def test_zero_anchors_and_damped_synergy_even_at_extremes():
    x = np.array([-4., 0, 3])
    assert_array_equal(damped_logsumexp(x, x[None], [1.], damping=.8), x)
    crop = x + 5
    delta = crop - np.maximum(x, -1.4)
    for n in range(1, 9):
        actual = damped_logsumexp(x, np.tile(crop, (n, 1)), np.ones(n), damping=.7)
        expected = x + .7 / 1.6 * np.log1p(n * np.expm1(1.6 * delta))
        assert_allclose(actual, expected)
        assert np.all(actual <= x + .7 * (delta + np.log(n) / 1.6) + 1e-12)
    assert np.isfinite(damped_logsumexp(x, np.array([x + 1.e4]), [1.], damping=.7)).all()
    assert_array_equal(zero_anchored([-100., -1., 0.]), np.zeros(3))
    assert_allclose(zero_anchored(1.), np.logaddexp(0, 1) - np.log(2))
    assert_allclose(null_residual(x, np.tile(x + 2, (3, 1)), [1., .8, .6]), 2.)


def test_null_margins_condition_on_crop_count_and_explicit_negatives():
    data = np.arange(12.)[:, None]
    mask = np.ones_like(data, bool)
    mask[-1] = False
    k = np.repeat([1, 2], 6)
    margins = fit_null_margins(data, mask, k, min_samples=3)
    assert_allclose(margins[1:3, 0], [np.quantile(data[:6], .95), np.quantile(data[6:11], .95)])
    router = SpatialRouter(["ring"])
    views = (View("global", (0, 0, 200, 200)), View("hand", (10, 10, 120, 120)))
    for value, expected in ((2., 0.), (100., 2.)):
        pooled = router.pool([[0.], [value]], views, mode="null", null_margins={"hand": margins})
        assert pooled.item() == expected


def test_null_pool_nonuniform_quality_exact_zero_and_caps():
    rng = np.random.default_rng(132)
    base = rng.normal(size=80)
    crops = rng.normal(size=(5, 80))
    weights = np.array([0., .7, 1., .1, .5])
    expected = .5 * np.log(weights @ np.exp(crops / .5) / weights.sum()) - base
    crops[0] = 1000.  # zero-quality outlier cannot move the maximum
    assert_allclose(null_residual(base, crops, weights), expected)
    assert_array_equal(null_residual(base, crops, np.zeros(5)), np.zeros(80))
    assert_array_equal(zero_anchored(np.array([-2., 0.], np.float32)), [0., 0.])
    assert_allclose(zero_anchored(1000.), 1000. - np.log(2.))


def test_all_subject_states_exact_map_and_invariants():
    assert len(SUBJECT_STATES) == 392
    decoder = OntologyDecoder(COUNT_TAGS)
    for g, b, o, s in product(range(7), range(7), range(4), range(2)):
        scores = np.full(len(COUNT_TAGS), -20.)
        for start, n in ((0, g), (6, b), (12, o)):
            if n:
                scores[start + n - 1] = 10.
        scores[15] = 1. if s else -1.
        scores[16] = 0.
        scores[17:] = 0.  # neutral aggregate evidence recovers the exact-count MAP
        result = decoder.decode(scores)
        subj = result.subjects
        assert (subj.girls, subj.boys, subj.others) == (g, b, o)
        assert subj.solo == (bool(s) and g + b + o == 1)
        selected = set(np.array(COUNT_TAGS)[result.selected])
        assert ("no_humans" in selected) == (g + b + o == 0)
        assert ("multiple_girls" in selected) == (g >= 2)
        assert ("multiple_boys" in selected) == (b >= 2)
        assert ("multiple_others" in selected) == (o >= 2)
        assert not {"1girl", "2girls"} <= selected and not {"solo", "2girls"} <= selected
        # With all three aggregate votes overwhelming, keep the best exact
        # count >= 2 per group (the first legal count breaks ties).
        scores[17:] = 100.
        many = decoder.decode(scores).subjects
        assert (many.girls, many.boys, many.others) == (max(2, g), max(2, b), max(2, o))
        assert not many.solo


def test_random_map_matches_independent_enumeration():
    rng = np.random.default_rng(94)
    for m in rng.normal(size=(50, len(COUNT_INPUTS))):
        def value(row):
            g, b, o, s = row
            if s and g + b + o != 1:
                return -np.inf
            return ((m[g - 1] if g else 0) + (m[b + 5] if b else 0) + (m[o + 11] if o else 0)
                    + s * m[15] + (m[16] if not g + b + o else 0))

        expected = max(product(range(7), range(7), range(4), range(2)), key=value)
        assert tuple(SUBJECT_STATES[solve_subjects(m)]) == expected
        assert solve_subjects(np.r_[m, 0., 0., 0.]) == solve_subjects(m)

        extra = rng.normal(size=3)

        def aggregate_value(row):
            g, b, o, _ = row
            return value(row) + extra @ [g >= 2, b >= 2, o >= 2]

        expected = max(product(range(7), range(7), range(4), range(2)), key=aggregate_value)
        assert tuple(SUBJECT_STATES[solve_subjects(np.r_[m, extra])]) == expected


def _selected(decoder, scores, **options):
    z = np.array([scores.get(t, -6.) for t in decoder.tags])
    return {decoder.tags[i] for i in decoder.decode(z, **options).selected}


@pytest.mark.parametrize("group,one,two,three", [
    ("girls", "1girl", "2girls", "3girls"), ("boys", "1boy", "2boys", "3boys"),
    ("others", "1other", "2others", "3+others"),
])
def test_multiple_supports_uncertain_exact_count(group, one, two, three):
    multiple = "multiple_" + group
    scores = {one: .3, "solo": .1, two: -.2, three: -.4}
    d = OntologyDecoder([one, two, three, "solo", multiple])
    assert _selected(d, {**scores, multiple: 0.}) == {one, "solo"}
    assert _selected(d, {**scores, multiple: 2.}) == {two, multiple}
    # Aggregate-only vocabularies cannot emit a made-up exact tag.
    partial = OntologyDecoder([one, "solo", multiple])
    assert _selected(partial, {**scores, multiple: 2.}) == {multiple}
    negative = OntologyDecoder([one, "no_humans", multiple])
    assert _selected(negative, {one: -1., "no_humans": -4., multiple: 0.}) == {one}
    assert OntologyDecoder([multiple]).decode([0.]).subjects is None


def test_conditional_cliques_closed_eyes_and_ordinal_neighbors():
    tags = COUNT_TAGS + HAIR_LENGTH + BREAST_SIZE + ("closed_eyes", "blue_eyes", "green_eyes",
                                                   "heterochromia")
    decoder = OntologyDecoder(tags)
    scores = {"1girl": 4., "solo": 2., "closed_eyes": logit(.75), "blue_eyes": 3.,
              "green_eyes": 2., "short_hair": 2., "long_hair": 1.9, "very_long_hair": .2,
              "small_breasts": 1., "medium_breasts": 2.}
    single = _selected(decoder, scores)
    assert single == {"solo", "1girl", "closed_eyes", "long_hair", "medium_breasts"}
    assert "short_hair" in _selected(decoder, scores, use_smoothing=False)
    # A -6 aggregate margin counters this exact count; zero is neutral.
    assert _selected(decoder, {**scores, "2girls": 10.}) == single
    multi = _selected(decoder, {**scores, "2girls": 10., "multiple_girls": 0.})
    assert {"short_hair", "long_hair", "blue_eyes", "green_eyes", "2girls"} <= multi
    assert "solo" not in multi
    hetero = _selected(decoder, {**scores, "closed_eyes": -2., "heterochromia": 3.})
    assert {"blue_eyes", "green_eyes"} <= hetero
    male = _selected(decoder, {**scores, "1girl": -5., "1boy": 4.})
    assert not set(BREAST_SIZE) & male


@pytest.mark.parametrize("smooth", [False, True])
def test_nested_hair_is_one_bucket_but_retains_all_supported_labels(smooth):
    tags = ("1girl", "2girls", "short_hair", "medium_hair", "long_hair",
            "very_long_hair", "absurdly_long_hair")
    decoder = OntologyDecoder(tags)

    def calls(counts, lengths):
        result = decoder.decode([*counts, *lengths], use_smoothing=smooth)
        return set(np.array(tags)[result.closed_margins >= 0])

    assert calls([3., -4.], [1., .5, 4., 1.5, -4.]) == {"1girl", "long_hair", "very_long_hair"}
    assert calls([3., -4.], [-4., -4., -6., .5, -4.]) == {"1girl", "long_hair", "very_long_hair"}
    assert calls([3., -4.], [1., .5, -1., -1., 4.]) == {
        "1girl", "long_hair", "very_long_hair", "absurdly_long_hair"}
    assert calls([3., -4.], [4., .5, 1., 1., .5]) == {"1girl", "short_hair"}
    assert calls([-4., 3.], [2., -4., 4., 3., 1.]) == {
        "2girls", "short_hair", "long_hair", "very_long_hair", "absurdly_long_hair"}
    assert calls([3., -4.], [-4., -4., 4., -.1, -2.]) == {"1girl", "long_hair"}


def test_two_pass_veto_and_hard_soft_transitive_closure():
    dag = ImplicationDAG(5, [(1, 2), (2, 3), (0, 1)], [(3, 4)])
    z = np.array([.5, -5., -1., -1., -1.])
    result = dag.propagate(z)
    assert result[0] == -.75 and np.all(result < 0)
    assert_array_equal(dag.propagate(z, use_veto=False), [.5, .5, .5, .5, -.25])
    assert_array_equal(dag.propagate(z, use_veto=False, use_soft=False), [.5, .5, .5, .5, -1.])
    assert_array_equal(dag.propagate([2., -2., -1., 1., -1.], use_hard=False),
                       [2., -2., -1., 1., .25])
    with pytest.raises(ValueError, match="cycle"):
        ImplicationDAG(3, [(0, 1), (1, 2)], [(2, 0)])
    with pytest.raises(ValueError, match="appearance"):
        OntologyDecoder(["hero", "blue_hair"], categories=["character", "general"],
                        hard_edges=[("hero", "blue_hair")])


def test_random_dags_hard_consistency_in_threshold_space():
    rng = np.random.default_rng(9)
    edges = [(i, j) for i, j in combinations(range(32), 2) if rng.random() < .18]
    decoder = OntologyDecoder([f"attribute_{i}" for i in range(32)], hard_edges=edges)
    for _ in range(100):
        logits, tau = rng.normal(size=(2, 32)) * 3
        m = decoder.decode(logits, tau).margins
        for child, parent in edges:
            assert m[parent] >= m[child]
            assert not (m[child] >= 0 > m[parent])
    # A vetoed parent cannot be resurrected by another graph edge.
    decoder = OntologyDecoder(["1girl", "2girls", "solo", "pose"],
                              hard_edges=[("pose", "2girls")])
    assert _selected(decoder, {"1girl": 4, "2girls": 1, "solo": 2, "pose": 3}) == {"1girl", "solo"}


def test_real_ordinal_edge_pattern_keeps_one_state_and_full_closure_after_remap():
    tags = ("1girl", "solo", "long_hair", "very_long_hair", "absurdly_long_hair", "hero")
    categories = ["general"] * 5 + ["character"]
    ontology = dict(tags=["hero", "absurdly_long_hair", "very_long_hair", "long_hair", "missing"],
                    categories=["general"] * 5, E_hard=np.array([[1, 2], [2, 3], [4, 3], [0, 3]]),
                    E_soft=np.empty((0, 2), int), character_copyright=np.empty((0, 2), int),
                    framing_tags=FRAMING[::-1], J_ij=np.zeros((6, 6)))
    assert_array_equal(ontology_index(ontology, tags, categories), [-1, 4, 3, 2, -1])
    decoder = OntologyDecoder.from_ontology(ontology, tags, categories)
    result = decoder.decode([3., 2., -.5, .1, 4., -6.])
    assert_array_equal(result.selected, [0, 1, 4])
    assert set(result.derived) == {2, 3}
    assert_allclose(result.closed_margins[2:5], result.margins[4])
    assert_array_equal(result.selected, [0, 1, 4])


def test_qubo_matches_full_enumeration_and_relaxes():
    assert FRAME_STATES.shape == (64, 6)
    rng = np.random.default_rng(46)
    j = rng.random((6, 6))
    j += j.T
    np.fill_diagonal(j, 0)
    q = FramingQUBO(j)
    for m in rng.normal(size=(30, len(FRAMING))):
        for count, comic, views in ((1, 0, 0), (1, .5, .25), (1, .4, 1.), (2, 0, 0)):
            relax = (count == 1) * (1 - max(comic, views))
            best = max(FRAME_STATES, key=lambda x: x @ m - .5 * relax * (x @ j @ x))
            assert_array_equal(q.solve(m, count, comic, views), best)
    pair = np.array([-1., -1., 2., -1., 3., -1.])
    assert FramingQUBO().solve(pair).sum() == 1
    assert FramingQUBO().solve(pair, multiple_views=.99).sum() == 2


def test_bidirectional_identity_and_each_oc_gate():
    names = ["hero", "rival"] + [f"other_{i}" for i in range(8)]
    tags = ["1girl", "solo", "original", "series", *names]
    cats = ["general", "general", "copyright", "copyright"] + ["character"] * 10
    decoder = OntologyDecoder(tags, categories=cats, character_ips={"hero": ["series"]})
    strong = {"1girl": 3., "solo": 3., "hero": 4.}
    p = np.full((2, len(tags)), .9)
    first = _selected(decoder, strong, identity_evidence={"backbone_probs": p})
    assert {"hero", "series"} <= first
    assert "series" not in _selected(decoder, strong, use_coupling=False)
    assert "hero" in _selected(decoder, {**strong, "hero": -.3, "series": 3.})
    assert "hero" not in _selected(decoder, {**strong, "hero": -.3, "series": 3.}, use_coupling=False)
    # High-confidence fanart may have variants. The same gap/entropy
    # must still veto an ambiguous OC, even above the lifted threshold.
    close = {**strong, "rival": 3.}
    assert {"hero", "rival"} <= _selected(decoder, close)
    assert "hero" not in _selected(decoder, {**close, "original": 4.})
    flat = {**strong, "original": 4., **dict.fromkeys(names[1:], 2.)}
    assert "hero" not in _selected(decoder, flat)  # gap passes, entropy fails
    assert "hero" not in _selected(decoder, {**strong, "original": 4., "hero": .5})
    borderline = {**strong, "hero": logit(.71)}
    assert "hero" not in _selected(decoder, {**borderline, "rival": logit(.69)})
    assert "hero" not in _selected(decoder, borderline, identity_evidence={
        "backbone_probs": p, "backbone_ids": ["shared", "shared"]})
    assert "hero" in _selected(decoder, strong, identity_evidence={
        "backbone_probs": p, "backbone_ids": ["shared", "shared"]})
    p[1, 4] = .1
    assert "hero" not in _selected(decoder, borderline, identity_evidence={"backbone_probs": p})
    assert "hero" in _selected(decoder, strong, identity_evidence={"backbone_probs": p})
    p[1, 4] = np.nan  # absent from the second vocabulary, not a negative
    assert "hero" in _selected(decoder, borderline, identity_evidence={"backbone_probs": p})
    assert "hero" in _selected(decoder, strong, identity_evidence={"backbone_probs": p})
    assert "hero" not in _selected(decoder, strong, identity_evidence={"ccip_distance": p[0] + 1})
    assert "hero" in _selected(decoder, flat, use_shield=False)
    by_id = OntologyDecoder(tags, categories=cats, character_ips=np.array([[4, 3]], np.int32))
    assert _selected(by_id, strong) == first


def test_single_specialist_at_confidence_boundary_still_checks_oc_and_gap():
    d = OntologyDecoder(["modern", "rival", "original"],
                        categories=["character", "character", "copyright"])
    evidence = {"backbone_probs": [[.97, .01, .01], [.01, .01, .01]]}
    tau = [logit(.7), 0., 0.]

    def accepts(p, rival=-8., original=-8., artist_oc=0.):
        result = d.decode([logit(p), rival, original], tau,
                          identity_evidence={**evidence, "artist_oc": artist_oc})
        return 0 in result.selected

    # Consensus now changes at .72; .80 is the count-overflow boundary.
    assert not accepts(.719)
    assert accepts(.72) and accepts(.799)
    assert accepts(.80) and accepts(.99)
    assert not accepts(.80, original=4.)
    assert not accepts(.80, artist_oc=1.)
    assert accepts(.95, rival=logit(.94))
    assert not accepts(.95, rival=logit(.94), artist_oc=.35)
    assert not accepts(.99, artist_oc=.35)  # one of two votes, despite clearing the lift


def test_identity_confident_cast_outgrows_count_and_entropy_window_but_not_vetoes():
    names = [f"variant_{i}" for i in range(14)]
    decoder = OntologyDecoder(["1girl", *names], categories=["general"] + ["character"] * 14)
    z = logit([.99, *([.93] * 11), .80, .799, .91])
    tau = logit([.5] * 14 + [.92])
    dist = np.full(len(z), np.nan)
    dist[2] = 1.21
    result = decoder.decode(z, tau, identity_evidence={"ccip_distance": dist})
    assert result.subjects.n_subjects == 1
    assert set(result.selected) == set(range(13)) - {2}
    # The OC lift still applies even below the strict ambiguity boundary.
    only = OntologyDecoder(["hero"], categories=["character"])
    assert not only.decode([logit(.81)], [logit(.78)], identity_evidence={"artist_oc": .2}).selected.size


def test_compiler_closure_aliases_transitive_reduction_anchors_and_order():
    edges = [("micro_bikini", "bikini"), ("bikini", "swimsuit"), ("schoolgirl", "1girl")]
    compiler = TagCompiler(edges, aliases={"tiny": "micro_bikini"})
    seed = ["tiny", "schoolgirl", "tagme", "micro bikini", "commentary_request"]
    assert set(compiler.compile(seed).split(", ")) == {
        "micro_bikini", "bikini", "swimsuit", "schoolgirl", "1girl"}
    concise = compiler.compile(seed + ["1girl", "swimsuit"], mode="minimal_pruned")
    assert concise == "1girl, micro_bikini, schoolgirl"
    tags = ["solo", "1girl", "blue_eyes", "sketch", "^_^", ">_<", "watercolor_(medium)",
            "score_9", "best quality", "masterpiece", "highres", "@artist"]
    expected = "safe, 1girl, solo, main character, game title, >_<, ^_^, blue eyes"
    for ordered in (tags, reversed(tags), set(tags)):
        assert compiler.compile(ordered, mode="anima_s4", rating="general", characters=["main_character"],
                                copyrights=["game_title"], lora_mode="style") == expected
    assert compile_tags(["@_@", "o_o", "blue_eyes"], mode="anima_s4") == "@_@, blue eyes, o_o"


@pytest.mark.parametrize("bad", ["masterpiece", "MasterPiece", "best quality", "BEST_QUALITY",
                                 "score_9", "score_8_up", "score 7", "high_quality", "quality:good",
                                 "(masterpiece:1.1)", "best-quality", "[score_9]"])
def test_no_quality_or_score_in_any_anima_slot(bad):
    for slot in ("tags", "characters", "copyrights"):
        fields = {"tags": [], "characters": [], "copyrights": [], slot: [bad]}
        assert compile_tags(**fields, mode="anima_s4") == ""
    with pytest.raises(ValueError):
        compile_tags([], mode="anima_s4", rating=bad)


def test_pu_saturation_count_bounds_and_propensity():
    assert pu_fbeta(10., 9., 10., .4) == pytest.approx(8 / 14)
    assert pu_fbeta(10., 3., 10., .4) == pytest.approx(6 / 14)
    y = [[1, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
    z = np.zeros((4, 3))
    assert_allclose(estimate_propensity(z, y, prior_strength=0.), [.5, 1., .25])
    assert_allclose(estimate_propensity(z, y), [31/32, 1., 30/32])


def test_propensity_and_plugin_shrink_rare_tags_to_their_stratum():
    z = np.full((160, 256), -14.)
    z[:, 0] = np.linspace(-4., 4., len(z))
    z[:, 1] = -3.  # mass > 3 but no score in range
    z[0, 2] = 1.  # score in range but mass < 3
    z[:, 3] = 2.  # common, systematically under-labeled
    y = np.zeros_like(z, bool)
    y[:, 0] = z[:, 0] >= .5
    y[0, 2] = True
    y[:30, 3] = True
    strata = Strata.from_counts(["general"] * z.shape[1], [500] * z.shape[1])
    fit = Thresholds.fit(z, y, strata, c_hat=None)
    assert_allclose(fit.c_hat, np.clip((y.sum(0) + 30) / (expit(z).sum(0) + 30), .25, 1.))
    assert np.median(fit.c_hat) > .999 and .25 < fit.c_hat[3] < .4
    rare = np.setdiff1d(np.arange(z.shape[1]), [0, 3])
    assert fit.mu[0] > -2.4
    for field in (fit.plugin, fit.prior, fit.tau):
        assert_array_equal(field[rare], fit.mu[strata.index[rare]])
    assert_allclose(fit.prior[0], .35 * fit.plugin[0] + .65 * fit.mu[0])


def test_threshold_empty_stratum_and_minimum_tag_positives():
    z = np.column_stack((np.linspace(-3., 3., 16), np.full(16, -12.)))
    y = z > 1.5
    strata = Strata.from_counts(["general", "character"], [500, 5])
    default = Thresholds.fit(z, y, strata, kappa_0=0.)
    assert_array_equal(default.tau, default.prior)
    assert default.tau[1] == default.mu[strata.index[1]] > -2.4
    adapted = Thresholds.fit(z, y, strata, kappa_0=0., min_tag_positives=4)
    assert adapted.tau[0] > default.prior[0]
    assert adapted.tau[1] == default.tau[1]


def test_threshold_stratum_prior_pools_score_boundaries_within_category_only():
    s = Strata.from_counts(["general"] * 3 + ["character"], [1, 10000, 1000, 1])
    z = np.array([[-1., 1., -9., -.75], *([[0., 1., -9., -.75]] * 3)])
    y = np.array([[1, 1, 0, 1], *([[0, 1, 0, 1]] * 3)], bool)
    raw = Thresholds.fit(z, y, s, stratum_prior=0.)
    assert_allclose(raw.mu[s.index], [-1., 1., 0., -.75])
    # The general optimum is 1: at -1 the lone extra hit costs three FPs.
    shrunk = Thresholds.fit(z, y, s)
    assert_allclose(shrunk.mu[s.index], [49 / 51, 1., 1., -.75])
    assert_allclose(shrunk.tau, shrunk.mu[s.index])
    assert Thresholds.fit(z, y, s, stratum_prior=1.).tau[0] == 0.
    with pytest.raises(ValueError, match="shrinkage"):
        Thresholds.fit(z, y, s, stratum_prior=-1.)


@pytest.mark.parametrize("profile,beta", list(PROFILES.items()))
def test_eb_thresholds_map_objective_zero_positive_fallback_and_io(profile, beta, memory_files):
    rng = np.random.default_rng(42)
    z = rng.normal(size=(500, 4)) + [0, -.3, .3, -.8]
    y = rng.binomial(1, expit(z + [1., -.4, 0., 1.]))
    y[:, 3] = 0
    s = Strata.from_counts(["general"] * 4, [1000] * 4)
    c = np.array([.9, 1., .7, 1.])
    fit = Thresholds.fit(z, y, s, c_hat=c, profile=profile)
    assert_array_equal(fit.c_hat, c)
    assert fit.tau[3] == fit.prior[3]
    assert_allclose(fit.prior, .35 * fit.plugin + .65 * fit.mu[s.index])
    assert 0 < fit.variance[0] and fit.variance[0] != .45**2
    grid = np.linspace(-2.4, 3.2, 561)
    for t in range(4):
        def value(threshold):
            pred = expit((z[:, t, None] - threshold) / .12)
            n = y[:, t].sum()
            hits = (pred * y[:, t, None]).sum(0)
            count = c[t] * pred.sum(0)
            f = (1 + beta**2) * np.minimum(hits, count) / (beta**2 * n + count)
            return n * f - 12.5 / fit.variance[0] * (threshold - fit.prior[t])**2

        assert value(fit.tau[t]).item() >= value(grid).max() - 1e-5
    fit.save("memory/threshold")
    loaded = Thresholds.load("memory/threshold.json")
    assert profile == loaded.profile
    assert_array_equal(fit.tau, loaded.tau)
    assert_array_equal(fit.c_hat, loaded.c_hat)


def test_three_operating_points_learned_not_constant_offsets():
    assert PROFILES == {"balanced_f1": 1., "high_precision_lora": .6, "high_recall_search": 1.5}
    z = np.linspace(-4, 4, 500)[:, None]
    y = expit(z)
    s = Strata.from_counts(["general"], [100])
    tau = {profile: Thresholds.fit(z, y, s, profile=profile).tau.item() for profile in PROFILES}
    assert tau["high_precision_lora"] > tau["balanced_f1"] > tau["high_recall_search"]


def test_pca_whitens_rank_deficient_embeddings_and_exact_newton_equation():
    rng = np.random.default_rng(5)
    e = rng.normal(size=(500, 6))
    e = np.column_stack((e, e[:, 0], np.ones(len(e))))
    h = PCAWhitening.fit(e).transform(e)
    assert_allclose(np.cov(h.T), np.eye(6), atol=1e-12)
    z = rng.normal(size=len(h))
    y = rng.binomial(1, expit(h[:, 0]))
    v = newton_ridge(h, z, y, ridge=3.)
    w = expit(z) * (1 - expit(z))
    assert_allclose((h.T @ np.diag(w) @ h + 3 * np.eye(6)) @ v, h.T @ (y - expit(z)))


def test_oof_error_selection_disagreement_and_held_out_loss():
    rng = np.random.default_rng(21)
    e = rng.normal(size=(2000, 8))
    z = rng.normal(size=(len(e), 3)) * .2
    d = np.zeros((*z.shape, 5))
    d[..., 4] = rng.normal(size=z.shape)
    y = rng.binomial(1, expit(z + np.column_stack((2 * e[:, 3], 2 * d[:, 1, 4], e[:, 2]))))
    z[:, 2] = 5 * (2 * y[:, 2] - 1)
    train, holdout = slice(0, 1500), slice(1500, None)
    assert set(select_error_tags(z[train], y[train], top_k=3)) == {0, 1}
    head = ResidualCorrector.fit(e[train], z[train], y[train], disagreement=d[train], rank=8)
    baseline, truth = z[holdout], y[holdout]
    assert_array_equal(head.correct(baseline, e[holdout], enabled=False), baseline)
    no_d = head.correct(baseline, e[holdout], use_disagreement=False)
    fixed = head.correct(baseline, e[holdout], disagreement=d[holdout])
    compact = head.correct(baseline, e[holdout], selected_disagreement=d[holdout][:, head.tag_ids])
    assert_allclose(compact, fixed)
    assert _loss(no_d, truth) < _loss(baseline, truth)
    assert _loss(fixed, truth) < _loss(no_d, truth)
    assert_array_equal(fixed[:, 2], baseline[:, 2])
    assert_allclose(head.correct(z[-1], e[-1], disagreement=d[-1]), fixed[-1])
    assert_array_equal(head.correct(baseline, e[holdout], use_embedding=False,
                                    use_disagreement=False), baseline)


def test_auto_ridge_gates_noise_and_bounds_combined_residual():
    rng = np.random.default_rng(73)
    e = rng.normal(size=(160, 32))
    z = np.zeros((len(e), 3))
    d = rng.normal(size=(*z.shape, 5))
    d[..., 3] = 3.  # support count is constant within a tag
    d[..., 4] = 10. + .01 * d[..., 4]
    signal = e[:, 0] + 100 * (d[:, 0, 4] - 10.)
    y = np.column_stack((signal > 0., rng.integers(0, 2, len(e)), np.ones(len(e))))
    opts = dict(disagreement=d, ridge="auto", standardize_disagreement=True,
                max_delta=1.5, min_positives=10)
    head = ResidualCorrector.fit(e, z, y, oof_gate=True, **opts)
    assert set(head.tag_ids) == {0, 1}
    good, noise = np.argsort(head.tag_ids)
    assert head.v[:, good].any() and head.b[good].any()
    assert_array_equal(head.v[:, noise], 0.)
    assert_array_equal(head.b[noise], 0.)
    ungated = ResidualCorrector.fit(e, z, y, oof_gate=False, **opts)
    assert ungated.v[:, noise].any() and ungated.b[noise].any()
    assert_allclose(head.d_mean, d[:, head.tag_ids].mean(0))
    assert_allclose(head.d_std[:, 4], d[:, head.tag_ids, 4].std(0))
    assert np.all(head.d_std > 0)
    assert_array_equal(head.b[:, 3], 0.)
    raw = head.whitening.transform(e) @ head.v
    normalized = (d[:, head.tag_ids] - head.d_mean) / head.d_std
    raw += np.einsum("nkf,kf->nk", normalized, head.b)
    fixed = head.correct(z, e, disagreement=d)
    assert_allclose(fixed[:, head.tag_ids], 1.5 * np.tanh(raw / 1.5))
    assert_array_equal(fixed[:, 1:], z[:, 1:])
    assert _loss(fixed, y) < _loss(z, y)
    shifted = head.correct(z, e * 1e6, selected_disagreement=d[:, head.tag_ids] * 1e6)
    assert np.isfinite(shifted).all() and np.abs(shifted - z).max() == 1.5
    assert_allclose(shifted[0], head.correct(z[0], e[0] * 1e6, disagreement=d[0] * 1e6))


def test_auto_ridge_grid_matches_single_newton_step_and_legacy_head_is_linear():
    e = np.arange(30.)[:, None]
    z = np.zeros_like(e)
    y = e > 15
    auto = ResidualCorrector.fit(e, z, y, ridge="auto", ridge_grid=(400.,),
                                 min_positives=2, oof_gate=True, max_delta=None)
    h = auto.whitening.transform(e)
    assert_allclose(auto.v[:, 0], newton_ridge(h, z[:, 0], y[:, 0], ridge=400.))
    legacy = ResidualCorrector(auto.whitening, auto.tag_ids, auto.v, auto.b)
    assert legacy.d_mean is legacy.d_std is None
    assert_allclose(legacy.correct(z, e * 1e3), legacy.whitening.transform(e * 1e3) @ auto.v)
    fixed = ResidualCorrector.fit(e, z, y, ridge=1., min_positives=2, oof_gate=False,
                                  standardize_disagreement=False, max_delta=None)
    assert_allclose(fixed.v[:, 0], newton_ridge(h, z[:, 0], y[:, 0], ridge=1.))
    # A directionally correct but negligible improvement is not enough.
    weak = ResidualCorrector.fit(e, z, y, ridge_grid=(1.e7,), min_positives=2)
    assert_array_equal(weak.v, 0.)


def test_default_residual_replays_with_the_existing_bundle_fields():
    rng = np.random.default_rng(52)
    e = rng.normal(size=(160, 6))
    z = np.zeros((len(e), 2), np.float32)
    d = rng.normal(size=(*z.shape, 5)).astype(np.float32)
    d[..., 3] = 3.
    y = np.column_stack((e[:, 0] > 0., d[:, 1, 4] > 0.))
    head = ResidualCorrector.fit(e, z, y, disagreement=d, min_positives=10)
    restored = ResidualCorrector(head.whitening, head.tag_ids, head.v, head.b)
    expected = head.correct(z, e, disagreement=d)
    assert _loss(expected, y) < _loss(z, y)
    assert_array_equal(restored.correct(z, e, selected_disagreement=d[:, head.tag_ids]), expected)


def test_csls_spherical_multi_prototype_and_hub_penalty():
    bank = {"hero": [[1, 0, 0], [2, 0, 0], [0, 1, 0]],
            "artist": [[0, 0, 1]], "prop": [[1, 1, 0]]}
    scorer = CSLSScorer.fit(bank, prototypes=2, k=2)
    assert scorer.tags == tuple(bank)
    assert len(scorer.centers) == 4
    query = np.array([1., 0., 0.])
    raw = scorer.centers @ query
    sim = scorer.centers @ scorer.centers.T
    np.fill_diagonal(sim, -np.inf)
    density = np.sort(sim, axis=1)[:, -2:].mean(1)
    expected = raw - .5 * density - .5 * np.sort(raw)[-2:].mean()
    assert_allclose(scorer.score(query), [max(expected[:2]), *expected[2:]], atol=1e-6)
    assert scorer.score(query).argmax() == scorer.score([0., 1., 0.]).argmax() == 0
    assert scorer.score(query, use_csls=False)[0] == 1.
    assert_array_equal(scorer.correction(query, threshold=1.1), np.zeros(3))


def test_odir_and_lexical_evidence_improve_simplex_on_unseen_rows():
    rng = np.random.default_rng(88)
    z = rng.normal(size=(1000, 2, 4))
    lexical = LexicalBuckets(["armor", "suit", "skirt"], {"one": ["armor", "suit"], "none": []})
    attrs = rng.normal(size=(len(z), 3))
    features = lexical.transform(attrs)
    assert_allclose(features[:, 0], -np.log(np.prod(1 - expit(attrs[:, :2]), axis=1)))
    assert_allclose(features[:, 1], attrs[:, :2].max(1))
    assert not features[:, 2:].any()
    signal = z[:, 0, [1, 0, 2, 3]] * 2
    signal[:, 3] += 2 * features[:, 1]
    labels = np.argmax(signal + rng.gumbel(size=signal.shape), axis=1)
    train = slice(800)
    stacker = RatingStacker.fit(expit(z[train]), labels[train], lexical=features[train])
    p = stacker.predict_proba(expit(z[800:]), lexical=features[800:])
    assert_allclose(p.sum(1), 1.)
    assert (p > 0).all()
    assert_allclose(rating_risk(p), 1 - p[:, :2].sum(1))
    assert_allclose(stacker.predict_proba(expit(z[-1]), lexical=features[-1]), p[-1])
    raw = softmax(z[800:].mean(1), axis=1)
    assert np.log(p[np.arange(200), labels[800:]]).sum() > np.log(raw[np.arange(200), labels[800:]]).sum()


def test_rating_stacker_sfw_only_preserves_unobserved_nsfw_classes():
    rng = np.random.default_rng(123)
    # SFW-only calibration set (classes 0=general and 1=sensitive; zero 2=questionable or 3=explicit).
    n = 400
    y = rng.integers(0, 2, size=n)
    z = np.full((n, 3, 4), -6., dtype=float)
    for i, label in enumerate(y):
        # Deliberately bias raw general/sensitive so stacking meaningfully improves SFW.
        z[i, :, 0] = 2.0 if label == 0 else -0.2
        z[i, :, 1] = 1.5 if label == 1 else 0.5
        z[i, :, :2] += rng.normal(0., .3, size=(3, 2))
    lex = rng.normal(0., .2, size=(n, 4))
    stacker = RatingStacker.fit(z, y, lexical=lex, input_kind="logits")
    assert stacker.observed_classes == (0, 1)
    assert_allclose(stacker.weights[:, 2:], 0.)
    assert_allclose(stacker.intercept[2:], 0.)

    # Real questionable & explicit test cases (1D and 2D) must not collapse to sensitive.
    q_logits = np.array([
        [-5.0, -1.5, 2.2, -3.0],
        [-4.5, -1.0, 1.8, -3.5],
        [-5.0, -2.0, 2.5, -2.5],
    ])
    e_logits = np.array([
        [-7.0, -4.0, -1.0, 4.5],
        [-6.5, -3.5, -0.5, 4.0],
        [-7.0, -4.5, -1.2, 5.0],
    ])
    batch = np.stack([q_logits, e_logits], axis=0)
    batch_lex = np.zeros((2, 4))
    probs = stacker.predict_proba(batch, lexical=batch_lex)
    raw = softmax(batch, axis=-1).mean(axis=1)
    assert_allclose(probs.sum(axis=-1), 1.)
    assert_allclose(probs[:, 2:], raw[:, 2:])
    assert np.argmax(probs[0]) == 2 and probs[0, 2] > .85
    assert np.argmax(probs[1]) == 3 and probs[1, 3] > .95
    assert_allclose(stacker.predict_proba(q_logits, lexical=batch_lex[0]), probs[0])

    # Degenerate single-class calibration stays finite and valid on the simplex.
    one_class = RatingStacker.fit(z[:20], np.zeros(20, int), input_kind="logits")
    assert one_class.observed_classes == (0,)
    p1 = one_class.predict_proba(batch)
    assert_allclose(p1.sum(axis=-1), 1.)
    assert_allclose(p1[:, 1:], raw[:, 1:])


@pytest.mark.parametrize("population", [np.arange(12.), np.repeat(np.arange(4.), 3)])
def test_conformal_exact_exchangeable_leave_one_out_bound_with_and_without_ties(population):
    # Each possible next rank is equally likely; exercise both class-specific tails.
    for alpha in (0., .001, 1 / 12, .25, .5):
        fn, fp = 0, 0
        for i, held in enumerate(population):
            rest = np.delete(population, i)
            lower = ConformalRiskControl.fit(rest, np.ones(len(rest)), alpha_fn=alpha, alpha_fp=0.)
            upper = ConformalRiskControl.fit(rest, np.zeros(len(rest)), alpha_fn=0., alpha_fp=alpha)
            assert lower.fn_bound <= alpha and upper.fp_bound <= alpha
            fn += lower.decide(held) == "PASS"
            fp += upper.decide(held) == "FAIL"
        assert max(fn, fp) / len(population) <= alpha
        if len(np.unique(population)) == len(population):
            assert fn == fp == int(alpha * len(population))


def test_conformal_no_budget_ties_and_overlapping_thresholds():
    data = [0., .2, .4, .8, .9, 1.]
    y = [0, 0, 0, 1, 1, 1]
    gate = ConformalRiskControl.fit(data, y, alpha_fn=.01, alpha_fp=.1)
    assert_array_equal(gate.decide(data), ["REVIEW"] * 6)
    gate = ConformalRiskControl.fit(data, y, alpha_fn=.25, alpha_fp=.25)
    assert gate.pass_below == gate.fail_above
    assert_array_equal(gate.decide([.2, gate.pass_below, .9]), ["PASS", "REVIEW", "FAIL"])
    gate = ConformalRiskControl.fit([.8, .9, .1, .3], [0, 0, 1, 1], alpha_fn=.4, alpha_fp=.4)
    assert_array_equal(gate.decide([0., .1, .5, .9, 1.]), ["PASS", "REVIEW", "REVIEW", "REVIEW", "FAIL"])


def _person():
    return [Detection("person", (100, 20, 800, 1000), .99),
            Detection("head", (300, 80, 600, 380), .98),
            Detection("face", (340, 140, 560, 350), .91)]


def test_scene_graph_orphan_eye_duplicate_eye_and_three_real_eyes():
    eyes = [Detection("eye", (x, 210, x + 42, 246), .9) for x in (360, 430, 500)]
    brooch = Detection("eye", (380, 530, 450, 580), .99)
    boxes = _person() + eyes + [brooch, eyes[-1]]
    result = analyze_scene((900, 1000), boxes, {})
    assert len(result.regions["eye"]) == 3
    assert result.defects == {"defect:extra_eyes"}
    for eye in result.regions["eye"]:
        assert eye.parent.parent.parent is result.regions["person"][0]
        assert ioc(eye.box, eye.parent.box) == 1.
    for lore in ("third_eye", "extra_eyes"):
        assert not analyze_scene((900, 1000), boxes, {lore: .9}).defects
    assert not analyze_scene((900, 1000), _person() + eyes[:2] + [eyes[1], brooch], {}).defects


def test_validated_hands_foot_context_and_lore():
    hands = [Detection("hand", (x, 500, x + 90, 610), .9) for x in (115, 340, 600)]
    feet = [Detection("foot", (x, y, x + 100, y + 90), .95)
            for x, y in [(150, 800), (300, 200)]]
    boxes = _person() + hands + feet + [Detection("hand", (250, 700, 260, 710), .7)]
    scene = analyze_scene((900, 1000), boxes, {"solo": .9})
    assert len(scene.regions["hand"]) == 3
    assert "defect:extra_hands" in scene.defects
    assert len(scene.regions["foot"]) == 1
    assert not analyze_scene((900, 1000), boxes, {"solo": .9, "extra_arms": .7}).defects
    assert not analyze_scene((900, 1000), boxes, {"portrait": .9}).regions["foot"]
    assert len(analyze_scene((900, 1000), boxes, {"legs_up": .4}).regions["foot"]) == 2


def test_rendering_framing_and_defects_are_independent():
    boxes = _person() + [Detection("text", (10, 10, 70, 50), .85, ocr_confidence=.25)]
    scene = analyze_scene((900, 1000), boxes, {"painterly": .6, "upper_body": .8},
                          finish={"rough": .75}, aesthetic_percentile=.9)
    assert scene.finish_completeness == "polished_painterly"
    assert scene.framing_completeness == "VALID_INTENTIONAL_CROP"
    assert scene.defects == {"defect:garbled_text"}
    assert scene.curation_aesthetic_score == pytest.approx(.9 * .65)
    boxes.append(Detection("hand", (0, 400, 110, 520), .95, truncated=True))
    broken = analyze_scene((900, 1000), boxes, {"full_body": .9, "sketch": .8, "impasto": .7},
                            finish={"rough": .85}, aesthetic_percentile=.9, sharpness_ratio=.5)
    assert broken.finish_completeness == "rough"
    assert "defect:broken_crop" in broken.defects
    assert broken.curation_aesthetic_score == pytest.approx(.9 * .65 * .55 * .5)
    assert curation_aesthetic_score(.7, hand=.9, melt=.5) == pytest.approx(.7 * .505 * .7)
    missing = analyze_scene((900, 1000), [], {})
    assert missing.finish_completeness == missing.framing_completeness == "unknown"
    assert missing.curation_aesthetic_score is None
