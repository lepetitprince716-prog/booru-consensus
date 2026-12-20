"""Neutral rating calibration, split-conformal decisions and native-pixel geometry."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import floor, hypot, prod

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logit, softmax

from .views import Detection, area, intersection, iou

RATINGS = ("general", "sensitive", "questionable", "explicit")
LEXICAL_BUCKETS = {
    "explicit": """nipples areolae areola_slip pussy penis testicles anus sex vaginal cum fellatio
        masturbation uncensored mosaic_censoring bar_censor convenient_censoring tentacle_sex""".split(),
    "nudity": """nude completely_nude topless bottomless no_panties no_bra naked_towel naked_shirt
        naked_apron ass_visible_through_thighs""".split(),
    "suggestive": """underwear panties lingerie micro_bikini slingshot_swimsuit underboob sideboob
        pantyshot upskirt cameltoe spread_legs ahegao bondage bdsm torn_clothes""".split(),
    "counter": """winter_clothes armor suit formal_clothes evening_gown chiaroscuro backlighting
        sunset impasto dramatic_lighting silhouette""".split(),
    "gore": "gore blood decapitation amputee guillotine guro internal_organs self_harm".split(),
}


class LexicalBuckets:
    """Features only, never overrides. Input is calibrated general-tag log-odds."""

    def __init__(self, tags, buckets=LEXICAL_BUCKETS):
        index = {tag: i for i, tag in enumerate(tags)}
        self.columns = [np.array([index[t] for t in names if t in index], int)
                        for names in buckets.values()]

    def transform(self, logits):
        z = np.asarray(logits)
        out = np.zeros((*z.shape[:-1], 2 * len(self.columns)), float)
        for i, ix in enumerate(self.columns):
            if ix.size:
                values = z[..., ix]
                out[..., 2 * i] = np.logaddexp(0, values).sum(-1)
                out[..., 2 * i + 1] = values.max(-1)
        return out


def _rating_log_probs(scores, kind):
    raw = np.asarray(scores, float)
    if raw.ndim < 2 or raw.shape[-1] != 4 or not np.isfinite(raw).all():
        raise ValueError("expected finite [...,M,4] rating scores")
    if kind == "sigmoid":
        if np.any((raw < 0) | (raw > 1)):
            raise ValueError("sigmoid scores must be in [0,1]")
        raw = logit(np.clip(raw, 1e-6, 1 - 1e-6))
    elif kind != "logits":
        raise ValueError("input kind must be sigmoid or logits")
    return log_softmax(raw, axis=-1)


def _rating_features(scores, kind, lexical):
    logp = _rating_log_probs(scores, kind)
    x = logp.reshape(*logp.shape[:-2], -1)
    return x if lexical is None else np.concatenate((x, lexical), axis=-1)


@dataclass(frozen=True)
class RatingStacker:
    """Joint Dirichlet calibration: one 4x4 ODIR block per global rating head."""

    weights: np.ndarray
    intercept: np.ndarray
    input_kind: str
    n_models: int
    observed_classes: tuple[int, ...] = (0, 1, 2, 3)

    def __post_init__(self):
        obs = tuple(int(c) for c in self.observed_classes)
        if not obs or len(set(obs)) != len(obs) or not all(0 <= c < 4 for c in obs):
            raise ValueError(f"invalid observed_classes: {self.observed_classes!r}")
        object.__setattr__(self, "observed_classes", tuple(sorted(obs)))

    @classmethod
    def fit(cls, scores, labels, *, lexical=None, input_kind="sigmoid",
            lambda_off=.01, lambda_b=.01) -> RatingStacker:
        """Fit on disjoint held-out scores [N,M,4] and class IDs in RATINGS order.

        When calibration data only contains a strict subset of classes (e.g. SFW
        general+sensitive without questionable/explicit), fit the conditional ODIR
        model only over observed classes so unobserved class weights never blow up.
        """
        x = _rating_features(scores, input_kind, lexical)
        y = np.asarray(labels)
        if (x.ndim != 2 or not len(x) or y.shape != (len(x),)
                or not np.isin(y, np.arange(4)).all()):
            raise ValueError("expected one class index per image")
        y_int = y.astype(int)
        observed = tuple(c for c in range(4) if np.any(y_int == c))
        m = np.shape(scores)[1]
        k = len(observed)
        if k == 1:
            return cls(np.zeros((x.shape[1], 4)), np.zeros(4), input_kind, m, observed)

        obs_map = {c: col for col, c in enumerate(observed)}
        truth = np.eye(k)[[obs_map[int(v)] for v in y_int]]
        initial = np.zeros((x.shape[1] + 1, k))
        for col, c in enumerate(observed):
            initial[c:4 * m:4, col] = 1. / m
        penalty = np.full_like(initial, lambda_off)
        penalty[:4 * m][initial[:4 * m] > 0] = 0.
        penalty[-1] = lambda_b

        def objective(params):
            w = params.reshape(-1, k)
            logp = log_softmax(x @ w[:-1] + w[-1], axis=1)
            error = (np.exp(logp) - truth) / len(x)
            loss = -(truth * logp).sum() / len(x) + (penalty * w**2).sum()
            grad = np.vstack((x.T @ error, error.sum(0))) + 2 * penalty * w
            return loss, grad.ravel()

        result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"rating fit failed: {result.message}")
        w = result.x.reshape(-1, k)
        full_w = np.zeros((x.shape[1], 4))
        full_b = np.zeros(4)
        obs_idx = list(observed)
        full_w[:, obs_idx] = w[:-1]
        full_b[obs_idx] = w[-1]
        return cls(full_w, full_b, input_kind, m, observed)

    def predict_proba(self, scores, *, lexical=None):
        logp = _rating_log_probs(scores, self.input_kind)
        x = logp.reshape(*logp.shape[:-2], -1)
        features = x if lexical is None else np.concatenate((x, lexical), axis=-1)
        if np.shape(scores)[-2] != self.n_models or features.shape[-1] != len(self.weights):
            raise ValueError("rating heads and lexical features must match fitted inputs")
        if self.observed_classes == (0, 1, 2, 3):
            return softmax(features @ self.weights + self.intercept, axis=-1)
        # Conditional Bayes decomposition: keep raw ensemble mass for unobserved classes
        # (e.g. questionable/explicit) and split only the remaining observed mass.
        raw_mean = np.exp(logp).mean(axis=-2)
        obs_idx = list(self.observed_classes)
        unobs_idx = [c for c in range(4) if c not in obs_idx]
        cond = softmax(features @ self.weights[:, obs_idx] + self.intercept[obs_idx], axis=-1)
        obs_mass = raw_mean[..., obs_idx].sum(axis=-1, keepdims=True)
        out = np.empty_like(raw_mean)
        out[..., unobs_idx] = raw_mean[..., unobs_idx]
        out[..., obs_idx] = obs_mass * cond
        return out


def rating_risk(probabilities):
    return np.asarray(probabilities)[..., 2:].sum(-1)


@dataclass(frozen=True)
class ConformalRiskControl:
    """Class-conditional marginal error bounds under within-class exchangeability.

    The scoring function must be fixed *before* this calibration split. With n
    positives, a new positive ranks strictly below the kth smallest with
    probability <= k/(n+1). Reverse the order for negatives. Ties abstain.
    These are not per-dataset guarantees or error rates conditional on acceptance.
    """

    pass_below: float
    fail_above: float
    fn_bound: float
    fp_bound: float

    @classmethod
    def fit(cls, risk, positive, *, alpha_fn, alpha_fp) -> ConformalRiskControl:
        scores, y = np.asarray(risk, float), np.asarray(positive)
        if (scores.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all()
                or not np.isin(y, [0, 1]).all() or not (0 <= alpha_fn < 1 and 0 <= alpha_fp < 1)):
            raise ValueError("expected finite scores, binary labels and risk budgets in [0,1)")
        pos, neg = np.sort(scores[y == 1]), np.sort(scores[y == 0])
        k, j = floor(alpha_fn * (len(pos) + 1)), floor(alpha_fp * (len(neg) + 1))
        lo = pos[k - 1] if k else -np.inf
        hi = neg[-j] if j else np.inf
        if lo > hi:
            # Tighten both decision regions if the classes separate cleanly.
            lo = hi = .5 * (lo + hi)
        return cls(lo, hi, k / (len(pos) + 1), j / (len(neg) + 1))

    def decide(self, risk):
        scores = np.asarray(risk)
        result = np.where(scores < self.pass_below, "PASS",
                          np.where(scores > self.fail_above, "FAIL", "REVIEW"))
        return result.item() if result.ndim == 0 else result


def ioc(child, parent):
    return intersection(child, parent) / area(child)


def _expand(box, fraction):
    x, y, r, b = box
    dx, dy = fraction * (r - x), fraction * (b - y)
    return x - dx, y - dy, r + dx, b + dy


def _diagonal(box):
    x, y, r, b = box
    return hypot(r - x, b - y)


def _center(box, vertical=.5):
    x, y, r, b = box
    return .5 * (x + r), y + vertical * (b - y)


@dataclass(frozen=True, eq=False)
class Region:
    detection: Detection
    parent: Region | None = None

    @property
    def box(self):
        return self.detection.xyxy


@dataclass(frozen=True)
class SceneGraph:
    regions: dict[str, tuple[Region, ...]]
    defects: frozenset[str]
    finish_completeness: str
    framing_completeness: str
    curation_aesthetic_score: float | None


def _three_distinct(regions, confidence):
    candidates = [r for r in regions if r.detection.score >= confidence]
    return any(all(iou(a.box, b.box) < .20 for a, b in combinations(triple, 2))
               for triple in combinations(candidates, 3))


def curation_aesthetic_score(percentile, *, hand=0., eye=0., crop=0., text=0., melt=0.,
                            sharpness_ratio=1.):
    """sharpness_ratio is median foreground sharpness / calibrated reference."""
    factors = (.55 * hand, .50 * eye, .45 * crop, .35 * text, .60 * melt)
    return percentile * prod(1 - term for term in factors) * min(1., max(0., sharpness_ratio))


def analyze_scene(size, detections, tags, *, finish=None, aesthetic_percentile=None,
                  sharpness_ratio=1., melt=0.) -> SceneGraph:
    """Bind native-pixel detections. tags and finish hold calibrated probabilities.

    Missing OCR, keypoints and detector results are not evidence of a defect.
    Optional OCR confidence and keypoint truncation are fields on Detection.
    """
    w, h = size
    regions = {k: [] for k in ("person", "head", "face", "eye", "hand", "foot", "text")}
    boxes = {k: [] for k in regions}
    for d in sorted(detections, key=lambda item: -item.score):
        label = d.label.lower()
        if label.startswith("feet_"):
            label = "foot"
        if label not in boxes:
            continue
        if not isinstance(d, Detection):
            d = Detection(label, d.xyxy, d.score)
        if not any(iou(d.xyxy, old.xyxy) > .55 for old in boxes[label]):
            boxes[label].append(d)

    def p(*names):
        return max(tags.get(name, 0.) for name in names)

    def best_parent(d, candidates, minimum, padding=0.):
        score, parent = max(((ioc(d.xyxy, _expand(r.box, padding)), r) for r in candidates),
                            key=lambda item: item[0], default=(0., None))
        return parent if score >= minimum else None

    persons = regions["person"]
    persons.extend(Region(d) for d in boxes["person"])
    heads, faces = regions["head"], regions["face"]
    for d in boxes["head"]:
        person = best_parent(d, persons, .60, .10)
        if person or not persons:
            heads.append(Region(d, person))
    for d in boxes["face"]:
        parent = best_parent(d, (r for r in heads if .15 <= area(d.xyxy) / area(r.box) <= .95), .65)
        if parent:
            faces.append(Region(d, parent))
    for d in boxes["eye"]:
        def plausible(head):
            return .008 <= area(d.xyxy) / area(head.box) <= .18

        parent = best_parent(d, (r for r in faces if plausible(r.parent)), .70)
        if parent is None and (not faces or p("profile", "from_side") >= .30):
            parent = best_parent(d, (r for r in heads if plausible(r)), .70)
        if parent or (d.score >= .82 and p("monster", "floating_eyes") > .30):
            regions["eye"].append(Region(d, parent))

    def closest_person(d):
        x, y = _center(d.xyxy)

        def distance(r):
            a, b = _center(r.box, .35)
            return hypot(a - x, b - y)

        return min((r for r in persons if ioc(d.xyxy, _expand(r.box, .18)) >= .50),
                   key=distance, default=None)

    head_size = {r.parent: _diagonal(r.box) for r in reversed(heads)}
    large = 1.85 if p("foreshortening", "reaching_towards_viewer") >= .30 else 1.30
    for d in boxes["hand"]:
        person = closest_person(d)
        plausible = person is not None and (person not in head_size or
                    .18 <= _diagonal(d.xyxy) / head_size[person] <= large)
        if plausible or d.score >= .72:
            regions["hand"].append(Region(d, person if plausible else None))

    flexible = p("sitting", "lying", "legs_up", "pov_feet") >= .25
    portrait = p("portrait", "upper_body") >= .80 and p("feet", "barefoot", "shoes") < .25
    for d in boxes["foot"]:
        person = best_parent(d, persons, .5, .15)
        if not person or person not in head_size:
            continue
        below = _center(d.xyxy)[1] >= _center(person.box, .52)[1]
        effective = d.score * (1. if flexible or below else .30) * (.15 if portrait else 1.)
        if effective >= .48 and .20 <= _diagonal(d.xyxy) / head_size[person] <= 1.55:
            regions["foot"].append(Region(d, person))
    regions["text"].extend(Region(d) for d in boxes["text"])

    defects = set()
    if p("third_eye", "extra_eyes") < .15 and any(
            _three_distinct((e for e in regions["eye"] if e.parent is f), .55) for f in faces):
        defects.add("defect:extra_eyes")
    if (len(persons) == 1 and p("solo") > .80 and p("extra_arms", "multiple_arms") < .15
            and _three_distinct((r for r in regions["hand"] if r.parent is persons[0]), .60)):
        defects.add("defect:extra_hands")
    if any(d.score >= .60 and d.ocr_confidence is not None and d.ocr_confidence < .42
           for d in boxes["text"]):
        defects.add("defect:garbled_text")

    def clipped(box):
        x, y, r, b = box
        return min(x, y, w - r, h - b) <= 2

    broken_face = p("close-up", "head_out_of_frame") < .35 and any(clipped(f.box) for f in faces)
    broken_body = p("full_body") >= .65 and any(
        r.detection.truncated and clipped(r.box)
        for kind in ("hand", "foot", "head") for r in regions[kind])
    if broken_face or broken_body:
        framing = "DEFECT_BROKEN_CROP"
        defects.add("defect:broken_crop")
    elif p("portrait", "upper_body", "cowboy_shot") >= .5 and any(
            r.parent and h - r.parent.box[3] <= 4 and r.box[1] >= .025 * h for r in heads):
        framing = "VALID_INTENTIONAL_CROP"
    else:
        framing = "unknown" if not persons else "no_detected_clipping"
    finish = finish or {}
    state = max(finish, key=finish.get) if finish else "unknown"
    if (finish.get("rough", 0.) > .45 and aesthetic_percentile is not None
            and aesthetic_percentile >= .78 and p("sketch") < .20
            and p("impasto", "painterly", "watercolor_(medium)", "oil_painting_(medium)") >= .30):
        state = "polished_painterly"
    score = None if aesthetic_percentile is None else curation_aesthetic_score(
        aesthetic_percentile, hand="defect:extra_hands" in defects, eye="defect:extra_eyes" in defects,
        crop="defect:broken_crop" in defects, text="defect:garbled_text" in defects, melt=melt,
        sharpness_ratio=sharpness_ratio)
    return SceneGraph({k: tuple(v) for k, v in regions.items()}, frozenset(defects),
                      state, framing, score)
