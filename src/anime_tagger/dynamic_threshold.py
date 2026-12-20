"""Artist-cross-fitted, image-dependent General threshold in log-odds units."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, xlogy

from .meta_fusion import artist_folds, micro_f1


LIMIT = .35
MIN_GAIN = .0005
FEATURES = ("log_mass", "entropy_top64", "log_aspect_ratio", "fraction_high", "max_char_prob")


def _features(p, log_aspect_ratio=0., max_char_prob=0.):
    """p contains General columns only. Accept one image or a batch."""
    p = np.asarray(p)
    if p.ndim not in (1, 2) or not p.shape[-1] or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("expected finite General probabilities")
    aspect = np.broadcast_to(log_aspect_ratio, p.shape[:-1])
    char = np.broadcast_to(max_char_prob, p.shape[:-1])
    if not np.isfinite(aspect).all() or not ((char >= 0) & (char <= 1)).all():
        raise ValueError("invalid log aspect ratio or character probability")
    k = min(64, p.shape[-1])
    top = np.partition(p, -k, axis=-1)[..., -k:].astype(float)
    entropy = -xlogy(top, top) - xlogy(1 - top, 1 - top)
    return np.stack((np.log1p(p.sum(-1, dtype=float)), entropy.mean(-1), aspect,
                     (p > .7).mean(-1), char), -1)


def _solve(x, margins, y, l2):
    """Coordinate search on exact pooled counts. Only boundary events can switch."""
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.
    design = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    fixed = margins >= LIMIT
    tp, den = (fixed & y).sum(), fixed.sum() + y.sum()
    rows, cols = np.nonzero((margins >= -LIMIT) & ~fixed)
    boundary, hits = margins[rows, cols], y[rows, cols]

    def objective(w):
        offsets = np.clip(design @ w, -LIMIT, LIMIT)
        called = boundary >= offsets[rows]
        f1 = 2 * (tp + (called & hits).sum()) / max(1, den + called.sum())
        return f1 - l2 * (w @ w)

    # A pure intercept can improve even white noise by simply calling more
    # tags. Compare to this train-only static control as well as the zero offset.
    w = np.zeros(design.shape[1])
    best, constant = objective(w), 0.
    for bias in np.linspace(-LIMIT, LIMIT, 71):
        w[-1] = bias
        score = objective(w)
        if score > best:
            best, constant = score, bias
    w[-1] = constant
    for step in (.07, .02, .005, .001):
        for j in range(len(w)):
            start = chosen = w[j]
            for move in range(-5, 6):
                w[j] = start + step * move
                score = objective(w)
                if score > best:
                    best, chosen = score, w[j]
            w[j] = chosen
    return mean, scale, w, constant


def _offset(x, mean, scale, w):
    return np.clip(((x - mean) / scale) @ w[:-1] + w[-1], -LIMIT, LIMIT)


@dataclass
class DynamicImageThreshold:
    """Predict a scalar offset to add to General thresholds, never to other heads."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray  # standardized slopes followed by intercept
    active: bool
    metrics: dict

    features = staticmethod(_features)

    def predict(self, p, *, log_aspect_ratio=0., max_char_prob=0.):
        if not self.active:
            return np.zeros(np.shape(p)[:-1])
        x = _features(p, log_aspect_ratio, max_char_prob)
        return _offset(x, self.mean, self.scale, self.weights)

    @staticmethod
    def fit_fold(logits, labels, thresholds, log_aspect_ratio, max_char_prob, *, l2=.01):
        """Compress one outer training partition before discarding its upstream fits."""
        x = _features(expit(logits), log_aspect_ratio, max_char_prob)
        return _solve(x, logits - thresholds, np.asarray(labels, bool), l2)

    @classmethod
    def fit(cls, p, labels, artist_cluster, **options):
        """Train on General probabilities. As with Thresholds.tau, cuts are logits."""
        return cls.fit_logits(logit(np.asarray(p)), labels, artist_cluster, **options)

    @classmethod
    def fit_logits(cls, logits, labels, artist_cluster, *, thresholds=0., log_aspect_ratio=0.,
                   max_char_prob=0., folds=5, l2=.01, fold_inputs=None):
        """fold_inputs[j] is fit_fold's train-only result in artist_folds order.

        A stacked caller supplies these to avoid reusing other folds' OOF planes
        (their upstream fits saw this fold's labels). Final fit uses all cal OOF.
        """
        z, y = np.asarray(logits), np.asarray(labels)
        if (z.ndim != 2 or y.shape != z.shape or not np.all((y == 0) | (y == 1))
                or not np.isfinite(thresholds).all() or not np.isfinite(l2) or l2 <= 0):
            raise ValueError("invalid dynamic threshold training data or ridge")
        y = y.astype(bool, copy=False)
        x = _features(expit(z), log_aspect_ratio, max_char_prob)
        margins = z - thresholds
        offsets, static = np.empty((2, len(z)))
        for j, (tr, val) in enumerate(artist_folds(artist_cluster, len(z), folds)):
            mean, scale, weights, constant = (_solve(x[tr], margins[tr], y[tr], l2)
                                              if fold_inputs is None else fold_inputs[j])
            offsets[val] = _offset(x[val], mean, scale, weights)
            static[val] = constant
        before = micro_f1(margins, y, 0.)
        control = micro_f1(margins, y, static[:, None])
        after = micro_f1(margins, y, offsets[:, None])
        active = after - max(before, control) >= MIN_GAIN
        mean, scale, weights, _ = _solve(x, margins, y, l2)
        if not active:
            weights.fill(0.)
            offsets.fill(0.)
        metrics = dict(active=active, folds=folds, l2=l2, baseline_micro_f1=before,
                       static_micro_f1=control, micro_f1=after, gain=after - before, min_gain=MIN_GAIN)
        model = cls(mean, scale, weights, active, metrics)
        model.oof_offsets = offsets
        return model

    def save(self, path):
        path = Path(path)
        np.savez_compressed(path.with_suffix(".npz"), mean=self.mean, scale=self.scale,
                            weights=self.weights)
        meta = dict(kind="dynamic_threshold", version=1, features=FEATURES, active=self.active,
                    metrics=self.metrics)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["kind"], meta["version"], tuple(meta["features"])) != ("dynamic_threshold", 1, FEATURES):
            raise ValueError("incompatible dynamic threshold artifact")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            return cls(f["mean"], f["scale"], f["weights"], meta["active"], meta["metrics"])
