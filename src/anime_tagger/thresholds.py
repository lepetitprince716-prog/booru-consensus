"""Observed micro-F1 and PU-corrected F-beta decisions in log-odds space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .calibration import Strata, load_artifact, save_artifact
from .meta_fusion import artist_folds


PROFILES = {"balanced_f1": 1., "high_precision_lora": .6, "high_recall_search": 1.5}
LOW, HIGH = -2.4, 3.2
OBSERVED_PRIORS = (np.inf, 80, 30, 10)  # Prefer more shrinkage on exact ties.


def _observed_optimum(z, y, default):
    """Exact >= sweep. Only boundaries containing a positive can improve F1."""
    positives = z[y]
    if not positives.size:
        return default
    # Avoid sorting the entire character vocabulary. If even finding every
    # remaining positive cannot win, the long negative tail is irrelevant.
    for lower in (LOW, -np.inf):
        scores, hits = np.unique(positives[positives >= lower], return_counts=True)
        if not len(scores):
            continue
        included = z[z >= scores[0]]
        bins = np.bincount(np.searchsorted(scores, included, side="right"),
                           minlength=len(scores) + 1)
        called = bins[:0:-1].cumsum()
        tp = hits[::-1].cumsum()
        f1 = 2 * tp / (len(positives) + called)
        best = f1.argmax()
        missing = len(positives) - tp[-1]
        if not missing or f1[best] >= 2 * len(positives) / (len(positives) + called[-1] + missing):
            break
    top = scores[-1 - best]
    # Use the interior of the optimal interval, not a brittle equality at
    # the weakest positive. Keep the centre if it is already optimal.
    bottom = np.max(z, where=z < top, initial=-np.inf)
    if bottom < default <= top:
        return default
    if not np.isfinite(bottom):
        return top
    mid = z.dtype.type((float(bottom) + float(top)) / 2)
    return mid if mid > bottom else top


def observed_candidates(logits, labels, strata, *, min_tag_positives=10):
    """Fit one partition. The first row is the unmodified category optimum.

    Treat an empirical tag cut as an observation with precision proportional
    to its positive support. The prior precision is in pseudo-positives.
    """
    z, y = np.asarray(logits, "f"), np.asarray(labels)
    if (z.ndim != 2 or z.shape != y.shape or not len(z) or z.shape[1:] != strata.index.shape
            or not np.isfinite(z).all() or not np.all((y == 0) | (y == 1))):
        raise ValueError("expected aligned finite logits and binary observations")
    y = y.astype(bool, copy=False)
    names = strata.categories[strata.index]
    center = np.where(names == "character", logit(.85), logit(.35)).astype("f")
    plugin = center.copy()
    support = y.sum(0)
    for category in ("general", "character"):
        cols = np.flatnonzero(names == category)
        if not len(cols):
            continue
        pooled = _observed_optimum(z[:, cols], y[:, cols], center[cols[0]])
        plugin[cols] = center[cols] = pooled
        for i in cols[support[cols] >= min_tag_positives]:
            plugin[i] = _observed_optimum(z[:, i], y[:, i], pooled)
    weight = support / (support + np.asarray(OBSERVED_PRIORS)[:, None])
    cuts = center + weight * (plugin - center)
    return cuts.astype("f"), plugin


def observed_f1(logits, labels, strata, artist_cluster, *, folds=5, fold_inputs=None):
    """Select shrinkage independently on pooled artist holdouts, then refit.

    Return the deployment artifact, train-only cuts [fold, tag] and OOF scores.
    Stacked callers supply observed_candidates(...)[0] from the inner OOF
    predictions of each training partition, never slices of a global OOF fit.
    """
    z, y = np.asarray(logits, "f"), np.asarray(labels)
    splits = artist_folds(artist_cluster, len(z), folds)
    full, plugin = observed_candidates(z, y, strata)
    if fold_inputs is None:
        fold_inputs = [observed_candidates(z[tr], y[tr], strata)[0] for tr, _ in splits]
    grid = np.asarray(fold_inputs, "f")
    if grid.shape != (folds, *full.shape) or not np.isfinite(grid).all():
        raise ValueError("expected one observed threshold grid per training fold")
    tau, cuts = full[0].copy(), grid[:, 0].copy()
    metrics = {}
    for category in ("general", "character"):
        cols = np.flatnonzero(strata.categories[strata.index] == category)
        if not len(cols):
            continue
        counts = np.zeros((len(full), 2), np.int64)
        for j, (_, val) in enumerate(splits):
            ix = np.ix_(val, cols)
            scores, target = z[ix], y[ix].astype(bool, copy=False)
            for k, cut in enumerate(grid[j]):
                called = scores >= cut[cols]
                counts[k] += (2 * (called & target).sum(), called.sum() + target.sum())
        scores = counts[:, 0] / np.maximum(1, counts[:, 1])
        best = scores.argmax()
        cuts[:, cols] = grid[:, best, cols]
        tau[cols] = full[best, cols]
        metrics[category] = dict(prior="inf" if not best else OBSERVED_PRIORS[best],
                                 tau=float(full[0, cols[0]]), micro_f1=float(scores[best]),
                                 trials=dict(zip(map(str, OBSERVED_PRIORS), scores.tolist(), strict=True)))
    mu = np.empty(len(strata.categories))
    for g, cols in strata.groups():
        mu[g] = full[0, cols[0]]
    fit = Thresholds(strata, "balanced_f1", tau, mu, np.zeros_like(mu), plugin,
                     full[0], np.ones(len(tau)))
    return fit, cuts, metrics


def estimate_propensity(logits, labels, minimum=.25, prior_strength=30.):
    """Shrink observed / expected positives toward complete annotation."""
    if not np.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("prior_strength must be finite and nonnegative")
    observed = np.sum(labels, axis=0)
    expected = np.zeros_like(observed, dtype=float)
    for start in range(0, len(logits), 64):
        expected += expit(logits[start:start + 64]).sum(0, dtype=float)
    return np.clip((observed + prior_strength) / np.maximum(expected + prior_strength, 1e-12),
                   minimum, 1.)


def pu_fbeta(predicted, hits, positives, c_hat=1., beta=1.):
    """Counts may be hard or sigmoid-smoothed; hits and positives are observed."""
    weighted = np.asarray(c_hat) * predicted
    return ((1 + beta**2) * np.minimum(weighted, hits)
            / np.maximum(beta**2 * positives + weighted, 1e-15))


def _stratum_optimum(parts, positives, beta, default):
    # Exact pooled sweep at distinct score boundaries. For heterogeneous c,
    # integrate propensity over predictions, not over all tags in the group.
    if not positives or not parts:
        return default
    scores, weights, targets = (np.concatenate(values) for values in zip(*parts))
    scores = np.minimum(scores, HIGH)
    order = np.argsort(-scores)
    scores = scores[order]
    counts = np.cumsum(weights[order])
    hits = np.cumsum(targets[order], dtype=float)
    f = pu_fbeta(counts, hits, positives, beta=beta)
    f[:-1][scores[:-1] == scores[1:]] = -1
    return scores[f.argmax()]


def _maximize(objective, size, seed=None):
    """Parallel coarse global search then local golden refinement, one column/tag."""
    step = .2
    best = np.full(size, LOW)
    value = objective(best)
    for x in np.linspace(LOW, HIGH, 29)[1:]:
        f = objective(x)
        better = f > value
        best[better], value[better] = x, f[better]
    if seed is not None:
        better = objective(seed) >= value
        best[better] = seed[better]
    left, right = np.maximum(LOW, best - step), np.minimum(HIGH, best + step)
    phi = (5**.5 - 1) / 2
    for _ in range(18):
        lo = right - phi * (right - left)
        hi = left + phi * (right - left)
        go_left = objective(lo) >= objective(hi)
        left, right = np.where(go_left, left, lo), np.where(go_left, hi, right)
    mid = (left + right) / 2
    return np.where(objective(mid) > objective(best), mid, best)


@dataclass(frozen=True)
class Thresholds:
    strata: Strata
    profile: str
    tau: np.ndarray
    mu: np.ndarray
    variance: np.ndarray
    plugin: np.ndarray
    prior: np.ndarray
    c_hat: np.ndarray

    @classmethod
    def fit(cls, logits, labels, strata: Strata, *, profile="balanced_f1",
            c_hat=1., kappa_0=25., bandwidth=.12, min_variance_count=100,
            min_tag_positives=10, stratum_prior=50.) -> Thresholds:
        """Set c_hat=None for marginal PU estimates, 1 for fully labeled data.

        stratum_prior counts pseudo-positives at the pooled category optimum.
        """
        z, y = np.asarray(logits), np.asarray(labels)
        if z.ndim != 2 or z.shape != y.shape or z.shape[1:] != strata.index.shape or not len(z):
            raise ValueError("expected aligned [N,V] logits and labels")
        if (profile not in PROFILES or kappa_0 < 0 or bandwidth <= 0 or min_tag_positives < 0
                or not np.isfinite(stratum_prior) or stratum_prior < 0):
            raise ValueError("invalid threshold profile, shrinkage or bandwidth")
        beta = PROFILES[profile]
        c = (estimate_propensity(z, y) if c_hat is None
             else np.broadcast_to(np.asarray(c_hat, float), (z.shape[1],)))
        if not ((0 < c) & (c <= 1)).all():
            raise ValueError("c_hat must be in (0,1]")
        tau, plugin, prior, empirical = np.zeros((4, z.shape[1]))
        informative = np.zeros(z.shape[1], bool)
        mu = np.empty(len(strata.tiers))
        variance = np.full_like(mu, .45**2)
        positives = y.sum(0)
        support = np.bincount(strata.index, weights=positives, minlength=len(mu))
        pooled = {}
        chunk = max(1, 500_000 // len(y))
        for g, cols in strata.groups():
            parts = []
            for start in range(0, len(cols), chunk):
                ix = cols[start:start + chunk]
                raw, target = z[:, ix].astype(float), y[:, ix]
                if not np.isfinite(raw).all() or not ((target >= 0) & (target <= 1)).all():
                    raise ValueError("invalid threshold data")
                # Retain only scores that can participate in the pooled sweep.
                row, col = np.nonzero(raw >= LOW)
                if row.size:
                    parts.append((raw[row, col], c[ix[col]], target[row, col]))
                p = expit(raw)
                mass = p.sum(0)
                # A maximizer pinned to LOW by an empty search range is not
                # evidence for a lower decision threshold.
                keep = (mass >= 3.) & (raw.max(0) >= LOW)
                informative[ix] = keep
                if keep.any():
                    raw, p, mass = raw[:, keep], p[:, keep], mass[keep]

                    def expected(t):
                        s = expit((raw - t) / bandwidth)
                        return pu_fbeta(s.sum(0), (s * p).sum(0), mass, beta=beta)

                    plugin[ix[keep]] = _maximize(expected, len(mass))
                rich = ix[positives[ix] >= min_variance_count]
                if len(rich):
                    scores = z[:, rich].astype(float)
                    hits = y[:, rich]

                    def observed(t):
                        s = expit((scores - t) / bandwidth)
                        return pu_fbeta(s.sum(0), (s * hits).sum(0), positives[rich], c[rich], beta)

                    empirical[rich] = _maximize(observed, len(rich))
            active = cols[informative[cols]]
            default = np.median(plugin[active]) if len(active) else 0.
            mu[g] = _stratum_optimum(parts, support[g], beta, default)
            if stratum_prior:
                pooled.setdefault(strata.categories[g], []).extend(parts)
            rich = cols[positives[cols] >= min_variance_count]
            if len(rich) > 1:
                variance[g] = max(np.var(empirical[rich], ddof=1), 1e-6)
        # Pool the score boundaries, not the optima: F-beta is nonlinear.
        for category, parts in pooled.items():
            groups = strata.categories == category
            if groups.sum() == 1:
                continue
            active = informative & groups[strata.index]
            default = np.median(plugin[active]) if active.any() else 0.
            counts = support[groups]
            center = _stratum_optimum(parts, counts.sum(), beta, default)
            mu[groups] = (counts * mu[groups] + stratum_prior * center) / (counts + stratum_prior)

        for g, cols in strata.groups():
            active = cols[informative[cols]]
            plugin[cols[~informative[cols]]] = mu[g]
            prior[cols] = mu[g]
            prior[active] = .35 * plugin[active] + .65 * mu[g]
            tau[cols] = prior[cols]
            seen = cols[(positives[cols] > 0) & (positives[cols] >= min_tag_positives)]
            for start in range(0, len(seen), chunk):
                ix = seen[start:start + chunk]
                raw, target = z[:, ix].astype(float), y[:, ix]

                def posterior(t):
                    s = expit((raw - t) / bandwidth)
                    f = pu_fbeta(s.sum(0), (s * target).sum(0), positives[ix], c[ix], beta)
                    return positives[ix] * f - .5 * kappa_0 / variance[g] * (t - prior[ix])**2

                tau[ix] = _maximize(posterior, len(ix), prior[ix])
        return cls(strata, profile, tau, mu, variance, plugin, prior, c)

    def save(self, path):
        save_artifact(path, "thresholds", self.strata, tau=self.tau, profile=self.profile,
                      mu=self.mu, variance=self.variance, prior=self.prior, plugin=self.plugin,
                      c_hat=self.c_hat)

    @classmethod
    def load(cls, path) -> Thresholds:
        strata, arrays = load_artifact(path, "thresholds")
        arrays["profile"] = str(arrays["profile"])
        return cls(strata, **arrays)
