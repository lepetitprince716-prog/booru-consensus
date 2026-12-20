"""Correlated stratum pool plus artist-cross-fitted, nonnegative specialists.

A tag's effective coefficients are a = scale * w with w on the active
simplex. Freeze the stratum's variance gain gamma (from R). This makes
the specialist objective convex even when models are perfectly correlated.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .calibration import Strata, load_artifact, save_artifact
from .fusion import FusionPooler, _correlation


def artist_folds(artist_cluster, n, folds=5):
    """GroupKFold's largest-first assignment without a runtime sklearn dependency."""
    groups = np.asarray(artist_cluster)
    if groups.shape != (n,) or any(g is None or str(g) in ("", "nan") for g in groups):
        raise ValueError("one artist cluster per image is required")
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if not 2 <= folds <= len(counts):
        raise ValueError("not enough distinct artist clusters for requested folds")
    loads = np.zeros(folds, int)
    owner = np.empty(len(counts), int)
    for i in np.argsort(-counts, kind="stable"):
        owner[i] = j = loads.argmin()
        loads[j] += counts[i]
    fold = owner[ids]
    return [(np.flatnonzero(fold != j), np.flatnonzero(fold == j)) for j in range(folds)]


def bce(z, y):
    return float(np.mean(np.logaddexp(0., z) - y * z, dtype=np.float64))


def micro_f1(z, y, tau):
    called = z >= tau
    return float(2 * (called * y).sum() / max(1, called.sum() + y.sum()))


def disagreement(logits, support):
    """[..., M, K] -> [..., K, 3]: std, range and vocabulary coverage."""
    mask = np.asarray(support, bool)
    count = mask.sum(0, dtype=np.float32)
    divisor = np.maximum(count, 1)
    z = np.asarray(logits)
    mean = np.where(mask, z, 0.).sum(-2) / divisor
    centered = np.where(mask, z - mean[..., None, :], 0.)
    var = np.einsum("...mk,...mk->...k", centered, centered) / divisor
    # The centered active interval contains zero, so the zero-filled gaps
    # cannot change its extrema, even for singleton and empty support.
    spread = centered.max(-2) - centered.min(-2)
    return np.stack([np.sqrt(var), spread,
                     np.broadcast_to(count / len(mask), mean.shape)], -1)


def _fit_base(z, y, mask, prior, strata):
    """Fit a FusionPooler with the normalized gradient used in the tournament.

    For h = Ew/s, s² = w'Rw, dh/dw = E/s - h Rw/s². Factoring 1/s
    out of *both* terms despite h already being normalized can stall SLSQP.
    """
    prior = np.asarray(prior, float)
    names, ids = np.unique(strata.categories, return_inverse=True)
    cats = ids[strata.index]
    corr = np.stack([_correlation(z, mask, prior, np.flatnonzero(cats == i))
                     for i in range(len(names))])
    m = len(mask)
    weights = np.full((m, len(ids)), 1. / m)
    multiple = mask.sum(0) > 1
    for g, cols in strata.groups():
        cols = cols[multiple[cols]]
        if not len(cols):
            continue
        active = mask[:, cols]
        matrix = corr[ids[g]]
        size = len(cols) * len(z)

        def objective(w):
            a = w[:, None] * active
            ra = matrix @ a
            variance = (a * ra).sum(0)
            singular = variance <= 1e-12 * a.sum(0)**2
            ra[:, singular] = a[:, singular].sum(0)
            variance[singular] = ra[0, singular]**2
            s = np.sqrt(variance)
            grad = w - 1. / m
            loss = .5 * (grad @ grad)
            step = max(1, 1_000_000 // (len(z) * m))
            for start in range(0, len(cols), step):
                block = slice(start, start + step)
                ix = cols[block]
                e = np.where(active[:, block], z[:, :, ix] - prior[ix], 0.)
                h = np.einsum("nmv,mv->nv", e, a[:, block]) / s[block]
                pred = h + prior[ix]
                err = expit(pred) - y[:, ix]
                loss += (np.logaddexp(0., pred) - pred * y[:, ix]).sum()
                grad += np.einsum("nv,nmv->m", err / s[block], e)
                grad -= (active[:, block] * ra[:, block] *
                         ((err * h).sum(0) / variance[block])).sum(1)
            return loss / size, grad / size

        fit = minimize(objective, weights[:, g], method="SLSQP", jac=True,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                    "jac": lambda w: np.ones_like(w)},
                       bounds=[(1e-6, 1.)] * m, options={"ftol": 1e-10, "maxiter": 300})
        if not fit.success:
            raise RuntimeError(f"stratum fit failed: {fit.message}")
        weights[:, g] = fit.x / fit.x.sum()
    pool = FusionPooler(mask, prior, weights[:, strata.index], corr, category_index=cats)
    pool.stratum_weights, pool.correlations, pool.categories = weights, corr, names
    return pool


def _design(z, pool, k, aspect, spread):
    support = pool.support[:, k]
    gamma = pool.gamma[k] if pool.use_correlation_gain else 1.
    x = z[:, support, k].astype(float)
    # At a=w_stratum, this dot product exactly represents the base logit.
    features = [gamma * x + (1 - gamma) * pool.prior[k], np.ones(len(x))]
    if spread:
        features.extend([x.std(1), np.ptp(x, axis=1), aspect])
    return np.column_stack(features)


def _solve(x, y, w, ridge):
    m = len(w)
    center = np.zeros(x.shape[1])
    center[:m] = w

    def objective(theta):
        z = x @ theta
        diff = theta - center
        scale_error = theta[:m].sum() - 1.
        penalty = diff @ diff + scale_error**2
        grad = x.T @ (expit(z) - y) + ridge * diff
        grad[:m] += ridge * scale_error
        return (np.logaddexp(0., z) - y * z).sum() + .5 * ridge * penalty, grad

    result = minimize(objective, center, jac=True, method="L-BFGS-B",
                      bounds=[(0., None)] * m + [(None, None)] * (len(center) - m))
    if not result.success:
        raise RuntimeError(f"specialist fit failed: {result.message}")
    return result.x


@dataclass
class HierarchicalTagFusion:
    base: FusionPooler
    strata: Strata
    active: np.ndarray
    weights: np.ndarray  # [V,M], on the simplex when supported
    scale: np.ndarray
    bias: np.ndarray
    spread: np.ndarray
    lambda_w: np.ndarray
    oof_gain: np.ndarray

    @classmethod
    def fit(cls, logits, labels, support_mask, prior_logits, strata, artist_cluster, *,
            folds=5, min_positives=10, lambda_grid=(1., 10., 100.), min_oof_gain=5e-4,
            log_aspect_ratio=None, use_spread=True, base=None, fold_inputs=None,
            spatial_inputs=None):
        """Fit on [N,M,V]. Never share a full-cal fitted prior with a validation fold.

        For stacked training, fold_inputs supplies (base_tr, raw_tr, base_va,
        raw_va) in artist_folds order. Both partitions use only that split's
        training artists for every upstream fit, including link selection.
        """
        z, y = np.asarray(logits), np.asarray(labels)
        mask = np.asarray(support_mask, bool)
        if z.shape != (len(y), *mask.shape) or y.shape != (len(z), mask.shape[1]):
            raise ValueError("expected aligned [N,M,V], [N,V], [M,V]")
        grid = np.asarray(lambda_grid, float)
        if (min_positives < 1 or min_oof_gain < 0 or not grid.size
                or not np.all(np.isfinite(grid) & (grid > 0))):
            raise ValueError("invalid specialist support, gain or ridge")
        splits = artist_folds(artist_cluster, len(y), folds)
        aspect = np.zeros(len(z)) if log_aspect_ratio is None else np.asarray(log_aspect_ratio)
        if aspect.shape != (len(z),) or not np.isfinite(aspect).all():
            raise ValueError("expected one log aspect ratio per image")
        if base is None:
            base = _fit_base(z, y, mask, prior_logits, strata)
        v = mask.shape[1]
        out = cls(base, strata, np.zeros(v, bool), base.weights.copy(), np.ones(v, "f"),
                  np.zeros(v, "f"), np.zeros((v, 3), "f"), np.zeros(v), np.zeros(v))
        cols = np.flatnonzero((y.sum(0) >= min_positives) & mask.any(0))
        out.oof_logits = np.empty_like(y, dtype="f")
        if spatial_inputs is not None:
            out.spatial_oof_logits = np.empty_like(y, dtype="f")
        loss = np.zeros((len(cols), len(grid)))
        trials = np.empty((len(grid), len(z), len(cols)), "f")
        if spatial_inputs is not None:
            spatial_trials = np.empty_like(trials)
        ref = np.zeros(len(cols))
        for j, (train, val) in enumerate(splits):
            if fold_inputs is None:
                raw_tr, raw_va = z[train], z[val]
                base_tr = base_va = _fit_base(raw_tr, y[train], mask, prior_logits, strata)
            else:
                base_tr, raw_tr, base_va, raw_va = fold_inputs[j]
            out.oof_logits[val] = base_va.fuse(raw_va)
            aspect_tr, aspect_va = aspect[train], aspect[val]
            if spatial_inputs is not None:
                spatial_va = spatial_inputs[val]
                out.spatial_oof_logits[val] = base_va.fuse(spatial_va)
            for i, k in enumerate(cols):
                target = y[:, k]
                w = base_tr.weights[k, mask[:, k]]
                x_va = _design(raw_va, base_va, k, aspect_va, use_spread)
                baseline = bce(x_va[:, :len(w)] @ base_va.weights[k, mask[:, k]], target[val]) * len(val)
                ref[i] += baseline
                if target[train].sum() < min_positives or target[train].all():
                    loss[i] += baseline
                    trials[:, val, i] = out.oof_logits[val, k]
                    if spatial_inputs is not None:
                        spatial_trials[:, val, i] = out.spatial_oof_logits[val, k]
                    continue
                x_tr = _design(raw_tr, base_tr, k, aspect_tr, use_spread)
                if spatial_inputs is not None:
                    held = _design(spatial_va, base_va, k, aspect_va, use_spread)
                for g, ridge in enumerate(grid):
                    theta = _solve(x_tr, target[train], w, ridge)
                    pred = x_va @ theta
                    loss[i, g] += bce(pred, target[val]) * len(val)
                    trials[g, val, i] = pred
                    if spatial_inputs is not None:
                        spatial_trials[g, val, i] = held @ theta
        for i, k in enumerate(cols):
            gains = (ref[i] - loss[i]) / len(z)
            best = gains.argmax()
            out.oof_gain[k] = gains[best]
            if gains[best] <= min_oof_gain:
                continue
            support = mask[:, k]
            w = base.weights[k, support]
            theta = _solve(_design(z, base, k, aspect, use_spread), y[:, k], w, grid[best])
            a = theta[:len(w)]
            out.active[k] = True
            out.oof_logits[:, k] = trials[best, :, i]
            if spatial_inputs is not None:
                out.spatial_oof_logits[:, k] = spatial_trials[best, :, i]
            out.lambda_w[k] = grid[best]
            out.scale[k] = a.sum()
            if a.sum() > 0:
                out.weights[k, support] = a / a.sum()
            out.bias[k] = theta[len(w)]
            if use_spread:
                out.spread[k] = theta[len(w) + 1:]
        return out

    @cached_property
    def _plan(self):
        # Fold accepted affine maps into the existing coefficient plane.
        # Leave every inactive row (including unsupported priors) bit-exact.
        b = self.base
        w = (b.gain_weights if b.use_correlation_gain else b.weights).copy(order="K")
        offset = (b._offset if b.use_correlation_gain else b._plain_offset).copy()
        ix = np.flatnonzero(self.active)
        gain = b.gamma[ix] if b.use_correlation_gain else np.ones(len(ix), "f")
        w[ix] = self.weights[ix] * (gain * self.scale[ix])[:, None]
        offset[ix] = (1 - gain) * b.prior[ix] * self.scale[ix] + self.bias[ix]
        ids = ix[self.spread[ix].any(1)]
        return w, offset, ids, np.ascontiguousarray(b.support[:, ids]), self.spread[ids]

    def fuse(self, logits, *, log_aspect_ratio=0.):
        w, offset, ids, support, spread = self._plan
        raw = self.base._aligned(logits)
        result = np.einsum("...mv,vm->...v", raw, w) + offset
        if len(ids):
            d = disagreement(np.ascontiguousarray(raw[..., ids]), support)
            d[..., 2] = np.asarray(log_aspect_ratio)[..., None]
            result[..., ids] += np.einsum("...kd,kd->...k", d, spread)
        return result

    predict = fuse

    def save(self, path):
        b = self.base
        save_artifact(path, "hierarchical_fusion", self.strata, support=b.support, prior=b.prior,
                      W=b.stratum_weights, R=b.correlations, gain=b.use_correlation_gain,
                      active=self.active, weights=self.weights, scale=self.scale, bias=self.bias,
                      spread=self.spread, lambda_w=self.lambda_w, oof_gain=self.oof_gain)

    @classmethod
    def load(cls, path):
        strata, a = load_artifact(path, "hierarchical_fusion")
        w, r = a.pop("W"), a.pop("R")
        cats, ids = np.unique(strata.categories, return_inverse=True)
        base = FusionPooler(a.pop("support"), a.pop("prior"), w[:, strata.index], r,
                            category_index=ids[strata.index], use_correlation_gain=bool(a.pop("gain")))
        base.stratum_weights, base.correlations, base.categories = w, r, cats
        return cls(base, strata, **a)
