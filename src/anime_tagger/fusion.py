"""Coverage-aware log-odds pooling. Logits are [..., models, tags]."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .calibration import Strata


def prior_log_odds(post_counts, total_posts):
    return logit((np.asarray(post_counts) + .5) / (total_posts + 1))


@dataclass(frozen=True)
class Disagreement:
    v_dis: np.ndarray
    max_p: np.ndarray
    min_p: np.ndarray
    n_support: np.ndarray

    def features(self, delta_camie=0.):
        return np.stack(np.broadcast_arrays(self.v_dis, self.max_p, self.min_p,
                                            self.n_support, delta_camie), axis=-1)


def _correlation(z, support, prior, cols):
    """Pairwise Pearson on overlapping evidence, not on zero-filled vocabularies."""
    m = len(support)
    corr = np.eye(m)
    for i in range(m):
        for j in range(i):
            shared = cols[support[i, cols] & support[j, cols]]
            # Parallel covariance accumulation avoids an N x M x V residual copy.
            count, mx, my, xx, yy, xy = 0, 0., 0., 0., 0., 0.
            for start in range(0, len(shared), 256):
                ix = shared[start:start + 256]
                x = z[:, i, ix].astype(float) - prior[ix]
                y = z[:, j, ix].astype(float) - prior[ix]
                nx, ny = x.mean(), y.mean()
                dx, dy = nx - mx, ny - my
                x -= nx
                y -= ny
                frac = x.size / (count + x.size)
                xx += np.sum(x * x) + count * frac * dx**2
                yy += np.sum(y * y) + count * frac * dy**2
                xy += np.sum(x * y) + count * frac * dx * dy
                mx, my, count = mx + frac * dx, my + frac * dy, count + x.size
            if xx * yy > 0:
                r = np.clip(xy / np.sqrt(xx * yy), -1., 1.)
            else:
                r = float(count > 0 and xx == yy and mx == my)
            corr[i, j] = corr[j, i] = r
    return corr


def _simplex_objective(z, labels, support, prior, cols, corr, c_hat, ridge):
    # Split by support pattern. Singletons have no gradient w.r.t. reliability.
    patterns, indices = np.unique(support[:, cols].T, axis=0, return_inverse=True)
    groups = []
    for k, pattern in enumerate(patterns):
        active = np.flatnonzero(pattern)
        if len(active) < 2:
            continue
        ix = cols[indices == k]
        R = np.ones((len(active), len(active))) if corr is None else corr[np.ix_(active, active)]
        groups.append((active, ix, R))

    def objective(w):
        loss = .5 * ridge * np.sum((w - uniform)**2)
        grad = ridge * (w - uniform)
        for active, tags, R in groups:
            a = w[active]
            # gamma * normalized weight = a / sqrt(a'Ra).
            ra = R @ a
            if a @ ra <= 1e-12 * a.sum()**2:
                # Same fallback as inference for a singular anti-correlation.
                ra = np.full_like(a, a.sum())
            norm = np.sqrt(a @ ra)
            chunk = max(1, 1_000_000 // (len(z) * len(active)))
            for start in range(0, len(tags), chunk):
                ix = tags[start:start + chunk]
                evidence = z[:, active[:, None], ix] - prior[ix]
                pooled = np.einsum("nmv,m->nv", evidence, a) / norm
                prediction = prior[ix] + pooled
                # PU inverse-propensity correction of the positive linear BCE term.
                target = labels[:, ix] / c_hat[ix]
                loss += (np.logaddexp(0, prediction) - target * prediction).sum()
                error = expit(prediction) - target
                grad[active] += (np.einsum("nv,nmv->m", error, evidence)
                                 - ra * (error * pooled).sum() / norm) / norm
        return loss / samples, grad / samples

    uniform = 1. / len(support)
    samples = len(z) * sum(len(tags) for _, tags, _ in groups)
    return objective if samples else None


def _simplex_weights(z, labels, support, prior, cols, corr, c_hat, ridge):
    objective = _simplex_objective(z, labels, support, prior, cols, corr, c_hat, ridge)
    m = len(support)
    uniform = np.full(m, 1. / m)
    if objective is None:
        return uniform
    result = minimize(objective, uniform, method="SLSQP", jac=True, bounds=[(1e-6, 1.)] * m,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                   "jac": lambda w: np.ones_like(w)}, options={"ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"fusion fit failed: {result.message}")
    return result.x / result.x.sum()


class FusionPooler:
    """Compile once per active model set. Unsupported tags retain only the prior.

    support_mask is [M,V]; weights can be [M] or [M,V]. correlation is [M,M]
    or [C,M,M] with category_index[V]. Omit it for conservative gamma=1.
    """

    def __init__(self, support_mask, prior_logits, weights=None, correlation=None, *,
                 category_index=None, use_correlation_gain: bool = True):
        support = np.asarray(support_mask, bool)
        m, v = support.shape
        prior = np.asarray(prior_logits, np.float32)
        if not m or prior.shape != (v,) or not np.isfinite(prior).all():
            raise ValueError("expected one finite prior logit per tag and at least one model")
        w = np.ones((m, 1)) if weights is None else np.asarray(weights, float)
        if w.ndim == 1:
            w = w[:, None]
        if w.shape not in ((m, v), (m, 1)) or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("expected nonnegative [M] or [M,V] weights")
        active = np.where(support, w, 0.)
        total = active.sum(0)
        # If a stratum assigned all mass to unavailable models, use uniform
        # weights within the available subset (in particular, exact singletons).
        active[:, total == 0] = support[:, total == 0]
        active /= np.where(total > 0, total, np.maximum(1, support.sum(0)))
        self.n_support = support.sum(0, dtype=np.int32)
        self.gamma = np.ones(v, dtype=np.float32)
        if correlation is not None:
            R = np.asarray(correlation, float)
            if R.ndim == 2:
                R = R[None]
            if R.shape[1:] != (m, m) or not np.isfinite(R).all():
                raise ValueError("expected finite [C,M,M] correlations")
            ids = np.zeros(v, int) if category_index is None else np.asarray(category_index)
            if ids.shape != (v,) or (ids < 0).any() or (ids >= len(R)).any():
                raise ValueError("invalid category index")
            for c in np.unique(ids):
                ix = (ids == c) & (self.n_support > 1)
                a = active[:, ix]
                variance = np.einsum("mv,mk,kv->v", a, R[c], a)
                # Singular anti-correlations have no finite variance-matching gain.
                valid = variance > 1e-12
                self.gamma[ix] = 1 / np.sqrt(np.where(valid, variance, 1.))
        self.support = support
        # One branch-free mask for the runtime's aligned float32 buffers. A
        # multiply by zero would keep NaN payloads in missing vocabulary cells.
        self._bits = np.where(support, np.uint32(0xffffffff), np.uint32(0))
        self._missing = np.where(support, np.float32(0), np.float32(np.inf))
        self.prior = prior
        self.weights = np.ascontiguousarray(active, np.float32).T  # [V,M]
        self.gain_weights = self.weights * self.gamma[:, None]
        self.use_correlation_gain = use_correlation_gain
        self._offset = (1 - self.gamma) * prior
        self._offset[self.n_support == 0] = prior[self.n_support == 0]
        self._plain_offset = np.where(self.n_support == 0, prior, 0.)

    @classmethod
    def fit(cls, logits, labels, support_mask, prior_logits, strata: Strata, *,
            c_hat=1., ridge=1., use_correlation_gain=True) -> FusionPooler:
        """Estimate R by category and simplex weights by stratum on OOF logits."""
        z, y = np.asarray(logits), np.asarray(labels)
        mask, prior = np.asarray(support_mask, bool), np.asarray(prior_logits, float)
        if (z.ndim != 3 or not len(z) or z.shape[1:] != mask.shape
                or y.shape != (len(z), len(prior)) or strata.index.shape != prior.shape):
            raise ValueError("expected [N,M,V] predictions and [N,V] labels")
        c = np.broadcast_to(np.asarray(c_hat, float), prior.shape)
        if not ((c > 0) & (c <= 1)).all():
            raise ValueError("invalid labeling propensity")
        categories, ids = np.unique(strata.categories, return_inverse=True)
        cat = ids[strata.index]
        R = np.stack([_correlation(z, mask, prior, np.flatnonzero(cat == k))
                      for k in range(len(categories))])
        W = np.empty((len(mask), len(ids)))
        for g, cols in strata.groups():
            W[:, g] = _simplex_weights(z, y, mask, prior, cols,
                                       R[ids[g]] if use_correlation_gain else None, c, ridge)
        pool = cls(mask, prior, W[:, strata.index], R, category_index=cat,
                   use_correlation_gain=use_correlation_gain)
        pool.stratum_weights, pool.correlations, pool.categories = W, R, categories
        return pool

    def _aligned(self, logits):
        z = np.asarray(logits)
        if z.shape[-2:] != self.support.shape:
            raise ValueError("expected [...,M,V] logits")
        if z.dtype == np.float32:
            return (z.view(np.uint32) & self._bits).view(np.float32)
        return np.where(self.support, z, 0.)

    def fuse(self, logits, *, use_correlation_gain: bool | None = None):
        z = self._aligned(logits)
        gain = self.use_correlation_gain if use_correlation_gain is None else use_correlation_gain
        w = self.gain_weights if gain else self.weights
        return np.einsum("...mv,vm->...v", z, w) + (self._offset if gain else self._plain_offset)

    def telemetry(self, logits, *, tag_ids=None) -> Disagreement:
        """Compute all columns during training, or just the fitted head's K at runtime."""
        if tag_ids is None:
            z = self._aligned(logits)
            weights, missing, support = self.weights, self._missing, self.n_support
        else:
            values = np.asarray(logits)[..., tag_ids]
            z = np.where(self.support[:, tag_ids], values, 0.)
            weights = self.weights[tag_ids]
            missing, support = self._missing[:, tag_ids], self.n_support[tag_ids]
        mean = np.einsum("...mv,vm->...v", z, weights)
        high = (z - missing).max(axis=-2)
        low = (z + missing).min(axis=-2)
        z -= mean[..., None, :]
        var = np.einsum("...mv,...mv,vm->...v", z, z, weights)
        return Disagreement(var, expit(high), np.where(support, expit(low), 0.),
                            np.broadcast_to(support, mean.shape))
