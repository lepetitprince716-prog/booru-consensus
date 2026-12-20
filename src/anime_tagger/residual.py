"""Frozen-embedding corrections. Select and fit with OOF outputs, never test rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit


@dataclass(frozen=True)
class PCAWhitening:
    center: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, embeddings, rank=32) -> PCAWhitening:
        x = np.asarray(embeddings, float)
        if x.ndim != 2 or len(x) < 2 or rank < 1:
            raise ValueError("expected at least two embeddings and positive rank")
        center = x.mean(0)
        _, s, vt = np.linalg.svd(x - center, full_matrices=False)
        # Never invert null directions (including duplicate frozen encoders).
        k = min(rank, np.count_nonzero(s > s[0] * max(x.shape) * np.finfo(float).eps))
        return cls(center, vt[:k].T * (np.sqrt(len(x) - 1) / s[:k]))

    def transform(self, embeddings):
        return (np.asarray(embeddings) - self.center) @ self.projection


def select_error_tags(oof_logits, labels, *, thresholds=0., top_k=512, min_positives=100,
                      fn_cost=1., fp_cost=1., importance=1., support_quality=1.):
    """Rank by weighted FN/FP per held-out image; exclude labels with no errors."""
    pred = np.asarray(oof_logits) >= thresholds
    truth = np.asarray(labels, bool)
    if pred.ndim != 2 or pred.shape != truth.shape or not len(pred) or top_k < 0:
        raise ValueError("expected aligned [N,V] scores and labels, nonnegative top_k")
    cost = fn_cost * (~pred & truth).sum(0) + fp_cost * (pred & ~truth).sum(0)
    score = cost / len(pred) * importance * support_quality
    candidates = np.flatnonzero((truth.sum(0) >= min_positives) & (score > 0))
    return candidates[np.argsort(-score[candidates], kind="stable")[:top_k]]


def newton_ridge(features, logits, labels, ridge=1.):
    """Exactly one Newton step, starting at zero with fixed base logit offset."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    return _ridge_path(np.asarray(features, float), logits, labels, [ridge])[:, 0]


def _ridge_path(h, logits, labels, grid):
    """Share the gradient and curvature across candidate penalties."""
    if not h.shape[1]:
        return np.empty((0, len(grid)))
    p = expit(np.asarray(logits, float))
    gram = h.T @ ((p * (1 - p))[:, None] * h)
    rhs = h.T @ (np.asarray(labels) - p)
    eye = np.eye(len(gram))
    return np.column_stack([cho_solve(cho_factor(gram + ridge * eye), rhs) for ridge in grid])


def _standardize(d, train):
    sample = d[train]
    mean, std = sample.mean(0), sample.std(0)
    # Constant features (notably n_support) contribute no residual.
    std[std < 1e-8] = 1.
    return (d - mean) / std, mean, std


def _bounded(delta, limit):
    return delta if limit is None else limit * np.tanh(delta / limit)


def _ridge_cv(embeddings, z, y, d, rank, grid, standardize, max_delta):
    """Return each tag's best penalty and mean held-out BCE reduction."""
    n, k = z.shape
    if n < 3:
        # No split can train a whitening transform and also hold out a row.
        return np.full(k, grid.max()), np.zeros(k)
    folds = np.random.default_rng(0).permutation(n) % 3
    gain = np.zeros((k, len(grid)))
    for fold in range(3):
        train, val = folds != fold, folds == fold
        h = PCAWhitening.fit(embeddings[train], rank).transform(embeddings)
        features = _standardize(d, train)[0] if d is not None and standardize else d
        for j in range(k):
            design = h if features is None else np.column_stack((h, features[:, j]))
            steps = _ridge_path(design[train], z[train, j], y[train, j], grid)
            delta = _bounded(design[val] @ steps, max_delta)
            base = z[val, j, None]
            gain[j] += (np.logaddexp(0., base) - np.logaddexp(0., base + delta)
                        + y[val, j, None] * delta).sum(0)
    return grid[gain.argmax(1)], gain.max(1) / n


@dataclass(frozen=True)
class ResidualCorrector:
    """A sparse head. d[..., t, :] = (v_dis, max_p, min_p, n_support, delta_camie)."""

    whitening: PCAWhitening
    tag_ids: np.ndarray
    v: np.ndarray
    b: np.ndarray
    d_mean: np.ndarray | None = None
    d_std: np.ndarray | None = None
    max_delta: float | None = None

    @classmethod
    def fit(cls, embeddings, oof_logits, labels, *, disagreement=None, rank=32,
            ridge: float | str = "auto", use_disagreement=True,
            standardize_disagreement=False, max_delta: float | None = None,
            oof_gate: bool | None = None, ridge_grid=(25., 100., 400., 1600., 6400.),
            **selection) -> ResidualCorrector:
        """Auto ridge uses three inner folds and gates non-improving tags.

        Numeric ridge defaults to the original ungated step. Standardization
        and a tanh bound (e.g. max_delta=1.5) require retaining the full head;
        the legacy four-array constructor is unstandardized and linear.
        """
        z, y = np.asarray(oof_logits), np.asarray(labels)
        ids = select_error_tags(z, y, **selection)
        grid = np.asarray(ridge_grid if ridge == "auto" else [ridge], float)
        if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid > 0)):
            raise ValueError("expected positive finite ridge penalties")
        if max_delta is not None and (not np.isfinite(max_delta) or max_delta <= 0):
            raise ValueError("max_delta must be positive and finite")
        if oof_gate is None:
            oof_gate = ridge == "auto"
        embeddings = np.asarray(embeddings)
        if len(embeddings) != len(z):
            raise ValueError("embeddings must match OOF rows")
        pca = PCAWhitening.fit(embeddings, rank)
        h = pca.transform(embeddings)
        d = None if disagreement is None or not use_disagreement else np.asarray(disagreement)
        if d is not None and d.shape != (*z.shape, 5):
            raise ValueError("expected disagreement features [N,V,5]")
        z, y = z[:, ids].astype(float), y[:, ids]
        if d is not None:
            d = d[:, ids].astype(float, copy=False)
        penalties = np.full(len(ids), grid[0])
        keep = np.ones(len(ids), bool)
        if len(ids) and (ridge == "auto" or oof_gate):
            penalties, gain = _ridge_cv(embeddings, z, y, d, rank, grid,
                                        standardize_disagreement, max_delta)
            if oof_gate:
                keep = gain > 1e-4
        mean = std = None
        if d is not None and standardize_disagreement:
            d, mean, std = _standardize(d, slice(None))
        width = h.shape[1]
        v = np.zeros((width, len(ids)))
        b = np.zeros((len(ids), 5 if d is not None else 0))
        for j in np.flatnonzero(keep):
            design = h if d is None else np.column_stack((h, d[:, j]))
            step = newton_ridge(design, z[:, j], y[:, j], penalties[j])
            v[:, j], b[j] = step[:width], step[width:]
        return cls(pca, ids, v, b, mean, std, max_delta)

    def correct(self, base_logits, embeddings, *, disagreement=None, selected_disagreement=None,
                enabled=True, use_embedding=True, use_disagreement=True):
        """Use full training features or compact runtime features in tag_ids order."""
        z = np.asarray(base_logits)
        if not enabled or not len(self.tag_ids):
            return z
        out = z.astype(np.result_type(z, np.float32), copy=True)
        delta = self.whitening.transform(embeddings) @ self.v if use_embedding else 0.
        if use_disagreement and self.b.shape[1]:
            if selected_disagreement is not None:
                selected = np.asarray(selected_disagreement)
                if selected.shape != (*z.shape[:-1], len(self.tag_ids), 5):
                    raise ValueError("expected compact disagreement in fitted tag order")
            elif np.shape(disagreement) == (*z.shape, 5):
                selected = np.asarray(disagreement)[..., self.tag_ids, :]
            else:
                raise ValueError("head was fitted with disagreement features")
            if self.d_mean is not None:
                selected = (selected - self.d_mean) / self.d_std
            delta = delta + np.einsum("...kf,kf->...k", selected, self.b)
        out[..., self.tag_ids] += _bounded(delta, self.max_delta)
        return out


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _centers(samples, count):
    """Deterministic farthest-first spherical k-means, one tag at a time."""
    x = _unit(np.asarray(samples, np.float32))
    if x.ndim != 2 or not len(x):
        raise ValueError("expected a nonempty reference matrix per tag")
    centers = [x[0]]
    best = x @ centers[0]
    for _ in range(1, min(count, len(x))):
        farthest = int(best.argmin())
        if best[farthest] >= 1 - 1e-6:
            break
        centers.append(x[farthest])
        best = np.maximum(best, x @ centers[-1])
    c = np.stack(centers)
    for _ in range(20):
        assigned = np.argmax(x @ c.T, axis=1)
        sums = np.zeros_like(c)
        np.add.at(sums, assigned, x)
        new = np.where(np.linalg.norm(sums, axis=1, keepdims=True) > 0, _unit(sums), c)
        if np.allclose(c, new):
            break
        c = new
    return c


def _neighborhood(similarities, k):
    return np.partition(similarities, -k, axis=-1)[..., -k:].mean(-1)


@dataclass(frozen=True)
class CSLSScorer:
    """Open-set cosine scores, grouped by tag. The prototype itself is not a neighbor."""

    tags: tuple[str, ...]
    centers: np.ndarray
    offsets: np.ndarray
    density: np.ndarray
    k: int

    @classmethod
    def fit(cls, references, *, prototypes=4, k=16) -> CSLSScorer:
        if not references or prototypes < 1 or k < 1:
            raise ValueError("expected references and positive neighborhood sizes")
        groups = [_centers(samples, prototypes) for samples in references.values()]
        centers = np.concatenate(groups)
        offsets = np.cumsum([0] + [len(c) for c in groups[:-1]])
        n = len(centers)
        density = np.zeros(n, np.float32)
        # Streaming exact top-k; avoid materializing the full bank x bank matrix.
        if n > 1:
            step = max(1, 4_000_000 // n)
            for i in range(0, n, step):
                sim = centers[i:i + step] @ centers.T
                np.fill_diagonal(sim[:, i:], -np.inf)
                density[i:i + step] = _neighborhood(sim, min(k, n - 1))
        return cls(tuple(references), centers, offsets, density, min(k, n))

    def score(self, embeddings, *, use_csls=True):
        sim = _unit(np.asarray(embeddings, np.float32)) @ self.centers.T
        if use_csls:
            local = _neighborhood(sim, self.k)
            sim -= .5 * self.density
            sim -= .5 * local[..., None]
        return np.maximum.reduceat(sim, self.offsets, axis=-1)

    def correction(self, embeddings, *, threshold, scale=1.):
        return scale * np.maximum(0., self.score(embeddings) - threshold)
