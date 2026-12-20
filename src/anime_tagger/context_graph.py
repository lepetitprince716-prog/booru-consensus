"""Sparse context correction of fused log-odds, before thresholding and closure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from .decoder import ontology_index


def _matrix(graph, key, keep):
    parts = tuple(graph[f"{key}_{part}"] for part in ("data", "indices", "indptr"))
    w = sparse.csr_matrix(parts, shape=(len(keep), len(keep)), dtype=float)
    w.check_format(full_check=True)
    if not np.isfinite(w.data).all() or (w.data < 0).any() or w.diagonal().any():
        raise ValueError("expected finite nonnegative context weights without self-loops")
    # Missing neighbors supply zero surprise, not a negative vote or extra
    # weight for the remaining neighbors.
    return w[keep][:, keep]


def _objective(theta, z, y, pos, neg, group, l2):
    """Mean per-image joint BCE, with gates centered at zero and scales at one."""
    k = (len(theta) - 2) // 2
    bp, bn = theta[:k][group], theta[k:2*k][group]
    mp, mn = np.tanh(theta[-2] * pos), np.tanh(theta[-1] * neg)
    logits = z + bp * mp - bn * mn
    loss = (np.logaddexp(0., logits) - y * logits).sum() / len(z)
    err = (expit(logits) - y) / len(z)
    grad = np.empty_like(theta)
    grad[:k] = np.bincount(group, weights=(err * mp).sum(0), minlength=k)
    grad[k:2*k] = -np.bincount(group, weights=(err * mn).sum(0), minlength=k)
    grad[-2] = (err * pos * (1 - mp**2)).sum(0) @ bp
    grad[-1] = -(err * neg * (1 - mn**2)).sum(0) @ bn
    deviation = theta.copy()
    deviation[-2:] -= 1.
    return loss + .5 * l2 * (deviation @ deviation), grad + l2 * deviation


class ContextualRefiner:
    """Compile an open context NPZ (or array mapping) to ensemble column order.

    Without canonical_tags, inputs use graph order. Gates are scalars or
    vectors in sorted matched category order (groups). Unmapped logits pass
    through unchanged; only the compact graph participates in sparse products.
    """

    def __init__(self, graph, categories=None, *, canonical_tags=None, beta_pos=0.,
                 beta_neg=0., scale_pos=1., scale_neg=1.):
        tags, cats = np.asarray(graph["tags"], str), np.asarray(graph["categories"], str)
        if canonical_tags is None:
            canonical_tags = tags
        self.canonical_tags = tuple(canonical_tags)
        if categories is None:
            lookup = dict(zip(tags, cats, strict=True))
            categories = [lookup.get(t, "") for t in self.canonical_tags]
        self.vocab_categories = tuple(categories)
        if len(set(self.canonical_tags)) != len(self.canonical_tags):
            raise ValueError("duplicate canonical tags")
        ids = ontology_index(dict(tags=tags, categories=cats), self.canonical_tags,
                             self.vocab_categories)
        keep = ids >= 0
        self.columns = ids[keep]
        self.tags, self.categories = tags[keep], cats[keep]
        self.prior = np.asarray(graph["prior"], float)[keep]
        if self.prior.ndim != 1 or not np.all((self.prior >= 0) & (self.prior <= 1)):
            raise ValueError("invalid context prior")
        self.pos, self.neg = (_matrix(graph, key, keep) for key in ("pos", "neg"))
        self.groups, self.index = np.unique(self.categories, return_inverse=True)
        self.beta_pos = np.broadcast_to(np.asarray(beta_pos, float), self.groups.shape).copy()
        self.beta_neg = np.broadcast_to(np.asarray(beta_neg, float), self.groups.shape).copy()
        self.scale_pos, self.scale_neg = float(scale_pos), float(scale_neg)
        params = np.r_[self.beta_pos, self.beta_neg, self.scale_pos, self.scale_neg]
        if not np.isfinite(params).all() or (params < 0).any():
            raise ValueError("expected finite nonnegative gates and scales")

    def _messages(self, z):
        u = expit(z) - self.prior
        return (self.pos @ u.T).T, (self.neg @ np.maximum(u, 0.).T).T

    def transform(self, logits, *, steps=1):
        """One update or a half-damped second update anchored to the input."""
        z = np.asarray(logits)
        if z.ndim not in (1, 2) or z.shape[-1] != len(self.canonical_tags):
            raise ValueError("expected [V] or [N,V] logits in canonical order")
        if steps not in (1, 2) or not np.isfinite(z).all():
            raise ValueError("expected finite logits and one or two context steps")
        if not (self.beta_pos.any() or self.beta_neg.any()):
            return z
        bp, bn = self.beta_pos[self.index], self.beta_neg[self.index]

        def delta(current):
            pos, neg = self._messages(current)
            return bp * np.tanh(self.scale_pos * pos) - bn * np.tanh(self.scale_neg * neg)

        base = z[..., self.columns].astype(float, copy=False)
        update = delta(base)
        if steps == 2:
            update = .5 * (update + delta(base + update))
        out = z.astype(np.result_type(z, np.float32), copy=True)
        refined = (base + update).astype(out.dtype, copy=False)
        # A saturated step can round just outside its budget (e.g. 30 + 0.1).
        over = np.abs(refined - base) > bp + bn
        np.nextafter(refined, base, out=refined, where=over, dtype=out.dtype)
        out[..., self.columns] = refined
        return out

    @classmethod
    def fit(cls, oof_logits, truth, graph, categories, *, l2=1e-3, canonical_tags=None):
        """Fit one-step gates on held-out calibration predictions only.

        The caller supplies strictly out-of-fold logits and matching labels,
        never training predictions, risk-control rows or test rows. Select
        ridge on three inner image folds, requiring lower BCE than both
        identity and zero log-odds. Below six images, fit directly with l2.
        """
        model = cls(graph, categories, canonical_tags=canonical_tags)
        z, y = np.asarray(oof_logits), np.asarray(truth)
        if (z.ndim != 2 or not len(z) or z.shape != y.shape
                or z.shape[1] != len(model.canonical_tags)):
            raise ValueError("expected aligned nonempty [N,V] OOF logits and labels")
        z = z[:, model.columns].astype(float, copy=False)
        y = y[:, model.columns].astype(float, copy=False)
        if (not np.isfinite(z).all() or not np.all((y >= 0) & (y <= 1))
                or not np.isfinite(l2) or l2 < 0):
            raise ValueError("invalid OOF logits, labels or ridge")
        if not (model.pos.nnz or model.neg.nnz):
            return model
        # Share gates on small folds. Sparse products do not depend on theta.
        k = len(model.groups) if len(z) >= 64 else 1
        group = model.index if k > 1 else np.zeros_like(model.index)
        pos, neg = model._messages(z)
        initial = np.r_[np.zeros(2*k), 1., 1.]

        def solve(data, ridge):
            result = minimize(_objective, initial, args=(*data, group, ridge),
                              jac=True, method="L-BFGS-B", bounds=[(0., None)] * len(initial),
                              options={"ftol": 1e-11, "gtol": 1e-8})
            if not result.success:
                raise RuntimeError(f"context fit failed: {result.message}")
            return result.x

        data = z, y, pos, neg
        if len(z) >= 6:
            l2_grid = (1e-4, 1e-3, 1e-2)
            folds = np.random.default_rng(0).permutation(len(z)) % 3
            losses = np.zeros(len(l2_grid))
            for fold in range(3):
                train = tuple(x[folds != fold] for x in data)
                val, target, plus, minus = (x[folds == fold] for x in data)
                for j, ridge in enumerate(l2_grid):
                    theta = solve(train, ridge)
                    pred = (val + theta[:k][group] * np.tanh(theta[-2] * plus)
                            - theta[k:2*k][group] * np.tanh(theta[-1] * minus))
                    losses[j] += (np.logaddexp(0., pred) - target * pred).sum()
            # Each held-out cell counts once; the ridge penalty is training-only.
            identity_bce = (np.logaddexp(0., z) - y * z).mean()
            # On independent noise a chance gain can beat the original
            # logits while still losing to zero log-odds (BCE = log 2).
            baseline = min(identity_bce, np.log(2.))
            best = losses.argmin()
            if losses[best] / z.size >= baseline - 1e-6:
                return model
            l2 = l2_grid[best]
        theta = solve(data, l2)
        bp, bn = theta[:k], theta[k:2*k]
        sp, sn = theta[-2:]
        model.beta_pos[:] = bp
        model.beta_neg[:] = bn
        model.scale_pos = sp if bp.any() else 1.
        model.scale_neg = sn if bn.any() else 1.
        return model

    def save(self, path):
        """Store the induced graph and gates together, without a graph dependency."""
        path = Path(path)
        arrays = dict(tags=self.tags, categories=self.categories, prior=self.prior,
                      canonical_tags=self.canonical_tags, vocab_categories=self.vocab_categories,
                      beta_pos=self.beta_pos, beta_neg=self.beta_neg,
                      scale_pos=self.scale_pos, scale_neg=self.scale_neg)
        for key, matrix in (("pos", self.pos), ("neg", self.neg)):
            for part in ("data", "indices", "indptr"):
                arrays[f"{key}_{part}"] = getattr(matrix, part)
        with path.with_suffix(".npz").open("wb") as f:
            np.savez_compressed(f, **arrays)
        meta = dict(kind="context_graph", version=1, groups=self.groups.tolist(),
                    vocab_size=len(self.canonical_tags), graph_size=len(self.columns))
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (meta["kind"], meta["version"]) != ("context_graph", 1):
            raise ValueError("incompatible context artifact")
        with path.with_suffix(".npz").open("rb") as f, np.load(f, allow_pickle=False) as data:
            return cls(data, data["vocab_categories"], canonical_tags=data["canonical_tags"],
                       beta_pos=data["beta_pos"], beta_neg=data["beta_neg"],
                       scale_pos=data["scale_pos"], scale_neg=data["scale_neg"])
