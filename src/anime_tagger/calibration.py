"""Post-hoc log-odds calibration. Fit one artifact per model, in native tag order.

All fits consume held-out predictions, never the test fold. Rows are images,
columns are tags. Missing annotations can be excluded with an observation mask.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def debias_asl_logits(logits, gamma_pos=0.0, gamma_neg=2.0, clip_m=0.0):
    """Invert the ASL stationary condition, returning float32 posterior log-odds.

    Factor A = q**gamma_pos / p * (1 + gamma_pos * (-p log p / q)),
    with q = 1 - p. B is the same function with p replaced by 1 - p_m.
    log(B) - log(A) avoids constructing either derivative or a saturated posterior.
    """
    if not (np.isfinite([gamma_pos, gamma_neg, clip_m]).all() and
            gamma_pos >= 0 and gamma_neg >= 0 and 0 <= clip_m < 1):
        raise ValueError("expected finite nonnegative gammas and 0 <= clip_m < 1")
    limit = float(np.finfo(np.float32).max)
    z = np.clip(np.asarray(logits, dtype=np.float64), -limit, limit)
    if np.isnan(z).any():
        raise ValueError("ASL logits contain NaN")
    if not (gamma_pos or gamma_neg or clip_m):
        return z.astype(np.float32)

    def log_slope(log_x, log_complement, gamma):
        if gamma == 0:
            return -log_x
        # -x log(x)/(1-x) tends to 1 at x=1, even when log(x) rounds to -0.
        ratio = np.divide(np.exp(log_x) * log_x, np.expm1(log_x),
                          out=np.ones_like(log_x), where=log_x != 0)
        return gamma * log_complement - log_x + np.log1p(gamma * ratio)

    log_p = -np.logaddexp(0., -z)
    log_q = -np.logaddexp(0., z)
    shifted = expit(z) - clip_m
    floor = 1e-7
    log_pm = np.log(np.maximum(shifted, floor))
    # Preserve the upper tail even for z so large that sigmoid(z) == 1.
    log_qm = np.logaddexp(log_q, np.log(clip_m)) if clip_m else log_q
    log_qm = np.where(shifted < floor, np.log1p(-floor), log_qm)
    result = log_slope(log_qm, log_pm, gamma_neg) - log_slope(log_p, log_q, gamma_pos)
    if clip_m:
        # The negative loss is flat here: stationary posterior zero.
        result = np.where(z <= logit(clip_m), -limit, result)
    return np.clip(result, -limit, limit).astype(np.float32)


@dataclass(frozen=True)
class Strata:
    """Dense tag -> stratum index; (category, tier) is unique per stratum."""

    index: np.ndarray
    categories: np.ndarray
    tiers: np.ndarray

    @classmethod
    def from_counts(cls, categories, frequencies) -> Strata:
        names = np.asarray(categories, dtype=str)
        counts = np.asarray(frequencies)
        if names.ndim != 1 or counts.shape != names.shape or not names.size:
            raise ValueError("expected nonempty parallel category and frequency vectors")
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("invalid post frequencies")
        bins = (100, 1000, 10000, 100000, 1000000)
        stride = len(bins) + 1
        tier = np.searchsorted(bins, counts, side="right")
        unique, cat = np.unique(names, return_inverse=True)
        keys, index = np.unique(stride * cat + tier, return_inverse=True)
        return cls(index.astype(np.int32), unique[keys // stride], keys % stride + 1)

    def groups(self):
        for g in range(len(self.tiers)):
            yield g, np.flatnonzero(self.index == g)


def save_artifact(path, kind, strata, **arrays):
    """Pair a portable numeric archive with a human-readable stratum manifest."""
    path = Path(path)
    manifest = dict(kind=kind, version=1, categories=strata.categories.tolist(),
                    tiers=strata.tiers.tolist())
    with path.with_suffix(".npz").open("wb") as f:
        np.savez_compressed(f, index=strata.index, **arrays)
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_artifact(path, kind):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (meta["kind"], meta["version"]) != (kind, 1):
        raise ValueError("incompatible calibration artifact")
    with path.with_suffix(".npz").open("rb") as f, np.load(f, allow_pickle=False) as data:
        arrays = dict(data)
    strata = Strata(arrays.pop("index"), np.array(meta["categories"]), np.array(meta["tiers"]))
    return strata, arrays


def _negative_counts(z, refined, cols):
    """Exact multiplicities for negatives with no trainable tag offset."""
    raw = z[:, cols]
    if refined is None:
        values, counts = np.unique(raw, return_counts=True)
        return values.astype(float), counts, None
    # Most two-stage scores are unchanged. Keep each changed pair intact
    # because its contribution also depends on the learned refinement weight.
    final = refined[:, cols]
    changed = raw != final
    values, counts = np.unique(raw[~changed], return_counts=True)
    extra = raw[changed].astype(float)
    return (np.r_[values, extra], np.r_[counts, np.ones(len(extra))],
            np.r_[np.zeros(len(values)), final[changed] - extra])


def _fit_group(z, y, cols, refined, u, observed, ridge):
    # theta = log(T), beta, rho, alpha, tag offsets, optional propensity offsets.
    n, tags = len(z), len(cols)
    step = max(1, 1_000_000 // tags)

    def batches():
        # Slice first: a whole 40k x 30k tail stratum would take 9.6 GB per
        # float64 array. Retain a single small stratum across line searches.
        for start in range(0, n, step):
            rows = slice(start, start + step)
            raw = z[rows, cols].astype(float, copy=False)
            target = y[rows, cols].astype(float, copy=False)
            diff = None if refined is None else refined[rows, cols] - raw
            valid = None if observed is None else observed[rows, cols]
            if valid is not None:
                raw[~valid] = target[~valid] = 0
                if diff is not None:
                    diff[~valid] = 0
            yield rows, raw, target, diff, valid

    cached = list(batches()) if n <= step else None
    has_pos = np.zeros(tags, bool)
    for _, raw, target, diff, _ in cached or batches():
        if (not np.isfinite(raw).all() or not ((target >= 0) & (target <= 1)).all()
                or (diff is not None and not np.isfinite(diff).all())):
            raise ValueError("invalid observed logits or labels")
        has_pos |= target.any(0)
    # On short calibration folds most tags have zero positives. Their offsets
    # are fixed at zero, so repeated scores have identical loss and gradient.
    # Keep the original streaming path for large folds, masks and PU fits.
    negatives = None
    if u is None and observed is None and not has_pos.all() and n * tags <= 2_000_000:
        negatives = _negative_counts(z, refined, cols[~has_pos])
        cols = cols[has_pos]
        tags = len(cols)
        cached = list(batches())
    eta0 = logit(.95)
    initial = np.zeros(4 + tags * (2 if u is not None else 1))
    initial[2] = 1 if refined is not None else 0
    initial[3] = 1 if u is not None else 0

    def objective(x):
        log_t, beta, rho, alpha = x[:4]
        delta = x[4:4 + tags]
        scale = np.exp(-log_t)
        grad = np.zeros_like(x)
        grad[:2] = x[:2]
        grad[4:4 + tags] = ridge * delta
        if u is not None:
            grad[4 + tags:] = x[4 + tags:]
        loss = .5 * (x @ grad)
        if negatives is not None:
            raw, count, diff = negatives
            scaled = raw * scale if diff is None else (raw + rho * diff) * scale
            visual = scaled + beta
            loss += count @ np.logaddexp(0., visual)
            dz = count * expit(visual)
            grad[0] -= dz @ scaled
            grad[1] += dz.sum()
            if diff is not None:
                grad[2] += scale * (dz @ diff)
        for rows, raw, target, diff, valid in cached or batches():
            scaled = raw * scale if diff is None else (raw + rho * diff) * scale
            visual = scaled + beta + delta
            if u is None:
                nll = np.logaddexp(0, visual) - target * visual
                dz = expit(visual) - target
            else:
                propensity = alpha * u[rows, None] + eta0 + x[4 + tags:]
                # logit(sigmoid(a) sigmoid(b)) = a+b-log(1+exp(a)+exp(b)).
                joint = visual + propensity - np.logaddexp(0, np.logaddexp(visual, propensity))
                nll = np.logaddexp(0, joint) - target * joint
                error = expit(joint) - target
                dz = error * expit(np.logaddexp(0, propensity) - visual)
                dc = error * expit(np.logaddexp(0, visual) - propensity)
                if valid is not None:
                    dc *= valid
                grad[3] += dc.sum(1) @ u[rows]
                grad[4 + tags:] += dc.sum(0)
            if valid is not None:
                dz *= valid
                nll *= valid
            loss += nll.sum()
            grad[0] -= (dz * scaled).sum()
            grad[1] += dz.sum()
            if diff is not None:
                grad[2] += scale * (dz * diff).sum()
            grad[4:4 + tags] += dz.sum(0)
        if negatives is None:
            # Fixed offsets must not affect L-BFGS curvature estimates either.
            grad[4:4 + tags][~has_pos] = 0.
        return loss, grad

    bounds = [(-5, 5), (None, None), (0, 1.2 if refined is not None else 0),
              (0, None if u is not None else 0)]
    if negatives is not None:
        bounds.extend([(None, None)] * tags)
    else:
        bounds.extend((None, None) if valid else (0, 0) for valid in has_pos)
    if u is not None:
        bounds.extend([(None, None)] * tags)
    result = minimize(objective, initial, method="L-BFGS-B", bounds=bounds, jac=True,
                      options={"maxiter": 300})
    if not result.success:
        raise RuntimeError(f"calibration failed: {result.message}")
    if negatives is not None:
        delta = np.zeros(len(has_pos))
        delta[has_pos] = result.x[4:]
        return np.r_[result.x[:4], delta]
    return result.x


@dataclass(frozen=True)
class LogOddsCalibrator:
    strata: Strata
    temperature: np.ndarray
    beta: np.ndarray
    delta: np.ndarray
    rho: np.ndarray
    alpha: np.ndarray
    eta: np.ndarray
    u95: float

    @classmethod
    def fit(cls, logits, labels, strata: Strata, *, refined_logits=None, observed=None,
            annotation_counts=None, lambda_delta=25.0) -> LogOddsCalibrator:
        """Joint EB/PU fit. Supply initial logits as logits when using Camie.

        Pass the initial value through for any unrefined candidate. The fitted
        propensity models annotations only; transform returns visual log-odds.
        """
        z, y = np.asarray(logits), np.asarray(labels)
        if z.ndim != 2 or z.shape != y.shape or z.shape[1:] != strata.index.shape:
            raise ValueError("expected aligned [N,V] logits and labels")
        if lambda_delta < 0 or not len(z):
            raise ValueError("invalid ridge or empty calibration fold")
        refined = None if refined_logits is None else np.asarray(refined_logits)
        mask = None if observed is None else np.asarray(observed, bool)
        if any(a is not None and a.shape != z.shape for a in (mask, refined)):
            raise ValueError("refinement and observation mask must match logits")
        u, u95 = None, 0.
        if annotation_counts is not None:
            k = np.asarray(annotation_counts, float)
            if k.shape != (len(z),) or not np.isfinite(k).all() or (k < 0).any():
                raise ValueError("expected one nonnegative annotation count per image")
            u = np.log1p(k)
            u95 = float(np.quantile(u, .95))
            u -= u95
        log_t, beta, rho, alpha = np.zeros((4, len(strata.tiers)))
        delta, eta = np.zeros((2, z.shape[1]))
        for g, cols in strata.groups():
            params = _fit_group(z, y, cols, refined, u, mask, lambda_delta)
            log_t[g], beta[g], rho[g], alpha[g] = params[:4]
            delta[cols] = params[4:4 + len(cols)]
            if u is not None:
                eta[cols] = logit(.95) + params[4 + len(cols):]
        return cls(strata, np.exp(log_t), beta, delta, rho, alpha, eta, u95)

    @cached_property
    def _affine(self):
        g = self.strata.index
        return tuple(a.astype(np.float32) for a in
                     (1 / self.temperature[g], self.beta[g] + self.delta, self.rho[g]))

    def transform(self, logits, *, refined_logits=None, use_calibration=True,
                  use_refinement=True):
        scale, shift, rho = self._affine
        z = np.asarray(logits)
        if z.shape[-1:] != scale.shape:
            raise ValueError("logits must match the fitted vocabulary")
        if use_refinement and refined_logits is not None:
            z = z + rho * (np.asarray(refined_logits) - z)
        return z * scale + shift if use_calibration else z

    def propensity(self, annotation_counts):
        if not np.any(self.eta):
            raise ValueError("fit with annotation_counts to estimate propensity")
        u = np.log1p(np.asarray(annotation_counts))[..., None] - self.u95
        return expit(u * self.alpha[self.strata.index] + self.eta)

    def save(self, path):
        save_artifact(path, "log_odds", self.strata, temperature=self.temperature,
                      beta=self.beta, delta=self.delta, rho=self.rho, alpha=self.alpha,
                      eta=self.eta, u95=self.u95)

    @classmethod
    def load(cls, path) -> LogOddsCalibrator:
        strata, arrays = load_artifact(path, "log_odds")
        return cls(strata, **arrays)
