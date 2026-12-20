"""Gated sibling-context corrections; only the long-hair chain is nested."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .decoder import BREAST_SIZE, HAIR_LENGTH
from .meta_fusion import artist_folds, bce, micro_f1
from .neural_refiner import evidence_clamp


LADDER = ("long_hair", "very_long_hair", "absurdly_long_hair")
GROUPS = {
    "hair_length": HAIR_LENGTH,
    "breast_size": (*BREAST_SIZE, "breasts"),
    "mouth_state": ("smile", "open_mouth", "closed_mouth", "parted_lips", "grin", "frown",
                    "expressionless"),
    "eye_gaze": ("looking_at_viewer", "looking_away", "looking_back", "looking_to_the_side",
                 "looking_down", "looking_up"),
    "framing": ("portrait", "upper_body", "cowboy_shot", "full_body", "close-up", "wide_shot"),
    "posture": ("standing", "sitting", "lying", "kneeling", "crouching"),
}


def _features(z, aspect):
    aspect = np.broadcast_to(aspect, z.shape[:-1])
    return np.concatenate((np.clip(z, -8., 8.) / 4., expit(z), aspect[..., None],
                           np.ones_like(z[..., :1])), axis=-1)


def _fit(z, y, aspect, l2):
    x = _features(z, aspect).astype(float)
    shape = x.shape[1], z.shape[1]

    def objective(params):
        pred = z + x @ params.reshape(shape)
        loss = (np.logaddexp(0., pred) - y * pred).sum()
        grad = x.T @ (expit(pred) - y)
        return loss + .5 * l2 * (params @ params), grad.ravel() + l2 * params

    result = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"ordinal fit failed: {result.message}")
    return result.x.reshape(shape).astype("f")


def _project(z, names, tau, solo):
    rejected = np.zeros(z.shape, bool)
    # Project downwards: the constraint alone must never raise an absent parent.
    chain = [names.index(t) for t in LADDER if t in names]
    if len(chain) > 1:
        z[..., chain] = np.minimum.accumulate(z[..., chain], axis=-1)
    # Don't force different people into the same size. The decoder handles
    # multi-person slot counts; flat chest is not a positive size subclass.
    if "flat_chest" in names:
        sizes = [names.index(t) for t in BREAST_SIZE if t in names]
        margin = z[..., sizes] - tau[..., sizes]
        if "breasts" in names:
            j = names.index("breasts")
            margin[..., 0] = np.where(margin[..., 0] >= z[..., j] - tau[..., j],
                                      margin[..., 0], -np.inf)
        best = margin.argmax(-1)
        reject = solo[..., None] & (np.arange(len(sizes)) != best[..., None])
        if "breasts" in names:
            keep_flat = (best == 0) & np.isfinite(margin[..., 0])
            reject[..., 0] |= solo & ~keep_flat
            rejected[..., j] = solo & keep_flat
        rejected[..., sizes] = reject
        z = np.where(rejected, np.minimum(z, tau - 1e-5), z)
    return z, rejected


def _correct(z, tau, aspect, weights):
    raw = _features(z, aspect) @ weights
    return z + evidence_clamp(raw, expit(z), expit(tau))


@dataclass
class OrdinalCalibrator:
    tags: tuple[str, ...]
    tau: np.ndarray  # log-odds as in Thresholds.tau
    weights: dict[str, np.ndarray]
    metrics: dict

    def __post_init__(self):
        index = {tag: i for i, tag in enumerate(self.tags)}
        self.solo = index.get("solo")
        self.groups = {}
        for name, members in GROUPS.items():
            names = tuple(t for t in members if t in index)
            if len(names) >= 2:
                self.groups[name] = names, np.array([index[t] for t in names])

    @classmethod
    def fit(cls, logits, labels, tags, artist_cluster, *, thresholds=0., log_aspect_ratio=None,
            folds=5, lambda_grid=(1., 10., 100.), fold_inputs=None):
        """Select a separate ridge for each group on paired OOF BCE and F1."""
        z, y = np.asarray(logits, "f"), np.asarray(labels)
        if (z.ndim != 2 or z.shape != y.shape or z.shape[-1] != len(tags)
                or not np.isfinite(z).all() or not np.all((y == 0) | (y == 1))
                or not len(lambda_grid) or min(lambda_grid) <= 0):
            raise ValueError("invalid ordinal training data or ridge")
        splits = artist_folds(artist_cluster, len(z), folds)
        aspect = np.broadcast_to(0. if log_aspect_ratio is None else log_aspect_ratio, (len(z),))
        tau = np.broadcast_to(np.asarray(thresholds, "f"), (len(tags),))
        obj = cls(tuple(tags), tau, {}, {})
        obj.oof_logits = z.copy()
        obj.oof_unprojected = z.copy()
        for name, (members, ix) in obj.groups.items():
            target = y[:, ix]
            anchor, cuts = np.empty_like(z[:, ix]), np.empty_like(z[:, ix])
            solo = np.zeros(len(z), bool)
            trial = np.empty((len(lambda_grid), *anchor.shape), "f")
            for j, (train, val) in enumerate(splits):
                raw, cutoff = (z, tau) if fold_inputs is None else fold_inputs[j]
                sub = raw[:, ix]
                if obj.solo is not None:
                    solo[val] = raw[val, obj.solo] >= cutoff[obj.solo]
                cuts[val] = cutoff[ix]
                anchor[val] = sub[val]
                for i, l2 in enumerate(lambda_grid):
                    w = _fit(sub[train], target[train], aspect[train], l2)
                    trial[i, val] = _correct(sub[val], cutoff[ix], aspect[val], w)
            baseline, _ = _project(anchor.copy(), members, cuts, solo)
            projected, _ = _project(trial.copy(), members, cuts, solo)
            ref, f1 = bce(baseline, target), micro_f1(baseline, target, cuts)
            scores = [(bce(p, target), micro_f1(p, target, cuts)) for p in projected]
            accepted = [i for i, (loss, score) in enumerate(scores) if loss < ref and score > f1]
            best = min(accepted or range(len(scores)), key=lambda i: scores[i][0])
            obj.metrics[name] = dict(active=bool(accepted), baseline_bce=ref, baseline_f1=f1,
                                     bce=scores[best][0], micro_f1=scores[best][1],
                                     ridge=lambda_grid[best])
            if accepted:
                obj.weights[name] = _fit(z[:, ix], target, aspect, lambda_grid[best])
            obj.oof_logits[:, ix] = projected[best] if accepted else baseline
            obj.oof_unprojected[:, ix] = trial[best] if accepted else anchor
        return obj

    def correct(self, logits, *, log_aspect_ratio=0.):
        """Fit-time evidence floors stay fixed even when the decision cut moves."""
        z = np.asarray(logits)
        if z.shape[-1] != len(self.tags):
            raise ValueError("ordinal vocabulary mismatch")
        out = z.astype(np.result_type(z, np.float32), copy=True)
        for name, w in self.weights.items():
            _, ix = self.groups[name]
            out[..., ix] = _correct(out[..., ix], self.tau[ix], log_aspect_ratio, w)
        return out

    def project(self, logits, thresholds):
        """Return finite scores plus hard vetoes for subsequent ontology closure."""
        z = np.asarray(logits)
        if z.shape[-1] != len(self.tags):
            raise ValueError("ordinal vocabulary mismatch")
        out = z.astype(np.result_type(z, np.float32), copy=True)
        rejected = np.zeros(z.shape, bool)
        tau = np.broadcast_to(thresholds, z.shape)
        solo = (z[..., self.solo] >= tau[..., self.solo] if self.solo is not None
                else np.zeros(z.shape[:-1], bool))
        for members, ix in self.groups.values():
            out[..., ix], rejected[..., ix] = _project(out[..., ix], members, tau[..., ix], solo)
        return out, rejected

    def predict(self, logits, *, log_aspect_ratio=0., thresholds=None, project_only=False):
        z = logits if project_only else self.correct(logits, log_aspect_ratio=log_aspect_ratio)
        return self.project(z, self.tau if thresholds is None else thresholds)[0]

    def save(self, path):
        path = Path(path)
        np.savez_compressed(path.with_suffix(".npz"), tau=self.tau, tags=self.tags, **self.weights)
        meta = dict(kind="ordinal", version=1, groups=self.metrics)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["kind"], meta["version"]) != ("ordinal", 1):
            raise ValueError("incompatible ordinal artifact")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            a = dict(data)
        return cls(tuple(a.pop("tags").tolist()), a.pop("tau"), a, meta["groups"])
