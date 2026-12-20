"""Shared, candidate-only residual over calibrated backbone logits (B3++).

The training unit is an image/tag pair; the split unit is always an artist.
Only the fitting functions import torch. Frozen folds average bounded deltas,
not raw network outputs or probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import numpy as np

from .meta_fusion import artist_folds

_LOG4 = float(np.log(4.))
_HIDDEN = {1: (64, 32), 2: (128, 64)}
_CONTEXT = ("graph_pos", "graph_neg", "in_graph", "img_log_density",
            "img_mean_entropy", "img_max_char_prob")


def _sigmoid(z):
    # Pooled logits are float32. Avoid overflowing exp on strong negative evidence.
    return 1. / (1. + np.exp(-np.maximum(z, -88.)))


@dataclass
class _Neighborhood:
    """Incoming edges on graph columns only, packed to the mined fan-in (32/24).

    The short list selects *targets*, not sources. Keep the original weights:
    messages are A @ p, not normalized averages or deviations from the prior.
    """

    columns: np.ndarray
    pos_ids: np.ndarray
    pos_weights: np.ndarray
    neg_ids: np.ndarray
    neg_weights: np.ndarray

    @classmethod
    def compile(cls, graph, tags, categories):
        from .context_graph import ContextualRefiner

        mapped = ContextualRefiner(graph, categories, canonical_tags=tags)

        def pack(matrix):
            degree = np.diff(matrix.indptr)
            mask = np.arange(degree.max(initial=0)) < degree[:, None]
            ids = np.zeros(mask.shape, np.int32)
            weights = np.zeros(mask.shape, "f")
            ids[mask], weights[mask] = matrix.indices, matrix.data
            return ids, weights

        return cls(mapped.columns, *pack(mapped.pos), *pack(mapped.neg))

    def lookup(self, width):
        n = len(self.columns)
        if (self.columns.shape != (n,) or self.columns.dtype.kind not in "iu"
                or np.any((self.columns < 0) | (self.columns >= width))
                or len(np.unique(self.columns)) != n):
            raise ValueError("invalid graph columns")
        for ids, weights in ((self.pos_ids, self.pos_weights), (self.neg_ids, self.neg_weights)):
            if (ids.ndim != 2 or len(ids) != n or ids.shape != weights.shape
                    or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= n))
                    or not np.isfinite(weights).all() or (weights < 0).any()):
                raise ValueError("invalid consensus graph edges")
        index = np.full(width, -1, np.int32)
        index[self.columns] = np.arange(n)
        return index

    def messages(self, base, image, target):
        p = _sigmoid(base[:, self.columns])

        def gather(ids, weights):
            sources = ids[target]
            values = p[0, sources] if len(p) == 1 else p[image[:, None], sources]
            return np.einsum("ij,ij->i", values, weights[target])

        return gather(self.pos_ids, self.pos_weights), gather(self.neg_ids, self.neg_weights)


@dataclass
class Candidates:
    image: np.ndarray
    tag: np.ndarray
    x: np.ndarray

    @classmethod
    def join(cls, batches):
        return cls(*(np.concatenate([getattr(b, key) for b in batches])
                     for key in ("image", "tag", "x")))


def _gelu(x):
    # Same tanh approximation as torch, without a general-purpose power ufunc.
    t = x * x
    t *= .044715
    t += 1.
    t *= x
    t *= .7978845608028654
    np.tanh(t, out=t)
    t += 1.
    t *= .5
    t *= x
    return t


def _delta(x, w):
    h = (x - w["mean"]) / w["std"]
    h = h @ w["w1"]
    h += w["b1"]
    # The wider head uses ReLU to keep all five members on the CPU budget.
    h = np.maximum(h, 0., out=h) if "scale" in w else _gelu(h)
    h = h @ w["w2"]
    h += w["b2"]
    if "scale" in w:
        h -= h.mean(-1, keepdims=True)
        var = np.einsum("...i,...i->...", h, h) / h.shape[-1]
        h *= (1. / np.sqrt(var + 1e-5))[..., None]
        h *= w["scale"]
        h += w["shift"]
        np.maximum(h, 0., out=h)
    else:
        h = _gelu(h)
    return 3. * np.tanh((h @ w["w3"] + w["b3"])[..., 0] / 3.)


def _network(width, feature_version=1):
    from torch import nn

    first, second = _HIDDEN[feature_version]
    def activation():
        return nn.ReLU() if feature_version == 2 else nn.GELU(approximate="tanh")

    layers = [nn.Linear(width, first), activation(), nn.Dropout(.1), nn.Linear(first, second)]
    if feature_version == 2:
        layers.append(nn.LayerNorm(second))
    model = nn.Sequential(*layers, activation(), nn.Linear(second, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def _train(x, y, cuts, train, stop, *, m, feature_version, epochs, patience, batch_size, lr,
           weight_decay, device, seed):
    """Select duration on inner artists, then refit on the entire training fold."""
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    width = x.shape[1]
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")

    def run(rows, held, limit):
        torch.manual_seed(seed)
        model = _network(width, feature_version).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        values = x[rows]
        mean = values.mean(0, dtype=np.float64).astype("f")
        std = values.std(0, dtype=np.float64).astype("f")
        std[std < 1e-5] = 1.
        # Support bits and the character flag are categorical, not continuous.
        mean[m:2*m], std[m:2*m] = 0., 1.
        mean[2*m + 12], std[2*m + 12] = 0., 1.
        if feature_version == 2:
            mean[2*m + 16], std[2*m + 16] = 0., 1.  # in_graph

        def tensors(data, ids):
            return tuple(torch.as_tensor(a, device=device) for a in
                         ((data - mean) / std, data[:, 2*m], y[ids]))

        def predict(features, base):
            return base + 3. * torch.tanh(model(features).flatten() / 3.)

        features, base, labels = tensors(values, rows)
        if held is not None:
            valid, anchor, target = tensors(x[held], held)
            tau = torch.as_tensor(cuts[held], device=device)
        best, length = np.inf, 0
        for epoch in range(1, limit + 1):
            model.train()
            for ix in torch.randperm(len(rows), device=device).split(batch_size):
                opt.zero_grad(set_to_none=True)
                loss = binary_cross_entropy_with_logits(predict(features[ix], base[ix]), labels[ix])
                loss.backward()
                opt.step()
            schedule.step()
            if held is not None:
                model.eval()
                with torch.no_grad():
                    pred = predict(valid, anchor)
                    called = pred > tau
                    f1 = 2 * (called * target).sum() / (called.sum() + target.sum()).clamp_min(1)
                    score = (binary_cross_entropy_with_logits(pred, target) - f1).item()
                if not np.isfinite(score):
                    raise FloatingPointError("non-finite consensus validation score")
                if score < best:
                    best, length = score, epoch
                elif epoch - length >= patience:
                    break
        if held is not None:
            return length
        weights = dict(mean=mean, std=std)
        for i, layer in enumerate((model[0], model[3], model[-1]), 1):
            weights[f"w{i}"] = layer.weight.detach().cpu().numpy().T.copy()
            weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
        if feature_version == 2:
            weights["scale"] = model[4].weight.detach().cpu().numpy()
            weights["shift"] = model[4].bias.detach().cpu().numpy()
        return weights

    length = run(train, stop, epochs)
    return run(np.concatenate((train, stop)), None, length), length


def _accepted(gain, f1_gain):
    return (gain > 1e-4 and f1_gain >= 0.) or (gain > 0. and f1_gain >= .0005)


class CrossModelConsensusNet:
    """A five-member residual head, bound to the pool's vocabulary and model order."""

    def __init__(self, support_mask, prior_logits, categories, *, candidate_floor=.015,
                 cooccurrence=None, canonical_tags=None, feature_version=None):
        self.support = np.asarray(support_mask, bool)
        self.prior = np.asarray(prior_logits, "f")
        cats = np.asarray(categories)
        if (self.support.ndim != 2 or not len(self.support)
                or self.prior.shape != (self.support.shape[1],) or cats.shape != self.prior.shape
                or not np.isfinite(self.prior).all() or not 0 < candidate_floor < 1):
            raise ValueError("expected aligned support, priors, categories and a probability floor")
        self.general = cats == "general"
        self.character = cats == "character"
        self.eligible = self.general | self.character
        if feature_version is None:
            feature_version = 2 if cooccurrence is not None else 1
        if feature_version not in _HIDDEN:
            raise ValueError("unknown consensus feature version")
        self.feature_version = feature_version
        self.hidden_dims = _HIDDEN[feature_version]
        self.width = 2 * len(self.support) + 14 + (len(_CONTEXT) if feature_version == 2 else 0)
        self.graph = None
        if feature_version == 2:
            self.general_ids = np.flatnonzero(self.general)
            self.char_ids = np.flatnonzero(self.character)
            if cooccurrence is not None:
                if isinstance(cooccurrence, _Neighborhood):
                    self.graph = cooccurrence
                else:
                    if canonical_tags is None:
                        raise ValueError("canonical_tags required to map cooccurrence")
                    self.graph = _Neighborhood.compile(cooccurrence, canonical_tags, cats)
                self.graph_index = self.graph.lookup(len(cats))
        self.n_support = self.support.sum(0, dtype=np.int32)
        self.coverage = (np.log1p(self.n_support) / np.log1p(len(self.support))).astype("f")
        self.candidate_floor = float(candidate_floor)
        self.cutoff = float(np.log(candidate_floor / (1 - candidate_floor)))
        self.tau = np.where(self.character, np.log(.85/.15), np.log(.35/.65)).astype("f")
        self.fold_weights = ()
        self.active = False
        self.metrics = {}
        self._epochs = []
        self._totals = np.zeros(9)

    def _context(self, base, i, k, out):
        out.fill(0.)
        if self.graph is not None:
            targets = self.graph_index[k]
            keep = targets >= 0
            out[keep, 0], out[keep, 1] = self.graph.messages(base, i[keep], targets[keep])
            out[keep, 2] = 1.
        if len(self.general_ids):
            p = _sigmoid(base[:, self.general_ids])
            out[:, 3] = np.log1p(p.sum(1, dtype=float))[i]
            n = min(64, p.shape[1])
            p.partition(-n, axis=1)
            top = p[:, -n:].astype(float)
            # At either endpoint the entropy term 0 log(0) is zero.
            q = 1. - top
            entropy = -top * np.log(np.maximum(top, 1e-100)) - q * np.log(np.maximum(q, 1e-100))
            out[:, 4] = entropy.mean(1)[i]
        if len(self.char_ids):
            out[:, 5] = _sigmoid(base[:, self.char_ids].max(1))[i]

    def candidates(self, logits, z_base, log_aspect_ratio=0., *, rows=None):
        """Shortlist by supported visual evidence before computing any context."""
        z = np.asarray(logits)
        base = np.asarray(z_base)
        if z.ndim == 2:
            z, base = z[None], base[None]
        if (z.ndim != 3 or z.shape[1:] != self.support.shape
                or base.shape != (len(z), len(self.prior))):
            raise ValueError("expected [N,M,V] logits and [N,V] pooled logits")
        aspect = np.broadcast_to(np.asarray(log_aspect_ratio, "f"), (len(z),))
        # Aligned missing cells are normally NaN. Reduce before materializing
        # a boolean cube; recheck support on the shortlist for finite fillers.
        high = np.fmax.reduce(z, axis=1)
        i, k = np.divmod(np.flatnonzero((high >= self.cutoff) & self.eligible), len(self.prior))
        a = self.support[:, k].T
        values = z[i, :, k].astype("f", copy=False)
        keep = ((values >= self.cutoff) & a).any(1)
        if not keep.all():
            i, k, a, values = i[keep], k[keep], a[keep], values[keep]
        n = self.n_support[k]
        count = n.astype("f")
        prior = self.prior[k]
        e = np.where(a, np.clip(values - prior[:, None], -12., 12.), 0.)
        ordered = np.sort(np.where(a, e, np.inf), axis=1)
        ix = np.arange(len(n))
        high = ordered[ix, n - 1]
        second = ordered[ix, np.maximum(0, n - 2)]
        median = (ordered[ix, n // 2] + ordered[ix, (n - 1) // 2]) * .5
        centered = np.where(a, e - (e.sum(1) / count)[:, None], 0.)
        std = np.sqrt(np.einsum("ij,ij->i", centered, centered) / count)
        # range = high - low is already in the first affine layer's span.
        # Do not spend a fifteenth scalar on that redundant coordinate.
        m = len(self.support)
        x = np.empty((len(i), self.width), "f")
        x[:, :m], x[:, m:2*m] = e, a
        extra = x[:, 2*m:2*m + 14].T
        extra[:7] = base[i, k], high, second, median, ordered[:, 0], std, high - second
        for j, cut in enumerate((-_LOG4, 0., _LOG4), 2*m + 7):
            x[:, j] = ((values > cut) & a).sum(1) / n
        extra[-4:] = self.coverage[k], prior, self.character[k], aspect[i]
        if self.feature_version == 2 and len(i):
            self._context(base, i, k, x[:, 2*m + 14:])
        if not np.isfinite(x).all():
            raise ValueError("non-finite consensus features")
        return Candidates(i if rows is None else rows[i], k, x)

    @cached_property
    def _bag(self):
        # Fold, candidate, feature. Broadcast means and biases over candidates;
        # keep the fold-specific centering before the first matrix product.
        return {key: np.stack([np.atleast_2d(w[key]) for w in self.fold_weights])
                for key in self.fold_weights[0]}

    def fuse(self, logits, z_base, *, log_aspect_ratio=0.):
        out = np.asarray(z_base, dtype=np.float32)
        if not self.active:
            return out
        pairs = self.candidates(logits, out, log_aspect_ratio)
        if not len(pairs.image):
            return out
        delta = _delta(pairs.x, self._bag).mean(0)
        result = out.copy()
        result.reshape(-1, len(self.prior))[pairs.image, pairs.tag] += delta
        return result

    predict = fuse

    def fit_member(self, pairs, labels, artist_cluster, *, rows=None, epochs=25, patience=4,
                   batch_size=8192, lr=.002, weight_decay=None, device="auto", seed=42):
        """Fit one outer member. No stopping decision can see its OOF artists."""
        if weight_decay is None:
            weight_decay = .002 if self.feature_version == 2 else .001
        if (device not in ("auto", "cuda", "mps", "cpu") or min(epochs, patience, batch_size) < 1
                or epochs > 25 or lr <= 0 or weight_decay < 0):
            raise ValueError("invalid consensus training options")
        groups = np.asarray(artist_cluster)
        if rows is None:
            rows = np.arange(len(groups))
        fit, stop = artist_folds(groups[rows], len(rows), min(5, len(np.unique(groups[rows]))))[0]
        train = np.flatnonzero(np.isin(pairs.image, rows[fit]))
        held = np.flatnonzero(np.isin(pairs.image, rows[stop]))
        if not len(train) or not len(held):
            return None
        y = np.asarray(labels[pairs.image, pairs.tag], "f")
        weights, length = _train(pairs.x[:, :self.width], y, self.tau[pairs.tag], train, held,
                                 m=len(self.support), feature_version=self.feature_version,
                                 epochs=epochs, patience=patience, batch_size=batch_size, lr=lr,
                                 weight_decay=weight_decay, device=device, seed=seed)
        self.fold_weights += (weights,)
        self._epochs.append(length)
        return weights

    def predict_candidates(self, pairs, weights):
        """Evaluate one fold member on pre-extracted candidate rows."""
        return (_delta(pairs.x[:, :self.width], weights) if weights is not None
                else np.zeros(len(pairs.image), "f"))

    def score_member(self, weights, logits, base, labels, aspect, *, pairs=None):
        """Score just the held-out predictions, never the in-sample bag."""
        if pairs is None:
            pairs = self.candidates(logits, base, aspect)
        delta = self.predict_candidates(pairs, weights)
        self.observe(base, labels, pairs, delta)
        result = base.copy()
        result[pairs.image, pairs.tag] += delta
        return result

    def observe(self, base, labels, pairs, delta):
        """Pool full Union General counts, including every sub-floor false negative.

        Only candidate cells can change. Accumulate their exact BCE difference
        against the *same* view, not against a different TTA or specialist head.
        """
        mask = self.general if self.general.any() else self.eligible
        keep = mask[pairs.tag]
        i, k = pairs.image[keep], pairs.tag[keep]
        old = base[i, k].astype(float)
        new = (base[i, k] + delta[keep]).astype(float)
        truth = labels[i, k]
        diff = np.logaddexp(0., old) - np.logaddexp(0., new) + truth * (new - old)
        changed = (new > self.tau[k]).astype(int) - (old > self.tau[k])
        self._totals[5:] += [diff.sum(), changed @ truth, changed.sum(), len(delta)]
        for j in range(0, len(base), 32):
            z, y = base[j:j+32, mask], labels[j:j+32, mask]
            called = z > self.tau[mask]
            self._totals[:5] += [z.size, np.logaddexp(0., np.where(y, -z, z)).sum(dtype=float),
                                 (called * y).sum(), called.sum(), y.sum()]

    def finish(self):
        n, loss, hit, pred, pos, gain, dhit, dpred, size = self._totals.tolist()
        before = 2 * hit / max(1, pred + pos)
        after = 2 * (hit + dhit) / max(1, pred + dpred + pos)
        self.active = len(self.fold_weights) == 5 and _accepted(gain / max(n, 1), after - before)
        self.metrics = dict(active=self.active, candidates=int(size), epochs=self._epochs,
                            feature_version=self.feature_version, hidden_dims=list(self.hidden_dims),
                            baseline_bce=loss / max(n, 1), bce=(loss - gain) / max(n, 1),
                            baseline_micro_f1=before, micro_f1=after)
        return self

    def fit_candidates(self, pairs, z_base, labels, artist_cluster, *, seed=42, fold_inputs=None,
                       **options):
        """Cross-fit a compact table assembled in batches from a full union."""
        y = np.asarray(labels)
        if (y.shape != np.shape(z_base) or y.shape != (len(artist_cluster), len(self.prior))
                or (y.dtype != bool and not np.all((y == 0) | (y == 1)))):
            raise ValueError("expected aligned binary labels, pooled logits and artist clusters")
        delta = np.zeros(len(pairs.x), "f")
        for j, (train, val) in enumerate(artist_folds(artist_cluster, len(y), 5)):
            training = pairs if fold_inputs is None else fold_inputs[j]
            w = self.fit_member(training, y, artist_cluster, rows=train, seed=seed+j, **options)
            if w is not None:
                held = np.isin(pairs.image, val)
                delta[held] = _delta(pairs.x[held, :self.width], w)
        self.observe(z_base, y, pairs, delta)
        self.finish()
        self.oof_logits = np.asarray(z_base)
        if self.active:
            self.oof_logits = self.oof_logits.copy()
            self.oof_logits[pairs.image, pairs.tag] += delta
        return self

    @classmethod
    def fit(cls, logits, z_base, labels, support_mask, prior_logits, categories, artist_cluster,
            *, candidate_floor=.015, log_aspect_ratio=0., cooccurrence=None, canonical_tags=None,
            feature_version=None, **options):
        """Compare both heads on fixed evidence when a graph is supplied.

        An explicit version fits just that ablation. For stacked upstream fits
        the runner rebuilds the evidence and fits both members inside each split.
        """
        net = cls(support_mask, prior_logits, categories, candidate_floor=candidate_floor,
                  cooccurrence=cooccurrence, canonical_tags=canonical_tags,
                  feature_version=feature_version)
        pairs = net.candidates(logits, z_base, log_aspect_ratio)
        net.fit_candidates(pairs, z_base, labels, artist_cluster, **options)
        if feature_version is not None or cooccurrence is None:
            return net
        original = cls(support_mask, prior_logits, categories, candidate_floor=candidate_floor)
        original.fit_candidates(pairs, z_base, labels, artist_cluster, **options)
        return cls.select(original, net)

    @staticmethod
    def select(original, enhanced):
        """A tie or a split decision keeps the proven head and its five weights."""
        a, b = original.metrics, enhanced.metrics
        wins = enhanced.active and b["bce"] < a["bce"] and b["micro_f1"] > a["micro_f1"]
        winner = enhanced if wins else original
        winner.metrics = dict(winner.metrics, selected="v2_graph" if wins else "v1_base",
                              trials=dict(v1_base=a, v2_graph=b))
        return winner

    @staticmethod
    def filename(feature_version):
        return "consensus_net.npz" if feature_version == 2 else "consensus.npz"

    def save(self, path):
        arrays = {f"{j}_{key}": value for j, w in enumerate(self.fold_weights)
                  for key, value in w.items()}
        if self.graph is not None:
            arrays.update({f"graph_{key}": value for key, value in vars(self.graph).items()})
        np.savez_compressed(Path(path).with_suffix(".npz"), version=self.feature_version,
                            feature_version=self.feature_version, support=self.support,
                            prior=self.prior, general=self.general, character=self.character,
                            floor=self.candidate_floor, active=self.active, folds=len(self.fold_weights),
                            metrics=json.dumps(self.metrics), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(Path(path).with_suffix(".npz"), allow_pickle=False) as a:
            version = int(a.get("feature_version", 1))
            if (version not in _HIDDEN or int(a["version"]) != version
                    or (bool(a["active"]) and int(a["folds"]) != 5)):
                raise ValueError("invalid consensus archive")
            graph = None
            if "graph_columns" in a:
                graph = _Neighborhood(**{k: a[f"graph_{k}"] for k in _Neighborhood.__annotations__})
            cats = np.where(a["general"], "general", np.where(a["character"], "character", ""))
            net = cls(a["support"], a["prior"], cats, candidate_floor=float(a["floor"]),
                      feature_version=version, cooccurrence=graph)
            net.active = bool(a["active"])
            net.metrics = json.loads(str(a["metrics"]))
            keys = ("mean", "std", "w1", "b1", "w2", "b2", "w3", "b3")
            if version == 2:
                keys += ("scale", "shift")
            net.fold_weights = tuple({k: a[f"{j}_{k}"] for k in keys} for j in range(int(a["folds"])))
        return net
