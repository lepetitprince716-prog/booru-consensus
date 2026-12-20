"""Artist-cross-fitted visual/graph residual. Torch is a training option only."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .meta_fusion import artist_folds, bce, micro_f1
from .thresholds import estimate_propensity


SOFT_F1_GRID = (0., .15, .30)
MAX_BCE_REGRESSION = .01  # relative to the same folds trained with BCE alone


def sigmoid(z):
    return 1. / (1. + np.exp(np.clip(-z, -88., 88.)))


def evidence_clamp(raw_delta, p, tau_star, floor_prob_ratio=.25):
    """Both p and tau_star are probabilities, not log-odds."""
    return np.where(p < floor_prob_ratio * np.asarray(tau_star),
                    np.minimum(raw_delta, 0.), np.clip(raw_delta, -3., 1.5))


def graph_adjacency(graph, tags, categories):
    """Induce both incoming CSR graphs in active vocabulary order."""
    from scipy.sparse import csr_matrix
    from .context_graph import ContextualRefiner

    mapped = ContextualRefiner(graph, categories, canonical_tags=tags)

    def reorder(matrix):
        edges = matrix.tocoo()
        return csr_matrix((edges.data, (mapped.columns[edges.row], mapped.columns[edges.col])),
                          shape=(len(tags), len(tags)), dtype=np.float32)

    return reorder(mapped.pos), reorder(mapped.neg)


@dataclass
class _Graph:
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray

    def __post_init__(self):
        self.indices = self.indices.astype(np.intp, copy=False)
        degree = np.diff(self.indptr)
        self.rows = np.flatnonzero(degree)
        self.starts = self.indptr[self.rows].astype(np.intp)
        # The mined graph caps fan-in at 32/24. Pack near-regular rows once
        # for a single gather + dot; keep skewed graphs in CSR.
        width = int(degree.max(initial=0))
        self.packed = None
        if width and width * len(self.rows) <= 2 * len(self.data):
            mask = np.arange(width) < degree[self.rows, None]
            ix = np.zeros(mask.shape, np.intp)
            values = np.zeros(mask.shape, "f")
            ix[mask], values[mask] = self.indices, self.data
            self.packed = ix, values

    @classmethod
    def compile(cls, a, v):
        from scipy.sparse import csr_matrix

        w = csr_matrix((v, v), dtype="f") if a is None else csr_matrix(a, dtype="f", copy=True)
        if (w.shape != (v, v) or not np.isfinite(w.data).all()
                or (w.data < 0).any() or w.diagonal().any()):
            raise ValueError("expected finite nonnegative adjacency without self-loops")
        w.eliminate_zeros()
        mass = np.asarray(w.sum(axis=1)).ravel()
        mass[mass == 0] = 1.
        w.data /= np.repeat(mass, np.diff(w.indptr))
        return cls(w.data, w.indices, w.indptr)

    def messages(self, p):
        # No dense V x V matrix or scipy sparse runtime needed for a request.
        out = np.zeros_like(p)
        if self.packed is not None and p.size == p.shape[-1]:
            ix, values = self.packed
            out[..., self.rows] = np.einsum("ij,ij->i", p.ravel()[ix], values)
        elif len(self.rows):
            values = p[..., self.indices] * self.data
            out[..., self.rows] = np.add.reduceat(values, self.starts, axis=-1)
        return out


def _gelu(x):
    t = np.tanh(.7978845608028654 * (x + .044715 * x**3))
    return .5 * x * (1 + t), t


def _torch_forward(w, z, p, e, local, floor):
    import torch
    from torch.nn.functional import gelu

    h = gelu(p @ w["wp"] + e @ w["we"] + w["bh"], approximate="tanh")
    raw = h @ w["up"] + (local * w["local"]).sum(-1)
    delta = torch.where(p < floor, raw.clamp_max(0.), raw.clamp(-3., 1.5))
    return z + delta


def _torch_hybrid_loss(pred, labels, tau, propensity, soft_f1_weight, *, beta=5.,
                       gamma=0., smoothing=0.):
    """Observed positives have unit weight; only soft false positives are discounted.

    The propensity is estimated on training artists, never on the scoring fold.
    Keep the calibration term on ordinary log-odds and smooth only its labels.
    """
    import torch.nn.functional as F

    labels = labels.to(pred.dtype)
    target = labels * (1 - smoothing) + .5 * smoothing
    if gamma:
        loss = (target * F.softplus(-pred)
                + (1 - target) * pred.sigmoid().pow(gamma) * F.softplus(pred)).mean()
    else:
        loss = F.binary_cross_entropy_with_logits(pred, target)
    if not soft_f1_weight:
        return loss
    q = (beta * (pred - tau)).sigmoid()
    mass = labels + (1 - labels) * propensity
    dice = 2 * (q * labels).sum() / (labels.sum() + (q * mass).sum() + 1e-7)
    return (1 - soft_f1_weight) * loss + soft_f1_weight * (1 - dice)


def _numpy_loss_grad(pred, labels, tau, propensity, soft_f1_weight, *, beta=5.,
                     gamma=0., smoothing=0.):
    target = labels * (1 - smoothing) + .5 * smoothing
    prob = sigmoid(pred)
    grad = prob - target
    if gamma:
        neg = prob**gamma * (prob + gamma * (1. - prob) * np.logaddexp(0., pred))
        grad = target * (prob - 1.) + (1. - target) * neg
    grad *= (1 - soft_f1_weight) / grad.size
    if soft_f1_weight:
        q = sigmoid(beta * (pred - tau))
        mass = labels + (1 - labels) * propensity
        den = labels.sum() + (q * mass).sum() + 1e-7
        dice = 2 * (q * labels).sum() / den
        grad += (soft_f1_weight * beta / den) * q * (1 - q) * (dice * mass - 2 * labels)
    return grad


def _numpy_step(w, batch, labels, floor, tau, propensity, soft_f1_weight, **options):
    """Exact gradients of the same tanh-GELU bottleneck, clamp and loss as torch."""
    z, p, e, local = batch
    x = p @ w["wp"] + e @ w["we"] + w["bh"]
    h, t = _gelu(x)
    raw = h @ w["up"] + np.einsum("...vd,vd->...v", local, w["local"])
    pred = z + evidence_clamp(raw, p, floor, 1.)
    grad = _numpy_loss_grad(pred, labels, tau, propensity, soft_f1_weight, **options)
    grad *= np.where(p < floor, raw <= 0, (raw >= -3) & (raw <= 1.5))
    dx = (grad @ w["up"].T) * (.5 * (1 + t) + .5 * x * (1 - t*t)
                               * .7978845608028654 * (1 + 3 * .044715 * x*x))
    return dict(wp=p.T @ dx, we=e.T @ dx, bh=dx.sum(0), up=h.T @ grad,
                local=np.einsum("nv,nvd->vd", grad, local))


def _train(model, data, y, rows, *, epochs, schedule, device, batch_size, lr, decay,
           smoothing, gamma, seed, soft_f1_weight, beta, validate=None, patience=4):
    """Train without looking at outer held-out rows. Return the best inner epoch."""
    rng = np.random.default_rng(seed)
    floor = model.floor_prob_ratio * model.tau_star
    labels = y.astype("f", copy=False)
    with np.errstate(divide="ignore"):
        tau = np.log(model.tau_star) - np.log1p(-model.tau_star)
    propensity = (estimate_propensity(data[0][rows], labels[rows]).astype("f")
                  if soft_f1_weight else np.ones_like(tau))
    options = dict(beta=beta, gamma=gamma, smoothing=smoothing)
    w = model.weights
    if device == "numpy":
        m, v = ({k: np.zeros_like(a) for k, a in w.items()} for _ in range(2))
    else:
        import torch
        import torch.nn.functional as F

        tw = {k: torch.tensor(a, device=device, requires_grad=True) for k, a in w.items()}
        tensors = [torch.as_tensor(a, device=device) for a in data]
        labels, floor, tau, propensity = [torch.as_tensor(a, device=device)
                                          for a in (labels, floor, tau, propensity)]
        if validate is not None:
            held = torch.as_tensor(validate, device=device)
        opt = torch.optim.AdamW(tw.values(), lr=lr, weight_decay=decay)
    best, best_epoch, step = np.inf, 0, 0
    for epoch in range(1, epochs + 1):
        rate = lr * .5 * (1 + np.cos(np.pi * (epoch - 1) / schedule))
        order = rng.permutation(rows)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            step += 1
            if device == "numpy":
                grad = _numpy_step(w, [a[idx] for a in data], labels[idx], floor, tau,
                                   propensity, soft_f1_weight, **options)
                for k, g in grad.items():
                    m[k] = .9 * m[k] + .1 * g
                    v[k] = .999 * v[k] + .001 * g*g
                    w[k] *= 1 - rate * decay
                    w[k] -= rate * (m[k] / (1 - .9**step)) / (np.sqrt(v[k] / (1 - .999**step)) + 1e-8)
                np.maximum(w["local"][:, :2], 0., out=w["local"][:, :2])
            else:
                opt.param_groups[0]["lr"] = float(rate)
                opt.zero_grad(set_to_none=True)
                ids = torch.as_tensor(idx, device=device)
                pred = _torch_forward(tw, *(a[ids] for a in tensors), floor)
                loss = _torch_hybrid_loss(pred, labels[ids], tau, propensity, soft_f1_weight,
                                          **options)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    tw["local"][:, :2].clamp_(min=0)
        if validate is not None:
            if device == "numpy":
                score = bce(model._forward(*(a[validate] for a in data)), y[validate])
            else:
                with torch.no_grad():
                    val = _torch_forward(tw, *(a[held] for a in tensors), floor)
                    score = F.binary_cross_entropy_with_logits(val, labels[held]).item()
            if not np.isfinite(score):
                raise FloatingPointError("non-finite validation BCE")
            if score < best:
                best, best_epoch = score, epoch
            elif epoch - best_epoch >= patience:
                break
    if device != "numpy" and validate is None:
        model.weights = {k: a.detach().cpu().numpy() for k, a in tw.items()}
    return best_epoch


def _select_weight(trials, baseline_bce, baseline_f1):
    """BCE control is mandatory. Keep the original no-regression gate vs identity."""
    limit = trials[0]["bce"] * (1 + MAX_BCE_REGRESSION)
    eligible = [row for row in trials if row["bce"] < baseline_bce and row["bce"] <= limit
                and row["micro_f1"] > baseline_f1]
    return max(eligible, key=lambda row: (row["micro_f1"], -row["bce"]), default=None)


@dataclass
class VisualGatedGraphRefiner:
    """Operate on an externally ordered, compact general/character vocabulary."""

    weights: dict[str, np.ndarray]
    tau_star: np.ndarray
    pos: _Graph
    neg: _Graph
    floor_prob_ratio: float = .25
    active: bool = True
    metrics: dict | None = None
    fold_weights: tuple[dict[str, np.ndarray], ...] = ()

    @classmethod
    def initialize(cls, n_tags, *, tau_star=.35, rank=128, vis_dim=0, dis_dim=0,
                   A_pos=None, A_neg=None, floor_prob_ratio=.25, seed=42):
        rng = np.random.default_rng(seed)
        tau = np.broadcast_to(np.asarray(tau_star, "f"), (n_tags,)).copy()
        if (min(rank, n_tags) < 1 or not 0 < floor_prob_ratio <= 1
                or not np.all((tau > 0) & (tau <= 1))):
            raise ValueError("invalid rank, tag count or probability threshold")

        def down(size):
            return (rng.standard_normal((size, rank)) / np.sqrt(max(1, size))).astype("f")

        weights = dict(wp=down(n_tags), we=down(vis_dim), bh=np.zeros(rank, "f"),
                       up=np.zeros((rank, n_tags), "f"), local=np.zeros((n_tags, 3 + dis_dim), "f"))
        return cls(weights, tau, _Graph.compile(A_pos, n_tags), _Graph.compile(A_neg, n_tags),
                   floor_prob_ratio)

    def _features(self, logits, disagreement, e_vis):
        z = np.asarray(logits, "f")
        if z.ndim not in (1, 2) or z.shape[-1] != len(self.tau_star) or not np.isfinite(z).all():
            raise ValueError("expected finite active-vocabulary logits")
        p = sigmoid(z)
        vis_dim = len(self.weights["we"])
        e = np.empty((*z.shape[:-1], 0), "f") if e_vis is None else np.asarray(e_vis, "f")
        if e.shape != (*z.shape[:-1], vis_dim) or not np.isfinite(e).all():
            raise ValueError("missing or misaligned visual features")
        if vis_dim:
            e = e - e.mean(-1, keepdims=True)
            e /= np.sqrt((e*e).mean(-1, keepdims=True) + 1e-5)
        dis_dim = self.weights["local"].shape[1] - 3
        d = np.empty((*z.shape, 0), "f") if disagreement is None else np.asarray(disagreement, "f")
        if d.shape != (*z.shape, dis_dim) or not np.isfinite(d).all():
            raise ValueError("missing or misaligned disagreement features")
        local = np.empty((*z.shape, dis_dim + 3), "f")
        # Bound training scratch by edges x batch instead of edges x corpus.
        flat = p.reshape(-1, p.shape[-1])
        block = local.reshape(*flat.shape, -1)
        for i in range(0, len(flat), 32):
            batch = flat[i:i + 32]
            block[i:i + 32, :, 0] = self.pos.messages(batch)
            block[i:i + 32, :, 1] = -self.neg.messages(batch)
        local[..., 2] = 1.
        local[..., 3:] = d
        return z, p, e, local

    def _forward(self, z, p, e, local):
        # Compute graph messages and visual normalization only once. Average
        # *clamped residuals*, not logits (roundoff must not lift an absent tag).
        members = self.fold_weights or (self.weights,)
        evidence = p if z.dtype == p.dtype else sigmoid(z)
        delta = np.zeros_like(z)
        for w in members:
            h, _ = _gelu(p @ w["wp"] + e @ w["we"] + w["bh"])
            raw = h @ w["up"] + np.einsum("...vd,vd->...v", local, w["local"])
            delta += evidence_clamp(raw, evidence, self.tau_star, self.floor_prob_ratio)
        return z + delta / len(members)

    def predict(self, z_bar, disagreement=None, e_vis=None):
        if not self.active:
            return np.asarray(z_bar)
        z, p, e, local = self._features(z_bar, disagreement, e_vis)
        # The MLP is FP32; preserve a higher precision anchor for zero deltas.
        anchor = np.asarray(z_bar)
        return self._forward(anchor if anchor.dtype == np.float64 else z, p, e, local)

    @classmethod
    def fit(cls, z_bar, labels, artist_cluster, *, tau_star=.35, disagreement=None, e_vis=None,
            A_pos=None, A_neg=None, rank=128, floor_prob_ratio=.25, folds=5, epochs=20,
            patience=4, batch_size=64, lr=.003, weight_decay=.01, label_smoothing=0.,
            asl_gamma=0., device="auto", seed=42, fold_inputs=None, bagged_folds=True,
            soft_f1_weight=None, beta=5.):
        """Tune duration inside each training split, then gate on untouched artists.

        Optional fold_inputs[j] = (z, disagreement, tau_star) are fold-local
        upstream planes; no held-out label participates in their estimation.
        None searches the default Soft-F1 grid; 0 runs just the BCE control.
        With bagging disabled the accepted head is refit at the median duration.
        """
        z, y = np.asarray(z_bar), np.asarray(labels)
        grid = SOFT_F1_GRID if soft_f1_weight is None else tuple(dict.fromkeys((0., float(soft_f1_weight))))
        if (z.ndim != 2 or z.shape != y.shape or not np.all((y == 0) | (y == 1))
                or min(epochs, batch_size, patience) < 1 or not 0 <= label_smoothing < 1
                or asl_gamma < 0 or not np.isfinite(beta) or beta <= 0
                or any(not 0 <= weight <= 1 for weight in grid)
                or device not in ("auto", "cuda", "cpu", "mps", "numpy")):
            raise ValueError("invalid refiner training data or hyperparameters")
        if device == "auto":
            try:
                import torch
            except ImportError:
                device = "numpy"
            else:
                device = ("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

        def fresh(tau):
            return cls.initialize(z.shape[1], tau_star=tau, rank=rank, seed=seed,
                                  vis_dim=0 if e_vis is None else np.shape(e_vis)[-1],
                                  dis_dim=0 if disagreement is None else np.shape(disagreement)[-1],
                                  A_pos=A_pos, A_neg=A_neg, floor_prob_ratio=floor_prob_ratio)

        options = dict(schedule=epochs, device=device, batch_size=batch_size, lr=lr,
                       decay=weight_decay, smoothing=label_smoothing, gamma=asl_gamma,
                       seed=seed, patience=patience, beta=beta)
        baseline, cutoff = (np.empty_like(z, dtype="f") for _ in range(2))
        predictions = {a: np.empty_like(baseline) for a in grid}
        lengths = {a: [] for a in grid}
        members = {a: [] for a in grid}
        groups = np.asarray(artist_cluster)
        for j, (train, val) in enumerate(artist_folds(groups, len(y), folds)):
            raw, dis, tau = ((z, disagreement, tau_star) if fold_inputs is None else fold_inputs[j])
            template = fresh(tau)
            data = template._features(raw, dis, e_vis)
            inner = groups[train]
            fit, stop = artist_folds(inner, len(train), min(folds, len(np.unique(inner))))[0]
            # Same initialization/order across loss candidates. Choose duration on
            # inner artists, then keep precisely the outer model that produced OOF.
            def reset():
                return replace(template, weights={k: w.copy() for k, w in template.weights.items()})

            for a in grid:
                length = _train(reset(), data, y, train[fit], epochs=epochs, validate=train[stop],
                                soft_f1_weight=a, **options)
                lengths[a].append(length)
                model = reset()
                _train(model, data, y, train, epochs=length, soft_f1_weight=a, **options)
                predictions[a][val] = model._forward(*(v[val] for v in data))
                if bagged_folds:
                    members[a].append(model.weights)
            baseline[val] = raw[val]
            with np.errstate(divide="ignore"):
                cutoff[val] = np.log(template.tau_star) - np.log1p(-template.tau_star)
            del data
        model = fresh(tau_star)
        ref, ref_f1 = bce(baseline, y), micro_f1(baseline, y, cutoff)
        trials = [dict(soft_f1_weight=a, bce=bce(pred, y), micro_f1=micro_f1(pred, y, cutoff),
                       epochs=lengths[a]) for a, pred in predictions.items()]
        winner = _select_weight(trials, ref, ref_f1)
        model.active = winner is not None
        selected = winner or trials[0]
        a = selected["soft_f1_weight"]
        model.metrics = dict(selected, baseline_bce=ref, baseline_micro_f1=ref_f1,
                             trials=trials, max_bce_regression=MAX_BCE_REGRESSION, beta=beta,
                             bagged_folds=bagged_folds, device=device, active=model.active)
        model.oof_logits = predictions[a] if model.active else baseline
        if bagged_folds:
            model.fold_weights = tuple(members[a])
            model.weights = model.fold_weights[0]
        elif model.active:
            data = model._features(z, disagreement, e_vis)
            _train(model, data, y, np.arange(len(z)), epochs=int(np.median(lengths[a])),
                   soft_f1_weight=a, **options)
        return model

    def save(self, path, *, dtype="float32"):
        if dtype not in ("float16", "float32"):
            raise ValueError("expected float16 or float32")
        arrays = {}
        for k, w in self.weights.items():
            if self.fold_weights:
                w = np.stack([member[k] for member in self.fold_weights])
            arrays[k] = w.astype(dtype, copy=False)
        for key, graph in (("pos", self.pos), ("neg", self.neg)):
            for part in ("data", "indices", "indptr"):
                arrays[key + "_" + part] = getattr(graph, part)
        path = Path(path)
        np.savez_compressed(path.with_suffix(".npz"), tau_star=self.tau_star, **arrays)
        meta = dict(kind="neural_refiner", version=2, active=self.active, folds=len(self.fold_weights),
                    floor_prob_ratio=self.floor_prob_ratio, metrics=self.metrics)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["kind"] != "neural_refiner" or meta["version"] not in (1, 2):
            raise ValueError("incompatible refiner artifact")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            weights = {k: data[k].astype("f") for k in ("wp", "we", "bh", "up", "local")}
            count = meta.get("folds", 0)
            if count and any(len(w) != count for w in weights.values()):
                raise ValueError("inconsistent refiner fold count")
            members = tuple({k: w[i] for k, w in weights.items()} for i in range(count))
            graphs = [_Graph(*(data[key + "_" + k] for k in ("data", "indices", "indptr")))
                      for key in ("pos", "neg")]
            return cls(members[0] if members else weights, data["tau_star"], *graphs,
                       meta["floor_prob_ratio"], meta["active"], meta["metrics"], members)


# Existing callers and v1 artifacts use the short name.
NeuralRefiner = VisualGatedGraphRefiner
