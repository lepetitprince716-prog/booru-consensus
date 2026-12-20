"""Threshold-centered factor decoding. Graphs and state tables are compiled offline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import chain, product

import numpy as np
from scipy.special import expit, logit, softmax, xlogy

from .spatial import EYE_COLORS, HAIR_LENGTH

GIRLS = ("1girl", "2girls", "3girls", "4girls", "5girls", "6+girls")
BOYS = ("1boy", "2boys", "3boys", "4boys", "5boys", "6+boys")
OTHERS = ("1other", "2others", "3+others")
COUNT_INPUTS = GIRLS + BOYS + OTHERS + ("solo", "no_humans")
COUNT_TAGS = COUNT_INPUTS + ("multiple_girls", "multiple_boys", "multiple_others")
_LONG = HAIR_LENGTH.index("long_hair")
BREAST_SIZE = ("flat_chest", "small_breasts", "medium_breasts", "large_breasts",
               "huge_breasts", "gigantic_breasts")
FRAMING = ("close-up", "portrait", "upper_body", "cowboy_shot", "full_body", "lower_body")

SUBJECT_STATES = np.array(list(product(range(7), range(7), range(4), range(2))), np.int32)
_g, _b, _o, _s = SUBJECT_STATES.T
_total = _g + _b + _o
_LEGAL = (_s == 0) | (_total == 1)
_COUNT_OUTPUT = np.column_stack([_g[:, None] == np.arange(1, 7), _b[:, None] == np.arange(1, 7),
                                _o[:, None] == np.arange(1, 4), _s, _total == 0,
                                _g >= 2, _b >= 2, _o >= 2]).astype(bool)
_COUNT_DESIGN = _COUNT_OUTPUT.astype(np.float64)


@dataclass(frozen=True)
class Subjects:
    girls: int
    boys: int
    others: int
    solo: bool

    @property
    def n_subjects(self):
        return self.girls + self.boys + self.others


def solve_subjects(margins, valid=_LEGAL):
    """Exact MAP in COUNT_TAGS order, or COUNT_INPUTS without aggregate votes."""
    margins = np.asarray(margins)
    if margins.shape not in ((len(COUNT_INPUTS),), (len(COUNT_TAGS),)):
        raise ValueError("expected COUNT_INPUTS or COUNT_TAGS margins")
    scores = _COUNT_DESIGN[:, :len(margins)] @ margins
    scores[~valid] = -np.inf
    return int(scores.argmax())


FRAME_STATES = np.array(list(product((0., 1.), repeat=6)))
# Replace these starting penalties with the solo, single-panel corpus estimates.
_DEFAULT_J = np.array([
    [0, 0, 2, 4, 6, 5], [0, 0, 1, 4, 6, 5], [2, 1, 0, 4, 6.4, 5],
    [4, 4, 4, 0, 5.8, 3], [6, 6, 6.4, 5.8, 0, 4], [5, 5, 5, 3, 4, 0],
])


class FramingQUBO:
    def __init__(self, repulsion=_DEFAULT_J):
        j = np.asarray(repulsion, float)
        if (j.shape != (6, 6) or not np.allclose(j, j.T) or np.any(j < 0)
                or np.any(j.diagonal() != 0) or not np.isfinite(j).all()):
            raise ValueError("expected symmetric nonnegative 6x6 penalties with zero diagonal")
        self.cost = .5 * ((FRAME_STATES @ j) * FRAME_STATES).sum(1)
        self.active = FRAME_STATES.astype(bool)

    def solve(self, margins, n_subjects=1, comic=0., multiple_views=0.):
        gain = 1. - max(comic, multiple_views) if n_subjects == 1 else 0.
        return self.active[(FRAME_STATES @ margins - gain * self.cost).argmax()]


class _Messages:
    """Compile fan-in so simultaneous writes to one tag reduce exactly once."""

    def __init__(self, src, dst, soft=None):
        order = np.argsort(dst, kind="stable")
        self.src = src[order]
        self.dst, self.starts = np.unique(dst[order], return_index=True)
        self.soft = None if soft is None else soft[order].astype(np.float32)

    def reduce(self, op, values):
        if len(self.dst) == len(self.src):
            return values
        return op.reduceat(values, self.starts)


class ImplicationDAG:
    """Edges are (child_id, parent_id). Closure runs once per DAG depth."""

    def __init__(self, size, hard_edges=(), soft_edges=()):
        edges = {}
        for soft, pairs in ((True, soft_edges), (False, hard_edges)):
            for a, b in pairs:
                if not (0 <= a < size and 0 <= b < size):
                    raise ValueError("invalid edge endpoint")
                edges[int(a), int(b)] = soft
        parents = {}
        degree = {}
        for child, parent in edges:
            parents.setdefault(child, []).append(parent)
            degree[parent] = degree.get(parent, 0) + 1
        leaves = [child for child in parents if child not in degree]
        self.layers = []
        remaining = len(edges)
        while leaves:
            layer = []
            following = []
            for child in leaves:
                for parent in parents[child]:
                    layer.append((child, parent, edges[child, parent]))
                    degree[parent] -= 1
                    if not degree[parent] and parent in parents:
                        following.append(parent)
            a, b, soft = np.array(layer, np.intp).T
            self.layers.append((a, b, soft.astype(bool)))
            remaining -= len(layer)
            leaves = following
        if remaining:
            raise ValueError("implication cycle")
        self.down = [_Messages(b[~s], a[~s]) for a, b, s in reversed(self.layers) if not s.all()]
        self.hard = [_Messages(a[~s], b[~s]) for a, b, s in self.layers if not s.all()]
        self.soft = [_Messages(a[s], b[s], s[s]) for a, b, s in self.layers if s.any()]
        self.both = [_Messages(a, b, s) for a, b, s in self.layers]

    def veto(self, margins, original, threshold=2.5):
        # Read only original parent margins. Parallel parents contribute additively.
        for layer in self.down:
            penalty = .5 * np.maximum(0., -original[layer.src] - threshold)
            margins[layer.dst] -= layer.reduce(np.add, penalty)

    def close(self, margins, *, use_hard=True, use_soft=True, soft_delta=.75, blocked=None):
        # A factor that ruled out a parent also rules out children requiring
        # that parent. Do not resurrect a losing count/identity via a soft edge.
        if blocked is not None and use_hard:
            for layer in self.down:
                rejected = blocked[layer.src]
                if rejected.any():
                    children = layer.dst[layer.reduce(np.logical_or, rejected)]
                    blocked[children] = True
                    margins[children] = -np.inf
        if use_hard:
            layers = self.both if use_soft else self.hard
        else:
            layers = self.soft if use_soft else ()
        for layer in layers:
            values = margins[layer.src]
            if layer.soft is not None:
                values -= soft_delta * layer.soft
            strongest = layer.reduce(np.maximum, values)
            if blocked is not None:
                strongest[blocked[layer.dst]] = -np.inf
            margins[layer.dst] = np.maximum(margins[layer.dst], strongest)

    def propagate(self, margins, *, use_veto=True, use_hard=True, use_soft=True, soft_delta=.75):
        out = np.array(margins, dtype=np.result_type(np.asarray(margins), np.float32), copy=True)
        if use_veto:
            self.veto(out, np.asarray(margins))
        self.close(out, use_hard=use_hard, use_soft=use_soft, soft_delta=soft_delta)
        return out


class IdentityGraph:
    """Only *visual* IP margins may send a message to a character.

    Per-backbone probabilities use NaN for missing vocabulary. If supplied,
    backbone_ids group multiple heads sharing an encoder into a single vote.
    """

    def __init__(self, index, categories, character_ips):
        self.characters = np.flatnonzero(np.asarray(categories) == "character")
        lookup = {i: k for k, i in enumerate(self.characters)}
        if isinstance(character_ips, Mapping):
            pairs = ((index[name], index[ip]) for name, ips in character_ips.items()
                     if name in index for ip in ([ips] if isinstance(ips, str) else ips) if ip in index)
        else:
            # Dense ID pairs from an ontology in the same canonical order.
            pairs = character_ips
        links = []
        for child, parent in pairs:
            if child not in lookup or categories[parent] != "copyright":
                raise ValueError("expected character -> copyright edges")
            if parent != index.get("original"):
                links.append((lookup[child], parent))
        self.source, self.target = np.asarray(links, int).reshape(-1, 2).T

    def apply(self, m, tau, n_subjects, *, original=0., artist_oc=0., backbone_probs=None,
              backbone_ids=None, ccip_distance=None, ccip_threshold=1., use_shield=True,
              use_coupling=True, ip_weight=.35, min_gap=1.30, max_entropy=.42):
        ids = self.characters
        if not ids.size:
            return
        joint = m[ids] + tau[ids]
        if use_coupling and self.source.size:
            ip = m[self.target]
            positive = ip > 0
            if positive.any():
                boost = np.zeros_like(joint)
                np.maximum.at(boost, self.source[positive], ip[positive])
                joint += ip_weight * boost
        if not (joint >= tau[ids]).any():
            m[ids] = -np.inf
            return
        # Counts limit uncertain identities, not confident variants or an
        # undercounted cast. Ten is the entropy window, not an identity cap.
        limit = max(1, n_subjects, np.count_nonzero(joint >= logit(.80)))
        take = min(ids.size, max(limit, 10))
        candidates = np.argpartition(-joint, take - 1)[:take]
        candidates = candidates[np.argsort(-joint[candidates], kind="stable")]
        top = candidates[:limit]
        accepted = joint[top] >= tau[ids[top]]
        if use_shield:
            confidence = expit(joint[top])
            oc = max(original, artist_oc)
            accepted &= confidence >= expit(tau[ids[top]]) + .2 * oc
            strict = (oc >= .35) | (confidence < .72)
            if n_subjects <= 1 and take > 1 and strict.any():
                scores = joint[candidates[:10]]
                p = softmax(scores)
                entropy = -xlogy(p, p).sum() / np.log(len(p))
                accepted[strict] &= (scores[0] - scores[1] >= min_gap) and (entropy <= max_entropy)
            if backbone_probs is not None and strict.any():
                evidence = np.asarray(backbone_probs)[:, ids[top[strict]]]
                votes = evidence >= .28
                if backbone_ids is not None:
                    families = np.asarray(backbone_ids)
                    votes = np.stack([votes[families == f].any(0) for f in np.unique(families)])
                available = np.isfinite(evidence).sum(0)
                accepted[strict] &= (available > 0) & (votes.sum(0) >= np.minimum(2, available))
            if ccip_distance is not None:
                dist = np.asarray(ccip_distance)[ids[top]]
                accepted &= np.isnan(dist) | (dist <= 1.2 * ccip_threshold)
        m[ids] = -np.inf
        winners = ids[top[accepted]]
        m[winners] = joint[top[accepted]] - tau[winners]
        if use_coupling and self.source.size:
            values = m[ids[self.source]]
            passed = values >= 0
            np.maximum.at(m, self.target[passed], 1.15 * values[passed])


@dataclass(frozen=True)
class Decoded:
    margins: np.ndarray
    subjects: Subjects | None
    derived: dict[int, float] = field(default_factory=dict)

    @property
    def selected(self):
        """Factor-state IDs (at most N hair lengths, even for nested concepts)."""
        return np.flatnonzero(self.margins >= 0)

    @property
    def closed_margins(self):
        """Booru labels including nested lengths and implied superclasses."""
        if not self.derived:
            return self.margins
        closed = self.margins.copy()
        for parent, margin in self.derived.items():
            closed[parent] = margin
        return closed


def ontology_index(ontology, tags, categories):
    """Map each ontology column to the corresponding runtime ID, or -1.

    Reuse the nonnegative entries to scatter frequencies and prior logits.
    Homonyms in another category are not evidence for the requested tag.
    """
    ids = {(name, category): i for i, (name, category) in
           enumerate(zip(tags, categories, strict=True))}
    pairs = zip(ontology["tags"], ontology["categories"], strict=True)
    return np.fromiter((ids.get((t, c), ids.get((f"{c}:{t}", c), -1)) for t, c in pairs),
                       dtype=np.intp)


class OntologyDecoder:
    """Compile a canonical vocabulary. Inputs to decode are single-image log-odds."""

    @classmethod
    def from_ontology(cls, ontology, tags, categories):
        """Compile an open NPZ or array mapping, remapping both axes by name/category."""
        ids = ontology_index(ontology, tags, categories)

        def remap(key):
            pairs = ids[ontology[key]]
            return pairs[(pairs >= 0).all(1)]

        framing = list(ontology["framing_tags"])
        order = [framing.index(name) for name in FRAMING]
        return cls(tags, categories=categories, hard_edges=remap("E_hard"),
                   soft_edges=remap("E_soft"), character_ips=remap("character_copyright"),
                   repulsion=ontology["J_ij"][np.ix_(order, order)])

    def __init__(self, tags, *, categories=None, hard_edges=(), soft_edges=(),
                 character_ips=None, repulsion=_DEFAULT_J):
        self.tags = tuple(tags)
        self.index = {t: i for i, t in enumerate(self.tags)}
        if len(self.index) != len(self.tags):
            raise ValueError("duplicate canonical tags")

        def edges(pairs):
            for a, b in pairs:
                if isinstance(a, str):
                    if a not in self.index or b not in self.index:
                        continue
                    a, b = self.index[a], self.index[b]
                if categories is not None and categories[a] == "character" and categories[b] == "general":
                    raise ValueError("character appearance is not an implication")
                yield a, b

        # The long family occupies a single subject slot. Its implications
        # also hold for partial vocabularies and decoders without an ontology.
        family = reversed(HAIR_LENGTH[_LONG:])
        self.long_hair = np.array([self.index[t] for t in family if t in self.index], int)
        nested = zip(self.long_hair, self.long_hair[1:])
        self.graph = ImplicationDAG(len(tags), chain(edges(hard_edges), nested), edges(soft_edges))
        self.frames = FramingQUBO(repulsion)
        self.identity = None if categories is None else IdentityGraph(
            self.index, categories, () if character_ips is None else character_ips)
        self.groups = {}
        for group in (COUNT_TAGS, HAIR_LENGTH, BREAST_SIZE, EYE_COLORS, FRAMING):
            columns = np.array([self.index.get(t, -1) for t in group])
            positions = np.flatnonzero(columns >= 0)
            self.groups[group] = positions, columns[positions]
        # Some ordinal states are also ontology subclasses: absurdly long ->
        # very long -> long. Keep their implications for closure, but don't
        # spend another subject's attribute slot on a derived superclass.
        self.ordinal_parents = {}
        for group in (HAIR_LENGTH, BREAST_SIZE):
            cols = self.groups[group][1]
            for a, b, soft in reversed(self.graph.layers):
                nested = ~soft & np.isin(a, cols) & np.isin(b, cols)
                for child, parent in zip(a[nested], b[nested]):
                    ancestors = self.ordinal_parents.setdefault(child, set())
                    ancestors.add(parent)
                    ancestors.update(self.ordinal_parents.get(parent, ()))
        pos, _ = self.groups[COUNT_TAGS]
        missing = np.ones(15, bool)
        missing[pos[pos < 15]] = False
        self.has_exact_counts = not missing.all()
        self.aggregate_only = []
        # With only an aggregate and no exact plural label, use the minimum
        # plural count internally. Only columns in the vocabulary are emitted.
        for name, start, end in (("multiple_girls", 1, 6), ("multiple_boys", 7, 12),
                                 ("multiple_others", 13, 15)):
            if name in self.index and missing[start:end].all():
                missing[start] = False
                self.aggregate_only.append(COUNT_TAGS.index(name))
        self.count_evidence = not missing.all()
        self.valid = _LEGAL & ~_COUNT_DESIGN[:, :15][:, missing].any(1)
        if "solo" not in self.index:
            self.valid &= _s == 0

    def _counts(self, m):
        slots, cols = self.groups[COUNT_TAGS]
        inputs = np.zeros(len(COUNT_TAGS))
        inputs[slots] = m[cols]
        valid = self.valid
        if self.aggregate_only:
            if not self.has_exact_counts and not (inputs[self.aggregate_only] > 0).any():
                return None
            # A neutral aggregate must not create a free, unobserved count
            # that outscores the available (possibly negative) exact labels.
            for slot in self.aggregate_only:
                if inputs[slot] <= 0:
                    valid = valid & ~_COUNT_OUTPUT[:, slot]
        k = solve_subjects(inputs, valid)
        active = _COUNT_OUTPUT[k, slots]
        m[cols] = np.where(active, np.maximum(0., m[cols]), -np.inf)
        g, b, o, s = SUBJECT_STATES[k]
        return Subjects(int(g), int(b), int(o), bool(s))

    def _clique(self, m, group, limit, smooth):
        positions, cols = self.groups[group]
        if not cols.size:
            return
        scores = m[cols]
        buckets = np.minimum(positions, _LONG) if group == HAIR_LENGTH else positions
        if smooth:
            padded = np.zeros(len(group) + 2)
            padded[positions + 1] = np.maximum(0., scores + 1)
            bonus = .15 * (padded[positions] + padded[positions + 2])
            # A parent alone cannot promote a more specific length.
            bonus[(positions != buckets) & (scores < 0)] = 0.
            scores += bonus
        if limit < len(cols):
            best = np.full(len(group), -np.inf)
            np.maximum.at(best, buckets, scores)
            keep = np.zeros(len(group), bool)
            keep[np.argsort(-best, kind="stable")[:limit]] = True
            scores[~keep[buckets]] = -np.inf
        m[cols] = scores

    def decode(self, logits, thresholds=0., *, use_veto=True, use_closure=True,
               use_hard=True, use_soft=True, use_counts=True, use_cliques=True, use_smoothing=True,
               use_framing=True, use_identity=True, use_shield=True, use_coupling=True,
               identity_evidence=None) -> Decoded:
        z = np.asarray(logits)
        if z.shape != (len(self.tags),):
            raise ValueError("expected one logit per canonical tag")
        tau = np.broadcast_to(np.asarray(thresholds, dtype=np.result_type(z, np.float32)), z.shape)
        original = z - tau
        m = original.copy()
        if use_veto:
            # A positive subtype is itself evidence for the parent. A missing
            # long-hair signal must not veto the only positive extension.
            if len(self.long_hair) > 1:
                original[self.long_hair] = np.maximum.accumulate(original[self.long_hair])
            self.graph.veto(m, original)

        def probability(name):
            i = self.index.get(name)
            return float(expit(z[i])) if i is not None else 0.

        subjects = self._counts(m) if use_counts and self.count_evidence else None
        solo = subjects.solo if subjects else probability("solo") >= .5
        count = subjects.n_subjects if subjects else 1
        if use_cliques:
            self._clique(m, HAIR_LENGTH, count, use_smoothing)
            eligible = subjects is None or subjects.girls or subjects.others
            self._clique(m, BREAST_SIZE, count if eligible else 0, use_smoothing)
            eyes = 0 if solo and probability("closed_eyes") >= .75 else count
            self._clique(m, EYE_COLORS, eyes * (2 if probability("heterochromia") >= .35 else 1), False)
        if use_framing:
            positions, cols = self.groups[FRAMING]
            if cols.size:
                scores = np.full(6, -1.)
                scores[positions] = m[cols]
                chosen = self.frames.solve(scores, count, probability("comic"), probability("multiple_views"))
                m[cols[~chosen[positions]]] = -np.inf
        if use_identity and self.identity is not None:
            self.identity.apply(m, tau, count, original=probability("original"),
                                use_shield=use_shield, use_coupling=use_coupling,
                                **(identity_evidence or {}))
        derived = {}
        if use_closure and self.graph.layers:
            blocked = np.isneginf(m)
            ancestors = set()
            if use_hard and use_cliques:
                for child, parents in self.ordinal_parents.items():
                    if m[child] >= 0:
                        ancestors.update(p for p in parents if blocked[p])
                for parent in ancestors:
                    blocked[parent] = False
            self.graph.close(m, use_hard=use_hard, use_soft=use_soft, blocked=blocked)
            if use_cliques and len(self.long_hair) > 1:
                # Keep one factor state for contradiction scoring. All other
                # supported lengths remain in closed_margins for output/F1.
                best = self.long_hair[m[self.long_hair].argmax()]
                ancestors.update(i for i in self.long_hair if i != best)
            for parent in ancestors:
                if m[parent] >= 0:
                    derived[int(parent)] = float(m[parent])
                    m[parent] = -np.inf
        return Decoded(m, subjects, derived)
