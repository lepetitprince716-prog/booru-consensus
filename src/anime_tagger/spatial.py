"""Compile chirality and per-view permissions once, then pool a single model's views."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .views import View, horizontal_flip
from .vocab import canonicalize_tag

# The 2026 union contains the drive pair, not most of the anatomical pairs.
# Never infer a swap from names (e.g. Left and Right in Atomic Heart).
SWAPS = tuple((tag, tag.replace("left", "right")) for tag in """
left-hand_drive facing_left looking_left looking_to_the_left looking_to_left light_from_left
eyepatch_on_left_eye left_eye_covered hair_over_left_eye mole_under_left_eye scar_on_left_eye
holding_with_left_hand raised_left_arm raised_left_hand raised_left_leg left_hand_up left_arm_up
left_leg_up left_eye_closed closed_left_eye
""".split())
_NO_FLIP = frozenset("""
sign text english_text japanese_text chinese_text korean_text cyrillic_text artist_name
copyright_name copyright_notice twitter_username web_address email_address qr_code watermark
signature dated numbered clock calendar number numbers letter letters logo speech_bubble
sound_effects comic 4koma manga reading left-to-right right-to-left left-to-right_manga
right-to-left_comic left-handed right-handed kimono right-over-left_kimono
playing_guitar playing_violin drawing_bow sword_at_side guitar violin bow_(weapon)
""".split())
_SCRIPT = re.compile(
    r"(?<![a-z0-9])(?:text|written|writing|lettering|letters?|numbers?|username|watermark|"
    r"signature|logo|sign|signboard|script|kanji|hiragana|katakana|speech_bubble|sound_effects?|"
    r"comic|4koma|manga|clock|calendar|kimono|guitar|violin|bow_\(weapon\)|handed)(?![a-z0-9])"
)
_DIRECTION = re.compile(r"(?<![a-z0-9])(?:left|right)(?![a-z0-9])")
_LEFT_BODY = re.compile(r"(?:^|_)left_(?:eye|hand|arm|leg|foot|ear|cheek|shoulder|wrist|"
                        r"ankle|thigh|knee|elbow|finger|palm|breast|side)(?:_|$)")
HAIR_LENGTH = ("bald", "very_short_hair", "short_hair", "medium_hair", "long_hair",
               "very_long_hair", "absurdly_long_hair")
COLORS = "blue red green brown yellow grey gray black white silver gold pink orange purple aqua violet amber multicolored".split()
EYE_COLORS = tuple(color + "_eyes" for color in COLORS)
_HEAD = frozenset("""heterochromia eyelashes eyeshadow bags_under_eyes wink one_eye_closed blush
tears sweatdrop fang sharp_teeth tongue_out parted_lips lipstick mole_under_eye freckles facial_mark
glasses sunglasses eyepatch monocle hairclip hair_ribbon hair_flower hairband ahoge animal_ears horns
halo crown hat earrings choker collar necklace hair_ornament smile open_mouth closed_mouth pupils
sidelocks hair_between_eyes hair_over_one_eye looking_at_viewer closed_eyes blush_stickers
eyebrows_visible_through_hair frown grin teeth hair_bow ear_piercing""".split())
_HAND = frozenset("""gloves fingerless_gloves wrist_cuffs bracelet watch ring nail_polish claws v
thumbs_up middle_finger pointing finger_gun heart_hands clenched_hand holding_phone holding_cup
holding_pen holding_cigarette holding_wand holding_fan extra_digits fewer_digits bad_hands
hand_up hands_up holding hand_on_own_face hand_on_own_chest fingernails""".split())
_FOOT = frozenset("""barefoot toes soles toenail_polish anklet socks ankle_socks bobby_socks kneehighs
thighhighs pantyhose shoes boots high_heels sandals loafers mary_janes sneakers slippers geta bad_feet""".split())
_TILE = frozenset("""dress skirt pleated_skirt shirt pants jacket coat shorts bikini swimsuit uniform
school_uniform serafuku ribbon bow belt weapon sword katana bag umbrella standing sitting lying cat
dog flower holding_sword wings tail necktie armor signature watermark logo sign holding_sign
bare_shoulders long_sleeves short_sleeves sleeveless off_shoulder thighs""".split())
_LOCKED = frozenset("""solo solo_focus multiple_girls multiple_boys multiple_others no_humans couple
trio group crowd close-up portrait upper_body cowboy_shot full_body lower_body wide_shot feet_out_of_frame
head_out_of_frame from_above from_below from_behind dutch_angle pov indoors outdoors day night sky
comic 4koma multiple_views reference_sheet monochrome greyscale border letterboxed general sensitive
questionable explicit safe nsfw scenery landscape from_side from_front backlighting sunlight
silhouette dramatic_lighting light_rays dusk dawn sunset full_color multiple_panels
close_up extreme_close-up panorama foreshortening""".split())
_COUNT = re.compile(r"\d+\+?(?:girl|boy|other|person|people|human)s?")
_DAMPING = {"head": .8, "hand": .7, "foot": .7, "tile": .65}


@dataclass(frozen=True)
class Chirality:
    permutation: np.ndarray
    alpha0: np.ndarray
    alpha1: np.ndarray
    classes: np.ndarray

    @cached_property
    def _blend_plan(self):
        flipped = self.alpha1 / (self.alpha0 + self.alpha1)
        swapped = np.flatnonzero(self.permutation != np.arange(len(flipped)))
        return flipped, swapped, np.flatnonzero(self.alpha1 == 0)

    def blend(self, original, flipped):
        # Keep the full-vocabulary path contiguous. Only gather the few
        # asymmetric columns instead of permuting an entire logit vector.
        weight, swapped, excluded = self._blend_plan
        original, flipped = np.asarray(original), np.asarray(flipped)
        aligned = np.array(flipped, dtype=np.result_type(original, flipped, np.float32), copy=True)
        aligned[..., swapped] = aligned[..., self.permutation[swapped]]
        aligned[..., excluded] = original[..., excluded]
        return original + weight * (aligned - original)


def build_chirality(tags, categories=None, pairs=SWAPS) -> Chirality:
    tags = tuple(map(canonicalize_tag, tags))
    n = len(tags)
    partner = np.arange(n)
    classes = np.full(n, "C_inv", dtype="U12")
    a, b = np.ones(n, np.float32), np.full(n, .85, np.float32)
    index, anatomical = {}, []
    for i, t in enumerate(tags):
        cat = "general" if categories is None else categories[i]
        if t in _NO_FLIP or _SCRIPT.search(t):
            b[i], classes[i] = 0., "C_no-flip"
            continue
        if _DIRECTION.search(t):
            b[i], classes[i] = 0., "C_no-flip"
            if pairs is SWAPS and _LEFT_BODY.search(t):
                anatomical.append((t, t.replace("left_", "right_", 1)))
        elif cat == "character":
            a[i], b[i], classes[i] = .78, .22, "C_asym-char"
        if cat == "general":
            index[t] = i
    for left, right in (*pairs, *anatomical):
        if left in index and right in index:
            i, j = index[left], index[right]
            partner[i], partner[j] = j, i
            b[[i, j]], classes[[i, j]] = .85, "C_swap"
    if not np.array_equal(partner[partner], np.arange(n)):
        raise ValueError("conflicting chirality pairs")
    return Chirality(partner, a, b, classes)


def predict_view_batches(tagger, images, batch_size=None):
    """One vectorized call unless constrained by the caller or the model."""
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    limit = getattr(tagger, "max_batch_size", None)
    step = min(batch_size or len(images), limit or len(images))
    if not len(images):
        return
    for start in range(0, len(images), step):
        yield tagger.predict_batch(images[start:start + step])


def predict_chirality_batch(tagger, images, chirality=None, *, batch_size=None):
    """Return [B,V] original and blended logits, preserving native column order."""
    images = list(images)
    if chirality is None:
        chirality = build_chirality(tagger.tags, getattr(tagger, "categories", None))
    if not images:
        empty = np.empty((0, len(chirality.permutation)), np.float32)
        return empty, empty.copy()
    views = images + [horizontal_flip(im) for im in images]
    parts = [p.logits for p in predict_view_batches(tagger, views, batch_size)]
    logits = parts[0] if len(parts) == 1 else np.concatenate(parts)
    orig, flip = np.split(logits, 2)
    return orig, chirality.blend(orig, flip)


def build_routing_masks(tags, categories=None, *, tile_tags=(), tile_height=1., tile_area=1.):
    """Boolean allowlists. Unknown tags stay global until assigned a route."""
    masks = {k: np.zeros(len(tags), bool) for k in _DAMPING}
    tile = _TILE.union(tile_tags)
    for i, t in enumerate(map(canonicalize_tag, tags)):
        cat = "general" if categories is None else categories[i]
        if (t in _LOCKED or cat == "rating" or _COUNT.fullmatch(t)
                or t.startswith(("rating:", "rating_", "artist:", "meta:", "cropped_", "multiple_"))
                or t.endswith(("_background", "_out_of_frame", "_focus", "_shot", "_view",
                               "_lighting", "_comic", "_4koma"))):
            continue
        if cat in {"character", "copyright"}:
            masks["tile"][i] = tile_area >= .40
        elif cat == "general":
            if t in HAIR_LENGTH:
                masks["tile"][i] = tile_height >= .70
            elif t in _HEAD or t.endswith(("_eyes", "_pupils", "_ears", "_glasses", "_earrings",
                                         "_choker", "_hair_ornament")):
                masks["head"][i] = True
            elif t in _HAND or t.endswith(("_nails", "_gloves")):
                masks["hand"][i] = True
            elif t in _FOOT or t.endswith(("_socks", "_boots", "_shoes")):
                masks["foot"][i] = True
            elif t in tile or t.endswith(("_dress", "_shirt", "_skirt", "_jacket", "_sign", "_ribbon")):
                masks["tile"][i] = True
    return masks


def damped_logsumexp(base, crops, scores, *, damping, floor=-1.4, beta=1.6, eta=.5):
    """Carbon: log(1 + sum(expm1(beta*delta))) / beta, stable even at +1000."""
    if not len(crops):
        return base
    crops = np.asarray(crops)
    crops = crops.astype(np.result_type(crops, np.float32), copy=False)
    weight = np.asarray(scores)[:, None]**eta
    x = beta * weight * np.maximum(0., crops - np.maximum(base, floor))
    peak = x.max(0)
    # The overwhelming majority of a tile's permitted tags do not clear
    # the evidence floor. Don't evaluate exponentials for those columns.
    active = np.flatnonzero(peak > 0)
    result = np.array(base, dtype=np.result_type(base, x), copy=True)
    if not active.size:
        return result
    x, peak = x[:, active], peak[active]
    # Factor out the largest exponential; -expm1(-x) is exact at x=0.
    scaled = np.sum(np.exp(x - peak) * -np.expm1(-x), axis=0)
    result[active] += (damping / beta) * (peak + np.log(np.exp(-peak) + scaled))
    return result


def zero_anchored(x):
    x = np.asarray(x)
    positive = np.maximum(x, 0.)
    # softplus(x) - log(2) = x + log((1 + exp(-x)) / 2) for x >= 0.
    return np.maximum(0., positive + np.log1p(.5 * np.expm1(-positive)))


def null_residual(base, crops, scores, temperature=.5):
    """Raw d_t on the permitted crops; use the same function on held-out negatives."""
    q, crops = np.asarray(scores), np.asarray(crops)
    valid = q > 0
    if not valid.any():
        return np.zeros_like(base)
    if not valid.all():
        q, crops = q[valid], crops[valid]
    if len(q) == 1:
        return crops[0] - base
    peak = crops.max(0)
    total = np.einsum("i,ij->j", q, np.exp((crops - peak) / temperature))
    return peak - base + temperature * np.log(total / q.sum())


def fit_null_margins(residuals, negatives, counts, *, groups=None, max_count=8,
                     min_samples=20, quantile=.95, fallback=.75):
    """Fit one region type. Returns [K+1,V] margins; counts may vary per tag."""
    d, mask = np.asarray(residuals), np.asarray(negatives, bool)
    n, v = d.shape
    k = np.asarray(counts)
    if k.shape == (n,):
        k = k[:, None]
    k = np.broadcast_to(k, d.shape)
    groups = np.zeros(v, int) if groups is None else np.asarray(groups)
    out = np.full((max_count + 1, v), fallback, float)
    for num in range(1, max_count + 1):
        valid = mask & (k == num)
        for g in np.unique(groups):
            cols = np.flatnonzero(groups == g)
            pooled = d[:, cols][valid[:, cols]]
            if pooled.size:
                out[num, cols] = np.quantile(pooled, quantile)
        rich = np.flatnonzero(valid.sum(0) >= min_samples)
        if rich.size:
            samples = np.where(valid[:, rich], d[:, rich], np.nan)
            out[num, rich] = np.nanquantile(samples, quantile, axis=0)
    return out


class SpatialRouter:
    """One router per model vocabulary. Routes are disjoint across ROI types."""

    def __init__(self, tags, categories=None, *, tile_tags=(), pairs=SWAPS):
        tags = tuple(map(canonicalize_tag, tags))
        self.chirality = build_chirality(tags, categories, pairs)
        self.masks = build_routing_masks(tags, categories, tile_tags=tile_tags)
        self._cols = {k: np.flatnonzero(v) for k, v in self.masks.items()}
        ix = self._cols["tile"]
        is_hair = np.array([tags[i] in HAIR_LENGTH for i in ix], bool)
        is_identity = (np.zeros(len(ix), bool) if categories is None else
                       np.isin(np.asarray(categories)[ix], ["character", "copyright"]))
        self._tiles = {
            (hair, identity): ix[(hair | ~is_hair) & (identity | ~is_identity)]
            for hair in (False, True) for identity in (False, True)
        }
        self._solo = tags.index("solo") if "solo" in tags else None
        self._eyes = np.array([i for i in self._cols["head"] if tags[i] in EYE_COLORS
                               or tags[i].endswith("_pupils") or tags[i] == "pupils"], int)

    def pool(self, logits, views: tuple[View, ...], *, mode="carbon", null_margins=None,
             use_flip=True, debleed=True, alpha=.5, cap=2., temperature=.5,
             floor=-1.4, beta=1.6, eta=.5):
        """Pool [views,V] logits. null_margins maps kind -> [count,V] fitted table."""
        z = np.asarray(logits)
        if not views or views[0].kind != "global" or z.shape != (len(views), len(self.chirality.alpha0)):
            raise ValueError("expected aligned [views,V] with global first")
        if mode not in {"carbon", "null", "off"}:
            raise ValueError("expected carbon, null or off")
        base = z[0]
        local = {k: [] for k in _DAMPING}
        for i, view in enumerate(views[1:], 1):
            if view.kind == "hflip":
                if use_flip:
                    base = self.chirality.blend(base, z[i])
            elif view.score > 0:
                local[view.kind].append(i)
        if mode == "off":
            return base
        out = base.astype(np.result_type(z, np.float32), copy=True)
        for kind, rows in local.items():
            ix = self._cols[kind]
            if not rows or not ix.size:
                continue
            if kind == "tile":
                # All planner tiles have the same native square size.
                _, _, w, h = views[0].box
                x, y, r, b = views[rows[0]].box
                ix = self._tiles[(b - y) >= .70 * h, (r - x) * (b - y) >= .40 * w * h]
            scores = np.array([views[i].score for i in rows], np.float32)
            # Only gather permitted columns: excluded evidence is equivalent
            # to -inf, without ever feeding -inf through a calibrator.
            crops = z[np.ix_(rows, ix)]
            if mode == "carbon":
                out[ix] = damped_logsumexp(base[ix], crops, scores, damping=_DAMPING[kind],
                                           floor=floor, beta=beta, eta=eta)
            else:
                d = null_residual(base[ix], crops, scores, temperature)
                margin = .75 if null_margins is None or kind not in null_margins else (
                    null_margins[kind][len(rows), ix])
                out[ix] += scores.max() * np.minimum(cap, alpha * zero_anchored(d - margin))
        heads = local["head"]
        if (debleed and self._solo is not None and base[self._solo] > np.log(9.)
                and len(heads) == 1 and views[heads[0]].score > .85):
            eyes = self._eyes
            out[eyes] = .2 * base[eyes] + .8 * z[heads[0], eyes]
        return out
