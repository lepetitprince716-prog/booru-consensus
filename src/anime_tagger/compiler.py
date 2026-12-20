"""Deterministic caption serialization from selected canonical tags, not raw logits."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from .decoder import COUNT_TAGS, FRAMING

_ANCHORS = frozenset((*COUNT_TAGS, *FRAMING, "solo_focus", "multiple_views", "comic"))
_ADMIN = frozenset("""tagme commentary md5_mismatch duplicate sample_watermark commission
weibo_username twitter_username""".split())
_RENDER = frozenset("""sketch lineart impasto painterly cel_shading flat_color thick_outlines
no_lineart halftone screentones chromatic_aberration anime_coloring anime_screencap game_cg
retro_artstyle realistic photorealistic monochrome greyscale rough traditional_media digital_media
3d watercolor oil_painting soft_shading hard_shading thin_lines thick_lines""".split())
_QUALITY = re.compile(
    r"(?<![a-z0-9])(?:masterpiece|quality|score(?:[_-]?\d+)?|aesthetic|"
    r"absurdres|highres|lowres|newest)(?![a-z0-9])"
)
_RATINGS = {"general": "safe", "safe": "safe", "sensitive": "sensitive",
            "questionable": "nsfw", "nsfw": "nsfw", "explicit": "explicit"}


def _normalize(tag):
    if "," in tag or not tag.strip():
        raise ValueError("expected a single nonempty tag, not a caption")
    return "_".join(tag.lower().split())


def _emoticon(tag):
    return not any(c.isalnum() for c in tag) or re.fullmatch(r"([a-z0-9])_+\1", tag)


def _format(tag):
    return tag if _emoticon(tag) else tag.replace("_", " ")


def _admin(t):
    return (t in _ADMIN or t.startswith("commentary_") or t.endswith("_request")
            or (t.startswith("bad_") and t.endswith("_id")))


class TagCompiler:
    """Compile a reusable alias/implication graph; no full-vocab scan per caption."""

    def __init__(self, implications=(), *, aliases=None, anchors=_ANCHORS):
        self.aliases = {_normalize(a): _normalize(b) for a, b in (aliases or {}).items()}
        self.anchors = frozenset(anchors)
        self.parents = {}
        self._closure = {}
        for child, parent in implications:
            child, parent = self.resolve(child), self.resolve(parent)
            if child != parent:
                self.parents.setdefault(child, set()).add(parent)
        for child in self.parents:
            self._ancestors(child, set())

    def resolve(self, name):
        t = _normalize(name)
        seen = set()
        while t in self.aliases and self.aliases[t] != t:
            if t in seen:
                raise ValueError("cyclic tag alias")
            seen.add(t)
            t = self.aliases[t]
        return t

    def _ancestors(self, t, path):
        if t in self._closure:
            return self._closure[t]
        if t in path:
            raise ValueError("cyclic implication")
        path.add(t)
        parents = set(self.parents.get(t, ()))
        for parent in self.parents.get(t, ()):
            parents.update(self._ancestors(parent, path))
        path.remove(t)
        self._closure[t] = parents
        return parents

    def compile(self, tags: Iterable[str] | Mapping[str, float], *, mode="danbooru_closed",
                rating=None, characters=(), copyrights=(), lora_mode=None) -> str:
        """Specify a rating separately; never infer a default from a missing head."""
        if mode not in {"danbooru_closed", "minimal_pruned", "anima_s4"}:
            raise ValueError("unknown caption mode")
        if lora_mode not in {None, "style"}:
            raise ValueError("unknown LoRA mode")
        anima = mode == "anima_s4"
        scores = {}
        slots = {}

        def add(names, slot):
            items = names.items() if isinstance(names, Mapping) else ((t, 0.) for t in names)
            for name, score in items:
                t = self.resolve(name)
                scores[t] = max(scores.get(t, -float("inf")), score)
                slots[t] = min(slots.get(t, 4), slot)

        add(tags, 4)
        add(characters, 2)
        add(copyrights, 3)
        for t in list(scores):
            artist = t.startswith(("@", "artist:")) and not _emoticon(t)
            if _admin(t) or (anima and (_QUALITY.search(t) or t.startswith(("rating:", "rating_"))
                                        or t in _RATINGS or artist)):
                del scores[t]
            elif lora_mode == "style" and (t in _RENDER or artist
                                            or t.endswith(("_(medium)", "_(style)", "_shading",
                                                           "_outlines", "_coloring"))):
                del scores[t]
        if mode == "danbooru_closed":
            for t, score in list(scores.items()):
                for parent in self._closure.get(t, ()):
                    if not _admin(parent):
                        scores[parent] = max(scores.get(parent, -float("inf")), score)
        else:
            implied = set()
            for t in scores:
                implied.update(self._closure.get(t, ()))
            for t in implied - self.anchors:
                scores.pop(t, None)

        def key(t):
            if t in COUNT_TAGS:
                return 1, COUNT_TAGS.index(t), t
            return slots.get(t, 4), -scores[t], t

        words = sorted(scores, key=key)
        if rating is not None:
            r = _normalize(rating).removeprefix("rating:")
            if r not in _RATINGS:
                raise ValueError("unknown rating")
            words.insert(0, _RATINGS[r] if anima else r)
        return ", ".join(_format(t) for t in words) if anima else ", ".join(words)


def compile_tags(tags, *, implications=(), aliases=None, **options):
    return TagCompiler(implications, aliases=aliases).compile(tags, **options)
