"""Etiket şemaları.

İkili şema:      0 = normal, 1 = toxic (hatespeech + offensive)
Üç sınıflı şema: 0 = normal, 1 = offensive, 2 = hatespeech

Her iki şemada da 0 = normal olduğundan "toksiklik olasılığı" = 1 - P(normal)
olarak tanımlanır; yanlılık metrikleri ve açıklamalar bu ortak skoru kullanır.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

RAW_LABELS = ("normal", "offensive", "hatespeech")
NORMAL_ID = 0


@dataclass(frozen=True)
class LabelScheme:
    name: str
    names: tuple[str, ...]
    raw_to_id: dict[str, int]

    @property
    def num_labels(self) -> int:
        return len(self.names)

    @property
    def id2label(self) -> dict[int, str]:
        return dict(enumerate(self.names))

    @property
    def label2id(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}

    def is_toxic(self, label_id: int) -> bool:
        return label_id != NORMAL_ID

    def aggregate(self, raw_labels: list[str]) -> int | None:
        """Etiketleyici oylarını şemaya çevirip katı çoğunluğu döndürür; çoğunluk yoksa None."""
        if not raw_labels:
            return None
        ids = [self.raw_to_id[label] for label in raw_labels]
        label, count = Counter(ids).most_common(1)[0]
        return label if count * 2 > len(ids) else None


BINARY = LabelScheme(
    name="binary",
    names=("normal", "toxic"),
    raw_to_id={"normal": 0, "offensive": 1, "hatespeech": 1},
)

THREE_CLASS = LabelScheme(
    name="three_class",
    names=("normal", "offensive", "hatespeech"),
    raw_to_id={"normal": 0, "offensive": 1, "hatespeech": 2},
)

SCHEMES = {s.name: s for s in (BINARY, THREE_CLASS)}


def get_scheme(name: str) -> LabelScheme:
    try:
        return SCHEMES[name]
    except KeyError as e:
        raise ValueError(f"Bilinmeyen etiket şeması: {name!r} (seçenekler: {list(SCHEMES)})") from e
