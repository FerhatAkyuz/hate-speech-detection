"""HateXplain kayıtlarını `Post` nesnelerine ve train/val/test bölünmelerine dönüştürür."""

from __future__ import annotations

import csv
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .labels import LabelScheme, get_scheme
from .preprocessing import DEFAULT_DROP, clean_tokens

logger = logging.getLogger(__name__)

# HateXplain makalesinin yanlılık değerlendirmesinde kullandığı 10 topluluk.
BIAS_COMMUNITIES = (
    "African", "Islam", "Jewish", "Homosexual", "Women",
    "Refugee", "Arab", "Caucasian", "Asian", "Hispanic",
)  # fmt: skip


@dataclass
class Post:
    id: str
    tokens: list[str]
    label: int
    rationale: list[int]  # kelime düzeyinde 0/1, len == len(tokens)
    targets: list[str] = field(default_factory=list)
    raw_labels: list[str] = field(default_factory=list)
    has_rationale: bool = False
    source: str = "hatexplain"

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def aggregate_rationale(rationales: list[list[int]], n_tokens: int, mode: str = "majority") -> list[int]:
    """Gerekçe veren etiketleyicilerin maskelerini tek maskeye indirger.

    HateXplain'de gerekçeyi yalnızca gönderiyi toksik bulan etiketleyiciler verir (2 ya da 3 kişi).
      majority: gerekçe verenlerin katı çoğunluğu (2/2, 2/3, 3/3)
      any:      en az bir kişi
      all:      herkes
    """
    if not rationales:
        return [0] * n_tokens
    n = len(rationales)
    sums = [0] * n_tokens
    for r in rationales:
        for i in range(min(n_tokens, len(r))):
            sums[i] += int(r[i])
    if mode == "majority":
        return [1 if s * 2 > n else 0 for s in sums]
    if mode == "any":
        return [1 if s >= 1 else 0 for s in sums]
    if mode == "all":
        return [1 if s == n else 0 for s in sums]
    raise ValueError(f"Bilinmeyen gerekçe birleştirme modu: {mode!r}")


def aggregate_targets(annotators: list[dict], min_votes: int = 2) -> list[str]:
    """En az `min_votes` etiketleyicinin seçtiği hedef topluluklar ('None' hariç)."""
    c = Counter(t for a in annotators for t in set(a.get("target") or []) if t and t != "None")
    return sorted(t for t, n in c.items() if n >= min_votes)


def parse_post(
    post_id: str,
    item: dict,
    scheme: LabelScheme,
    rationale_mode: str = "majority",
    drop: tuple[str, ...] = DEFAULT_DROP,
) -> Post | None:
    raw_labels = [a["label"] for a in item["annotators"]]
    label = scheme.aggregate(raw_labels)
    if label is None:
        return None
    raw_tokens = item["post_tokens"]
    rationales = item.get("rationales") or []
    has_rationale = any(sum(r) > 0 for r in rationales)
    if scheme.is_toxic(label):
        rationale = aggregate_rationale(rationales, len(raw_tokens), rationale_mode)
    else:
        rationale = [0] * len(raw_tokens)
    tokens, rationale = clean_tokens(raw_tokens, rationale, drop=drop)
    if not tokens:
        return None
    return Post(
        id=post_id,
        tokens=tokens,
        label=label,
        rationale=rationale,
        targets=aggregate_targets(item["annotators"]),
        raw_labels=raw_labels,
        has_rationale=has_rationale,
    )


@dataclass
class SplitStats:
    total: int = 0
    kept: int = 0
    no_majority: int = 0
    empty_after_cleaning: int = 0
    toxic_without_rationale: int = 0


def build_splits(
    data: dict,
    divisions: dict,
    scheme: LabelScheme | str = "binary",
    rationale_mode: str = "majority",
    drop: tuple[str, ...] = DEFAULT_DROP,
    drop_toxic_without_rationale: bool = True,
) -> tuple[dict[str, list[Post]], dict[str, SplitStats]]:
    """Resmi train/val/test bölünmelerini üretir.

    Kalite filtresi (gerekçesi olmayan toksik örnekleri atmak) YALNIZCA train'e uygulanır.
    val/test'ten yalnızca çoğunluk etiketi olmayan ya da temizlikten sonra boş kalan
    gönderiler çıkar; bunlar istatistiklerde raporlanır.
    """
    if isinstance(scheme, str):
        scheme = get_scheme(scheme)
    splits: dict[str, list[Post]] = {}
    stats: dict[str, SplitStats] = {}
    for split in ("train", "val", "test"):
        st = SplitStats()
        posts = []
        for pid in divisions[split]:
            st.total += 1
            item = data[pid]
            if scheme.aggregate([a["label"] for a in item["annotators"]]) is None:
                st.no_majority += 1
                continue
            post = parse_post(pid, item, scheme, rationale_mode, drop)
            if post is None:
                st.empty_after_cleaning += 1
                continue
            if (
                split == "train"
                and drop_toxic_without_rationale
                and scheme.is_toxic(post.label)
                and not post.has_rationale
            ):
                st.toxic_without_rationale += 1
                continue
            posts.append(post)
        st.kept = len(posts)
        splits[split], stats[split] = posts, st
    return splits, stats


# Sentetik veri dosyasındaki kodlama: 0 = normal, 1 = offensive, 2 = hatespeech
_SYNTHETIC_RAW = {0: "normal", 1: "offensive", 2: "hatespeech"}


def load_synthetic(path: str | Path, scheme: LabelScheme | str = "binary") -> list[Post]:
    if isinstance(scheme, str):
        scheme = get_scheme(scheme)
    posts = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter=";")):
            tokens = row["text"].lower().split()
            raw = _SYNTHETIC_RAW[int(row["old_label"])]
            posts.append(
                Post(
                    id=f"synthetic_{i}",
                    tokens=tokens,
                    label=scheme.raw_to_id[raw],
                    rationale=[0] * len(tokens),
                    raw_labels=[raw],
                    source="synthetic",
                )
            )
    return posts


def label_distribution(posts: list[Post], scheme: LabelScheme) -> dict[str, int]:
    c = Counter(p.label for p in posts)
    return {name: c.get(i, 0) for i, name in enumerate(scheme.names)}
