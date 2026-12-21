"""HateXplain verisini indirme, temizleme ve ikili (Toxic/Normal) etiketleme.

Bu modüldeki fonksiyonlar torch/transformers gerektirmez; böylece testler ve veri
kalite raporu hafif bir ortamda çalışabilir.

Etiket şeması:
    0 -> Toxic  (hatespeech + offensive)
    1 -> Normal
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

DATASET_URL = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json"
DIVISIONS_URL = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/post_id_divisions.json"

LABEL_TOXIC = 0
LABEL_NORMAL = 1
ID2LABEL = {LABEL_TOXIC: "Toxic", LABEL_NORMAL: "Normal"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

TOXIC_RAW_LABELS = {"hatespeech", "offensive"}

# Bir kelimenin "insan gerekçesi" sayılması için en az kaç etiketleyicinin
# işaretlemesi gerektiği. Eğitimde ve plausibility ölçümünde AYNI değer kullanılır.
RATIONALE_MIN_VOTES = 2

_URL_RE = re.compile(r"^(https?://|www\.)\S*$", re.IGNORECASE)
_MENTION_RE = re.compile(r"^@\w+$")
_DROP_TOKENS = {"<user>", "<url>"}


# --------------------------------------------------------------------------- #
# İndirme
# --------------------------------------------------------------------------- #
def load_raw(cache_dir: str | Path = "data/raw") -> tuple[dict, dict]:
    """HateXplain ham JSON dosyalarını indirir (varsa önbellekten okur)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for url in (DATASET_URL, DIVISIONS_URL):
        path = cache_dir / url.rsplit("/", 1)[-1]
        if not path.exists():
            import requests  # yalnızca indirme gerektiğinde

            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out[0], out[1]


# --------------------------------------------------------------------------- #
# Etiket ve gerekçe
# --------------------------------------------------------------------------- #
def binary_label(annotators: list[dict]) -> int:
    """Her etiketleyicinin oyunu önce ikiliye çevirir, sonra çoğunluğu alır.

    Eski kod 3 sınıf üzerinden `max(set(labels), key=labels.count)` alıyordu; 3 farklı
    etiket olduğunda sonuç `set` sırasına bağlıydı. Resmi bölünmelerde böyle örnek
    yok, ama bu sürüm her girdide deterministiktir ve ikili şemaya doğrudan uyar
    ([hatespeech, offensive, normal] -> 2/3 Toxic).
    """
    votes = [a["label"] in TOXIC_RAW_LABELS for a in annotators]
    return LABEL_TOXIC if sum(votes) * 2 > len(votes) else LABEL_NORMAL


def three_way_disagreement(annotators: list[dict]) -> bool:
    """3 etiketleyicinin de farklı (3 sınıflı) etiket verip vermediği."""
    return len({a["label"] for a in annotators}) == 3


def aggregate_rationale(
    rationales: list[list[int]], n_tokens: int, min_votes: int = RATIONALE_MIN_VOTES
) -> list[int]:
    """Etiketleyici gerekçelerini kelime düzeyinde tek bir 0/1 maskeye indirger."""
    if not rationales:
        return [0] * n_tokens
    sums = [0] * n_tokens
    for r in rationales:
        for i in range(min(n_tokens, len(r))):
            sums[i] += int(r[i])
    return [1 if s >= min_votes else 0 for s in sums]


# --------------------------------------------------------------------------- #
# Temizlik (token düzeyinde, gerekçe ile hizalı)
# --------------------------------------------------------------------------- #
def clean_tokens(tokens: list[str], rationale: list[int]) -> tuple[list[str], list[int]]:
    """Kullanıcı adı, URL ve mention token'larını atar; '#' işaretini kaldırır.

    Temizlik token listesi üzerinde yapılır ve gerekçe maskesinden aynı konumlar
    silinir. Böylece modelin gördüğü token'lar, LIME'ın açıkladığı kelimeler ve
    insan gerekçesi birebir aynı sırada kalır.
    """
    out_tokens: list[str] = []
    out_rat: list[int] = []
    for tok, r in zip(tokens, rationale):
        t = tok.strip()
        if not t or t.lower() in _DROP_TOKENS or _URL_RE.match(t) or _MENTION_RE.match(t):
            continue
        if t.startswith("#") and len(t) > 1:
            t = t[1:]
        t = re.sub(r"\s+", "_", t)  # token içinde boşluk kalmasın (text.split() ile hizalı)
        out_tokens.append(t)
        out_rat.append(int(r))
    return out_tokens, out_rat


def build_example(post_id: str, item: dict) -> dict:
    """Ham bir HateXplain kaydını eğitimde kullanılacak sözlüğe çevirir."""
    raw_tokens = item["post_tokens"]
    label = binary_label(item["annotators"])
    if label == LABEL_TOXIC:
        rationale = aggregate_rationale(item.get("rationales") or [], len(raw_tokens))
    else:
        rationale = [0] * len(raw_tokens)
    tokens, rationale = clean_tokens(raw_tokens, rationale)
    return {
        "id": post_id,
        "tokens": tokens,
        "text": " ".join(tokens),
        "label": label,
        "rationale": rationale,
        "raw_labels": [a["label"] for a in item["annotators"]],
        "has_annotator_rationale": bool(item.get("rationales"))
        and any(sum(r) > 0 for r in item["rationales"]),
    }


def build_splits(
    data: dict,
    divisions: dict,
    drop_toxic_without_rationale: bool = True,
) -> dict[str, list[dict]]:
    """train/val/test listelerini üretir.

    Not: Resmi bölünmeler 3 farklı etiketli ("undecided") gönderileri zaten içermez,
    bu yüzden eski "anlaşmazlık temizliği" burada gereksizdir.

    Kalite filtresi YALNIZCA train setine uygulanır; val/test resmi bölünmeyle
    aynı kalır (yalnızca temizlik sonrası tamamen boş kalan gönderiler atılır).
    """
    splits: dict[str, list[dict]] = {}
    for split in ("train", "val", "test"):
        examples = []
        for pid in divisions[split]:
            ex = build_example(pid, data[pid])
            if not ex["tokens"]:
                continue
            if (
                split == "train"
                and drop_toxic_without_rationale
                and ex["label"] == LABEL_TOXIC
                and not ex["has_annotator_rationale"]
            ):
                continue
            examples.append(ex)
        splits[split] = examples
    return splits


# --------------------------------------------------------------------------- #
# Sentetik veri
# --------------------------------------------------------------------------- #
# synthetic.csv'deki eski 3 sınıflı kodlama: 0=Normal, 1=Offensive, 2=Hate
_SYNTHETIC_TO_BINARY = {0: LABEL_NORMAL, 1: LABEL_TOXIC, 2: LABEL_TOXIC}


def load_synthetic(path: str | Path = "data/synthetic.csv") -> list[dict]:
    examples = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter=";")):
            tokens = row["text"].split()
            label = _SYNTHETIC_TO_BINARY[int(row["old_label"])]
            examples.append(
                {
                    "id": f"synthetic_{i}",
                    "tokens": tokens,
                    "text": " ".join(tokens),
                    "label": label,
                    "rationale": [0] * len(tokens),
                    "raw_labels": [],
                    "has_annotator_rationale": False,
                }
            )
    return examples


# --------------------------------------------------------------------------- #
# Özet
# --------------------------------------------------------------------------- #
def label_counts(examples: Iterable[dict]) -> dict[str, int]:
    c = Counter(ex["label"] for ex in examples)
    return {ID2LABEL[k]: c.get(k, 0) for k in ID2LABEL}
