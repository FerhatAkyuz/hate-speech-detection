"""Açıklama kalitesi metrikleri (ERASER / HateXplain).

Plausibility (insan gerekçesiyle uyum):
    token_f1    : top-k kelime maskesi ile gerekçe maskesi arasında kelime düzeyinde F1
    iou_f1      : ERASER IOU-F1 — ardışık kelime grupları (span) IOU >= 0.5 ise eşleşir
    auprc       : sürekli skorların gerekçe maskesine göre ortalama hassasiyeti
Faithfulness (açıklamanın modele sadakati):
    comprehensiveness : P(toksik | tam metin) - P(toksik | top-k kelime çıkarılmış)   (yüksek = iyi)
    sufficiency       : P(toksik | tam metin) - P(toksik | yalnızca top-k kelime)      (düşük = iyi)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score


def top_k_mask(scores: Sequence[float], k: int, positive_only: bool = True) -> list[int]:
    """En yüksek skorlu k kelimeyi 1 yapar (eşitlikte önce gelen konum)."""
    scores = np.asarray(scores, dtype=float)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    mask = [0] * len(scores)
    for i in order[: max(k, 0)]:
        if positive_only and scores[i] <= 0:
            break
        mask[i] = 1
    return mask


def token_prf(gold: Sequence[int], pred: Sequence[int]) -> tuple[float, float, float]:
    if len(gold) != len(pred):
        raise ValueError("Maskeler aynı uzunlukta olmalı")
    tp = sum(1 for g, p in zip(gold, pred, strict=True) if g and p)
    n_pred, n_gold = sum(pred), sum(gold)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def spans(mask: Sequence[int]) -> list[tuple[int, int]]:
    """0/1 maskedeki ardışık 1 gruplarını [başlangıç, bitiş) olarak döndürür."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [0]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    return out


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 0.0


def iou_match_counts(
    gold: Sequence[int], pred: Sequence[int], threshold: float = 0.5
) -> tuple[int, int, int, int]:
    """(eşleşen tahmin span, toplam tahmin span, eşleşen altın span, toplam altın span)."""
    gs, ps = spans(gold), spans(pred)
    mp = sum(1 for p in ps if any(span_iou(p, g) >= threshold for g in gs))
    mg = sum(1 for g in gs if any(span_iou(p, g) >= threshold for p in ps))
    return mp, len(ps), mg, len(gs)


def auprc(gold: Sequence[int], scores: Sequence[float]) -> float:
    gold = np.asarray(gold)
    if gold.sum() == 0 or gold.sum() == len(gold):
        return float("nan")
    return float(average_precision_score(gold, np.asarray(scores, dtype=float)))


def remove_positions(tokens: Sequence[str], mask: Sequence[int]) -> list[str]:
    return [t for t, m in zip(tokens, mask, strict=True) if not m]


def keep_positions(tokens: Sequence[str], mask: Sequence[int]) -> list[str]:
    return [t for t, m in zip(tokens, mask, strict=True) if m]
