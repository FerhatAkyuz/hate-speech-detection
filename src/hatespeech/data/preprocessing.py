"""Token düzeyinde ön işleme.

Temizlik her zaman token listesi üzerinde yapılır ve aynı konumlar gerekçe
maskesinden de silinir. Böylece model, açıklama yöntemleri ve insan gerekçesi
birebir aynı kelime dizisini görür (text.split(" ") == tokens).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

DEFAULT_DROP = ("<user>", "<url>", "<email>", "<phone>")

_URL_RE = re.compile(r"^(https?://|www\.)\S*$", re.IGNORECASE)
_MENTION_RE = re.compile(r"^@\w+$")
_PLACEHOLDER_RE = re.compile(r"^<([a-z_]+)>$")
_RAW_TOKEN_RE = re.compile(r"<[a-z_]+>|[\w'’]+|[^\w\s]", re.UNICODE)
_ASCII_PUNCT_RE = re.compile(r"^[!-/:-@\[-`{-~]+$")


def clean_token(token: str, drop: Iterable[str] = DEFAULT_DROP) -> str | None:
    """Tek bir token'ı temizler; atılacaksa None döner."""
    t = token.strip()
    if not t:
        return None
    low = t.lower()
    if low in set(drop) or _URL_RE.match(t) or _MENTION_RE.match(t):
        return None
    m = _PLACEHOLDER_RE.match(low)
    if m:  # <number> -> number, <censored> -> censored
        return m.group(1)
    if t.startswith("#") and len(t) > 1:
        t = t[1:]
    return re.sub(r"\s+", "_", t)


def clean_tokens(
    tokens: list[str], rationale: list[int] | None = None, drop: Iterable[str] = DEFAULT_DROP
) -> tuple[list[str], list[int]]:
    """Token'ları temizler ve gerekçe maskesini aynı konumlarda kırpar."""
    drop = tuple(d.lower() for d in drop)
    if rationale is None:
        rationale = [0] * len(tokens)
    if len(rationale) != len(tokens):
        raise ValueError(f"Gerekçe uzunluğu ({len(rationale)}) token sayısıyla ({len(tokens)}) eşleşmiyor")
    out_t, out_r = [], []
    for tok, r in zip(tokens, rationale, strict=True):
        c = clean_token(tok, drop)
        if c is not None:
            out_t.append(c)
            out_r.append(int(r))
    return out_t, out_r


def tokenize_raw_text(text: str, drop: Iterable[str] = DEFAULT_DROP) -> list[str]:
    """Ham metni (ör. kullanıcı girdisi) HateXplain'e benzer kelimelere böler ve temizler.

    HateXplain token'larında ASCII noktalama işareti neredeyse yoktur (emojiler vardır);
    dağılımı eşlemek için yalnızca ASCII noktalamadan oluşan parçalar atılır.
    """
    words = []
    for raw in text.split():
        if _URL_RE.match(raw) or _MENTION_RE.match(raw):
            continue
        raw = raw.lstrip("#") or raw
        words.extend(w for w in _RAW_TOKEN_RE.findall(raw.lower()) if not _ASCII_PUNCT_RE.match(w))
    tokens, _ = clean_tokens(words, drop=drop)
    return tokens
