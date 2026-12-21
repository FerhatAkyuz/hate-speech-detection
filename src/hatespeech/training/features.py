"""Post -> model girdisi (subword düzeyinde hizalanmış gerekçe maskesiyle)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from ..data.hatexplain import Post


def encode_words(tokenizer, words: Sequence[str], max_length: int):
    """Kelime listesini kodlar. Hızlı (fast) tokenizer gerekir (word_ids için)."""
    enc = tokenizer(list(words), is_split_into_words=True, truncation=True, max_length=max_length)
    if not hasattr(enc, "word_ids"):
        raise TypeError("Hızlı (fast) bir tokenizer gerekli")
    return enc


def align_word_mask(word_ids: Sequence[int | None], word_mask: Sequence[int]) -> list[int]:
    """Kelime düzeyindeki 0/1 maskeyi subword'lere yayar; özel token'lar 0 alır."""
    return [0 if w is None or w >= len(word_mask) else int(word_mask[w]) for w in word_ids]


class PostDataset(Dataset):
    def __init__(self, posts: list[Post], tokenizer, max_length: int = 128):
        self.items = []
        for p in posts:
            enc = encode_words(tokenizer, p.tokens, max_length)
            item = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            item["labels"] = int(p.label)
            item["rationale_mask"] = align_word_mask(enc.word_ids(), p.rationale)
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


class PostCollator:
    """Dinamik dolgu yapar; gerekçe maskesini de aynı uzunluğa getirir."""

    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        model_keys = ("input_ids", "attention_mask", "token_type_ids")
        batch = self.tokenizer.pad(
            [{k: f[k] for k in model_keys if k in f} for f in features],
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        length = batch["input_ids"].shape[1]
        rat = torch.zeros((len(features), length), dtype=torch.float)
        for i, f in enumerate(features):
            r = f.get("rationale_mask") or []
            if self.tokenizer.padding_side == "left":
                rat[i, length - len(r) :] = torch.tensor(r, dtype=torch.float)
            else:
                rat[i, : len(r)] = torch.tensor(r, dtype=torch.float)
        batch["rationale_mask"] = rat
        batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return dict(batch)
