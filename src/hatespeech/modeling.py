"""Model/tokenizer yükleme ve eğitilmiş model klasörü meta verisi."""

from __future__ import annotations

import json
from pathlib import Path

from .data.labels import LabelScheme, get_scheme

META_FILE = "hatespeech_meta.json"


def load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    if not getattr(tok, "is_fast", False):
        raise TypeError(
            f"{name_or_path}: hızlı (fast) tokenizer bulunamadı; word_ids hizalaması için gerekli"
        )
    return tok


def load_classifier(name_or_path: str, scheme: LabelScheme | None = None, eager_attention: bool = False):
    """Sınıflandırıcıyı yükler. `scheme` verilirse yeni bir sınıflandırma başı kurulur."""
    from transformers import AutoModelForSequenceClassification

    kwargs = {}
    if scheme is not None:
        kwargs.update(num_labels=scheme.num_labels, id2label=scheme.id2label, label2id=scheme.label2id)
    if eager_attention:
        kwargs["attn_implementation"] = "eager"
    return AutoModelForSequenceClassification.from_pretrained(name_or_path, **kwargs)


def save_meta(
    model_dir: str | Path, *, scheme: LabelScheme, max_length: int, drop_placeholders, extra=None
) -> None:
    meta = {
        "label_scheme": scheme.name,
        "labels": list(scheme.names),
        "max_length": max_length,
        "drop_placeholders": list(drop_placeholders),
        **(extra or {}),
    }
    Path(model_dir, META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_meta(model_dir: str | Path) -> dict:
    path = Path(model_dir, META_FILE)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    # Meta dosyası yoksa config.json'daki etiket adlarından çıkar.
    cfg = json.loads(Path(model_dir, "config.json").read_text(encoding="utf-8"))
    n = len(cfg.get("id2label", {}))
    return {"label_scheme": "three_class" if n == 3 else "binary", "max_length": 128}


def scheme_from_dir(model_dir: str | Path) -> LabelScheme:
    return get_scheme(load_meta(model_dir)["label_scheme"])
