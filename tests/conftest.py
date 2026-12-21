"""Testler internete çıkmaz: HateXplain biçiminde sahte veri ve minik rastgele modeller üretilir."""

from __future__ import annotations

import json
import random

import pytest

TOXIC_WORDS = ["vermin", "scum", "filthy", "trash", "disgusting", "parasites"]
NEUTRAL_WORDS = [
    "people",
    "today",
    "the",
    "city",
    "they",
    "are",
    "we",
    "like",
    "food",
    "game",
    "weather",
    "friends",
]
COMMUNITIES = ["African", "Islam", "Jewish", "Women", "Refugee"]


def _make_post(rng: random.Random, i: int) -> tuple[str, dict]:
    kind = rng.choice(["normal", "offensive", "hatespeech"])
    n = rng.randint(5, 12)
    tokens = ["<user>"] + [rng.choice(NEUTRAL_WORDS) for _ in range(n)]
    rationale_pos = []
    if kind != "normal":
        for _ in range(rng.randint(1, 2)):
            pos = rng.randint(1, len(tokens))
            tokens.insert(pos, rng.choice(TOXIC_WORDS))
        rationale_pos = [j for j, t in enumerate(tokens) if t in TOXIC_WORDS]
    if rng.random() < 0.2:
        tokens.append("<number>")
    target = rng.choice(COMMUNITIES)
    if kind == "normal":
        labels = ["normal", "normal", rng.choice(["normal", "offensive"])]
        targets = [[target] if rng.random() < 0.6 else ["None"] for _ in range(3)]
        rationales = []
    else:
        other = "offensive" if kind == "hatespeech" else "hatespeech"
        labels = [kind, kind, rng.choice([other, "normal"])]
        targets = [[target]] * 3
        n_rat = sum(lab != "normal" for lab in labels)
        rationales = [[1 if j in rationale_pos else 0 for j in range(len(tokens))] for _ in range(n_rat)]
    pid = f"post_{i}"
    item = {
        "post_id": pid,
        "annotators": [
            {"label": lab, "annotator_id": k, "target": t}
            for k, (lab, t) in enumerate(zip(labels, targets, strict=True))
        ],
        "rationales": rationales,
        "post_tokens": tokens,
    }
    return pid, item


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    rng = random.Random(0)
    data = dict(_make_post(rng, i) for i in range(160))
    ids = list(data)
    divisions = {"train": ids[:110], "val": ids[110:135], "test": ids[135:]}
    d = tmp_path_factory.mktemp("raw")
    (d / "dataset.json").write_text(json.dumps(data))
    (d / "post_id_divisions.json").write_text(json.dumps(divisions))
    return d


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    """Aynı kelime dağarcığını paylaşan minik BERT ve DistilBERT (sınıflandırma başı yok, gerçek önceden eğitilmiş modeller gibi)."""
    pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import (
        BertConfig,
        BertModel,
        DistilBertConfig,
        DistilBertModel,
        PreTrainedTokenizerFast,
    )

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = sorted(set(TOXIC_WORDS + NEUTRAL_WORDS + ["number", "you", "a", "nice", "idiot", "##s"]))
    vocab = {w: i for i, w in enumerate(specials + words)}
    root = tmp_path_factory.mktemp("models")
    out = {}
    for name in ("bert", "distilbert"):
        tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
        tk.normalizer = normalizers.BertNormalizer(lowercase=True)
        tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tk.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
        )
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tk,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        path = root / name
        tok.save_pretrained(path)
        if name == "bert":
            cfg = BertConfig(
                vocab_size=len(vocab),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=128,
            )
            BertModel(cfg).save_pretrained(path)
        else:
            cfg = DistilBertConfig(
                vocab_size=len(vocab),
                dim=32,
                n_layers=2,
                n_heads=2,
                hidden_dim=64,
                max_position_embeddings=128,
            )
            DistilBertModel(cfg).save_pretrained(path)
        out[name] = str(path)
    return out


def tiny_overrides(raw_dir, model: str, out_dir, *extra: str) -> list[str]:
    return [
        f"data.cache_dir={raw_dir}",
        f"model.name_or_path={model}",
        f"train.output_dir={out_dir}",
        "train.epochs=2",
        "train.learning_rate=1.0e-3",
        "train.batch_size=16",
        "train.eval_batch_size=32",
        "train.logging_steps=5",
        "train.fp16=false",
        *extra,
    ]
