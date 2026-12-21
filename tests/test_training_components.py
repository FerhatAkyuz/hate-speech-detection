import pytest

torch = pytest.importorskip("torch")

from hatespeech.data import BINARY  # noqa: E402
from hatespeech.data.hatexplain import Post  # noqa: E402
from hatespeech.training import (  # noqa: E402
    PostCollator,
    PostDataset,
    align_word_mask,
    attention_supervision_loss,
    compute_class_weights,
    distillation_loss,
)


def test_align_word_mask():
    assert align_word_mask([None, 0, 0, 1, 2, None], [1, 0, 1]) == [0, 1, 1, 0, 1, 0]
    assert align_word_mask([None, 0, 5, None], [1]) == [0, 1, 0, 0]


def test_dataset_and_collator(tiny_models):
    from hatespeech.modeling import load_tokenizer

    tok = load_tokenizer(tiny_models["bert"])
    posts = [
        Post("a", ["they", "are", "vermin"], 1, [0, 0, 1]),
        Post("b", ["nice", "weather", "today", "friends", "food"], 0, [0, 0, 0, 0, 0]),
    ]
    ds = PostDataset(posts, tok, max_length=16)
    assert ds[0]["rationale_mask"] == [0, 0, 0, 1, 0]  # [CLS] they are vermin [SEP]
    batch = PostCollator(tok)([ds[0], ds[1]])
    assert batch["input_ids"].shape == batch["rationale_mask"].shape == (2, 7)
    assert batch["rationale_mask"][0].tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert batch["labels"].tolist() == [1, 0]


def test_truncation_keeps_alignment(tiny_models):
    from hatespeech.modeling import load_tokenizer

    tok = load_tokenizer(tiny_models["bert"])
    words = ["they"] * 20 + ["vermin"]
    ds = PostDataset([Post("x", words, 1, [0] * 20 + [1])], tok, max_length=8)
    assert len(ds[0]["input_ids"]) == len(ds[0]["rationale_mask"]) == 8
    assert sum(ds[0]["rationale_mask"]) == 0  # gerekçeli kelime kesildi


def test_distillation_loss():
    logits = torch.tensor([[2.0, -1.0], [0.5, 0.5]])
    assert distillation_loss(logits, logits, 2.0).item() == pytest.approx(0.0, abs=1e-6)
    assert distillation_loss(logits, -logits, 2.0).item() > 0


def test_attention_supervision_loss():
    # tek katman, tek başlık, L=3; [CLS] dikkati tamamen 2. token üzerinde
    attn = torch.zeros(1, 1, 3, 3)
    attn[0, 0, 0] = torch.tensor([0.0, 0.0, 1.0])
    rat = torch.tensor([[0.0, 0.0, 1.0]])
    mask = torch.ones(1, 3)
    assert attention_supervision_loss((attn,), rat, mask).item() == pytest.approx(0.0, abs=1e-6)
    rat2 = torch.tensor([[0.0, 1.0, 1.0]])  # hedef 0.5/0.5 -> 0.5*(-log 1e-12) büyük
    assert attention_supervision_loss((attn,), rat2, mask).item() > 5
    # gerekçesiz satırlar kayba katılmaz
    assert attention_supervision_loss((attn,), torch.zeros(1, 3), mask).item() == 0.0


def test_class_weights():
    posts = [Post(str(i), ["a"], lab, [0]) for i, lab in enumerate([0, 0, 0, 1])]
    w = compute_class_weights(posts, BINARY)
    assert w[1] > w[0]
    assert (w * torch.tensor([3.0, 1.0])).sum().item() == pytest.approx(4.0)
