import pytest

from hatespeech.data import (
    BINARY,
    THREE_CLASS,
    aggregate_rationale,
    aggregate_targets,
    build_splits,
    clean_tokens,
    get_scheme,
    load_raw,
    load_synthetic,
    parse_post,
    tokenize_raw_text,
)


def ann(*labels, targets=None):
    targets = targets or [["None"]] * len(labels)
    return [
        {"label": lab, "annotator_id": i, "target": t}
        for i, (lab, t) in enumerate(zip(labels, targets, strict=True))
    ]


# ---------------- etiketler ----------------
@pytest.mark.parametrize(
    ("labels", "binary", "three"),
    [
        (["hatespeech", "hatespeech", "normal"], 1, 2),
        (["normal", "normal", "offensive"], 0, 0),
        (["offensive", "offensive", "hatespeech"], 1, 1),
        # 3 farklı etiket: ikili şemada 2/3 toksik, üç sınıfta çoğunluk yok
        (["hatespeech", "offensive", "normal"], 1, None),
        (["normal", "offensive", "hatespeech"], 1, None),
    ],
)
def test_label_aggregation(labels, binary, three):
    assert BINARY.aggregate(labels) == binary
    assert THREE_CLASS.aggregate(labels) == three


def test_scheme_properties():
    assert BINARY.num_labels == 2 and THREE_CLASS.num_labels == 3
    assert BINARY.id2label == {0: "normal", 1: "toxic"}
    assert THREE_CLASS.is_toxic(1) and THREE_CLASS.is_toxic(2) and not THREE_CLASS.is_toxic(0)
    with pytest.raises(ValueError):
        get_scheme("five_class")


# ---------------- gerekçe ve hedefler ----------------
def test_aggregate_rationale_modes():
    two = [[1, 1, 0], [1, 0, 1]]
    assert aggregate_rationale(two, 3, "majority") == [1, 0, 0]  # 2 kişiden 2'si
    assert aggregate_rationale(two, 3, "any") == [1, 1, 1]
    assert aggregate_rationale(two, 3, "all") == [1, 0, 0]
    three = [[1, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert aggregate_rationale(three, 3, "majority") == [1, 1, 0]  # 3 kişiden 2'si
    assert aggregate_rationale([], 2) == [0, 0]
    assert aggregate_rationale([[1, 1, 1, 1]], 2, "any") == [1, 1]  # uzun maske kırpılır
    with pytest.raises(ValueError):
        aggregate_rationale(two, 3, "half")


def test_aggregate_targets():
    a = ann("hatespeech", "hatespeech", "normal", targets=[["Islam", "Arab"], ["Islam"], ["None"]])
    assert aggregate_targets(a) == ["Islam"]
    assert aggregate_targets(a, min_votes=1) == ["Arab", "Islam"]


# ---------------- ön işleme ----------------
def test_clean_tokens_alignment():
    toks = ["<user>", "you", "#trash", "http://x.co", "@bob", "<number>", "lol", "<URL>"]
    rat = [0, 1, 1, 1, 0, 0, 0, 1]
    t, r = clean_tokens(toks, rat)
    assert t == ["you", "trash", "number", "lol"]
    assert r == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        clean_tokens(["a"], [1, 0])


def test_tokenize_raw_text():
    out = tokenize_raw_text("@bob Check https://x.co — you are SO dumb!!! #idiots isn’t 😂")
    assert out == ["check", "—", "you", "are", "so", "dumb", "idiots", "isn’t", "😂"]
    assert tokenize_raw_text("   ") == []


# ---------------- gönderi ve bölünmeler ----------------
def test_parse_post():
    item = {
        "post_tokens": ["<user>", "<user>", "go", "away", "vermin"],
        "annotators": ann("offensive", "hatespeech", "normal", targets=[["Refugee"], ["Refugee"], ["None"]]),
        "rationales": [[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]],
    }
    p = parse_post("p", item, BINARY)
    assert p.label == 1 and p.tokens == ["go", "away", "vermin"] and p.rationale == [0, 0, 1]
    assert p.text.split(" ") == p.tokens and p.targets == ["Refugee"] and p.has_rationale
    assert parse_post("p", item, THREE_CLASS) is None  # üç sınıfta çoğunluk yok


def test_normal_post_has_empty_rationale():
    item = {
        "post_tokens": ["nice", "day"],
        "annotators": ann("normal", "normal", "offensive"),
        "rationales": [[1, 1]],
    }
    assert parse_post("p", item, BINARY).rationale == [0, 0]


def test_filters_only_train():
    toxic_no_rat = {
        "post_tokens": ["a", "b"],
        "annotators": ann("hatespeech", "hatespeech", "normal"),
        "rationales": [],
    }
    only_user = {"post_tokens": ["<user>"], "annotators": ann("normal", "normal", "normal"), "rationales": []}
    data = {"t": toxic_no_rat, "v": toxic_no_rat, "s": toxic_no_rat, "e": only_user}
    splits, stats = build_splits(data, {"train": ["t"], "val": ["v"], "test": ["s", "e"]})
    assert len(splits["train"]) == 0 and stats["train"].toxic_without_rationale == 1
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 1 and stats["test"].empty_after_cleaning == 1


def test_build_splits_on_fixture(raw_dir):
    data, divisions = load_raw(raw_dir)
    splits, stats = build_splits(data, divisions, "binary")
    assert set(splits) == {"train", "val", "test"}
    for posts in splits.values():
        for p in posts:
            assert len(p.tokens) == len(p.rationale) > 0
            assert "<user>" not in p.tokens
    assert stats["test"].kept == len(splits["test"])


def test_synthetic():
    posts = load_synthetic("data/synthetic.csv", "binary")
    assert len(posts) == 50
    assert sum(p.label == 0 for p in posts) == 17
    three = load_synthetic("data/synthetic.csv", "three_class")
    assert {p.label for p in three} == {0, 1, 2}
