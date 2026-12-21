from src.data import (
    LABEL_NORMAL,
    LABEL_TOXIC,
    aggregate_rationale,
    binary_label,
    build_example,
    build_splits,
    clean_tokens,
    load_synthetic,
)


def ann(*labels):
    return [{"label": l, "annotator_id": i, "target": []} for i, l in enumerate(labels)]


def test_binary_label_majority():
    assert binary_label(ann("hatespeech", "hatespeech", "normal")) == LABEL_TOXIC
    assert binary_label(ann("normal", "normal", "offensive")) == LABEL_NORMAL
    # 3 farklı etiket: ikili şemada 2/3 Toxic, sonuç deterministik
    assert binary_label(ann("hatespeech", "offensive", "normal")) == LABEL_TOXIC
    assert binary_label(ann("normal", "offensive", "hatespeech")) == LABEL_TOXIC


def test_aggregate_rationale_min_votes_and_lengths():
    r = [[1, 1, 0, 0], [1, 0, 1], [1, 1, 0, 0, 1]]  # farklı uzunluklar
    assert aggregate_rationale(r, 4) == [1, 1, 0, 0]
    assert aggregate_rationale(r, 4, min_votes=1) == [1, 1, 1, 0]
    assert aggregate_rationale([], 3) == [0, 0, 0]


def test_clean_tokens_keeps_rationale_aligned():
    tokens = ["<user>", "you", "are", "#trash", "http://x.co", "@bob", "lol"]
    rat = [0, 1, 0, 1, 1, 0, 0]
    t, r = clean_tokens(tokens, rat)
    assert t == ["you", "are", "trash", "lol"]
    assert r == [1, 0, 1, 0]
    assert len(t) == len(r)


def test_build_example_text_matches_tokens():
    item = {
        "post_tokens": ["<user>", "<user>", "go", "away", "idiots"],
        "annotators": ann("offensive", "offensive", "normal"),
        "rationales": [[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]],
    }
    ex = build_example("p1", item)
    assert ex["label"] == LABEL_TOXIC
    assert ex["tokens"] == ["go", "away", "idiots"]
    assert ex["text"].split(" ") == ex["tokens"]
    assert ex["rationale"] == [0, 0, 1]


def test_normal_example_has_empty_rationale():
    item = {"post_tokens": ["nice", "day"], "annotators": ann("normal", "normal", "normal"), "rationales": []}
    ex = build_example("p2", item)
    assert ex["label"] == LABEL_NORMAL and ex["rationale"] == [0, 0]


def test_filters_only_train():
    toxic_no_rat = {"post_tokens": ["a", "b"], "annotators": ann("hatespeech", "hatespeech", "normal"), "rationales": []}
    data = {"t": toxic_no_rat, "v": toxic_no_rat, "s": toxic_no_rat}
    splits = build_splits(data, {"train": ["t"], "val": ["v"], "test": ["s"]})
    assert len(splits["train"]) == 0
    assert len(splits["val"]) == 1 and len(splits["test"]) == 1


def test_synthetic_mapping():
    ex = load_synthetic("data/synthetic.csv")
    assert len(ex) == 50
    assert {e["label"] for e in ex} == {LABEL_TOXIC, LABEL_NORMAL}
    assert sum(e["label"] == LABEL_NORMAL for e in ex) == 17
