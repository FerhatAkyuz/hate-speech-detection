import math

import numpy as np
import pytest

from hatespeech.data import BINARY, THREE_CLASS
from hatespeech.evaluation import (
    bias_metrics,
    classification_metrics,
    generalized_mean,
    softmax,
    toxicity_scores,
)
from hatespeech.explain import auprc, iou_match_counts, span_iou, spans, token_prf, top_k_mask


# ---------------- sınıflandırma ----------------
def test_classification_metrics_binary():
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    m = classification_metrics([0, 1, 1, 1], probs, BINARY)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[1, 0], [1, 2]]
    assert m["auroc_toxicity"] == pytest.approx(1.0)
    assert m["per_class"]["toxic"]["recall"] == pytest.approx(2 / 3)


def test_classification_metrics_three_class():
    probs = softmax(np.array([[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0], [0, 3.0, 0]]))
    m = classification_metrics([0, 1, 2, 2], probs, THREE_CLASS)
    assert m["accuracy"] == pytest.approx(0.75)
    assert "auroc_macro_ovr" in m
    np.testing.assert_allclose(toxicity_scores(probs), 1 - probs[:, 0])


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1000.0, 0.0], [-5.0, 5.0]]))
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert np.isfinite(p).all()


# ---------------- yanlılık ----------------
def test_bias_metrics_hand_example():
    # g grubu: toksik skorlar 0.9/0.8, normal 0.7; arka plan: toksik 0.6, normal 0.1/0.2
    y = [1, 1, 0, 1, 0, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.1, 0.2]
    t = [["G"], ["G"], ["G"], [], [], []]
    r = bias_metrics(y, s, t, communities=["G"], min_subgroup_size=1, min_class_size=1)
    g = r["per_community"]["G"]
    assert g["subgroup_auc"] == pytest.approx(1.0)
    # BPSN: arka plan toksik (0.6) vs grup normal (0.7) -> 0
    assert g["bpsn_auc"] == pytest.approx(0.0)
    # BNSP: grup toksik (0.9, 0.8) vs arka plan normal (0.1, 0.2) -> 1
    assert g["bnsp_auc"] == pytest.approx(1.0)
    assert g["n"] == 3 and g["n_toxic"] == 2 and g["n_normal"] == 1


def test_bias_small_groups_are_nan_and_flagged():
    r = bias_metrics(
        [1, 0, 1], [0.9, 0.1, 0.8], [["A"], [], ["B"]], communities=["A", "B"], min_subgroup_size=2
    )
    assert math.isnan(r["per_community"]["A"]["subgroup_auc"])
    assert r["summary"]["communities_evaluated"] == 0


def test_generalized_mean():
    assert generalized_mean([0.8, 0.8]) == pytest.approx(0.8)
    assert generalized_mean([0.9, 0.5]) < np.mean([0.9, 0.5])  # p<0 kötü gruba ağırlık verir
    assert math.isnan(generalized_mean([float("nan")]))
    assert generalized_mean([0.0, 0.9]) == 0.0


# ---------------- açıklama metrikleri ----------------
def test_top_k_mask():
    assert top_k_mask([0.1, 0.5, -0.9, 0.3], 2) == [0, 1, 0, 1]
    assert top_k_mask([0.1, 0.5, -0.9, 0.3], 10) == [1, 1, 0, 1]  # negatifler hiç seçilmez
    assert top_k_mask([0.1, 0.5, -0.9, 0.3], 10, positive_only=False) == [1, 1, 1, 1]
    assert top_k_mask([0.2, 0.2], 1) == [1, 0]  # eşitlikte önce gelen


def test_token_prf():
    assert token_prf([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx((0.5, 0.5, 0.5))
    assert token_prf([0, 0], [0, 0]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        token_prf([1], [1, 0])


def test_spans_and_iou():
    assert spans([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    assert spans([]) == []
    assert span_iou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    # altın: [1,3) ; tahmin: [1,2) IOU 0.5 eşleşir, [4,5) eşleşmez
    assert iou_match_counts([0, 1, 1, 0, 0], [0, 1, 0, 0, 1]) == (1, 2, 1, 1)


def test_auprc():
    assert auprc([0, 1, 0], [0.1, 0.9, 0.2]) == pytest.approx(1.0)
    assert math.isnan(auprc([0, 0], [0.1, 0.2]))
