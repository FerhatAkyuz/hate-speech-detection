import pytest

from src.explain import token_prf, top_k_mask


def test_top_k_mask_uses_positive_weights_by_position():
    weights = [(0, 0.1), (1, 0.5), (2, -0.9), (3, 0.3)]
    assert top_k_mask(weights, 4, 2) == [0, 1, 0, 1]
    # negatif ağırlık (Normal yönü) asla işaretlenmez
    assert top_k_mask(weights, 4, 10) == [1, 1, 0, 1]


def test_repeated_words_are_not_all_marked():
    # "bad good bad": yalnızca 2. konumdaki "bad" önemliyse sadece o işaretlenir
    assert top_k_mask([(2, 0.8), (0, -0.1)], 3, 1) == [0, 0, 1]


def test_token_prf():
    p, r, f = token_prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert p == pytest.approx(0.5) and r == pytest.approx(0.5) and f == pytest.approx(0.5)
    assert token_prf([0, 0], [0, 0]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        token_prf([1], [1, 0])
