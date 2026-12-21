"""Bir modeli bir açıklama yöntemiyle test setinde değerlendirir."""

from __future__ import annotations

import logging
import time

import numpy as np

from ..data import Post, build_splits, load_raw
from ..predictor import BasePredictor
from .metrics import auprc, iou_match_counts, keep_positions, remove_positions, token_prf, top_k_mask

logger = logging.getLogger(__name__)


def select_posts(
    posts: list[Post],
    predictor: BasePredictor,
    num_examples: int | None,
    only_correct: bool,
    seed: int,
) -> list[Post]:
    """Gerekçesi olan toksik gönderiler; isteğe bağlı olarak yalnızca modelin toksik dediği gönderiler."""
    cand = [p for p in posts if predictor.scheme.is_toxic(p.label) and sum(p.rationale) > 0]
    if only_correct and cand:
        tox = predictor.toxicity([p.tokens for p in cand])
        cand = [p for p, t in zip(cand, tox, strict=True) if t >= 0.5]
    if num_examples and num_examples < len(cand):
        idx = np.random.default_rng(seed).choice(len(cand), num_examples, replace=False)
        cand = [cand[i] for i in sorted(idx)]
    return cand


def evaluate_explanations(
    predictor: BasePredictor,
    posts: list[Post],
    method: str,
    k: int | str = 5,
    **method_kw,
) -> dict:
    rows, failures = [], []
    iou = np.zeros(4)
    t0 = time.time()
    for n, post in enumerate(posts, 1):
        try:
            scores = predictor.word_scores(post.tokens, method, **method_kw)
        except Exception as e:  # hatayı yutmadan kaydet
            failures.append({"id": post.id, "error": repr(e)})
            continue
        kk = sum(post.rationale) if k == "auto" else int(k)
        pred = top_k_mask(scores, kk)
        p, r, f = token_prf(post.rationale, pred)
        iou += iou_match_counts(post.rationale, pred)
        full, removed, only = predictor.toxicity(
            [post.tokens, remove_positions(post.tokens, pred), keep_positions(post.tokens, pred)]
        )
        rows.append(
            {
                "id": post.id,
                "k": kk,
                "token_precision": p,
                "token_recall": r,
                "token_f1": f,
                "auprc": auprc(post.rationale, scores),
                "p_toxic": float(full),
                "comprehensiveness": float(full - removed),
                "sufficiency": float(full - only),
            }
        )
        if n % 50 == 0:
            logger.info("%s: %d/%d (%.1fs)", method, n, len(posts), time.time() - t0)

    def mean(key):
        vals = [r[key] for r in rows if r[key] == r[key]]  # NaN hariç
        return float(np.mean(vals)) if vals else float("nan")

    mp, npred, mg, ngold = iou
    iou_p = mp / npred if npred else 0.0
    iou_r = mg / ngold if ngold else 0.0
    summary = {
        "method": method,
        "k": k,
        "n_explained": len(rows),
        "n_failed": len(failures),
        "plausibility": {
            "token_f1": mean("token_f1"),
            "token_precision": mean("token_precision"),
            "token_recall": mean("token_recall"),
            "iou_f1": 2 * iou_p * iou_r / (iou_p + iou_r) if iou_p + iou_r else 0.0,
            "auprc": mean("auprc"),
        },
        "faithfulness": {"comprehensiveness": mean("comprehensiveness"), "sufficiency": mean("sufficiency")},
        "runtime_sec": round(time.time() - t0, 1),
    }
    if failures:
        logger.warning("%d örnek açıklanamadı; ilk hata: %s", len(failures), failures[0]["error"])
    return {"summary": summary, "per_example": rows, "failures": failures}


def run_explanation_eval(
    predictor: BasePredictor,
    methods: list[str],
    cache_dir: str = "data/raw",
    split: str = "test",
    num_examples: int | None = 200,
    only_correct: bool = False,
    k: int | str = 5,
    seed: int = 42,
    lime_samples: int = 1000,
    ig_steps: int = 32,
    drop: tuple[str, ...] | None = None,
) -> dict:
    data, divisions = load_raw(cache_dir)
    kw = {"drop": drop} if drop is not None else {}
    splits, _ = build_splits(data, divisions, scheme=predictor.scheme, **kw)
    posts = select_posts(splits[split], predictor, num_examples, only_correct, seed)
    logger.info("%d toksik %s gönderisi açıklanacak: %s", len(posts), split, methods)
    results = {}
    for m in methods:
        method_kw = {"num_samples": lime_samples, "seed": seed} if m == "lime" else {}
        if m == "integrated_gradients":
            method_kw["steps"] = ig_steps
        results[m] = evaluate_explanations(predictor, posts, m, k=k, **method_kw)
    return {
        "config": {
            "split": split,
            "num_examples": len(posts),
            "only_correct": only_correct,
            "k": k,
            "seed": seed,
            "lime_samples": lime_samples,
            "ig_steps": ig_steps,
        },
        "methods": results,
    }
