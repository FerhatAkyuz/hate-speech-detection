"""Tahminlerden tam değerlendirme raporu üretir (sınıflandırma + yanlılık) ve diske yazar."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..data.hatexplain import Post
from ..data.labels import LabelScheme
from .bias import bias_metrics
from .metrics import classification_metrics, toxicity_scores


def evaluate_predictions(posts: list[Post], probs: np.ndarray, scheme: LabelScheme) -> dict:
    y = [p.label for p in posts]
    tox = toxicity_scores(probs)
    return {
        "classification": classification_metrics(y, probs, scheme),
        "bias": bias_metrics([int(scheme.is_toxic(v)) for v in y], tox, [p.targets for p in posts]),
    }


def write_predictions(path: str | Path, posts: list[Post], probs: np.ndarray, scheme: LabelScheme) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "pred", "p_toxic", *[f"p_{n}" for n in scheme.names], "targets", "text"])
        for post, pr in zip(posts, probs, strict=True):
            w.writerow(
                [
                    post.id,
                    scheme.names[post.label],
                    scheme.names[int(pr.argmax())],
                    f"{1 - pr[0]:.6f}",
                    *[f"{x:.6f}" for x in pr],
                    "|".join(post.targets),
                    post.text,
                ]
            )


def save_confusion_matrix(cm: list[list[int]], names, path: str | Path, title: str = "") -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return
    cm_arr = np.asarray(cm)
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.6 * n + 1.8, 1.4 * n + 1.4))
    ax.imshow(cm_arr, cmap="Blues")
    thresh = cm_arr.max() / 2 if cm_arr.size else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_arr[i, j] > thresh else "black")  # fmt: skip
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
