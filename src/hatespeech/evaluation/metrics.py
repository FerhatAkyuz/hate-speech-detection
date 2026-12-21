"""Sınıflandırma metrikleri."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ..data.labels import NORMAL_ID, LabelScheme


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def toxicity_scores(probs: np.ndarray) -> np.ndarray:
    """Her iki şemada da P(toksik) = 1 - P(normal)."""
    return 1.0 - probs[:, NORMAL_ID]


def _safe_auc(y_true, scores, **kw) -> float:
    try:
        return float(roc_auc_score(y_true, scores, **kw))
    except ValueError:  # tek sınıf vb.
        return float("nan")


def classification_metrics(y_true, probs: np.ndarray, scheme: LabelScheme) -> dict:
    """Doğruluk, macro/weighted F1, sınıf bazında P/R/F1, AUROC ve karışıklık matrisi."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)
    y_pred = probs.argmax(axis=-1)
    labels = list(range(scheme.num_labels))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    is_toxic_true = (y_true != NORMAL_ID).astype(int)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "auroc_toxicity": _safe_auc(is_toxic_true, toxicity_scores(probs)),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, name in enumerate(scheme.names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if scheme.num_labels > 2:
        out["auroc_macro_ovr"] = _safe_auc(y_true, probs, multi_class="ovr", average="macro", labels=labels)
    return out


def trainer_compute_metrics(scheme: LabelScheme):
    """HF Trainer için compute_metrics fonksiyonu üretir."""

    def compute(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        m = classification_metrics(labels, softmax(np.asarray(logits)), scheme)
        return {k: v for k, v in m.items() if isinstance(v, float)}

    return compute
