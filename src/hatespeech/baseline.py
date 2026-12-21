"""Klasik baseline: TF-IDF (kelime n-gram) + lojistik regresyon.

GPU gerektirmez; transformer modellerinin ne kadar katkı sağladığını ölçmek için
aynı veri, aynı bölünmeler ve aynı değerlendirme kodu ile çalışır.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .config import ExperimentConfig
from .data import label_distribution, load_dataset_from_config
from .evaluation import evaluate_predictions, save_confusion_matrix, write_predictions
from .utils import dump_json, environment_info, set_seed

logger = logging.getLogger(__name__)


class NgramAnalyzer:
    """Token listesinden küçük harfli 1..n kelime n-gramları üretir (joblib ile serileştirilebilir)."""

    def __init__(self, n: int = 2):
        self.n = n

    def __call__(self, tokens):
        toks = [t.lower() for t in tokens]
        feats = list(toks)
        for k in range(2, self.n + 1):
            feats.extend(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))
        return feats


def run_baseline(cfg: ExperimentConfig) -> dict:
    t0 = time.time()
    set_seed(cfg.train.seed)
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")

    splits, stats, scheme = load_dataset_from_config(cfg.data)
    train, val, test = splits["train"], splits["val"], splits["test"]
    for name, posts in (("train", train), ("val", val), ("test", test)):
        logger.info("%s: %d örnek %s", name, len(posts), label_distribution(posts, scheme))

    bc = cfg.baseline
    vec = TfidfVectorizer(
        analyzer=NgramAnalyzer(bc.ngram_max),
        min_df=bc.min_df,
        max_features=bc.max_features,
        sublinear_tf=True,
    )
    x_train = vec.fit_transform([p.tokens for p in train])
    x_val = vec.transform([p.tokens for p in val])
    y_train = np.array([p.label for p in train])
    y_val = np.array([p.label for p in val])

    search = []
    best = None
    for c in bc.c_grid:
        clf = LogisticRegression(
            C=c, class_weight=bc.class_weight, max_iter=5000, random_state=cfg.train.seed
        )
        clf.fit(x_train, y_train)
        f1 = f1_score(y_val, clf.predict(x_val), average="macro")
        search.append({"C": c, "val_f1_macro": float(f1)})
        logger.info("C=%-5g val macro F1=%.4f", c, f1)
        if best is None or f1 > best[0]:
            best = (f1, c, clf)
    _, best_c, clf = best

    bundle = {
        "vectorizer": vec,
        "classifier": clf,
        "label_scheme": scheme.name,
        "drop_placeholders": list(cfg.data.drop_placeholders),
        "C": best_c,
    }
    joblib.dump(bundle, out / "model.joblib")

    results: dict = {
        "name": cfg.name,
        "label_scheme": scheme.name,
        "model": "tfidf_logreg",
        "C": best_c,
        "c_search": search,
    }
    for split_name, posts in (("val", val), ("test", test)):
        probs = clf.predict_proba(vec.transform([p.tokens for p in posts]))
        results[split_name] = evaluate_predictions(posts, probs, scheme)
        write_predictions(out / f"predictions_{split_name}.csv", posts, probs, scheme)
    save_confusion_matrix(
        results["test"]["classification"]["confusion_matrix"],
        scheme.names,
        out / "confusion_matrix_test.png",
        cfg.name,
    )
    results.update(
        {
            "data_stats": {k: vars(v) for k, v in stats.items()},
            "n_examples": {"train": len(train), "val": len(val), "test": len(test)},
            "n_features": len(vec.vocabulary_),
            "train_runtime_sec": round(time.time() - t0, 1),
            "environment": environment_info(),
        }
    )
    dump_json(results, out / "metrics.json")
    c = results["test"]["classification"]
    logger.info(
        "TEST %s | acc=%.4f f1_macro=%.4f auroc=%.4f",
        cfg.name,
        c["accuracy"],
        c["f1_macro"],
        c["auroc_toxicity"],
    )
    return results
