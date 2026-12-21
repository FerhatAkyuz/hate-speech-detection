"""Bir deneyi uçtan uca çalıştırır: veri -> eğitim -> değerlendirme -> çıktılar."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import EarlyStoppingCallback, TrainingArguments

from ..config import ExperimentConfig
from ..data import Post, label_distribution, load_dataset_from_config
from ..data.labels import LabelScheme
from ..evaluation import (
    evaluate_predictions,
    save_confusion_matrix,
    softmax,
    trainer_compute_metrics,
    write_predictions,
)
from ..modeling import load_classifier, load_tokenizer, save_meta
from ..utils import dump_json, environment_info, set_seed
from .features import PostCollator, PostDataset
from .trainer import HateSpeechTrainer

logger = logging.getLogger(__name__)


def _subsample(posts: list[Post], n: int | None, seed: int) -> list[Post]:
    if not n or n >= len(posts):
        return posts
    idx = np.random.default_rng(seed).permutation(len(posts))[:n]
    return [posts[i] for i in sorted(idx)]


def compute_class_weights(posts: list[Post], scheme: LabelScheme) -> torch.Tensor:
    counts = np.bincount([p.label for p in posts], minlength=scheme.num_labels).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (scheme.num_labels * counts)
    return torch.tensor(w, dtype=torch.float)


def _use_fp16(setting: str) -> bool:
    s = str(setting).lower()
    return torch.cuda.is_available() if s == "auto" else s == "true"


def run_training(cfg: ExperimentConfig) -> dict:
    t0 = time.time()
    set_seed(cfg.train.seed)
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")

    # ---------------- Veri ----------------
    splits, stats, scheme = load_dataset_from_config(cfg.data)
    train = _subsample(splits["train"], cfg.data.max_train_samples, cfg.train.seed)
    val = _subsample(splits["val"], cfg.data.max_eval_samples, cfg.train.seed)
    test = _subsample(splits["test"], cfg.data.max_eval_samples, cfg.train.seed)
    for name, posts in (("train", train), ("val", val), ("test", test)):
        logger.info("%s: %d örnek %s", name, len(posts), label_distribution(posts, scheme))

    # ---------------- Model ----------------
    tokenizer = load_tokenizer(cfg.model.name_or_path)
    supervise = cfg.rationale.supervision_weight > 0
    model = load_classifier(cfg.model.name_or_path, scheme=scheme, eager_attention=supervise)

    teacher = None
    if cfg.distill.teacher:
        t_tok = load_tokenizer(cfg.distill.teacher)
        if t_tok.get_vocab() != tokenizer.get_vocab():
            raise ValueError(
                "Öğretmen ve öğrenci aynı kelime dağarcığını kullanmalı "
                "(ör. bert-base-uncased <-> distilbert-base-uncased)."
            )
        teacher = load_classifier(cfg.distill.teacher)
        if teacher.config.num_labels != scheme.num_labels:
            raise ValueError(
                f"Öğretmen {teacher.config.num_labels} sınıflı, öğrenci {scheme.num_labels} sınıflı; aynı etiket şeması gerekli."
            )
        logger.info(
            "Bilgi damıtma: öğretmen=%s alpha=%.2f T=%.1f",
            cfg.distill.teacher,
            cfg.distill.alpha,
            cfg.distill.temperature,
        )

    train_ds = PostDataset(train, tokenizer, cfg.data.max_length)
    val_ds = PostDataset(val, tokenizer, cfg.data.max_length)
    test_ds = PostDataset(test, tokenizer, cfg.data.max_length)

    tc = cfg.train
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=tc.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=tc.metric_for_best_model,
        greater_is_better=True,
        learning_rate=tc.learning_rate,
        per_device_train_batch_size=tc.batch_size,
        per_device_eval_batch_size=tc.eval_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        num_train_epochs=tc.epochs,
        weight_decay=tc.weight_decay,
        warmup_steps=tc.warmup_steps,
        lr_scheduler_type=tc.scheduler,
        fp16=_use_fp16(tc.fp16),
        logging_steps=tc.logging_steps,
        seed=tc.seed,
        data_seed=tc.seed,
        report_to="none",
        remove_unused_columns=False,  # rationale_mask collator'dan geçmeli
        label_names=["labels"],
    )
    trainer = HateSpeechTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=PostCollator(tokenizer),
        compute_metrics=trainer_compute_metrics(scheme),
        callbacks=[EarlyStoppingCallback(tc.early_stopping_patience)] if tc.early_stopping_patience else None,
        class_weights=compute_class_weights(train, scheme) if tc.class_weights else None,
        teacher=teacher,
        alpha=cfg.distill.alpha,
        temperature=cfg.distill.temperature,
        rationale_weight=cfg.rationale.supervision_weight,
    )
    train_result = trainer.train()

    # ---------------- Değerlendirme ----------------
    results: dict = {"name": cfg.name, "label_scheme": scheme.name}
    for split_name, ds, posts in (("val", val_ds, val), ("test", test_ds, test)):
        logits = trainer.predict(ds).predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = softmax(np.asarray(logits, dtype=np.float64))
        results[split_name] = evaluate_predictions(posts, probs, scheme)
        write_predictions(out / f"predictions_{split_name}.csv", posts, probs, scheme)

    cm = results["test"]["classification"]["confusion_matrix"]
    save_confusion_matrix(cm, scheme.names, out / "confusion_matrix_test.png", title=cfg.name)

    # ---------------- Kaydet ----------------
    final = out / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    if supervise:  # çıkarımda varsayılan (hızlı) dikkat uygulamasına dön
        model.config.attn_implementation = None
        model.config.save_pretrained(str(final))
    save_meta(
        final,
        scheme=scheme,
        max_length=cfg.data.max_length,
        drop_placeholders=cfg.data.drop_placeholders,
        extra={"experiment": cfg.name, "base_model": cfg.model.name_or_path},
    )
    results.update(
        {
            "data_stats": {k: vars(v) for k, v in stats.items()},
            "n_examples": {"train": len(train), "val": len(val), "test": len(test)},
            "train_runtime_sec": round(time.time() - t0, 1),
            "train_loss": float(train_result.training_loss),
            "best_checkpoint_metric": trainer.state.best_metric,
            "environment": environment_info(),
        }
    )
    dump_json(results, out / "metrics.json")
    dump_json(trainer.state.log_history, out / "log_history.json")
    if not tc.keep_checkpoints:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)

    c = results["test"]["classification"]
    b = results["test"]["bias"]["summary"]
    logger.info(
        "TEST %s | acc=%.4f f1_macro=%.4f auroc=%.4f | GMB subgroup=%.4f bpsn=%.4f bnsp=%.4f",
        cfg.name, c["accuracy"], c["f1_macro"], c["auroc_toxicity"], b["gmb_subgroup"], b["gmb_bpsn"], b["gmb_bnsp"],
    )  # fmt: skip
    return results
