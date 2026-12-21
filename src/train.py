"""İkili (Toxic/Normal) sınıflandırıcı eğitimi, isteğe bağlı bilgi damıtma ile.

Örnekler:
    # 1) Öğretmen (BERT)
    python -m src.train --model bert-base-uncased --output-dir outputs/bert-teacher

    # 2) Öğrenci (DistilBERT), öğretmenden gerçek bilgi damıtma ile
    python -m src.train --model distilbert-base-uncased \
        --teacher outputs/bert-teacher/final --output-dir outputs/distilbert-student

    # 3) Karşılaştırma için damıtmasız DistilBERT
    python -m src.train --model distilbert-base-uncased --output-dir outputs/distilbert-baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import ID2LABEL, LABEL2ID, LABEL_TOXIC, build_splits, label_counts, load_raw, load_synthetic


# --------------------------------------------------------------------------- #
# Veri -> HF Dataset
# --------------------------------------------------------------------------- #
def to_tokenized_dataset(examples: list[dict], tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_list(
        [{"id": e["id"], "tokens": e["tokens"], "labels": e["label"]} for e in examples]
    )

    def tok(batch):
        # Model de LIME de aynı temizlenmiş token listesini görür.
        return tokenizer(
            batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length
        )

    return ds.map(tok, batched=True, remove_columns=["id", "tokens"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_toxic": f1_score(labels, preds, pos_label=LABEL_TOXIC),
    }


# --------------------------------------------------------------------------- #
# Bilgi damıtma
# --------------------------------------------------------------------------- #
class DistillationTrainer(Trainer):
    """loss = alpha * CE(öğrenci, etiket) + (1 - alpha) * T^2 * KL(öğretmen || öğrenci)."""

    def __init__(self, *args, teacher=None, alpha: float = 0.5, temperature: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher
        self.alpha = alpha
        self.temperature = temperature
        self.teacher.to(self.args.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        ce = outputs.loss
        with torch.no_grad():
            t_logits = self.teacher(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).logits
        T = self.temperature
        kd = F.kl_div(
            F.log_softmax(outputs.logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        loss = self.alpha * ce + (1.0 - self.alpha) * kd
        return (loss, outputs) if return_outputs else loss


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="HateXplain ikili sınıflandırıcı eğitimi")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--teacher", default=None, help="Eğitilmiş öğretmen modelin klasörü (damıtmayı açar)")
    p.add_argument("--alpha", type=float, default=0.5, help="CE ağırlığı; 1-alpha KD ağırlığı")
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--scheduler", default="linear")
    p.add_argument("--early-stopping", type=int, default=0, help="0 = kapalı")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--use-synthetic", action="store_true", help="data/synthetic.csv'yi train'e ekle")
    p.add_argument("--synthetic-path", default="data/synthetic.csv")
    p.add_argument("--keep-toxic-without-rationale", action="store_true")
    p.add_argument("--cache-dir", default="data/raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=None, help="Hızlı deneme için")
    p.add_argument("--max-eval-samples", type=int, default=None, help="Hızlı deneme için")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, divisions = load_raw(args.cache_dir)
    splits = build_splits(
        data, divisions, drop_toxic_without_rationale=not args.keep_toxic_without_rationale
    )
    train_examples = splits["train"]
    if args.use_synthetic:
        train_examples = train_examples + load_synthetic(args.synthetic_path)
    rng = np.random.default_rng(args.seed)
    if args.max_train_samples:
        idx = rng.permutation(len(train_examples))[: args.max_train_samples]
        train_examples = [train_examples[i] for i in idx]
    val_examples, test_examples = splits["val"], splits["test"]
    if args.max_eval_samples:
        val_examples = val_examples[: args.max_eval_samples]
        test_examples = test_examples[: args.max_eval_samples]
    for name, ex in (("train", train_examples), ("val", val_examples), ("test", test_examples)):
        print(f"{name}: {len(ex)} örnek {label_counts(ex)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )
    train_ds = to_tokenized_dataset(train_examples, tokenizer, args.max_length)
    val_ds = to_tokenized_dataset(val_examples, tokenizer, args.max_length)
    test_ds = to_tokenized_dataset(test_examples, tokenizer, args.max_length)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.scheduler,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        report_to="none",
    )
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(args.early_stopping)] if args.early_stopping else None,
    )

    if args.teacher:
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher)
        if teacher_tok.get_vocab() != tokenizer.get_vocab():
            raise ValueError(
                "Öğretmen ve öğrenci aynı kelime dağarcığını kullanmalı "
                "(ör. bert-base-uncased <-> distilbert-base-uncased)."
            )
        teacher = AutoModelForSequenceClassification.from_pretrained(args.teacher)
        trainer = DistillationTrainer(
            **trainer_kwargs, teacher=teacher, alpha=args.alpha, temperature=args.temperature
        )
        print(f"Bilgi damıtma açık: öğretmen={args.teacher}, alpha={args.alpha}, T={args.temperature}")
    else:
        trainer = Trainer(**trainer_kwargs)

    trainer.train()

    # ---- Test ----
    pred = trainer.predict(test_ds)
    y_pred = np.argmax(pred.predictions, axis=-1)
    y_true = pred.label_ids
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=[ID2LABEL[0], ID2LABEL[1]], digits=4, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    metrics = {
        "model": args.model,
        "teacher": args.teacher,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "test_f1_toxic": float(f1_score(y_true, y_pred, pos_label=LABEL_TOXIC, zero_division=0)),
        "confusion_matrix": cm,
        "args": vars(args),
    }
    print(report)
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("test_")}, indent=2))

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    _save_confusion_matrix(cm, out_dir / "confusion_matrix.png", title=Path(args.model).name)
    print(f"Model: {final_dir}")


def _save_confusion_matrix(cm, path: Path, title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [ID2LABEL[0], ID2LABEL[1]]
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
