"""LIME ile açıklanabilirlik: insan gerekçeleriyle uyum (plausibility).

Eski notebook'taki ölçümden farkları:
  * LIME varsayılan olarak 1. sınıfı (burada "Normal") açıklar. Artık açıkça
    Toxic (0) sınıfı açıklanıyor.
  * Kelimeler metin içindeki KONUMLARINA göre eşleştiriliyor (LIME bow=False).
    Tekrar eden bir kelime artık tüm geçtiği yerlerde işaretli sayılmıyor.
  * Model, LIME ve insan gerekçesi aynı temizlenmiş token listesini kullanıyor;
    `<user>` gibi silinen token'lar yüzünden oluşan kayma ortadan kalktı.
  * İnsan gerekçesi eğitimdekiyle aynı tanım: en az 2 etiketleyicinin işaretlediği kelimeler.

Kullanım:
    python -m src.explain --model-dir outputs/distilbert-student/final \
        --num-examples 200 --output outputs/distilbert-student/plausibility.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import ID2LABEL, LABEL_TOXIC, build_splits, load_raw


# --------------------------------------------------------------------------- #
# Saf yardımcılar (torch/lime gerektirmez, test edilebilir)
# --------------------------------------------------------------------------- #
def top_k_mask(feature_weights: list[tuple[int, float]], n_tokens: int, k: int) -> list[int]:
    """Pozitif ağırlıklı (Toxic yönünde) en güçlü k kelime konumunu 1 yapar."""
    positive = sorted(((i, w) for i, w in feature_weights if w > 0), key=lambda x: -x[1])
    mask = [0] * n_tokens
    for i, _ in positive[:k]:
        if 0 <= i < n_tokens:
            mask[int(i)] = 1
    return mask


def token_prf(true: list[int], pred: list[int]) -> tuple[float, float, float]:
    """Kelime düzeyinde precision, recall, F1."""
    if len(true) != len(pred):
        raise ValueError("Maskeler aynı uzunlukta olmalı")
    tp = sum(1 for t, p in zip(true, pred) if t and p)
    n_pred, n_true = sum(pred), sum(true)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


# --------------------------------------------------------------------------- #
# Model sarmalayıcı
# --------------------------------------------------------------------------- #
class Classifier:
    """Metni (boşlukla ayrılmış token'lar) olasılıklara çevirir; eğitimle aynı tokenizasyon."""

    def __init__(self, model_dir: str, max_length: int = 128, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.max_length = max_length
        self.batch_size = batch_size

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        out = []
        for s in range(0, len(texts), self.batch_size):
            batch = [t.split(" ") for t in texts[s : s + self.batch_size]]
            enc = self.tokenizer(
                batch,
                is_split_into_words=True,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with self.torch.no_grad():
                logits = self.model(**enc).logits
            out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


def make_explainer(seed: int):
    from lime.lime_text import LimeTextExplainer

    return LimeTextExplainer(
        class_names=[ID2LABEL[0], ID2LABEL[1]],
        bow=False,  # özellik id'si = kelimenin konumu
        split_expression=lambda s: s.split(" "),
        random_state=seed,
    )


def explain_toxic(explainer, clf: Classifier, text: str, num_samples: int, num_features: int):
    exp = explainer.explain_instance(
        text,
        clf.predict_proba,
        labels=(LABEL_TOXIC,),
        num_features=num_features,
        num_samples=num_samples,
    )
    return exp, exp.as_map()[LABEL_TOXIC]


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description="LIME plausibility (insan gerekçesi uyumu)")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--num-examples", type=int, default=200, help="0 = uygun tüm test örnekleri")
    p.add_argument("--lime-samples", type=int, default=1000, help="Örnek başına LIME pertürbasyonu")
    p.add_argument("--top-k", default="5", help="Tam sayı ya da 'auto' (= insan gerekçesindeki kelime sayısı)")
    p.add_argument("--only-correct", action="store_true", help="Yalnızca modelin Toxic dediği örnekler")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--cache-dir", default="data/raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default=None, help="Sonuç JSON yolu")
    p.add_argument("--html", type=int, default=None, help="Bu indeksteki örnek için LIME HTML kaydet")
    args = p.parse_args(argv)

    data, divisions = load_raw(args.cache_dir)
    test = build_splits(data, divisions)["test"]
    clf = Classifier(args.model_dir, max_length=args.max_length)
    explainer = make_explainer(args.seed)

    candidates = [ex for ex in test if ex["label"] == LABEL_TOXIC and sum(ex["rationale"]) > 0]
    if args.only_correct:
        probs = clf.predict_proba([ex["text"] for ex in candidates])
        candidates = [ex for ex, pr in zip(candidates, probs) if pr.argmax() == LABEL_TOXIC]
    rng = np.random.default_rng(args.seed)
    if args.num_examples and args.num_examples < len(candidates):
        idx = sorted(rng.choice(len(candidates), args.num_examples, replace=False).tolist())
        candidates = [candidates[i] for i in idx]
    print(f"{len(candidates)} Toxic test örneği açıklanacak (LIME, {args.lime_samples} pertürbasyon)")

    rows, failures = [], []
    for n, ex in enumerate(candidates, 1):
        n_tok = len(ex["tokens"])
        k = sum(ex["rationale"]) if args.top_k == "auto" else int(args.top_k)
        try:
            _, weights = explain_toxic(explainer, clf, ex["text"], args.lime_samples, n_tok)
        except Exception as e:  # hatayı yutmak yerine kaydet
            failures.append({"id": ex["id"], "error": repr(e)})
            continue
        pred_mask = top_k_mask(weights, n_tok, k)
        prec, rec, f1 = token_prf(ex["rationale"], pred_mask)
        rows.append({"id": ex["id"], "k": k, "precision": prec, "recall": rec, "f1": f1})
        if n % 25 == 0:
            print(f"  {n}/{len(candidates)}  ortalama F1 şu ana kadar: {np.mean([r['f1'] for r in rows]):.4f}")

    summary = {
        "model_dir": args.model_dir,
        "n_explained": len(rows),
        "n_failed": len(failures),
        "top_k": args.top_k,
        "lime_samples": args.lime_samples,
        "only_correct": args.only_correct,
        "plausibility_token_f1": float(np.mean([r["f1"] for r in rows])) if rows else None,
        "token_precision": float(np.mean([r["precision"] for r in rows])) if rows else None,
        "token_recall": float(np.mean([r["recall"] for r in rows])) if rows else None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if failures:
        print(f"UYARI: {len(failures)} örnek açıklanamadı, ilk hata: {failures[0]['error']}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps({"summary": summary, "per_example": rows, "failures": failures}, indent=2),
            encoding="utf-8",
        )

    if args.html is not None:
        ex = test[args.html]
        exp, _ = explain_toxic(explainer, clf, ex["text"], args.lime_samples, 10)
        out = Path(args.output).with_suffix(f".example{args.html}.html") if args.output else Path(
            f"lime_example_{args.html}.html"
        )
        exp.save_to_file(str(out), labels=(LABEL_TOXIC,))
        print(f"LIME HTML: {out}  (gerçek: {ID2LABEL[ex['label']]})")


if __name__ == "__main__":
    main()
