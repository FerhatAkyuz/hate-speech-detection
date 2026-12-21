"""Eğitilmiş modeller için ortak tahmin + kelime düzeyinde açıklama arayüzü.

Her tahminci şunları sağlar:
    scheme                         : etiket şeması
    predict_proba(list[list[str]]) : (N, C) olasılıklar
    predict(list[str])             : ham metinler için etiket ve olasılıklar
    word_scores(tokens, method)    : kelime başına "toksiklik katkısı" (yüksek = daha toksik)

Yöntemler:
    occlusion   (her model)      : kelime çıkarılınca P(toksik)'teki düşüş
    lime        (her model)      : LIME, konum bazlı (bow=False), toksik yönü
    grad_x_input (transformer)   : gradyan × girdi gömmesi
    integrated_gradients (transf.): sıfır gömmeden entegre gradyanlar
    attention   (transformer)    : son katman [CLS] dikkati (başlık ortalaması)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .data.labels import NORMAL_ID, LabelScheme
from .data.preprocessing import tokenize_raw_text

GENERIC_METHODS = ("occlusion", "lime")
TRANSFORMER_METHODS = (*GENERIC_METHODS, "grad_x_input", "integrated_gradients", "attention")


class BasePredictor:
    scheme: LabelScheme
    methods: tuple[str, ...] = GENERIC_METHODS
    drop: tuple[str, ...] = ()

    # ---- alt sınıflar uygular ----
    def predict_proba(self, batch: Sequence[Sequence[str]]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _method_scores(self, tokens: list[str], method: str, **kw) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError(method)

    # ---- ortak ----
    def toxicity(self, batch: Sequence[Sequence[str]]) -> np.ndarray:
        return 1.0 - self.predict_proba(batch)[:, NORMAL_ID]

    def predict(self, texts: Sequence[str]) -> list[dict]:
        token_lists = [tokenize_raw_text(t, drop=self.drop) for t in texts]
        probs = self.predict_proba(token_lists)
        out = []
        for toks, pr in zip(token_lists, probs, strict=True):
            out.append(
                {
                    "label": self.scheme.names[int(pr.argmax())],
                    "p_toxic": float(1.0 - pr[NORMAL_ID]),
                    "probs": {n: float(p) for n, p in zip(self.scheme.names, pr, strict=True)},
                    "tokens": toks,
                }
            )
        return out

    def word_scores(self, tokens: Sequence[str], method: str = "occlusion", **kw) -> np.ndarray:
        tokens = list(tokens)
        if method not in self.methods:
            raise ValueError(
                f"{type(self).__name__} için desteklenmeyen yöntem: {method!r} (seçenekler: {self.methods})"
            )
        if not tokens:
            return np.zeros(0)
        if method == "occlusion":
            return self._occlusion(tokens)
        if method == "lime":
            return self._lime(tokens, **kw)
        return self._method_scores(tokens, method, **kw)

    def _occlusion(self, tokens: list[str]) -> np.ndarray:
        variants = [tokens] + [tokens[:i] + tokens[i + 1 :] for i in range(len(tokens))]
        tox = self.toxicity(variants)
        return tox[0] - tox[1:]

    def _lime(self, tokens: list[str], num_samples: int = 1000, seed: int = 42, **_) -> np.ndarray:
        try:
            from lime.lime_text import LimeTextExplainer
        except ImportError as e:  # pragma: no cover
            raise ImportError("LIME için: pip install 'hatespeech[explain]'") from e
        explainer = LimeTextExplainer(
            class_names=["normal", "toxic"],
            bow=False,
            split_expression=lambda s: s.split(" "),
            random_state=seed,
        )

        def fn(texts):
            t = self.toxicity([s.split(" ") for s in texts])
            return np.stack([1.0 - t, t], axis=1)

        exp = explainer.explain_instance(
            " ".join(tokens), fn, labels=(1,), num_features=len(tokens), num_samples=num_samples
        )
        scores = np.zeros(len(tokens))
        for idx, w in exp.as_map()[1]:
            scores[int(idx)] = w
        return scores


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class TransformerPredictor(BasePredictor):
    methods = TRANSFORMER_METHODS

    def __init__(self, model_dir: str | Path, device: str | None = None, batch_size: int = 64):
        import torch

        from .modeling import load_classifier, load_meta, load_tokenizer, scheme_from_dir

        self.torch = torch
        self.model_dir = str(model_dir)
        meta = load_meta(model_dir)
        self.scheme = scheme_from_dir(model_dir)
        self.max_length = int(meta.get("max_length", 128))
        self.drop = tuple(meta.get("drop_placeholders", ("<user>", "<url>", "<email>", "<phone>")))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = load_tokenizer(self.model_dir)
        self.model = load_classifier(self.model_dir).to(self.device).eval()
        self._attn_model = None

    def _encode(self, batch: Sequence[Sequence[str]]):
        enc = self.tokenizer(
            [list(t) for t in batch],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        return enc

    def _model_inputs(self, enc):
        return {k: enc[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def predict_proba(self, batch: Sequence[Sequence[str]]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(batch), self.batch_size):
                enc = self._encode(batch[s : s + self.batch_size])
                logits = self.model(**self._model_inputs(enc)).logits.float()
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, self.scheme.num_labels))
        return np.concatenate(out, axis=0)

    @staticmethod
    def _toxic_logprob(logits):
        import torch

        return torch.logsumexp(logits[:, 1:], dim=-1) - torch.logsumexp(logits, dim=-1)

    def _to_words(self, subword_scores, word_ids, n_words: int) -> np.ndarray:
        scores = np.zeros(n_words)
        for s, w in zip(subword_scores, word_ids, strict=True):
            if w is not None and w < n_words:
                scores[w] += float(s)
        return scores

    def _method_scores(self, tokens: list[str], method: str, steps: int = 32, **_) -> np.ndarray:
        enc = self._encode([tokens])
        word_ids = enc.word_ids(0)
        if method == "attention":
            return self._to_words(self._attention(enc), word_ids, len(tokens))
        if method == "grad_x_input":
            return self._to_words(self._integrated(enc, steps=1, baseline_scale=None), word_ids, len(tokens))
        if method == "integrated_gradients":
            return self._to_words(
                self._integrated(enc, steps=steps, baseline_scale=0.0), word_ids, len(tokens)
            )
        raise ValueError(method)  # pragma: no cover

    def _integrated(self, enc, steps: int, baseline_scale: float | None) -> np.ndarray:
        """steps=1 ve baseline yok: gradyan×girdi. Aksi halde sıfır gömmeden IG (Riemann, orta nokta)."""
        torch = self.torch
        inputs = self._model_inputs(enc)
        emb_layer = self.model.get_input_embeddings()
        with torch.no_grad():
            emb = emb_layer(inputs["input_ids"])  # (1, L, D)
        if baseline_scale is None:
            scaled = emb.clone().requires_grad_(True)
            mask = inputs["attention_mask"]
        else:
            alphas = (torch.arange(steps, device=emb.device, dtype=emb.dtype) + 0.5) / steps
            baseline = emb * baseline_scale
            scaled = (baseline + alphas.view(-1, 1, 1) * (emb - baseline)).requires_grad_(True)
            mask = inputs["attention_mask"].expand(steps, -1)
        logits = self.model(inputs_embeds=scaled, attention_mask=mask).logits.float()
        target = self._toxic_logprob(logits).sum()
        (grads,) = torch.autograd.grad(target, scaled)
        if baseline_scale is None:
            attr = (grads * emb).sum(-1)[0]
        else:
            attr = (grads.mean(0, keepdim=True) * (emb - emb * baseline_scale)).sum(-1)[0]
        return attr.detach().cpu().numpy()

    def _attention(self, enc) -> np.ndarray:
        torch = self.torch
        if self._attn_model is None:
            from .modeling import load_classifier

            self._attn_model = load_classifier(self.model_dir, eager_attention=True).to(self.device).eval()
        with torch.no_grad():
            out = self._attn_model(**self._model_inputs(enc), output_attentions=True)
        return out.attentions[-1][0, :, 0, :].mean(0).cpu().numpy()


# --------------------------------------------------------------------------- #
# TF-IDF + lojistik regresyon
# --------------------------------------------------------------------------- #
class BaselinePredictor(BasePredictor):
    methods = GENERIC_METHODS

    def __init__(self, path: str | Path):
        import joblib

        from .data.labels import get_scheme

        bundle = joblib.load(Path(path))
        self.vectorizer = bundle["vectorizer"]
        self.clf = bundle["classifier"]
        self.scheme = get_scheme(bundle["label_scheme"])
        self.drop = tuple(bundle.get("drop_placeholders", ("<user>", "<url>", "<email>", "<phone>")))

    def predict_proba(self, batch: Sequence[Sequence[str]]) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros((0, self.scheme.num_labels))
        return self.clf.predict_proba(self.vectorizer.transform([list(t) for t in batch]))


def load_predictor(path: str | Path, **kw) -> BasePredictor:
    """Klasör -> transformer; .joblib dosyası (ya da onu içeren klasör) -> TF-IDF baseline."""
    p = Path(path)
    if p.is_file() and p.suffix == ".joblib":
        return BaselinePredictor(p)
    if p.is_dir() and (p / "model.joblib").exists() and not (p / "config.json").exists():
        return BaselinePredictor(p / "model.joblib")
    if p.is_dir() and (p / "final" / "config.json").exists():
        p = p / "final"
    return TransformerPredictor(p, **kw)
