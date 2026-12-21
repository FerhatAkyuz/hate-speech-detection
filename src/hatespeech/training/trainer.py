"""Ek kayıplarla HF Trainer: sınıf ağırlıkları, bilgi damıtma ve gerekçe (dikkat) denetimi.

Toplam kayıp:
    L = alpha * CE_w(öğrenci, etiket) + (1 - alpha) * T^2 * KL(öğretmen_T || öğrenci_T)   [öğretmen varsa]
      + lambda * CE(gerekçe dağılımı, son katman [CLS] dikkati)                          [lambda > 0 ise]

Dikkat denetimi HateXplain'deki [Attn] yaklaşımıdır: son katmanda [CLS] token'ının
başlıklar üzerinden ortalanmış dikkat dağılımı, normalize edilmiş insan gerekçesine
çapraz entropi ile yaklaştırılır. Yalnızca gerekçesi olan örneklere uygulanır.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import Trainer
from transformers.modeling_outputs import SequenceClassifierOutput


def distillation_loss(student_logits, teacher_logits, temperature: float) -> torch.Tensor:
    T = temperature
    return F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),
        F.softmax(teacher_logits / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)


def attention_supervision_loss(attentions, rationale_mask, attention_mask) -> torch.Tensor:
    """Son katman [CLS] dikkati ile gerekçe dağılımı arasındaki çapraz entropi."""
    last = attentions[-1]  # (B, H, L, L)
    cls_attn = last[:, :, 0, :].mean(dim=1)  # (B, L)
    target = rationale_mask * attention_mask
    has = target.sum(dim=-1) > 0
    if not has.any():
        return cls_attn.sum() * 0.0
    target = target[has] / target[has].sum(dim=-1, keepdim=True)
    log_attn = torch.log(cls_attn[has].clamp_min(1e-12))
    return -(target * log_attn).sum(dim=-1).mean()


class HateSpeechTrainer(Trainer):
    def __init__(
        self,
        *args,
        class_weights: torch.Tensor | None = None,
        teacher=None,
        alpha: float = 0.5,
        temperature: float = 2.0,
        rationale_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # compute_loss batch ortalaması döndürür; gradyan biriktirmede bölmeyi Trainer'ın yapmasını
        # garanti eder (transformers 5'te model **kwargs aldığında aksi varsayılır).
        self.model_accepts_loss_kwargs = False
        self.class_weights = class_weights
        self.teacher = teacher
        self.alpha = alpha
        self.temperature = temperature
        self.rationale_weight = rationale_weight
        if self.teacher is not None:
            self.teacher.to(self.args.device).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        rationale = inputs.pop("rationale_mask", None)
        need_attn = self.rationale_weight > 0 and rationale is not None and model.training
        outputs = model(**inputs, output_attentions=need_attn)
        logits = outputs.logits

        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = F.cross_entropy(logits, labels, weight=weight)

        if self.teacher is not None:
            with torch.no_grad():
                t_logits = self.teacher(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
                ).logits
            loss = self.alpha * loss + (1.0 - self.alpha) * distillation_loss(
                logits, t_logits, self.temperature
            )

        if need_attn:
            if not outputs.attentions:
                raise RuntimeError(
                    "Model dikkat ağırlıklarını döndürmedi; attn_implementation='eager' ile yüklenmeli."
                )
            loss = loss + self.rationale_weight * attention_supervision_loss(
                outputs.attentions, rationale.to(logits.dtype), inputs["attention_mask"].to(logits.dtype)
            )

        # Yalnızca logits döndür: dikkat tensörlerinin tahmin sırasında biriktirilmesini önler.
        out = SequenceClassifierOutput(loss=loss, logits=logits)
        return (loss, out) if return_outputs else loss
