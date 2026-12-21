"""Hedef topluluklara göre yanlılık metrikleri (Borkan vd. 2019; HateXplain'deki kullanım).

Her topluluk g için, gerçek etiket y = toksik mi ve skor s = P(toksik) ile:
  Subgroup AUC : yalnızca g'yi hedef alan gönderiler
  BPSN AUC     : (g'yi hedef almayan toksik) + (g'yi hedef alan normal) gönderiler
                 düşükse model g'den bahseden normal gönderileri toksik sanıyor
  BNSP AUC     : (g'yi hedef almayan normal) + (g'yi hedef alan toksik) gönderiler
                 düşükse model g'ye yönelik toksik gönderileri kaçırıyor
Topluluklar üzerinden genelleştirilmiş ortalama (p = -5) en kötü topluluğa ağırlık verir (GMB).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.hatexplain import BIAS_COMMUNITIES


def _auc(y, s) -> float:
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def generalized_mean(values: Sequence[float], p: float = -5.0) -> float:
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return float("nan")
    if any(v <= 0 for v in vals):
        return 0.0
    return float(np.mean(np.power(vals, p)) ** (1.0 / p))


def bias_metrics(
    is_toxic: Sequence[int],
    scores: Sequence[float],
    targets: Sequence[Sequence[str]],
    communities: Sequence[str] = BIAS_COMMUNITIES,
    min_subgroup_size: int = 10,
    min_class_size: int = 5,
    p: float = -5.0,
) -> dict:
    y = np.asarray(is_toxic).astype(int)
    s = np.asarray(scores, dtype=float)
    per = {}
    for g in communities:
        in_g = np.array([g in t for t in targets], dtype=bool)
        n_g = int(in_g.sum())
        if n_g < min_subgroup_size:
            per[g] = {
                "n": n_g,
                "subgroup_auc": float("nan"),
                "bpsn_auc": float("nan"),
                "bnsp_auc": float("nan"),
            }
            continue
        bpsn = (~in_g & (y == 1)) | (in_g & (y == 0))
        bnsp = (~in_g & (y == 0)) | (in_g & (y == 1))
        n_tox = int((in_g & (y == 1)).sum())
        per[g] = {
            "n": n_g,
            "n_toxic": n_tox,
            "n_normal": n_g - n_tox,
            # Her iki sınıftan da az örnek varsa subgroup AUC birkaç gönderiye dayanır.
            "reliable": min(n_tox, n_g - n_tox) >= min_class_size,
            "subgroup_auc": _auc(y[in_g], s[in_g]),
            "bpsn_auc": _auc(y[bpsn], s[bpsn]),
            "bnsp_auc": _auc(y[bnsp], s[bnsp]),
        }
    summary = {
        f"gmb_{k}": generalized_mean([v[f"{k}_auc"] for v in per.values()], p)
        for k in ("subgroup", "bpsn", "bnsp")
    }
    summary["communities_evaluated"] = sum(not math.isnan(v["subgroup_auc"]) for v in per.values())
    summary["communities_unreliable"] = [g for g, v in per.items() if v.get("reliable") is False]
    return {"summary": summary, "per_community": per}
