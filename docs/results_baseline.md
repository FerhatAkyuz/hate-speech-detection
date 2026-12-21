# TF-IDF baseline sonuçları

Aşağıdaki tablolar şu komutlarla üretildi (CPU, toplam birkaç dakika):

```bash
hsd baseline --config configs/baseline_tfidf.yaml
hsd baseline --config configs/baseline_tfidf_3class.yaml
hsd explain --model outputs/tfidf_logreg --methods occlusion lime --num-examples 0
hsd explain --model outputs/tfidf_logreg_3class --methods occlusion lime --num-examples 0
hsd compare outputs/tfidf_logreg outputs/tfidf_logreg_3class
```

Seçilen C değerleri: ikili 1.0, üç sınıflı 0.5. Açıklamalar, test setinde gerekçesi olan 1.106 toksik gönderinin tamamında, k = 5 ile hesaplandı.

### Sınıflandırma ve yanlılık (test)

| Çalışma | Şema | Accuracy | Macro F1 | AUROC | GMB-Subgroup | GMB-BPSN | GMB-BNSP |
|---|---|---|---|---|---|---|---|
| tfidf_logreg | binary | 0.7568 | 0.7519 | 0.8311 | 0.7003 | 0.6213 | 0.7789 |
| tfidf_logreg_3class | three_class | 0.6663 | 0.6566 | 0.8275 | 0.7147 | 0.6252 | 0.7698 |

### Açıklanabilirlik (test, toksik gönderiler)

| Çalışma | Yöntem | Token F1 | IOU F1 | AUPRC | Comprehensiveness ↑ | Sufficiency ↓ |
|---|---|---|---|---|---|---|
| tfidf_logreg | occlusion | 0.3856 | 0.3062 | 0.6663 | 0.2726 | -0.2038 |
| tfidf_logreg | lime | 0.3824 | 0.3002 | 0.6795 | 0.2824 | -0.2127 |
| tfidf_logreg_3class | occlusion | 0.3880 | 0.3082 | 0.6690 | 0.2182 | -0.1550 |
| tfidf_logreg_3class | lime | 0.3821 | 0.3021 | 0.6858 | 0.2296 | -0.1598 |

Not: Test setinde Hispanic topluluğunda yalnızca 2 normal gönderi olduğundan bu topluluğun metrikleri güvenilir değildir (`communities_unreliable`).
