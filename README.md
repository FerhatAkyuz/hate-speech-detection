# Açıklanabilir Nefret Söylemi Tespiti

[![CI](https://github.com/FerhatAkyuz/hate-speech-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/FerhatAkyuz/hate-speech-detection/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FerhatAkyuz/hate-speech-detection/blob/main/notebooks/colab_pipeline.ipynb)

[HateXplain](https://github.com/punyajoy/HateXplain) veri seti üzerinde nefret söylemi tespiti için
uçtan uca, test edilmiş ve tekrarlanabilir bir araştırma altyapısı:

- **Modeller:** TF-IDF + lojistik regresyon baseline, BERT, DistilBERT
- **Bilgi damıtma:** BERT öğretmenden DistilBERT öğrenciye KL tabanlı damıtma
- **Gerekçe denetimi:** son katman `[CLS]` dikkatini insan gerekçelerine yaklaştıran ek kayıp (HateXplain [Attn])
- **İki etiket şeması:** ikili (normal / toxic) ve üç sınıflı (normal / offensive / hatespeech)
- **Değerlendirme:** accuracy, macro F1, AUROC ve hedef topluluklara göre yanlılık metrikleri (Subgroup / BPSN / BNSP AUC, GMB)
- **Açıklanabilirlik:** 5 yöntem (occlusion, LIME, gradyan×girdi, integrated gradients, dikkat), plausibility (token F1, IOU F1, AUPRC) ve faithfulness (comprehensiveness, sufficiency) ölçümleri
- **Araçlar:** `hsd` komut satırı, Python tahmin API'si, Gradio demosu, Colab notebook'u, 55 test ve GitHub Actions CI

## Sonuçlar

Test seti: 1.924 gönderi. TF-IDF satırları bu repodaki kodla üretildi. Transformer satırları,
[Colab notebook'u](notebooks/colab_pipeline.ipynb) çalıştırıldıktan sonra `hsd compare outputs/*` çıktısıyla doldurulacak.

**İkili (normal / toxic)**

| Model | Accuracy | Macro F1 | AUROC | GMB-Subgroup | GMB-BPSN | GMB-BNSP |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.7568 | 0.7519 | 0.8311 | 0.7003 | 0.6213 | 0.7789 |
| BERT (öğretmen) | – | – | – | – | – | – |
| DistilBERT | – | – | – | – | – | – |
| DistilBERT + damıtma | – | – | – | – | – | – |
| DistilBERT + damıtma + gerekçe | – | – | – | – | – | – |

**Üç sınıflı** (HateXplain makalesiyle aynı kurulum)

| Model | Accuracy | Macro F1 | AUROC | GMB-Subgroup | GMB-BPSN | GMB-BNSP |
|---|---|---|---|---|---|---|
| TF-IDF + LR (bu repo) | 0.6663 | 0.6566 | 0.8275 | 0.7147 | 0.6252 | 0.7698 |
| CNN-GRU (makale) | 0.627 | 0.606 | 0.793 | 0.654 | 0.623 | 0.659 |
| BERT (makale) | 0.690 | 0.674 | 0.843 | 0.762 | 0.709 | 0.757 |
| BERT-HateXplain [Attn] (makale) | 0.698 | 0.687 | 0.851 | 0.807 | 0.745 | 0.763 |
| BERT (bu repo) | – | – | – | – | – | – |

Makale satırları Mathew vd. (2021), Tablo 6'dan alındı. TF-IDF baseline'ının açıklama metrikleri için
[docs/results_baseline.md](docs/results_baseline.md) dosyasına bakın. Açıklama metrikleri top-k seçimine ve
uygulama ayrıntılarına bağlı olduğundan makaledeki açıklama sayılarıyla doğrudan karşılaştırılamaz
(bkz. [Metodoloji](docs/METHODOLOGY.md#makaleden-farklar)).

## Hızlı başlangıç

```bash
git clone https://github.com/FerhatAkyuz/hate-speech-detection.git
cd hate-speech-detection
pip install -e ".[explain]"        # geliştirme için: pip install -e ".[dev]"

hsd data-report                                    # veri indirilir (data/raw/) ve özetlenir
hsd baseline --config configs/baseline_tfidf.yaml  # GPU gerektirmez, ~1 dakika
hsd train    --config configs/bert_teacher.yaml    # GPU önerilir
hsd train    --config configs/distilbert_kd.yaml
hsd explain  --model outputs/distilbert_kd --methods all --num-examples 300
hsd compare  outputs/* --output outputs/results.md
```

Her yapılandırma değeri komut satırından değiştirilebilir:

```bash
hsd train --config configs/distilbert_kd_rationale.yaml \
    --set rationale.supervision_weight=10 train.epochs=3 train.output_dir=outputs/kd_rat_l10
```

### Tahmin

```bash
hsd predict --model outputs/distilbert_kd --explain occlusion "those people are filthy animals"
```

```python
from hatespeech.predictor import load_predictor

model = load_predictor("outputs/distilbert_kd")       # ya da outputs/tfidf_logreg
res = model.predict(["you are such an idiot lol"])[0]
res["label"], res["p_toxic"]
model.word_scores(res["tokens"], "integrated_gradients")
```

### Demo

```bash
pip install -e ".[demo,explain]"
python app/app.py --model outputs/distilbert_kd
```

## Deneyler

| Yapılandırma | Açıklama |
|---|---|
| `baseline_tfidf.yaml` / `baseline_tfidf_3class.yaml` | TF-IDF (1–2 gram) + lojistik regresyon; C değeri val macro F1 ile seçilir |
| `bert_teacher.yaml` | BERT-base, ikili; damıtma deneylerinin öğretmeni |
| `distilbert_baseline.yaml` | Damıtmasız DistilBERT (kontrol deneyi) |
| `distilbert_kd.yaml` | DistilBERT + bilgi damıtma (α=0.5, T=2) |
| `distilbert_kd_rationale.yaml` | Damıtma + gerekçe (dikkat) denetimi (λ=1) |
| `bert_3class.yaml` | Üç sınıflı BERT, sınıf ağırlıklı |

Her çalışma `outputs/<isim>/` altına şunları yazar:
- `final/`: model, tokenizer ve meta veri
- `metrics.json`: val ve test sonuçları, yanlılık metrikleri, ortam bilgisi
- `predictions_{val,test}.csv`, `confusion_matrix_test.png`, `log_history.json`, `config.yaml`
- `hsd explain` çalıştırıldıktan sonra `explanations.json`

## Proje yapısı

```
src/hatespeech/
  config.py            YAML + `a.b=c` geçersiz kılmalı, tip denetimli yapılandırma
  data/                indirme (SHA-256 denetimi), etiket şemaları, ön işleme, gerekçe ve hedef birleştirme
  training/            özellik çıkarma (subword hizalı gerekçe), collator, KD + gerekçe kayıplı Trainer
  evaluation/          sınıflandırma ve yanlılık metrikleri, raporlar
  explain/             plausibility ve faithfulness metrikleri, değerlendirme akışı
  predictor.py         transformer ve TF-IDF için ortak tahmin + açıklama arayüzü
  baseline.py          TF-IDF + lojistik regresyon
  cli.py, reporting.py `hsd` komutları ve karşılaştırma tabloları
configs/               deney yapılandırmaları
app/app.py             Gradio demosu
notebooks/             Colab'de tam deney akışı
tests/                 birim + uçtan uca testler (internetsiz, minik modellerle)
docs/                  metodoloji ve sonuçlar
```

## Testler

```bash
pip install -e ".[dev]"
pytest              # 55 test, CPU'da ~10 sn
ruff check src tests app && ruff format --check src tests app
```

Testler internete çıkmaz: HateXplain biçiminde sahte veri ve aynı kelime dağarcığını paylaşan minik
BERT/DistilBERT modelleri oluşturulur. Eğitim, damıtma, gerekçe denetimi, üç sınıf, tüm açıklama
yöntemleri (integrated gradients'ın tamlık özelliği dahil) ve CLI uçtan uca çalıştırılır.

## Belgeler

- [Metodoloji](docs/METHODOLOGY.md): etiketleme, ön işleme, kayıplar, metrik tanımları ve makaleden farklar
- [Model kartı](MODEL_CARD.md): kullanım amacı, sınırlamalar ve etik notlar
- [Baseline sonuçları](docs/results_baseline.md)

## Kaynak

Veri seti ve değerlendirme protokolü:

> Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P., & Mukherjee, A. (2021).
> *HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection.* AAAI 2021.
> [arXiv:2012.10289](https://arxiv.org/abs/2012.10289)

## Lisans

Kod MIT lisanslıdır ([LICENSE](LICENSE)). HateXplain verisi kendi lisansına tabidir ve repoya dahil edilmez;
ilk çalıştırmada orijinal kaynaktan indirilir.

> ⚠️ Veri seti ve `data/synthetic.csv` saldırgan ve nefret içeren ifadeler barındırır.
