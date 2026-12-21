# hate-speech-detection

NLP tabanlı nefret söylemi tespiti: [HateXplain](https://github.com/punyajoy/HateXplain) veri seti üzerinde
**ikili (Toxic / Normal)** sınıflandırma, BERT → DistilBERT **bilgi damıtma** ve modelin kararlarının
insan gerekçeleriyle ne kadar örtüştüğünü ölçen **LIME plausibility** analizi.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FerhatAkyuz/hate-speech-detection/blob/main/notebooks/colab_pipeline.ipynb)

## Proje yapısı

```
src/
  data.py        # indirme, ikili etiketleme, token düzeyinde temizlik, gerekçe birleştirme
  quality.py     # veri kalite raporu
  train.py       # eğitim (+ --teacher ile KL tabanlı bilgi damıtma), test metrikleri
  explain.py     # LIME plausibility (Toxic sınıfı, konum bazlı eşleştirme)
data/
  synthetic.csv  # elle yazılmış 50 örnek (isteğe bağlı, --use-synthetic)
notebooks/
  colab_pipeline.ipynb   # tüm akışı Colab'de çalıştırır
tests/           # veri ve ölçüm fonksiyonları için birim testleri
```

## Kurulum

```bash
pip install -r requirements.txt
pytest            # torch/GPU gerektirmeyen birim testleri
```

## Kullanım

```bash
# Veri kalite raporu (ham veri data/raw/ altına indirilir)
python -m src.quality

# 1) Öğretmen
python -m src.train --model bert-base-uncased --output-dir outputs/bert-teacher

# 2) Öğrenci: bilgi damıtma ile
python -m src.train --model distilbert-base-uncased --teacher outputs/bert-teacher/final \
    --output-dir outputs/distilbert-kd --epochs 10 --lr 3e-5 --weight-decay 0.05 \
    --warmup-steps 300 --scheduler cosine --early-stopping 2

# 3) Karşılaştırma: damıtmasız DistilBERT (aynı ayarlar, --teacher yok)
python -m src.train --model distilbert-base-uncased --output-dir outputs/distilbert-baseline ...

# 4) Plausibility
python -m src.explain --model-dir outputs/distilbert-kd/final --num-examples 200 \
    --output outputs/distilbert-kd/plausibility.json
```

Her eğitim `outputs/<isim>/` altına `final/` (model + tokenizer), `metrics.json`,
`classification_report.txt` ve `confusion_matrix.png` yazar.

## Yöntem

**Etiketler.** Her etiketleyicinin oyu önce ikiliye çevrilir (`hatespeech`/`offensive` → Toxic=0,
`normal` → Normal=1), sonra çoğunluk alınır. Resmi bölünmelerde 3 farklı etiketli gönderi yoktur.

**Gerekçe (rationale).** Bir kelime, en az 2 etiketleyici işaretlediyse insan gerekçesi sayılır.
Aynı tanım hem veride hem plausibility ölçümünde kullanılır.

**Temizlik.** `<user>`, URL ve @mention token'ları silinir, `#` kaldırılır. Temizlik token listesi
üzerinde yapılır ve gerekçe maskesi aynı konumlardan kırpılır. Böylece model, LIME ve insan gerekçesi
aynı kelime dizisini görür. Kalite filtresi (gerekçesi olmayan Toxic örnekleri atmak) yalnızca train'e uygulanır.

**Bilgi damıtma.** `--teacher` verildiğinde kayıp
`alpha · CE(öğrenci, etiket) + (1 − alpha) · T² · KL(öğretmen ‖ öğrenci)` olur (varsayılan alpha=0.5, T=2).
Öğretmen ve öğrencinin aynı kelime dağarcığını kullanması gerekir (bert-base-uncased ↔ distilbert-base-uncased).

**Plausibility.** Test setindeki, gerekçesi olan Toxic gönderiler için LIME **Toxic** sınıfını açıklar.
Toxic yönünde en güçlü k kelime (varsayılan 5, `--top-k auto` ile insan gerekçesindeki kelime sayısı)
konumlarına göre insan gerekçesiyle karşılaştırılır; kelime düzeyinde precision/recall/F1 raporlanır.

## Sonuçlar

Tam eğitim sonuçları notebook çalıştırıldıktan sonra buraya eklenecek.

| Model | Accuracy | Macro F1 | Toxic F1 | Plausibility F1 |
|---|---|---|---|---|
| BERT (öğretmen) | – | – | – | – |
| DistilBERT + damıtma | – | – | – | – |
| DistilBERT (damıtmasız) | – | – | – | – |

## Bilinen sınırlamalar / sonraki adımlar

- Gerekçeler henüz eğitimde kullanılmıyor; HateXplain makalesindeki gibi attention'a gerekçe denetimi eklenebilir.
- Sentetik veri (50 örnek) eğitim setine göre çok küçük; etkisi ayrı bir deneyle ölçülmeli.
- LIME stokastiktir; `--seed` ile sabitlenir, farklı tohumlarla tekrar edilmesi önerilir.

## Lisans

[LICENSE](LICENSE)
