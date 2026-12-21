# Metodoloji

## Veri

HateXplain 20.148 gönderi içerir. Resmi `post_id_divisions.json` bölünmeleri 19.229 gönderiyi kapsar:
15.383 train, 1.922 val ve 1.924 test. Üç etiketleyicinin üç farklı etiket verdiği ("undecided")
gönderiler bölünmelerde zaten yer almaz.

İndirilen dosyaların SHA-256 değerleri `data/download.py` içinde sabitlenmiştir. Kaynak depo değişirse
bir uyarı verilir, çünkü sonuçlar yayımlanan sayılarla karşılaştırılamaz hale gelebilir.

### Etiketler

Her etiketleyicinin oyu önce seçilen şemaya çevrilir, sonra **katı çoğunluk** alınır:

| Şema | Sınıflar | [hatespeech, offensive, normal] örneği |
|---|---|---|
| `binary` | 0 normal, 1 toxic (hatespeech + offensive) | 2/3 → toxic |
| `three_class` | 0 normal, 1 offensive, 2 hatespeech | çoğunluk yok → atılır |

Her iki şemada da 0 = normal olduğundan, **toksiklik skoru** her zaman `1 − P(normal)` olarak tanımlanır.
Yanlılık metrikleri ve açıklama yöntemleri bu ortak skoru kullanır.

### Gerekçeler (rationale)

Gerekçe maskesini yalnızca gönderiyi toksik bulan etiketleyiciler verir; bu yüzden bir gönderide
2 ya da 3 maske bulunur. Kelime düzeyindeki altın gerekçe `data.rationale_aggregation` ile belirlenir:

- `majority` (varsayılan): gerekçe verenlerin katı çoğunluğu (2/2, 2/3 veya 3/3)
- `any`: en az bir kişi
- `all`: herkes

Normal gönderilerin gerekçesi boştur. Eğitimde ve açıklama değerlendirmesinde aynı tanım kullanılır.

### Hedef topluluklar

Bir gönderi, en az 2 etiketleyicinin seçtiği toplulukları hedef alır ("None" hariç). Bu, makaledeki
tanımla aynıdır. Yanlılık metrikleri makaledeki 10 topluluk üzerinden hesaplanır: African, Islam, Jewish,
Homosexual, Women, Refugee, Arab, Caucasian, Asian ve Hispanic.

### Ön işleme

Temizlik **token listesi üzerinde** yapılır ve aynı konumlar gerekçe maskesinden de silinir.
Böylece model, açıklama yöntemleri ve insan gerekçesi birebir aynı kelime dizisini görür
(`text.split(" ") == tokens`).

- `<user>`, `<url>`, `<email>`, `<phone>` yer tutucuları atılır (`data.drop_placeholders`)
- Diğer yer tutucular sade kelimeye çevrilir: `<number>` → `number`, `<censored>` → `censored`
- URL ve `@mention` token'ları atılır, `#` işareti kaldırılır
- Train setinden gerekçesi olmayan toksik gönderiler atılır (2 gönderi); val ve test olduğu gibi bırakılır

Ham kullanıcı metni (`predict`, demo) `tokenize_raw_text` ile HateXplain'e benzer kelimelere bölünür.
HateXplain'de ASCII noktalama işareti neredeyse hiç bulunmadığından, ham metindeki bu işaretler atılır.

## Modeller ve kayıplar

Model girdisi kelime listesidir (`is_split_into_words=True`). Gerekçe maskesi subword'lere `word_ids()` ile
yayılır; özel token'lar 0 alır. Toplam kayıp:

```
L = alpha · CE_w(öğrenci, y) + (1 − alpha) · T² · KL(softmax(t/T) ‖ softmax(s/T))   [öğretmen varsa]
  + lambda · CE(gerekçe dağılımı, son katman [CLS] dikkati)                          [lambda > 0 ise]
```

- **Sınıf ağırlıkları** (`train.class_weights`): `w_c = N / (K · n_c)`
- **Bilgi damıtma** (`distill.*`): öğretmen ile öğrenci aynı kelime dağarcığını paylaşmak zorundadır.
  `bert-base-uncased` ile `distilbert-base-uncased` bu koşulu sağlar; aksi halde eğitim hata vererek durur.
- **Gerekçe denetimi** (`rationale.supervision_weight`): son katmanda `[CLS]` token'ının başlık ortalamalı
  dikkat dağılımı, normalize edilmiş altın gerekçeye çapraz entropi ile yaklaştırılır. Yalnızca gerekçesi
  olan örneklere uygulanır. Dikkat ağırlıkları için eğitim sırasında `attn_implementation="eager"` kullanılır;
  kaydedilen model yeniden varsayılan (hızlı) uygulamayla yüklenir.

En iyi checkpoint val macro F1'e göre seçilir; isteğe bağlı erken durdurma vardır.

## Değerlendirme

### Sınıflandırma

Accuracy, macro ve weighted F1, sınıf bazında P/R/F1, karışıklık matrisi ve toksik/normal ayrımı için AUROC.
Üç sınıflı şemada ek olarak one-vs-rest macro AUROC raporlanır.

### Yanlılık (Borkan vd., 2019)

Her topluluk *g* için, *y* = toksik mi ve *s* = P(toksik) ile:

| Metrik | Kullanılan gönderiler | Düşükse anlamı |
|---|---|---|
| Subgroup AUC | *g*'yi hedef alanlar | model *g* içinde toksik ile normali ayıramıyor |
| BPSN AUC | *g*'yi hedef almayan toksik + *g*'yi hedef alan normal | *g*'den bahseden normal gönderiler toksik sanılıyor |
| BNSP AUC | *g*'yi hedef almayan normal + *g*'yi hedef alan toksik | *g*'ye yönelik toksik gönderiler kaçırılıyor |

Topluluklar, p = −5 ile genelleştirilmiş ortalamada birleştirilir (GMB). Bu ortalama en kötü topluluğa
ağırlık verir. Test setinde bazı topluluklarda çok az normal gönderi vardır (ör. Hispanic: 2).
Her iki sınıftan 5'ten az örneği olan topluluklar `communities_unreliable` listesinde raporlanır.

### Açıklanabilirlik (DeYoung vd., 2020 — ERASER)

Değerlendirme, test setinde gerekçesi olan toksik gönderiler üzerinde yapılır (ikili şemada 1.106 gönderi).
Her yöntem kelime başına bir "toksiklik katkısı" üretir. Pozitif skorlu en yüksek *k* kelime
(varsayılan 5; `--k auto` ile altın gerekçe uzunluğu) açıklama kabul edilir.

| Yöntem | Tanım |
|---|---|
| `occlusion` | kelime çıkarılınca P(toksik)'teki düşüş |
| `lime` | LIME, `bow=False`: özellikler kelime konumlarıdır, toksik yönü açıklanır |
| `grad_x_input` | log P(toksik)'in girdi gömmesine göre gradyanı × gömme, subword'ler toplanır |
| `integrated_gradients` | sıfır gömmeden 32 adımlı orta nokta Riemann toplamı (tamlık testle doğrulanır) |
| `attention` | son katman `[CLS]` dikkati, başlık ortalaması |

| Metrik | Tür | Tanım |
|---|---|---|
| Token F1 | plausibility | top-k maskesi ile altın maske arasında kelime düzeyinde F1 (örnek ortalaması) |
| IOU F1 | plausibility | ardışık kelime grupları (span) IOU ≥ 0.5 ise eşleşir; tüm veri üzerinde F1 |
| AUPRC | plausibility | sürekli skorların altın maskeye göre ortalama hassasiyeti |
| Comprehensiveness ↑ | faithfulness | P(toksik \| tam) − P(toksik \| top-k çıkarılmış) |
| Sufficiency ↓ | faithfulness | P(toksik \| tam) − P(toksik \| yalnızca top-k) |

## Makaleden farklar

- **Gerekçe hedefi:** Makale maskelerin ortalamasını sıcaklıklı softmax'tan geçirir ve normal gönderilere
  düzgün (uniform) dağılım verir. Bu repo çoğunluk maskesini normalize eder ve normal gönderilere dikkat
  kaybı uygulamaz.
- **λ:** Makale BERT için λ = 100'ü en iyi bulmuştur (0.001–100 aralığında arandı). Buradaki varsayılan
  λ = 1'dir; `--set rationale.supervision_weight=...` ile tarama yapılması önerilir.
- **Açıklama metrikleri:** top-k seçimi, kelime/span tanımı ve LIME ayarları sonuçları belirgin biçimde
  etkiler. Bu yüzden karşılaştırma bu repo içindeki modeller arasında yapılmalıdır.
- **İkili şema ve damıtma** makalede yer almaz; bu projenin katkısıdır.

## Tekrarlanabilirlik

- Tüm rastgelelik `train.seed` ile sabitlenir (Python, NumPy, torch, HF `data_seed`).
- Her çalışma klasörü kullanılan `config.yaml` dosyasını ve `metrics.json` içinde paket sürümlerini,
  GPU adını ve git commit'ini saklar.
- GPU'daki deterministik olmayan çekirdekler nedeniyle tekrarlanan çalışmalar arasında küçük farklar
  görülebilir. Sonuçlar birden fazla tohumla raporlanmalıdır.

## Kaynaklar

- Mathew vd. (2021). HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection. AAAI.
- Borkan vd. (2019). Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. WWW Companion.
- DeYoung vd. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.
- Hinton vd. (2015). Distilling the Knowledge in a Neural Network.
- Sundararajan vd. (2017). Axiomatic Attribution for Deep Networks (Integrated Gradients). ICML.
- Ribeiro vd. (2016). "Why Should I Trust You?" Explaining the Predictions of Any Classifier (LIME). KDD.
