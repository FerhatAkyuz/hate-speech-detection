# Model Kartı

## Genel bakış

Bu repodaki modeller İngilizce sosyal medya gönderilerini **normal / toxic** (ikili) ya da
**normal / offensive / hatespeech** (üç sınıflı) olarak sınıflandırır. Her tahmin için kelime düzeyinde
açıklama üretebilirler. Modeller HateXplain veri seti üzerinde eğitilir ve değerlendirilir.

| | |
|---|---|
| Mimari | TF-IDF + lojistik regresyon, BERT-base-uncased, DistilBERT-base-uncased |
| Dil | İngilizce |
| Eğitim verisi | HateXplain train (15.381 gönderi; Twitter ve Gab) + isteğe bağlı 50 sentetik örnek |
| Değerlendirme | HateXplain test (1.924 gönderi); sınıflandırma, yanlılık ve açıklanabilirlik metrikleri |

## Amaçlanan kullanım

- Nefret söylemi tespiti ve açıklanabilirlik üzerine **araştırma ve eğitim**
- Bilgi damıtma ve gerekçe denetiminin etkilerini karşılaştırmak
- İnsan moderatörlere **yardımcı** sinyal üretmek; nihai karar insana ait olmalıdır

## Amaç dışı kullanım

- İnsan denetimi olmadan otomatik içerik kaldırma, hesap kapatma veya kişiler hakkında karar verme
- İngilizce dışındaki diller (Türkçe dahil) ya da Twitter/Gab'dan çok farklı alanlar
- Bireyleri izlemek veya profillemek

## Bilinen sınırlamalar ve riskler

- **Topluluklara göre yanlılık:** Model, belirli topluluklardan bahseden *normal* gönderileri daha sık
  toksik olarak işaretleyebilir. Bu durum düşük BPSN AUC değerlerinde görülür. Her çalışmanın
  `metrics.json` dosyasındaki `bias.per_community` alanı topluluk bazında incelenmelidir.
- **Küçük alt gruplar:** Test setinde bazı topluluklarda çok az normal örnek vardır (ör. Hispanic: 2).
  Bu toplulukların metrikleri güvenilir değildir ve `communities_unreliable` listesinde raporlanır.
- **Kimlik terimlerine aşırı bağımlılık:** Kelime çantası tabanlı baseline ve hatta transformer'lar, hakaret
  ya da kimlik terimlerinin varlığına aşırı ağırlık verebilir. İronik kullanım, alıntı, karşı-söylem ve
  topluluk içi kullanım (reclaimed slurs) yanlış sınıflandırılabilir.
- **Etiket belirsizliği:** "offensive" ile "hatespeech" arasındaki ayrım etiketleyiciler arasında bile
  tutarsızdır. Üç sınıflı modellerde en çok karışan sınıflar bunlardır.
- **Zamansal ve alan kayması:** Veri belirli bir dönemde toplanmıştır; sonradan ortaya çıkan argo ve kodlanmış ifadeler tanınmayabilir.
- **Açıklamalar:** Kelime skorları modelin davranışına dair yaklaşık bir bakış sunar. Yüksek plausibility,
  açıklamanın modele sadık olduğunu garanti etmez. Bu yüzden faithfulness metrikleri de raporlanır.

## Etik notlar

- Veri seti ve `data/synthetic.csv` saldırgan, ayrımcı ve nefret içeren ifadeler içerir. Bu içerikler
  yalnızca model eğitimi ve değerlendirmesi amacıyla kullanılır.
- Sentetik örnekler elle yazılmıştır, az sayıdadır (50) ve varsayılan olarak eğitime katılmaz.
- Gerçek bir moderasyon sisteminde kullanmadan önce hedef platformun verisiyle yeniden değerlendirme,
  topluluk bazında hata analizi ve itiraz mekanizması gereklidir.
