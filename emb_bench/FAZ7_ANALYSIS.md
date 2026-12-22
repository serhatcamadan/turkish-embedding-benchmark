# Faz 7 — Analiz: hangi fark gerçek, hangisi gürültü?

Kod: `faz7_analysis.py`; ham veri `analysis.json`, `sensitivity_alt_gold.json`. Girdi: Faz 5 `results.csv`
(25 answerable soru, k=5). Eşli bootstrap: 10.000 yeniden örnekleme, seed=17. "Gerçek" = `DECISION_RULE.md`:
recall farkı ≥3 soru **ve** %95 aralığı 0'ı dışlıyor.

## 1. Gürültü sınırı
Tek soru: **genel 4 puan (25), TR 6,25 (16), EN 11,1 (9)**; n=5'lik kategoride 20 puan. Aşağıdaki "Δ soru"
sütunu bu birimdedir (örn. +3 = 3 soru = 12 puan).

## 2. Eşli karşılaştırma (recall@5; B−A, soru sayısı; W/L/T = B'nin kazandığı/kaybettiği/berabere kaldığı soru)

| A → B | Δ soru | W / L / T | %95 aralık (ort.) | Δ TR / Δ EN | Gerçek mi? |
|---|---|---|---|---|---|
| minilm → e5-base | +6,0 | 6 / 0 / 19 | [0,08; 0,40] | +6,0 / 0 | **GERÇEK** |
| minilm → bge-m3 | +8,5 | 9 / 1 / 15 | [0,14; 0,56] | +7,5 / +1,0 | **GERÇEK** |
| minilm → openai-3-small | +6,0 | 7 / 1 / 17 | [0,04; 0,44] | +3,0 / +3,0 | **GERÇEK** |
| minilm → bm25 | +5,0 | 6 / 1 / 18 | [0,000; 0,400] | +5,0 / 0 | sınırda (alt sınır tam 0,000, aralık 0'a değiyor) → gürültü |
| e5-base → bge-m3 | +2,5 | 3 / 1 / 21 | [−0,02; 0,24] | +1,5 / +1,0 | gürültü (3 soru eşiğinin altında; aralık 0'a değiyor) |
| e5-base → openai-3-small | 0,0 | 4 / 4 / 17 | [−0,24; 0,24] | −3,0 / +3,0 | gürültü (dil bazında zıt yönler) |
| e5-base → bm25 | −1,0 | 2 / 3 / 20 | [−0,20; 0,12] | −1,0 / 0 | gürültü |
| bge-m3 → openai-3-small | −2,5 | 3 / 5 / 17 | [−0,32; 0,10] | −4,5 / +2,0 | gürültü |
| bge-m3 → bm25 | −3,5 | 3 / 6 / 16 | [−0,36; 0,08] | −2,5 / −1,0 | gürültü (3,5 soru ama aralık 0'ı içeriyor) |
| openai-3-small → bm25 | −1,0 | 4 / 5 / 16 | [−0,28; 0,20] | +2,0 / −3,0 | gürültü |

MRR (ikincil) eşli farklar: MiniLM'in e5/bge-m3/OpenAI/BM25'ten düşük olduğu ve **bge-m3'ün e5'ten yüksek
olduğu** (Δ +0,149, aralık [0,025; 0,290]) aralığı 0'ı dışlıyor; diğer MRR farkları 0'ı içeriyor.

### Sonuç (geçiş koşulu)
- **GERÇEK:** MiniLM, e5-base / bge-m3 / OpenAI'nin gerisinde (+6 ile +8,5 soru; yön tutarlı, aralık 0'ı dışlıyor).
  Fark ağırlıkla **TR sorularında** (MiniLM TR hit'i 0,25).
- **Gürültü:** e5-base, bge-m3, OpenAI ve BM25 arasındaki tüm recall farkları. Bu dörtlüyü sıralayacak kanıt yok.
  bge-m3'ün 3 soruluk önde oluşu (e5'e +2,5) ve MRR'daki anlamlı üstünlüğü bir **ipucu**, kuralı geçen bir bulgu değil.
- **Dil etkisi modele bağlı ama kanıtsız:** OpenAI EN'de, bge-m3 TR'de önde (zıt yönde 3-4,5 soru), her biri tek tek
  gürültü bandında.
- **Çoklu karşılaştırma uyarısı:** 10 çift test edildi; aralığı 0'ı dışlayan 3 çiftin hepsi MiniLM'i içeriyor ve
  yönleri tutarlı, bu yüzden MiniLM bulgusuna güveniyorum; ama büyüklükleri (+6…+8,5) 25 soruda belirsiz
  (aralıklar geniş).

## 3. Hata analizi (kaçan sorular)

Kaçan soru sayısı: MiniLM 16, e5 10, bge-m3 7, OpenAI 10, BM25 11. **Üç soruyu hiçbir model bulamadı
(q13, q17, q19); hepsini bulan 8 soru var (q04, q05, q06, q10, q11, q12, q16, q24).** En az bir modelin bulduğu
oran (oracle) 0,88.

Etiketleme kural-tabanlı ve çok-etiketli (etiketler örtüşür; nedensellik kanıtlamaz), tam liste `analysis.json`:

| Model | kaçan | kırpma | çapraz-dilli soru | tablo/sayısal | düşük sözcük örtüşmesi | cevap top-5'te başka yerde |
|---|---|---|---|---|---|---|
| minilm-l12 | 16 | 1 | 9 | 3 | 9 | 1 |
| e5-base | 10 | 0 | 7 | 1 | 7 | 2 |
| bge-m3 | 7 | 0 | 4 | 1 | 4 | 2 |
| openai-3-small | 10 | 0 | 5 | 1 | 5 | 2 |
| bm25 | 11 | 0 | 8 | 1 | 8 | 1 |

- **Dil (en belirgin örüntü):** soru dili ≠ belge dili olan 11 çapraz-dilli soruda hit: MiniLM 2/11, e5 4/11,
  bge-m3 **7/11**, OpenAI 6/11, BM25 3/11. Aynı dilli 14 soruda: MiniLM 7/14, e5 11/14, bge-m3 11/14, OpenAI 9/14,
  BM25 11/14. Yani dört modelin hata payının çoğu çapraz-dilli sorulardan; BM25'in çöküşü beklenen (sözcük
  örtüşmesi yok). bge-m3 çapraz-dilli soruda en sağlam. (Düşük sözcük örtüşmesi etiketi büyük ölçüde çapraz-dilli
  sorularla aynı soruları işaretliyor; ikisi bağımsız bir neden değil.)
- **Kırpma:** yalnızca MiniLM'de 1 soru (q09). Faz 2/6 ile tutarlı: kırpma hata nedeni olarak küçük.
- **PDF gürültüsü / tablo:** modele göre 1–3 kaçan soru sayısal-tablo ağırlıklı (örn. q13, MiniLM'de q09); küçük bir pay.
- **Elle doğrulanan üç "kimse bulamadı" sorusu:**
  - **q13 (TR soru, EN makale, Chinchilla Tablo 1):** gerçek model hatası. İlk sonuçlar doğru belgeden ama yanlış
    sayfalardan (s.29, s.35-36); doğru chunk (sayısal tablo, 'Gopher … 280 Billion') 12–38. sırada. Neden: tablo chunk'ı
    + çapraz-dilli sorgu ("Tablo 1" ↔ "Table 1").
  - **q17 ve q19 (KVKK madde 6): etiket kusuru.** e5/OpenAI/bge-m3'ün ilk sonucu, özel nitelikli veri listesini
    aynen yeniden yazan `kvkk_gerekce_ve_terimler_sozlugu` sayfa 27 chunk'ı. Cevap doğru ama etiket yalnızca
    `kvkk_kanun_6698` sayfa 2–3'ü sayıyor (KVKK belgeleri aynı içeriği tekrarlıyor). Etiket tek-belge olduğundan bu
    modeller hatalı yere "kaçırdı" diye puanlanıyor.

### Etiket duyarlılık analizi (post-hoc; birincil tablolar DEĞİŞMEDİ)
q17/q19'a alternatif altın olarak gerekçe-sözlük s.27 eklenirse hit@5: MiniLM 0,36 → 0,36; e5 0,60 → 0,68;
bge-m3 0,72 → 0,80; OpenAI 0,60 → 0,68; BM25 0,56 → 0,60. **Sıralama aynı, boşluklar korunuyor** (MiniLM hâlâ
en geride). Uyarı: bu düzeltme sonuçlara baktıktan sonra yapıldı, bu yüzden birincil sonuç yerine yalnızca duyarlılık
analizi olarak raporlanıyor. **Diğer kaçanlar alternatif kaynaklar için sistematik denetlenmedi** (yalnızca sezgisel
kural ve üç "herkesin kaçırdığı" soru elle okundu); küçük bir etiket sorunu başka sorularda da olabilir.
**Öneri:** Faz 8 öncesi test setine "kabul edilebilir alternatif kaynak" alanı eklenip ikinci bir okuyucuyla gözden geçirilmeli.

## 4. Skor eşiği uyarısı ("cevap yok" için)
Ham skorlar modeller arası kıyaslanamaz: top-1 cosine aralığı e5'te **0,81–0,92** (answerable) / 0,84–0,87
(unanswerable), MiniLM'de 0,50–0,84, bge-m3'te 0,57–0,81, OpenAI'de 0,36–0,76. e5'te iki dağılım neredeyse
tamamen üst üste biniyor.

| Model | Answerable top-1 (min–maks) | Unanswerable top-1 (min–maks) | AUC (answerable vs unanswerable) | Tüm cevapsızları reddeden eşik | Eşiğin üstünde kalan: answerable / hit olan |
|---|---|---|---|---|---|
| minilm-l12 | 0,50–0,84 | 0,45–0,73 | 0,83 | 0,727 | 15 / 6 (toplam hit 9) |
| e5-base | 0,81–0,92 | 0,84–0,87 | **0,65** | 0,874 | 12 / 10 (toplam hit 15) |
| bge-m3 | 0,57–0,81 | 0,54–0,64 | **0,94** | 0,636 | 19 / 15 (toplam hit 18) |
| openai-3-small | 0,36–0,76 | 0,54–0,66 | 0,69 | 0,661 | 12 / 7 (toplam hit 15) |

Sonuç: eşik **model başına yeniden ayarlanmalı** (tek ortak eşik anlamsız); "cevap yok" ayırt etmede bge-m3
belirgin en iyi (AUC 0,94), e5 en zayıfı (0,65). Yalnızca **5 cevapsız soru** var: bu eşikler dağıtım için değil,
yön göstermek içindir; gerçek eşik için çok daha fazla cevapsız soru gerekir. BM25 skorları ölçeksiz (normalize
değil), kıyas dışı bırakıldı.

## 5. TR-MTEB ile tutarlı mı?
**Sayısal olarak doğrulayamadım.** Arama sonuçlarında bu dört modeli kapsayan bir TR-MTEB retrieval tablosu
bulamadım; yalnızca makalenin kendisine ulaştım ([TR-MTEB, EMNLP Findings 2025](https://preview.aclanthology.org/new-sigs/2025.findings-emnlp.471/),
[ITU kaydı](https://research.itu.edu.tr/en/publications/tr-mteb-a-comprehensive-benchmark-and-embedding-model-suite-for-t/)).
Dolaylı kanıt: bir Türkçe hukuk-retrieval çalışması BGE-M3'ün karşılaştırılan modeller içinde retrieval ve
kümelemede en yüksek mutlak skorlara sahip olduğunu bildiriyor ([Mecellem](https://arxiv.org/pdf/2601.16018)); aynı
aramada paraphrase-multilingual-MiniLM için Türkçe retrieval sayısı çıkmadı, yalnızca morfolojide yetersiz kaldığı
yönünde bir geçiş cümlesi.
- **Nitel olarak tutarlı:** bge-m3'ün öne çıkması ve MiniLM'in (paraphrase modeli, retrieval için eğitilmemiş) en
  geride kalması literatürle uyumlu görünüyor; **ama bu benim doğrulamam değil**, kaynaklara bakmadan sıralama
  iddiası yazılmamalı.
- **Bu sette farklı olabilecek şeyler:** korpusumuz hukuk metni + PDF gürültüsü + tablo + çapraz-dilli sorular
  içeriyor; TR-MTEB'de yok. OpenAI'nin TR'de zayıf (0,44), EN'de güçlü (0,89) oluşu ve BM25'in rekabetçi çıkması bu
  tür bir kayma olabilir, ama n=25'te bunlar gürültü bandında.
- **Yapılacak:** TR-MTEB sonuç tablosundan (Hugging Face `trmteb` organizasyonu/results explorer) retrieval
  görevi sıralaması elle alınıp bu tabloyla karşılaştırılmalı. Yapılmadan "TR-MTEB ile tutarlı" cümlesi
  yayınlanmamalı.

## Sınırlamalar
Tek koşu, n=25 (16 TR / 9 EN), tek chunking, tek korpus; etiketler sayfa düzeyinde ve tek-belge; hata
etiketleri sezgisel (elle doğrulama yalnızca 3 soruda); skor eşiği analizi 5 cevapsız soruya dayanıyor.
