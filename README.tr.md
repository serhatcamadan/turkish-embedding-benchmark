> English version: [README.md](README.md)
> Blog yazısı (Türkçe): [25 soruyla dört embedding modelini yarıştırdım — birinci çıkmadı](https://medium.com/@serhatcamadan/25-soruyla-d%C3%B6rt-embedding-modelini-yar%C4%B1%C5%9Ft%C4%B1rd%C4%B1m-birinci-%C3%A7%C4%B1kmad%C4%B1-4d7d7c55f345)

# Türkçe/İngilizce embedding karşılaştırması — küçük bir RAG korpusunda

**Kısa sonuç.** 25 soruluk (16 TR, 9 EN) küçük bir setde, bir *paraphrase* modeli olan MiniLM, üç retrieval
modelinin (e5-base, bge-m3, OpenAI) **gerçekten gerisinde** (eşli bootstrap, recall@5'te +6…+8,5 soru; hit@5'te +6…+9). e5-base, bge-m3,
OpenAI ve BM25 arasında ise **fark bulunamadı**: tüm farklar tek-iki soruluk gürültü bandında. "Fark bulunamadı"
bu çalışmanın sonuçlarından biridir; küçük n yüzünden "yok" demek de değildir.

## Kurulum
- **Korpus:** 12 kamuya açık PDF (KVKK ve 3 KVKK Kurumu yayını, TCMB Enflasyon Raporu 2026-IV, 7 İngilizce ML makalesi), pdf→metin, 2867 chunk (sabit 500 karakter, örtüşme yok). PDF'ler ve chunk metni telif nedeniyle **dağıtılmıyor**.
- **Sorular:** 25 cevaplanabilir soru (16 TR, 9 EN; 11'i çapraz-dilli: soru dili ≠ belge dili). Etiket = (belge, sayfa); sorular retrieval sonucuna bakılmadan yazıldı. 5 cevapsız soru yalnızca skor eşiği analizinde kullanıldı.
- **Arama:** kesin (brute-force) cosine, k=5; HNSW yok. Aynı chunk'lar, aynı sorular, her model için kendi sorgu vektörü.
- **Donanım:** MacBook Air M4, 16 GB, fişte; yerel modeller CPU, batch 32. Tüm sürümler/hash'ler `emb_bench/MANIFEST.json`'da (chunks.jsonl sha256 `7df8c4f6ab871fbf…`).
- **Karar kuralı sonuçlardan ÖNCE yazıldı:** `emb_bench/DECISION_RULE.md` (hash MANIFEST'te).

## Sonuçlar
Hücrelerde parantez içi n verilmiştir (hit: isabet/soru sayısı). 1 soru = 4 puan (genel), 6,25 (TR), 11,1 (EN).

| Model | hit@5 genel | hit@5 TR | hit@5 EN | recall@5 genel | MRR genel | MRR TR | MRR EN |
|---|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | 0,36 (9/25) | 0,25 (4/16) | 0,56 (5/9) | 0,360 (n=25) | 0,220 (n=25) | 0,156 (n=16) | 0,333 (n=9) |
| multilingual-e5-base | 0,60 (15/25) | 0,62 (10/16) | 0,56 (5/9) | 0,600 (n=25) | 0,359 (n=25) | 0,332 (n=16) | 0,407 (n=9) |
| bge-m3 (dense) | 0,72 (18/25) | 0,75 (12/16) | 0,67 (6/9) | 0,700 (n=25) | 0,508 (n=25) | 0,542 (n=16) | 0,448 (n=9) |
| text-embedding-3-small (API) | 0,60 (15/25) | 0,44 (7/16) | 0,89 (8/9) | 0,600 (n=25) | 0,383 (n=25) | 0,224 (n=16) | 0,667 (n=9) |
| BM25 (embedding yok, referans) | 0,56 (14/25) | 0,56 (9/16) | 0,56 (5/9) | 0,560 (n=25) | 0,423 (n=25) | 0,380 (n=16) | 0,500 (n=9) |

**BM25 tokenizer düzeltmesi** (`emb_bench/ERRATA.md`, E1): ilk sürümde Türkçe `İ`/`ı` küçük harfe yanlış dönüşüyordu (`İlgili` → `i`+`lgili`, 610/2867 chunk etkilendi). Tabloda düzeltilmiş sürüm var. Önceki (hatalı) sürüm: hit@5 0,56 (değişmedi), MRR 0,397 → 0,423; TR MRR 0,339 → 0,380, EN MRR 0,500 (aynı). Hiçbir sorunun hit'i değişmedi, 6/25 soruda ilk doğru chunk sırası değişti. Düzeltme sonuçlar görüldükten sonra, iyileşme beklentisiyle yapıldı (parametre taraması yok).

recall@5 ≈ hit@5: yalnızca bge-m3'te q10 için 0,5 (çok-sayfalı altın etiket). Bu yüzden metindeki farklar recall@5 üzerinden (kuralın birincil metriği; örn. MiniLM → bge-m3 +8,5, e5 → bge-m3 +2,5), tablodaki hücreler ise hit sayısıdır (18, 15, 9; farklar +9 ve +3).

| Model | Boyut | max_seq | Lisans | Sorgu p50 / p95 (ms, n=500) | Kırpılan chunk (n=2867) | Ingest süresi (yerel: CPU; OpenAI: API) | Tepe RAM | Index | Maliyet (2867 chunk) |
|---|---|---|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | 384 | 128 | Apache-2.0 | 5,4 / 6,8 | %41,1 chunk / %8,1 token | 18,8 sn | 1210 MB | 7,0 MB | 0 |
| multilingual-e5-base | 768 | 512 | MIT | 15,3 / 19,5 | %0,0 chunk / %0,0 token | 75,5 sn | 2068 MB | 12,2 MB | 0 |
| bge-m3 (dense) | 1024 | 8192 | MIT | 47,1 / 62,4 | %0,0 chunk / %0,0 token | 244,3 sn | 3435 MB | 14,8 MB | 0 |
| text-embedding-3-small (API) | 1536 | 8191 | OpenAI kullanım şartları (API) | 338,3 / 610,4 | %0,0 chunk / %0,0 token | 18,7 sn | 225 MB | 22,7 MB | 0,0098 $ |
| BM25 (embedding yok, referans) | – | – | Apache-2.0 (rank-bm25) | 2,5 / 4,6 | – | 0,1 sn | 96 MB | 2,0 MB | 0 |

Gecikme = embed + arama (arama: yerel modellerde < 0,5 ms, OpenAI 1,2–1,5 ms (1536 boyut), BM25 2–5 ms; OpenAI için ağ dahil). Gecikmede 5 ısınma
çağrısı hariç, 25 soru × 20 tekrar. Tek koşu. (BM25 gecikmesi tokenizer düzeltmesi sonrası **pilde** yeniden ölçüldü; diğer satırlar fişteyken.)

### Eşli karşılaştırma (recall@5, 25 soru)
Kural: fark ≥ 3 soru **ve** eşli bootstrap (10.000, seed 17) %95 aralığı 0'ı dışlamalı.

| A → B | Δ recall (soru) | B kazanır / kaybeder / berabere | %95 aralık (ort.) | Gerçek mi? |
|---|---|---|---|---|
| minilm-l12 -> e5-base | +6,0 | 6 / 0 / 19 | [0,080; 0,400] | **EVET** |
| minilm-l12 -> bge-m3 | +8,5 | 9 / 1 / 15 | [0,140; 0,560] | **EVET** |
| minilm-l12 -> openai-3-small | +6,0 | 7 / 1 / 17 | [0,040; 0,440] | **EVET** |
| minilm-l12 -> bm25 | +5,0 | 6 / 1 / 18 | [0,000; 0,400] | hayır (gürültü) |
| e5-base -> bge-m3 | +2,5 | 3 / 1 / 21 | [-0,020; 0,240] | hayır (gürültü) |
| e5-base -> openai-3-small | +0,0 | 4 / 4 / 17 | [-0,240; 0,240] | hayır (gürültü) |
| e5-base -> bm25 | -1,0 | 2 / 3 / 20 | [-0,200; 0,120] | hayır (gürültü) |
| bge-m3 -> openai-3-small | -2,5 | 3 / 5 / 17 | [-0,320; 0,100] | hayır (gürültü) |
| bge-m3 -> bm25 | -3,5 | 3 / 6 / 16 | [-0,360; 0,080] | hayır (gürültü) |
| openai-3-small -> bm25 | -1,0 | 4 / 5 / 16 | [-0,280; 0,200] | hayır (gürültü) |

Çoklu karşılaştırma: 10 çift test edildi; "gerçek" çıkan 3 çiftin hepsi MiniLM'i içeriyor.

### Ablasyonlar (her satırda tek değişken; aynı 25 soru, aynı kural)
| Model | Koşul | hit@5 (n=25) | MRR | Δ recall (soru) | %95 aralık (ort.) | Anlamlı mı? |
|---|---|---|---|---|---|---|
| e5-base | KONTROL: önek var (`query: ` / `passage: `) | 0,60 (15/25) | 0,359 | – | – | – |
| e5-base | **iki tarafta da önek yok** (sorgu ve pasaj) | 0,60 (15/25) | 0,377 | +0,0 | [-0,12; 0,12] | hayır |
| e5-base | yalnız sorguda önek yok (pasajlar önekli) | 0,52 (13/25) | 0,357 | -2,0 | [-0,20; 0,00] | hayır |
| bge-m3 | KONTROL: max_seq 8192 | 0,72 (18/25) | 0,508 | – | – | – |
| bge-m3 | max_seq = 128 (chunk aynı) | 0,72 (18/25) | 0,471 | +0,0 | [0,00; 0,00] | hayır |
| MiniLM | KONTROL: 500 kar. chunk (%41 kırpılan) | 0,36 (9/25) | 0,220 | – | – | – |
| MiniLM | 250 kar. chunk (%0,28 kırpılan) | 0,40 (10/25) | 0,227 | +0,5 | [-0,06; 0,12] | hayır |
| e5-base | 250 kar. chunk (kısaltmanın tek başına etkisi için kontrol) | 0,52 (13/25) | 0,368 | -2,0 | [-0,28; 0,12] | hayır |
| BM25 | 250 kar. chunk (kontrol) | 0,52 (13/25) | 0,329 | -1,0 | [-0,12; 0,00] | hayır |

**Önek:** iki tarafta da önek yokken fark görülmedi (bir soru kazanıldı, biri kaybedildi); asıl risk asimetri: pasajlar önekliyken
yalnızca sorguda önek unutulursa −2 soru (eşik altı, yönü tutarlı). **max_seq=128:** hit/recall hiçbir soruda değişmedi, yalnızca sıralama
(top-5 listesi 16/25 soruda farklı). **Kısa chunk:** e5 ve BM25 kısaltmadan kaybetti, MiniLM'in +0,5 soruluk kazancı gürültü bandında.
Hiçbir ablasyon karar kuralını geçmedi. Ayrıntı: `emb_bench/FAZ6_ABLATION.md`.

## Yorum
MiniLM'in geride kalması en sağlam bulgu ve ağırlıkla Türkçe sorularda (TR hit 0,25); yalnızca kırpmayla
açıklanamıyor: chunk'ların %41'i 128 token'da kırpılıyor ama cevap yalnızca 1/25 soruda kırpılan bölgede kalıyor ve
bge-m3'ü 128 token'a kısıtlamak hit/recall'u hiçbir soruda değiştirmedi (yalnızca sıralamayı: MRR 0,508 → 0,471, iki tablo sorusunda). Dört güçlü aday arasında (e5-base, bge-m3, OpenAI, BM25) sıralama
yapılamıyor: sayısal olarak bge-m3 önde (hit 0,72) ve çapraz-dilli sorularda belirgin en sağlam (7/11; diğerleri 2–6/11),
"cevap yok" ayrımında da en iyi (AUC 0,94; yalnızca 5 cevapsız soruya dayanıyor, çok belirsiz), ama e5'e farkı kuralın birincil metriği recall@5'te yalnızca +2,5 soru (3 soru eşiğinin altında) ve aralık 0'a değiyor; hit@5'te +3 soru (18 − 15) ve aralık [0,000; 0,280]: ilk şart sağlanıyor ama alt sınır tam 0'da, yani sınırda (kurala göre yine "gerçek" değil). **İkincil metrik MRR'da ise bge-m3'ün e5'e üstünlüğü (+0,149, %95 aralık [0,025; 0,290]) aralığı 0'ın dışında tutuyor:** doğru chunk'ı daha üst sıraya koyuyor. Bu birincil metrik (recall) değil ve MRR için 10 çifte düzeltme uygulanmadı; bu yüzden eşitliği bozan bir bulgu değil, e5 ile bge-m3 arasında destekleyici bir ipucu. OpenAI İngilizce
sorularda en iyi (8/9) ama Türkçede zayıf (7/16) ve p95 gecikmesi (610 ms) önceden belirlenen 500 ms API sınırını aşıyor.
BM25'in embedding'siz olarak e5 ve OpenAI ile aynı bantta kalması, bu korpusta (madde numarası, terim) sözcüksel
eşleşmenin güçlü olduğunu gösteriyor (ilk BM25 sürümündeki Türkçe `İ`/`ı` tokenizer hatası düzeltildi: hit@5 değişmedi, yalnızca MRR 0,397 → 0,423; yani bu bulgu bir tokenizer artefaktı değil). İki yanlış-etiketli soru (q17, q19: aynı içerik başka bir KVKK belgesinde de var) skorları
1–2 soru düşürüyor; sıralamayı değiştirmiyor (analiz: `emb_bench/FAZ7_ANALYSIS.md`).

## Arama yöntemi kontrolü: exact vs Chroma HNSW (seçilen model e5-base)
Ölçümlerin tamamı kesin (brute-force) cosine ile yapıldı. Seçilen model için aynı sorgu vektörleriyle Chroma HNSW'yi
(varsayılan: M=16, ef_construction=100, ef_search=100) de denedik (`emb_bench/faz9_hnsw_check.py`, `hnsw_check.json`):
- **hit@5 0,60, recall@5 0,60, MRR 0,359 her iki yöntemde aynı.** Chroma'nın döndürdüğü skorlar exact skorlarla 1e-6 içinde aynı.
- **Top-5 listesi 25 sorunun 24'ünde birebir (sıralı) aynı.** Fark: q03'te HNSW, exact top-5'ten yalnızca 1 chunk döndürdü
  (sonraki sıralardan 4 chunk getirdi). q03 iki yöntemde de kaçan bir soru olduğu için metrik değişmedi.
- **Tekrarlanabilirlik uyarısı:** aynı koleksiyon ve sorguyla 5 ayrı süreçte q03 farkı 4 koşuda görüldü, 1 koşuda HNSW exact ile aynıydı
  (nedeni araştırılmadı). Yani bu sette HNSW ölçümü değiştirmezdi, ama yaklaşık aramanın hata vermeyeceğinin garantisi de yok:
  kaçırılan chunk doğru cevabı taşıyan bir soruda olsaydı hit değişirdi. Exact arama seçimi bu yüzden korunuyor.

## Karar (önceden yazılmış akışa göre)
1. **Baseline'dan fark gürültü sınırının üstünde mi?** Evet: e5-base, bge-m3, OpenAI, MiniLM'i gerçekten geçiyor (BM25 geçmiyor).
2. **Gecikme/RAM/veri izni uygun mu?** OpenAI **elendi** (p95 610 ms > 500 ms sınırı). e5-base ve bge-m3 uygun (yerel, p95 < 100 ms, kamuya açık veri; veri dışarı çıkmıyor).
3. Kalan iki aday arasındaki fark gürültü (recall@5 +2,5 soru < 3; hit@5 +3 soru ama aralık alt sınırı tam 0: sınırda) → `DECISION_RULE.md` eşitlik sırası: **daha düşük p95 gecikme → e5-base (19,5 ms) < bge-m3 (62,4 ms).**

**Seçilen model: `intfloat/multilingual-e5-base`.** Gerekçe: baseline'ı gerçekten geçiyor, bge-m3 ile ayırt edilemiyor,
3,2x daha düşük p95 gecikme, 1,66x daha az RAM, ~3x daha hızlı ingest (768 boyut, 512 token). **Kural eşitliği gecikmeyle bozdu; pratik avantaj RAM'de:** tepe RAM 2,1 GB (e5-base) karşı 3,4 GB (bge-m3); hedef ortam zayıf bir VPS olduğu için bu fark, kalite farkı ayırt edilemezken belirleyici. **Dikkat:** sorgu ve
pasaj önekleri (`query: `/`passage: `) tutarlı kullanılmalı: yalnızca sorgu önekini unutmak hit'i 0,60 → 0,52 düşürdü
(−2 soru, kanıt eşiğinin altında ama yönü tutarlı). **bge-m3 yakın alternatif:** çapraz-dilli sorularda, MRR'da
(+0,149, aralık 0'ı dışlıyor) ve "cevap yok" ayrımında üstün; hybrid (bge-m3 sparse) veya 1024-boyut deneyi gerekiyorsa
onunla çalışmak makul bir **bilinçli sapma** olur, ama bu çalışmanın önceden yazılmış kuralı e5-base'i seçiyor.

## Sınırlar (açıkça)
- **Küçük n:** 25 soru (16 TR / 9 EN); 1 soru = 4 / 6,25 / 11,1 puan. Güven aralıkları geniş; test setini büyütmek (ve etiketlere
  "kabul edilebilir alternatif kaynak" eklemek) planlanmalı.
- **Tek alan, tek korpus:** hukuk (KVKK) + merkez bankası raporu + ML makaleleri; sonuçlar genel bir TR-MTEB iddiası değildir.
  TR-MTEB ile sıralama tutarlılığı **bu çalışmada kontrol edilmedi** (kapsam dışı bırakıldı; bu modelleri kapsayan bir retrieval tablosu da bulunamamıştı). Bu çalışmadan TR-MTEB ile uyumlu/uyumsuz diye bir iddia çıkarılmamalı.
- **PDF gürültüsü:** pypdf çıktısı, tablolar sayısal/dağınık; fixed-500 chunk'lar kelime ortasında kesilir.
- **Tek chunking stratejisi:** yalnızca fixed-500 denendi. Yapı/başlık-duyarlı chunking'in (madde/bölüm sınırları) model sıralamasını veya retrieval kalitesini değiştirip değiştirmediği **test edilmedi** (structure/başlık hipotezi açık); sıralama başka bir chunking ile değişebilir.
- **Etiketler** sayfa düzeyinde ve tek-belge; hata etiketlemesi sezgisel (yalnızca 3 soru elle doğrulandı). **q17/q19 etiketleri (aynı içerik başka bir KVKK belgesinde de var) v2'de düzeltilecek** ("kabul edilebilir alternatif kaynak" alanı); bu rapordaki birincil sayılar v1 etiketleriyle, düzeltmenin etkisi yalnızca duyarlılık analizi olarak (`emb_bench/FAZ7_ANALYSIS.md`) verildi.
- **Gecikme/hız:** tek makine, tek koşu; OpenAI gecikmesi ağa bağlı. Cevapsız soru sayısı 5; skor eşikleri yön göstericidir.
- 10 çift karşılaştırıldı, çoklu karşılaştırma düzeltmesi uygulanmadı.

## Yeniden üretme
```bash
# .env.example'ı .env olarak kopyalayıp OPENAI_API_KEY girin (yalnızca OpenAI satırı için), sonra:
uv sync
uv run python scripts/download_sources.py   # 11/12 PDF'i indirir ve doğrular; 1'i elle konur (sources.yaml)
bash emb_bench/run_all.sh                           # ~20 dk, ~0,01 $ ; fişte değilse ALLOW_BATTERY=1
uv run python emb_bench/make_report.py              # bu dosyayı ham sonuçlardan üretir
```
Ham veri: `results.csv` (soru × model, 125 satır), `latency.json`, `ablation_results.csv`, `analysis.json`.
**OpenAI satırları bit-düzeyinde yeniden üretilemez:** API'nin döndürdüğü vektörler çağrılar arasında 4. ondalıkta değişir ve yakın skorlu (near-tie) sıralamaları çevirebilir (örn. q16, ilk doğru chunk sırası 3 → 4). Temiz kopyada tam yeniden koşuda OpenAI MRR 0,383 → 0,380 oldu (hit@5/recall@5 aynı). OpenAI MRR'ını ±0,005 kabul edin; yerel modeller ve BM25 birebir aynı çıktı.

## Lisanslar ve veri
Modeller: MiniLM Apache-2.0, multilingual-e5-base MIT, bge-m3 MIT (Hugging Face model kartlarından); OpenAI
text-embedding-3-small ticari API (kamuya açık belgeler gönderildi, kişisel veri yok). PDF'lerin kendi telif/lisans
koşulları geçerlidir; bu depo onları ve türev chunk/vektör dosyalarını dağıtmaz (`.gitignore`).

## Sonraki adımlar
Seçilen model e5-base ile hibrit arama: **e5-base + BM25 (RRF)** (BM25 indeksi hazır). bge-m3 sparse seçeneği yalnızca *bilinçli sapma* olursa
(bge-m3'e geçilirse) gündeme gelir. Ayrıca: test setini büyütmek ve q17/q19 etiketlerini v2'de düzeltmek; farklı chunking stratejilerini denemek.
