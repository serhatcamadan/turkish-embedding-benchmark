# Faz 4 — Tam ingest

2867 chunk (`chunks.jsonl`, sha256 `7df8c4f6…8520`), model başına 1 koleksiyon, brute-force cosine.
Koşullar: MacBook Air M4 (16 GB), **fişte (AC)**, modeller **sırayla**, ayrı alt süreçlerde; yerel modeller
**CPU**, batch=32; OpenAI batch=128. Ham veri: `index/<model>/ingest_stats.json`; kod: `faz4_ingest.py`.

| Model | Cihaz | Model yükleme | Encode süresi | chunk/sn | Tepe RAM | Index (diskte) | Teorik vektör | Maliyet |
|---|---|---|---|---|---|---|---|---|
| minilm-l12 | cpu | 5,2 sn | 18,8 sn | 152,3 | 1210 MB | 6,95 MB | 4,40 MB | 0 |
| e5-base | cpu | 4,5 sn | 75,5 sn | 38,0 | 2068 MB | 12,2 MB | 8,81 MB | 0 |
| bge-m3 | cpu | 4,9 sn | 244,3 sn (4 dk 4 sn) | 11,7 | 3435 MB | 14,81 MB | 11,74 MB | 0 |
| openai-3-small | api | 0,25 sn | 18,7 sn | 153,1* | 225 MB | 22,69 MB | 17,61 MB | **0,00977 $** (488.528 token) |
| bm25 | cpu | – | 0,05 sn | 56.216 | 83 MB | 2,01 MB | – | 0 |

\* OpenAI süresi ağ gecikmesini içerir; yerel modellerle chunk/sn doğrudan karşılaştırılamaz.

## Geçiş koşulu
`faz4_ingest.py --verify`: 5 koleksiyonun hepsinde **2867 chunk**, ID kümeleri `chunks.jsonl` ile birebir
aynı, vektör matrisi (2867, dim) ve koleksiyon kimliği (model/revision/hash) doğrulandı.

## Notlar
- Rate limit'e takılmadı (`wait_s = 0`, retry olmadı): hesap, tahmin edilen 40K token/dk sınırının
  üstünde. Tam OpenAI ingest 19 sn sürdü; "13 dk" planı gerekmedi.
- Maliyet beklentiyle tutarlı: 488.528 token = 0,00977 $ (Faz 2'de hesaplanan ~489K).
- Index boyutu teorik vektör boyutunun ~1,2–1,6 katı (SQLite + HNSW + metadata). Brief'teki 4,6/9,2/12,3/18,4 MB
  tahminleri bu ölçümle ±%15 içinde, ama gerçek diskteki boyut biraz daha büyük.
- bge-m3, MiniLM'den ~13x yavaş ve ~2,8x daha çok RAM kullanıyor; e5-base ~4x yavaş.
- `ingest_stats.json`'daki bm25 `device: "api"` etiketi etiketleme hatası (BM25 CPU'da, indexleme 51 ms);
  sayıları etkilemez.
- Tek koşu (n=1): süreler tekrar edilmedi, küçük farklar (örn. ±%10) gürültü sayılmalı.
