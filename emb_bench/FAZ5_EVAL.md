# Faz 5 — Değerlendirme (ham sonuçlar; anlamlılık testi Faz 6/7'de)

25 answerable soru (16 TR, 9 EN), k=5, brute-force numpy cosine (HNSW yok), chunks.jsonl aynı.
Ölçü cetveli `eval/eval_retrieval.py`'deki saf fonksiyonlar (sayfa düzeyi eşleşme). Kod: `faz5_eval.py`.
Veri: `results.csv` (soru x model, 125 satır), `metrics_summary.json`, `latency.json`, `latency_raw.csv`.

## Kalite (hit@5 / recall@5 / MRR)

| Model | Genel (25) | TR (16) | EN (9) |
|---|---|---|---|
| minilm-l12 (kontrol) | 0,360 / 0,360 / 0,220 | 0,250 / 0,250 / 0,156 | 0,556 / 0,556 / 0,333 |
| e5-base | 0,600 / 0,600 / 0,359 | 0,625 / 0,625 / 0,332 | 0,556 / 0,556 / 0,407 |
| bge-m3 | **0,720 / 0,700 / 0,508** | 0,750 / 0,719 / 0,542 | 0,667 / 0,667 / 0,448 |
| openai-3-small | 0,600 / 0,600 / 0,383 | 0,438 / 0,438 / 0,224 | **0,889 / 0,889 / 0,667** |
| bm25 (tokenizer düzeltmesi sonrası, bkz. ERRATA.md E1) | 0,560 / 0,560 / 0,423 | 0,563 / 0,563 / 0,380 | 0,556 / 0,556 / 0,500 |

- **Doğrulama:** MiniLM, önceki (bu repoda olmayan) bir harness'in `rag_fixed_500_0` sonucunu (0,36 / 0,36 / 0,22) birebir yeniden üretti; yeni
  hat eski ölçüm cetveliyle tutarlı.
- **recall ≠ hit ilk kez:** yalnızca bge-m3'te q10 (gold sayfa 60|61): top-5'te 2 doğru chunk var ama yalnızca
  1 gold sayfayı kapsıyor, recall 0,5. Tek soru: genel 0,72 → 0,70.
- 1 soru = 4 puan (genel), 6,25 puan (TR), 11,1 puan (EN). Bu tablodaki küçük farklar DECISION_RULE.md'deki
  "anlamlı fark" testinden (≥3 soru + eşleştirilmiş bootstrap) geçmeden "daha iyi" diye okunmamalı.
- Dil örüntüsü modele göre zıt: OpenAI EN'de en iyi (0,889) ama TR'de zayıf (0,438); bge-m3 TR'de en iyi (0,750).
  MiniLM TR'de en zayıf (0,250).

## Sorgu gecikmesi (ms; 25 soru x 20 tekrar = 500 ölçüm/model; 5 ısınma hariç; fişte)

| Model @ cihaz | embed p50 / p95 | arama p50 / p95 | **toplam p50 / p95** | maks |
|---|---|---|---|---|
| minilm-l12 @cpu | 5,3 / 6,7 | 0,09 / 0,10 | 5,4 / **6,8** | 9,7 |
| minilm-l12 @mps | 5,9 / 6,5 | 0,05 / 0,08 | 6,0 / 6,6 | 11,5 |
| e5-base @cpu | 15,1 / 19,3 | 0,15 / 0,17 | 15,3 / **19,5** | 23,0 |
| e5-base @mps | 10,6 / 26,9 | 0,13 / 0,46 | 10,7 / 27,3 | 85,8 |
| bge-m3 @cpu | 46,9 / 62,2 | 0,20 / 0,23 | 47,1 / **62,4** | 79,5 |
| bge-m3 @mps | 28,9 / 34,4 | 0,20 / 0,26 | 29,1 / 34,6 | 101,9 |
| openai-3-small (API) | 337 / 609 | 1,2 / 1,5 | 338 / **610** | 2204 |
| bm25 (düzeltme sonrası; **pilde ölçüldü**) | 0,004 / 0,009 | 2,5 / 4,6 | 2,5 / **4,6** | 6,8 |

- Embed ve arama ayrı ölçüldü; arama (3000 chunk, numpy) yerel vektör modellerinde <0,5 ms (OpenAI 1536 boyutla 1,2–1,5 ms, BM25 2–5 ms); gecikmeyi embed belirliyor.
- **Karar kuralı gecikme sınırı:** yerel modeller p95 ≤ 100 ms'yi rahat geçiyor (bge-m3 en yavaşı: 62 ms cpu).
  **OpenAI p95 = 610 ms, kuraldaki API sınırını (≤ 500 ms) aşıyor** → kurala göre "önerilen" seçilemez
  (raporlanır). Kural sonuçtan önce yazıldı, değiştirilmedi. Not: ağ gecikmesi konuma/saate bağlı, tek oturumluk
  ölçüm; p50 = 338 ms sınır içinde, aşan p95 uç değerlerle ilgili (maks 2,2 sn).
- MPS her zaman CPU'dan hızlı değil: MiniLM'de eşit, e5-base'de p50 daha iyi ama p95 daha kötü (iki yönlü
  dalgalanma, maks 86 ms). Kalite ölçümü CPU vektörleriyle yapıldı; MPS yalnızca gecikme için.
- Tek koşu (tek gün, tek makine); p95 500 örneğe dayanıyor ama koşular arası değişim ölçülmedi.

## Geçiş koşulu
`results.csv`: her model için 25 satır (5 model x 25 = 125 + başlık) — doğrulandı.
