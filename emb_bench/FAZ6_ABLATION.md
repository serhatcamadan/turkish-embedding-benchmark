# Faz 6 — Ablasyonlar (her koşuda tek değişken)

Kod: `faz6_ablation.py`; ham veri `ablation_results.csv`, `ablation_summary.json`. Ölçüm, Faz 5 ile **aynı
fonksiyon** (`score_retriever`) ve aynı 25 soru. Kontrol koşuları Faz 5 indeksleri; yeniden-üretim doğrulandı
(e5 kontrol vektörleri yeniden encode edilince min cosine = 0,99999994). Karşılaştırma: kural gereği ≥3 soru farkı
**ve** eşleştirilmiş bootstrap (10.000, seed=17) %95 aralığı 0'ı dışlamalı. **Hiçbir ablasyon bu kuralı geçmedi.**

| Ablasyon | Değişken | hit@5 | recall@5 | MRR | Δ recall (soru) | %95 aralık (ort.) | Anlamlı? |
|---|---|---|---|---|---|---|---|
| **e5 kontrol** | önek var (query:/passage:) | 0,60 | 0,60 | 0,359 | – | – | – |
| e5 | önek YOK (sorgu+pasaj) | 0,60 | 0,60 | 0,377 | 0 (+1 / −1) | [−0,12; +0,12] | hayır |
| e5 | yalnız sorgu öneği yok | 0,52 | 0,52 | 0,357 | −2 (TR −1, EN −1) | [−0,20; 0,00] | hayır |
| **bge-m3 kontrol** | max_seq 8192 | 0,72 | 0,70 | 0,508 | – | – | – |
| bge-m3 | max_seq = 128 (chunk aynı) | 0,72 | 0,70 | 0,471 | **0** (hit/recall 25/25 soruda aynı; MRR 2 soruda düştü) | [0; 0] | hayır |
| **MiniLM kontrol** | 500 kar., %41 kırpılan | 0,36 | 0,36 | 0,220 | – | – | – |
| MiniLM | 250 kar. chunk (%0,28 kırpılan) | 0,40 | 0,38 | 0,227 | +0,5 | [−0,06; +0,12] | hayır |
| e5 (kontrol için) | 250 kar. chunk | 0,52 | 0,52 | 0,368 | −2 | [−0,28; +0,12] | hayır |
| bm25 (kontrol için; düzeltilmiş tokenizer) | 250 kar. chunk | 0,52 | 0,52 | 0,329 | −1 | [−0,12; 0,00] | hayır |

## Bulgular
1. **e5 öneki: beklenen büyük düşüş yok.** Öneği hem pasajdan hem sorgudan kaldırınca recall değişmedi (bir soru
   kazandı, biri kaybetti; MRR hatta +0,018). Model tutarlı biçimde öneksiz kullanılınca bu sette zarar görmüyor.
   Asıl hata senaryosu **asimetri**: pasajlar önekli indeksliyken sorguya `query: ` eklemeyi unutmak (gerçekçi
   "önek unutuldu" durumu) hit'i 0,60 → 0,52 düşürdü (−2 soru, q05 ve q09 kaybedildi). Aralık 0'a değiyor
   (üst sınır 0,00) ve fark 3 soru eşiğinin altında: **yönü tutarlı bir uyarı, kanıtlanmış bir etki değil.**
2. **bge-m3'ü 128 token'a kısıtlamak hit/recall'u değiştirmedi** (soru bazında kontrol, `ablation_results.csv`:
   hit ve recall **0/25** soruda farklı). Ama "hiçbir şey değişmedi" doğru değil: top-5 listesi 16/25 soruda (7'sinde
   sıradan bağımsız küme olarak) farklı, top-1 chunk 4 soruda (q09, q17, q19, q21) farklı, ilk doğru chunk sırası 8
   soruda değişti (çoğu 1–2 basamak; q13 13→7, q09 1→3, q11 2→4) ve MRR yalnızca q09 (1,0→0,33) ve q11 (0,5→0,25)
   sorularında düştü = −0,037. İkisi de sayısal-tablo sorusu (q09, Faz 2'de cevabı 128 token dışına taşan tek soru).
   Yani kırpma sıralamayı hafifçe bozuyor ama bu sette isabeti bozmuyor. Faz 2'de cevap
   çıpasının neredeyse hep ilk 128 token içinde olduğu görülmüştü; bu ablasyon aynı şeyi model tarafından doğruluyor:
   **bu korpus + 500 karakterlik chunk'larda kırpma tek başına skoru açıklamıyor.** (En temiz test; chunk'lar aynı.)
3. **MiniLM kırpmasız (kısa chunk): +0,5 soru, gürültü içinde.** Kısa chunk'larla ayrıca yaptığımız kontroller
   (e5 −2, BM25 −1; BM25 değeri tokenizer düzeltmesi sonrası, ilk koşuda −2 idi) kısaltmanın başka modellere yaramadığını gösteriyor. MiniLM'in göreli kazancı (~+2,5 soru
   farkı) kırpma hipoteziyle uyumlu bir **ipucu**, ama n=25'te kanıt değil; chunk boyu da değiştiği için tek başına
   kırpmaya bağlanamaz.
4. **Hiçbir ablasyon karar kuralının eşiğini geçmedi:** ana tablodaki model sıralaması (Faz 5) bu ayarlara karşı
   dayanıklı görünüyor; ince ayar farkları (önek, 128 sınırı) 1–2 soruluk gürültü bandında.

## Yan bulgu: MPS vs CPU ingest verimi (fişte, batch 32, 2867 chunk, tek koşu)

| Model | CPU (Faz 4) | MPS | Hızlanma |
|---|---|---|---|
| minilm-l12 | 18,8 sn (152 chunk/sn) | 8,6 sn (333 chunk/sn) | 2,2x |
| e5-base | 75,5 sn (38 chunk/sn) | 40,7 sn (70 chunk/sn) | 1,9x |
| bge-m3 | 244,3 sn (11,7 chunk/sn) | 158,0 sn (18,1 chunk/sn) | 1,5x |

Ingest'te MPS her modelde CPU'dan hızlı (1,5–2,2x), model büyüdükçe kazanç azalıyor. Sorgu gecikmesinde (tek
sorgu) aynı örüntü yoktu (MiniLM'de eşit, e5'te p95 daha kötü): MPS'in avantajı toplu işte, tek sorguda değil.
Ham veri: `mps_ingest.json`. Kalite ölçümleri CPU vektörleriyle; MPS vektörlerinin kalitesi ayrıca ölçülmedi.

## Yapılmayanlar / uyarılar
- **"Her modele kendi en iyi chunking'i" (uzun gün):** yapılmadı; ana tabloya karıştırılmaması gereken ayrı bir
  deney, ihtiyaç olursa Faz 7 sonrasında.
- Kısa chunk indeksi 5729 chunk (`chunks_short.jsonl`, sha256 `a2585254…b11c`); kırpma %0 ulaşılamadı (birkaç
  sayısal tablo chunk'ı çok token-yoğun), eşik ≤ %0,5 alındı (%0,28).
- İlk koşu kısa-chunk adımında (%0 eşiği) hata verip durdu; eşik ≤ %0,5'e çekilip tüm ablasyonlar baştan
  koşuldu. Sonuçlar yalnızca bu son koşudan.
- Faz 5'in `results.csv`'si yeniden üretildi (kod yeniden düzenlendi): tüm hit/rank değerleri aynı; yalnızca OpenAI
  skorlarının 4. ondalığı değişti (API deterministik değil, maks. 0,0004).
- Tek koşu, 25 soru: 1 soru = 4 puan.
