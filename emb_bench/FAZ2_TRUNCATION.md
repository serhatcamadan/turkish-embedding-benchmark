# Faz 2 — Kırpma ölçümü

2867 chunk (`chunks.jsonl`, fixed-500 karakter). Token sayımı `truncation=False`, özel tokenlar
ve zorunlu önekler (e5: `passage: `) dahil. Sınır, SentenceTransformer `max_seq_length`'ten
okundu (OpenAI için config/API dokümanı). Ham sonuç: `truncation_results.json`;
kod: `faz2_truncation.py`; cevap çıpaları: `answer_anchors.json`.

| Model | max_seq | Ort. / medyan / p95 / maks token | **Kırpılan chunk %** | **Kaybolan token %** | Kırpılan chunk başına ort. kayıp | Cevap görünür (25 soru) |
|---|---|---|---|---|---|---|
| minilm-l12 | 128 | 131,2 / 125 / 183 / 404 | **41,12** (1179) | **8,06** | 25,7 token | 24/25 |
| e5-base | 512 | 133,2 / 127 / 185 / 406 | 0,00 | 0,00 | – | 25/25 |
| bge-m3 | 8192 | 131,2 / 125 / 183 / 404 | 0,00 | 0,00 | – | 25/25 |
| openai-3-small (cl100k) | 8191 | 170,4 / 182 / 239 / 409 | 0,00 | 0,00 | – | 25/25 |
| bm25 | – | kırpma yok | – | – | – | – |

## Bulgular
1. **MiniLM chunk'ların %41'ini kırpıyor, ama toplam metnin yalnızca %8'ini kaybediyor.** Kırpılan
   chunk'larda ortalama 25,7 token (~%17-20) kuyruk düşüyor; iki sütun birlikte okunmalı. Diğer üç modelde
   500 karakterlik chunk'lar sınırın çok altında (en uzun chunk 409 token).
2. **Cevap kırpılması MiniLM'in düşük skorunu açıklamıyor.** 25 sorunun 24'ünde cevap çıpası MiniLM'in
   gördüğü ilk 128 tokenın içinde. Yalnızca q09'da (TCMB tablosu, uzun sayısal chunk) cevap kırpıldı ve MiniLM bunu
   kaçırdı. Çapraz tablo (MiniLM hit@5, `rag_fixed_500_0`):

   | | hit | miss |
   |---|---|---|
   | cevap görünür | 9 | 15 |
   | cevap kırpıldı | 0 | 1 |

   MiniLM'in 16 kaçırdığı sorunun 15'inde cevap kırpılmamıştı; yani hatanın asıl nedeni kırpma değil
   (embedding kalitesi veya dil). Büyük modellerde (e5/bge-m3/OpenAI) kırpma avantajı en fazla 1 soru
   (q09) kadar olabilir, bu da karar kuralının "anlamlı fark" eşiğinin (3 soru) altında.
3. **Tokenizer notu (doğrulandı):** MiniLM, e5 ve bge-m3 aynı XLM-R sözlüğünü kullanıyor; sayılar
   neredeyse aynı (131,2 / 133,2 / 131,2). e5'in +2'si `passage: ` önekinden. OpenAI (cl100k) aynı
   metni **%30 daha çok token** sayıyor (170,4), yani Türkçe'de daha verimsiz; bu, API maliyetini ve
   token bazlı sınırları etkiler (maliyet hesabı 170,4 x 2867 = ~489K token üzerinden: ~0,0098 $).
4. **Beklentiler:** "Ortalama ~170 token olduğundan MiniLM'de yüksek kırpma" beklentisi kısmen
   doğru: 170 değeri tiktoken sayımıydı, XLM-R'da ortalama 131 olduğundan MiniLM'de ortalama chunk
   sınırın hemen üzerinde (kırpma yüksek ama hasar küçük). MiniLM tokenizer'ının `model_max_length`'i bu
   kurulumda 512 değil 128 okundu (yani "tokenizer 512 der" uyarısı bu sürümde tekrarlanmadı);
   kırpma sınırı yine de `max_seq_length` (128) alındı.

## Sınırlamalar
- Cevap görünürlüğü, **altın chunk**'ın içindeki çıpa için ölçüldü (gerçekte dönen chunk için değil).
  Çıpa = soru için asgari kanıt span'i; liste cevaplarında (q16, q17-19) ilk öğeler/ikili span kullanıldı.
- Çıpalar elle seçildi (retrieval sonucuna bakılmadan, gold sayfa metninden); 25 çıpanın 1'i (q18) iki
  chunk'a taşıyor ve her iki parça için görünürlük aranır.
- Görünürlük kuralı: kırpmada son slot `[SEP]`/`</s>`'e ayrıldığından token indeksi <= max_seq-2.
