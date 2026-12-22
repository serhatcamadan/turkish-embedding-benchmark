# Errata

## E1 — BM25 tokenizer'ında Türkçe büyük/küçük harf hatası
**Bulgu:** BM25 tokenizer'ı `re.findall(r"\w+", s.lower())` idi. Python'da `"İ".lower()` = `"i"` + U+0307
(birleştirici nokta); `\w` bu işareti token dışı saydığı için `"İlgili"` → `['i', 'lgili']`, `"KİŞİSEL"` →
`['ki', 'şi', 'sel']` oluyor ve küçük harfli `ilgili`/`kişisel` ile eşleşmiyordu. Ayrıca `Işık` → `işık` ama `ışık` →
`ışık` (I/ı) ayrışıyordu. Etki: 610/2867 chunk `İ` içeriyor (≈1754 sahte token); 1 soru `İ` içeriyor.
Tokenizer BM25'in Faz 0'da yazılan karar kuralında belirtilmemişti (`models.toml`'da "küçük harf + \w+" olarak geçiyordu).

**Düzeltme:** `bm25_tok.py` (tek kaynak): NFC, `İ`→`i`, `lower()`, `ı`→`i`, `\w+`. İngilizceyi bozmaz.
`faz3_pilot.py`, `faz4_ingest.py`, `faz5_eval.py` bu modülü kullanır. Yalnızca BM25 etkilenir; embedding
modelleri, vektörler ve diğer sonuçlar değişmez.

**Dürüstlük notu:** Düzeltme sonuçları gördükten ve "BM25 muhtemelen iyileşir" beklentisiyle yapıldı. Parametre
taraması yapılmadı (k1=1,5 / b=0,75 sabit, tek tokenizer değişikliği); eski sonuçlar [`archive/bm25_v1/`](../archive/bm25_v1/) ve
`bm25_v1_summary.json` içinde korunuyor, raporda ikisi de belirtiliyor.

**Etki (uygulandı, 25 soru):** hit@5 ve recall@5 değişmedi (0,56 → 0,56; hiçbir sorunun hit'i değişmedi);
MRR 0,397 → 0,423 (TR 0,339 → 0,380, EN 0,500 → 0,500); ilk doğru chunk sırası 6 soruda değişti (örn. q01: 19 → 6,
q15: 3 → 1). Diğer modellere karşı eşli recall sonuçları aynı (hiçbiri kuralı geçmiyor; MiniLM → BM25 +5 soru, aralık
[0,000; 0,400], alt sınır tam 0,000, hâlâ 0'a değiyor). Eşli MRR farkları BM25 lehine biraz arttı (MiniLM → BM25 +0,177 → +0,203, aralık 0'ı
dışlıyor; e5/bge-m3/OpenAI ile farklar hâlâ 0'ı içeriyor). Ablasyonda 250 karakterlik kısa chunk'ta BM25 hit'i 0,48 → 0,52,
kontrole göre farkı −2 → −1 soru (anlamlı değil). Karar, "hiçbir fark kuralı geçmiyor" sonucu ve seçilen model değişmedi.
BM25 sorgu gecikmesi düzeltme sonrası **pilde** yeniden ölçüldü (p95 4,3 → 4,6 ms; farkın nedeni pil/gürültü olabilir).
