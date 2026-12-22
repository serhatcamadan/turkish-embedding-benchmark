# Karar kuralı (sonuç görülmeden önce yazıldı)

Bu dosyanın SHA-256'sı `MANIFEST.json`'a ölçümden önce işlenir. Ölçümden sonra
değiştirilemez; değişiklik gerekirse yeni sürüm + gerekçe eklenir, eski kural silinmez.

## Sabitler (tüm modeller için aynı)
- Test seti: `eval/retrieval_v1.jsonl`, 25 answerable soru (16 TR, 9 EN). 5 unanswerable
  soru recall/MRR'a girmez.
- Chunk'lar: `chunks.jsonl` (fixed, 500 karakter, overlap 0, 2867 chunk). Model başına
  chunk boyutu AYARLANMAZ; kırpılma (truncation) bir bulgudur, düzeltilecek bir hata değil.
- k = 5, cosine benzerlik, brute-force (Chroma/HNSW yok; yaklaşık-arama gürültüsü ölçüme girmesin).
- Etiket = (doc_id, sayfa). Eşleşme: dönen chunk'ın [page_start, page_end] aralığı altın sayfayı içeriyorsa.
- Model başına resmi prefix/talimat kullanılır (örn. e5 için `query: ` / `passage: `); atlanamaz.
  `max_seq_length` modelin varsayılanı; chunk'ların yüzde kaçının kırpıldığı raporlanır.

## Metrikler
- Birincil: recall@5 (bu sette hit@5 ile özdeş; bkz. 01-rag README, rapora not düşülür).
- İkincil: MRR@5. Gösterge: TR ve EN ayrı; birleşik tek sayı tek başına karar vermez.
- Gecikme: tek sorgu embedding süresi, ısınma sonrası 50 sorgu, p50 ve p95 (ms); cihaz (cpu/mps) belirtilir.
  Ayrıca korpusu embed etme süresi (bilgi amaçlı).
- Maliyet: korpus token sayısı x liste fiyatı (API); yerel modeller için 0 $ + bellek (MB).

## "Anlamlı fark" tanımı
İki model arasında recall@5 farkı ancak şunların İKİSİ de sağlanırsa anlamlıdır:
1. Fark en az 3 soru (= 12 puan, genel n=25). TR için en az 2 soru, EN için en az 2 soru
   (tek soru TR'de 6,25, EN'de 11,1 puandır).
2. Soru bazlı eşleştirilmiş bootstrap (10.000 yeniden örnekleme, seed=17) %95 aralığı 0'ı içermiyor.
Aksi halde sonuç "eşit" ilan edilir; "biri daha iyi" yazılmaz. Bu sette 1-2 soruluk
farklar gürültü sayılır (Gün 17 bulgusu: kozmetik bir whitespace farkı bile 1-2 soru oynattı).

## Eşitlikte seçim sırası
1. Gecikme sınırını aşmayan modeller arasından, 2. daha düşük p95 gecikme,
3. daha düşük maliyet, 4. yerel/açık model (veri dışarı çıkmaz), 5. daha küçük vektör boyutu.

## Gecikme üst sınırı
Tek sorgu embedding p95 <= 100 ms (M4, cpu veya mps, isteğe bağlı API için ağ dahil <= 500 ms).
Sınırı aşan model değerlendirilir ve raporlanır, ama "önerilen" seçilemez.

## Dil bazlı karar
TR ve EN kazananı farklıysa tek kazanan ilan edilmez; iki ayrı öneri yazılır (Türkçe öncelikli
kullanım için TR sonucu esas alınır).

## Önceden bildirilen sınırlamalar
Küçük örneklem, sayfa düzeyi etiket, recall==hit, tek korpus, tek chunk boyutu. Sonuç
"bu korpus + bu soru seti" için geçerlidir, genel bir MTEB iddiası değildir.
