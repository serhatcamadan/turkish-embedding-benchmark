# Faz 3 — Pilot koşu (50 chunk + 3 soru, tüm modeller)

Kod: `faz3_pilot.py` (+ `embedders.py`, `store.py`). Örneklem: seed=17, 47 rastgele chunk + q06, q02, q22'nin
altın chunk'ları (EN-EN, TR-TR, TR soru → EN belge). Pilot geçici (in-memory) Chroma'da koştu; tam
ingest kalıcı dizine yazacak. **Sonuç: tüm assert'ler geçti** (4 vektör modeli + BM25).

| Kontrol | MiniLM | e5-base | bge-m3 | OpenAI | BM25 |
|---|---|---|---|---|---|
| Koleksiyon boyutu = config = modelin bildirdiği | 384 | 768 | 1024 | 1536 | – |
| Norm (min–maks) | 1,00000 | 1,00000 | 1,00000 | 0,99938–1,00051 | – |
| Mesafe uzayı cosine | ✓ | ✓ | ✓ | ✓ | – |
| `max_seq` config = okunan | 128 | 512 | 8192 | 8191 | – |
| Önek gönderilen metinde | – | `query: ` / `passage: ` ✓ | – | – | – |
| Bilinen cevap (chunk kendi metniyle 1. sırada) | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| Yanlış modelle açınca HATA | ✓ | ✓ | ✓ | ✓ | – |
| Yanlış `chunks_sha256` ile açınca HATA | ✓ | ✓ | ✓ | ✓ | – |

## Önek logu (modele gönderilen ilk metinler)
- e5: `'passage: eriments on two machine translation tasks...'` ve `"query: What is the name of QLoRA's best-performing..."`
- Diğer modeller: önek yok (config'te boş); gönderilen metin ham chunk/soru.
- (Chunk'ın `eriments` ile başlaması fixed-500 chunker'ın kelime ortasında kesmesinden; bilinen davranış.)

## Notlar
- OpenAI normu 1'den ±0,0006 sapıyor (API yuvarlaması); assert toleransı 1e-3. Karar: OpenAI için kodda
  yeniden normalize edilmedi (`normalize_in_code=false`), sapma sıralamayı etkilemeyecek kadar küçük.
- Kimlik doğrulaması: koleksiyon metadata'sında model id, ad, revision, dim, max_seq, önekler, normalize,
  `chunks_sha256`, `hnsw:space` var. `store.open_verified` / `store.verify` herhangi biri uyuşmazsa
  `CollectionMismatch` fırlatır; eval bu fonksiyonla açmalı.
- Arama: karar kuralı gereği kesin (brute-force) cosine, koleksiyondan okunan vektörlerle; HNSW kullanılmıyor.
- Bilgi amaçlı (assert değil): 50'lik havuzda altın chunk sırası — MiniLM 1/4/1, e5 1/3/1, bge-m3 1/2/1,
  OpenAI 1/11/1, BM25 1/1/1 (q06/q02/q22). Küçük havuzdan model kalitesi sonucu çıkarılmaz.
- Pilot API maliyeti: 9.885 token (~0,0002 $).
