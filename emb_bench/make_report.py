"""README.tr.md'yi (Turkce rapor) ham dosyalardan uretir (results.csv, latency.json, ingest_stats, analysis.json).
  uv run python emb_bench/make_report.py"""
import csv, json
from pathlib import Path
import numpy as np

H = Path(__file__).parent
R = list(csv.DictReader((H / "results.csv").open(encoding="utf-8")))
LAT = json.load((H / "latency.json").open())
AN = json.load((H / "analysis.json").open())
AB = json.load((H / "ablation_summary.json").open())
TRN = json.load((H / "truncation_results.json").open())
MAN = json.load((H / "MANIFEST.json").open())
IDX = H / "ingest_stats"   # yayinlanan (commit edilmis) ingest istatistikleri; ham indeksler dagitilmaz
ST = {m: json.load((IDX / f"{m}.json").open()) for m in ["minilm-l12", "e5-base", "bge-m3", "openai-3-small", "bm25"]}
f = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")
ORDER = ["minilm-l12", "e5-base", "bge-m3", "openai-3-small", "bm25"]
NAME = {"minilm-l12": "paraphrase-multilingual-MiniLM-L12-v2 (baseline)", "e5-base": "multilingual-e5-base", "bge-m3": "bge-m3 (dense)",
        "openai-3-small": "text-embedding-3-small (API)", "bm25": "BM25 (embedding yok, referans)"}


def cell(m, lang=None, key="hit"):
    rows = [r for r in R if r["model"] == m and (lang is None or r["q_lang"] == lang)]
    s = sum(float(r[key]) for r in rows); n = len(rows)
    return f"{f(s / n)} ({int(round(s))}/{n})" if key == "hit" else f(s / n, 3) + f" (n={n})"


quality = "| Model | hit@5 genel | hit@5 TR | hit@5 EN | recall@5 genel | MRR genel | MRR TR | MRR EN |\n|---|---|---|---|---|---|---|---|\n"
for m in ORDER:
    quality += f"| {NAME[m]} | {cell(m)} | {cell(m, 'tr')} | {cell(m, 'en')} | {cell(m, key='recall')} | {cell(m, key='mrr')} | {cell(m, 'tr', 'mrr')} | {cell(m, 'en', 'mrr')} |\n"

import os
if (H / "bm25_v1_summary.json").exists():
    v1 = json.load((H / "bm25_v1_summary.json").open())
    quality += (f"\n**BM25 tokenizer düzeltmesi** (`emb_bench/ERRATA.md`, E1): ilk sürümde Türkçe `İ`/`ı` küçük harfe yanlış dönüşüyordu "
                f"(`İlgili` → `i`+`lgili`, 610/2867 chunk etkilendi). Tabloda düzeltilmiş sürüm var. Önceki (hatalı) sürüm: hit@5 {f(v1['overall']['hit@5'])} "
                f"(değişmedi), MRR {f(v1['overall']['mrr'], 3)} → {cell('bm25', key='mrr')[:5]}; TR MRR {f(v1['tr']['mrr'], 3)} → {cell('bm25', 'tr', 'mrr')[:5]}, "
                f"EN MRR {f(v1['en']['mrr'], 3)} (aynı). Hiçbir sorunun hit'i değişmedi, 6/25 soruda ilk doğru chunk sırası değişti. "
                f"Düzeltme sonuçlar görüldükten sonra, iyileşme beklentisiyle yapıldı (parametre taraması yok).\n")
lat_key = {"minilm-l12": "minilm-l12@cpu", "e5-base": "e5-base@cpu", "bge-m3": "bge-m3@cpu", "openai-3-small": "openai-3-small@-", "bm25": "bm25@-"}
cost = "| Model | Boyut | max_seq | Lisans | Sorgu p50 / p95 (ms, n=500) | Kırpılan chunk (n=2867) | Ingest süresi (yerel: CPU; OpenAI: API) | Tepe RAM | Index | Maliyet (2867 chunk) |\n|---|---|---|---|---|---|---|---|---|---|\n"
LIC = {"minilm-l12": "Apache-2.0", "e5-base": "MIT", "bge-m3": "MIT", "openai-3-small": "OpenAI kullanım şartları (API)", "bm25": "Apache-2.0 (rank-bm25)"}
DIM = {"minilm-l12": 384, "e5-base": 768, "bge-m3": 1024, "openai-3-small": 1536, "bm25": "–"}
for m in ORDER:
    l = LAT[lat_key[m]]["total_ms"]; s = ST[m]
    tr = TRN.get(m)
    kp = f"%{f(tr['kirpilan_chunk_pct'], 1)} chunk / %{f(tr['kaybolan_token_pct'], 1)} token" if tr else "–"
    maxseq = tr["max_seq"] if tr else "–"
    c = f"{s['maliyet_usd']:.4f} $".replace(".", ",") if "maliyet_usd" in s else "0"
    cost += f"| {NAME[m]} | {DIM[m]} | {maxseq} | {LIC[m]} | {f(l['p50'], 1)} / {f(l['p95'], 1)} | {kp} | {f(s['encode_s'], 1)} sn | {int(s['peak_rss_mb'])} MB | {f(s['index_mb'], 1)} MB | {c} |\n"


def hit_pair(a, b):
    """e5 -> bge-m3 gibi bir cift icin hit@5 uzerinden eslesmis fark + bootstrap (seed 17, kuralla ayni)."""
    A = {r["question_id"]: float(r["hit"]) for r in R if r["model"] == a}; Bm = {r["question_id"]: float(r["hit"]) for r in R if r["model"] == b}
    q = sorted(A); dd = np.array([Bm[x] - A[x] for x in q]); rng = np.random.default_rng(17)
    bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dd.sum(), lo, hi
hp = hit_pair("e5-base", "bge-m3")
mr = AN["eslesmeli_mrr"]["e5-base -> bge-m3"]
mrr_txt = f"+{f(mr['delta_ort'], 3)}, %95 aralık [{f(mr['ci95'][0], 3)}; {f(mr['ci95'][1], 3)}]"
ABS, ABC = AB["ozet"], AB["karsilastirma"]
ABR = list(csv.DictReader((H / "ablation_results.csv").open(encoding="utf-8")))
find = lambda p: next(k for k in ABS if k.startswith(p))
spec = [("e5-base", "KONTROL: önek var (`query: ` / `passage: `)", find("e5-base | KONTROL"), None),
        ("e5-base", "**iki tarafta da önek yok** (sorgu ve pasaj)", find("e5-base | onek YOK"), "e5: onekli -> onek YOK"),
        ("e5-base", "yalnız sorguda önek yok (pasajlar önekli)", find("e5-base | yalniz SORGU"), "e5: onekli -> yalniz sorgu oneksiz"),
        ("bge-m3", "KONTROL: max_seq 8192", find("bge-m3 | KONTROL"), None),
        ("bge-m3", "max_seq = 128 (chunk aynı)", find("bge-m3 | max_seq=128"), "bge-m3: 8192 -> 128"),
        ("MiniLM", "KONTROL: 500 kar. chunk (%41 kırpılan)", find("minilm | KONTROL"), None),
        ("MiniLM", "250 kar. chunk (%0,28 kırpılan)", find("minilm-l12 | kisa chunk"), "minilm-l12: 500 -> 250 kar. chunk"),
        ("e5-base", "250 kar. chunk (kısaltmanın tek başına etkisi için kontrol)", find("e5-base | kisa chunk"), "e5-base: 500 -> 250 kar. chunk"),
        ("BM25", "250 kar. chunk (kontrol)", find("bm25 | kisa chunk"), "bm25: 500 -> 250 kar. chunk")]
abl = "| Model | Koşul | hit@5 (n=25) | MRR | Δ recall (soru) | %95 aralık (ort.) | Anlamlı mı? |\n|---|---|---|---|---|---|---|\n"
for mdl, cond, lab, ck in spec:
    rs = [r for r in ABR if r["model"] == lab]
    hh = f"{f(ABS[lab]['hit@5'])} ({sum(int(r['hit']) for r in rs)}/{len(rs)})"
    if ck:
        c = ABC[ck]
        abl += f"| {mdl} | {cond} | {hh} | {f(ABS[lab]['mrr'], 3)} | {('%+.1f' % c['delta_recall_sorular']).replace('.', ',')} | [{f(c['ci95'][0])}; {f(c['ci95'][1])}] | {'**EVET**' if c['anlamli_mi'] else 'hayır'} |\n"
    else:
        abl += f"| {mdl} | {cond} | {hh} | {f(ABS[lab]['mrr'], 3)} | – | – | – |\n"
pw = "| A → B | Δ recall (soru) | B kazanır / kaybeder / berabere | %95 aralık (ort.) | Gerçek mi? |\n|---|---|---|---|---|\n"
for k, v in AN["eslesmeli_recall"].items():
    pw += f"| {k} | {('%+.1f' % v['delta_soru']).replace('.', ',')} | {v['b_kazanir']} / {v['b_kaybeder']} / {v['berabere']} | [{f(v['ci95_ort'][0], 3)}; {f(v['ci95_ort'][1], 3)}] | {'**EVET**' if v['gercek'] else 'hayır (gürültü)'} |\n"

(H.parent / "README.tr.md").write_text(f"""> English version: [README.md](README.md)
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
- **Donanım:** MacBook Air M4, 16 GB, fişte; yerel modeller CPU, batch 32. Tüm sürümler/hash'ler `emb_bench/MANIFEST.json`'da (chunks.jsonl sha256 `{MAN['chunks_jsonl_sha256'][:16]}…`).
- **Karar kuralı sonuçlardan ÖNCE yazıldı:** `emb_bench/DECISION_RULE.md` (hash MANIFEST'te).

## Sonuçlar
Hücrelerde parantez içi n verilmiştir (hit: isabet/soru sayısı). 1 soru = 4 puan (genel), 6,25 (TR), 11,1 (EN).

{quality}
recall@5 ≈ hit@5: yalnızca bge-m3'te q10 için 0,5 (çok-sayfalı altın etiket). Bu yüzden metindeki farklar recall@5 üzerinden (kuralın birincil metriği; örn. MiniLM → bge-m3 +8,5, e5 → bge-m3 +2,5), tablodaki hücreler ise hit sayısıdır (18, 15, 9; farklar +9 ve +3).

{cost}
Gecikme = embed + arama (arama: yerel modellerde < 0,5 ms, OpenAI 1,2–1,5 ms (1536 boyut), BM25 2–5 ms; OpenAI için ağ dahil). Gecikmede 5 ısınma
çağrısı hariç, 25 soru × 20 tekrar. Tek koşu. (BM25 gecikmesi tokenizer düzeltmesi sonrası **pilde** yeniden ölçüldü; diğer satırlar fişteyken.)

### Eşli karşılaştırma (recall@5, 25 soru)
Kural: fark ≥ 3 soru **ve** eşli bootstrap (10.000, seed 17) %95 aralığı 0'ı dışlamalı.

{pw}
Çoklu karşılaştırma: 10 çift test edildi; "gerçek" çıkan 3 çiftin hepsi MiniLM'i içeriyor.

### Ablasyonlar (her satırda tek değişken; aynı 25 soru, aynı kural)
{abl}
**Önek:** iki tarafta da önek yokken fark görülmedi (bir soru kazanıldı, biri kaybedildi); asıl risk asimetri: pasajlar önekliyken
yalnızca sorguda önek unutulursa −2 soru (eşik altı, yönü tutarlı). **max_seq=128:** hit/recall hiçbir soruda değişmedi, yalnızca sıralama
(top-5 listesi 16/25 soruda farklı). **Kısa chunk:** e5 ve BM25 kısaltmadan kaybetti, MiniLM'in +0,5 soruluk kazancı gürültü bandında.
Hiçbir ablasyon karar kuralını geçmedi. Ayrıntı: `emb_bench/FAZ6_ABLATION.md`.

## Yorum
MiniLM'in geride kalması en sağlam bulgu ve ağırlıkla Türkçe sorularda (TR hit 0,25); yalnızca kırpmayla
açıklanamıyor: chunk'ların %41'i 128 token'da kırpılıyor ama cevap yalnızca 1/25 soruda kırpılan bölgede kalıyor ve
bge-m3'ü 128 token'a kısıtlamak hit/recall'u hiçbir soruda değiştirmedi (yalnızca sıralamayı: MRR 0,508 → 0,471, iki tablo sorusunda). Dört güçlü aday arasında (e5-base, bge-m3, OpenAI, BM25) sıralama
yapılamıyor: sayısal olarak bge-m3 önde (hit 0,72) ve çapraz-dilli sorularda belirgin en sağlam (7/11; diğerleri 2–6/11),
"cevap yok" ayrımında da en iyi (AUC 0,94; yalnızca 5 cevapsız soruya dayanıyor, çok belirsiz), ama e5'e farkı kuralın birincil metriği recall@5'te yalnızca +2,5 soru (3 soru eşiğinin altında) ve aralık 0'a değiyor; hit@5'te +{hp[0]:.0f} soru (18 − 15) ve aralık [{f(hp[1], 3)}; {f(hp[2], 3)}]: ilk şart sağlanıyor ama alt sınır tam 0'da, yani sınırda (kurala göre yine "gerçek" değil). **İkincil metrik MRR'da ise bge-m3'ün e5'e üstünlüğü ({mrr_txt}) aralığı 0'ın dışında tutuyor:** doğru chunk'ı daha üst sıraya koyuyor. Bu birincil metrik (recall) değil ve MRR için 10 çifte düzeltme uygulanmadı; bu yüzden eşitliği bozan bir bulgu değil, e5 ile bge-m3 arasında destekleyici bir ipucu. OpenAI İngilizce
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
3,2x daha düşük p95 gecikme, {f(ST['bge-m3']['peak_rss_mb'] / ST['e5-base']['peak_rss_mb'], 2)}x daha az RAM, ~3x daha hızlı ingest (768 boyut, 512 token). **Kural eşitliği gecikmeyle bozdu; pratik avantaj RAM'de:** tepe RAM {f(ST['e5-base']['peak_rss_mb'] / 1000, 1)} GB (e5-base) karşı {f(ST['bge-m3']['peak_rss_mb'] / 1000, 1)} GB (bge-m3); hedef ortam zayıf bir VPS olduğu için bu fark, kalite farkı ayırt edilemezken belirleyici. **Dikkat:** sorgu ve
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
""", encoding="utf-8")
print("yazildi")
