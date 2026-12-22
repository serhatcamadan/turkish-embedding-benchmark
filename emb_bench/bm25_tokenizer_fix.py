"""BM25 Turkce kucuk-harf duzeltmesi (bkz. ERRATA.md): yalniz BM25'i yeniden calistirir, raporu yeniden uretir.
  uv run python emb_bench/bm25_tokenizer_fix.py --dry-run   # hicbir dosyaya yazmaz; eski/yeni karsilastirmasi
  uv run python emb_bench/bm25_tokenizer_fix.py             # uygular (once archive/bm25_v1/ yedegi alir)
Diger modellerin vektorlerine/sonuclarina dokunmaz; yalniz BM25 satirlari degisir, analiz ve rapor yeniden uretilir."""
import argparse, csv, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import faz5_eval as F
import faz6_ablation as A
import faz4_ingest
from bm25_tok import tok as new_tok
from config import INDEX_DIR

OLD = lambda s: re.findall(r"\w+", s.lower())
BM = A.M["bm25"]


def pr(*a): print(*a, flush=True)


def agg(rows):
    def g(rs):
        return {"n": len(rs), "hit@5": round(float(np.mean([float(r["hit"]) for r in rs])), 4),
                "recall@5": round(float(np.mean([float(r["recall"]) for r in rs])), 4), "mrr": round(float(np.mean([float(r["mrr"]) for r in rs])), 4)}
    return {"overall": g(rows), "tr": g([r for r in rows if r["q_lang"] == "tr"]), "en": g([r for r in rows if r["q_lang"] == "en"])}


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def write_csv(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main(dry):
    pr("== 1) Tokenizer kontrolu (eski -> yeni)")
    for w in ["İlgili", "ilgili", "KİŞİSEL", "kişisel", "Işık", "ışık", "IRK", "ırk", "In", "in"]:
        pr(f"   {w:9} {OLD(w)!s:22} -> {new_tok(w)}")
    pr("   'İlgili' ve 'ilgili' ayni token mi?  eski:", OLD("İlgili") == OLD("ilgili"), "| yeni:", new_tok("İlgili") == new_tok("ilgili"))
    n_aff = sum("İ" in c["text"] for c in F.chunks)
    pr(f"   'İ' iceren chunk: {n_aff}/{len(F.chunks)}")

    # --- yeni BM25 (bellekte), Faz 5 ile ayni skorlama fonksiyonu ---
    new_rows, per_new = F.score_retriever(A.BM25Mem(F.chunks), F.CH, "bm25")
    old_rows = [r for r in read_csv(HERE / "results.csv") if r["model"] == "bm25"]
    s_old, s_new = agg(old_rows), agg(new_rows)
    pr("\n== 2) BM25 eski -> yeni (25 soru)")
    for k in ("overall", "tr", "en"):
        o, n = s_old[k], s_new[k]
        pr(f"   {k:8} n={o['n']:>2}  hit@5 {o['hit@5']:.2f} -> {n['hit@5']:.2f} | recall@5 {o['recall@5']:.2f} -> {n['recall@5']:.2f} | MRR {o['mrr']:.3f} -> {n['mrr']:.3f}")
    cmp_ = A.paired(old_rows, new_rows)
    pr("   eski->yeni eslesmis:", {k: cmp_[k] for k in ("delta_recall_sorular", "ci95", "b_kazanir", "b_kaybeder", "anlamli_mi")})
    flips = [(o["question_id"], int(o["hit"]), int(n["hit"])) for o, n in zip(old_rows, new_rows) if int(o["hit"]) != int(n["hit"])]
    rk = lambda r: r["first_correct_rank"]
    moved = [(o["question_id"], rk(o), rk(n)) for o, n in zip(old_rows, new_rows) if str(rk(o)) != str(rk(n))]
    pr("   hit degisen sorular (id, eski, yeni):", flips or "yok")
    pr(f"   ilk dogru chunk sirasi degisen soru: {len(moved)}/25", moved[:12])

    pr("\n== 3) Yeni BM25, diger modellere karsi (recall@5, eslesmis bootstrap, kural: >=3 soru ve aralik 0'i dislar)")
    allr = read_csv(HERE / "results.csv")
    for m in ["minilm-l12", "e5-base", "bge-m3", "openai-3-small"]:
        other = [r for r in allr if r["model"] == m]
        c = A.paired(other, new_rows)   # BM25(yeni) - model
        pr(f"   {m:15} BM25 - model: {c['delta_recall_sorular']:+.1f} soru  W/L {c['b_kazanir']}/{c['b_kaybeder']}  CI{c['ci95']}  anlamli={c['anlamli_mi']}")
    if dry:
        pr("\nDRY-RUN: hicbir dosya degistirilmedi. Uygulamak icin --dry-run olmadan calistir."); return

    # ---------------- UYGULA ----------------
    bk = HERE.parent / "archive" / "bm25_v1"; bk.mkdir(parents=True, exist_ok=True)
    for n in ["results.csv", "metrics_summary.json", "ablation_results.csv", "ablation_summary.json", "analysis.json", "latency.json", "latency_raw.csv", "MANIFEST.json", "FAZ7_ANALYSIS.md"]:
        if (HERE / n).exists() and not (bk / n).exists(): shutil.copy2(HERE / n, bk / n)
    if (INDEX_DIR / "bm25").exists() and not (bk / "bm25").exists(): shutil.copytree(INDEX_DIR / "bm25", bk / "bm25")
    (HERE / "bm25_v1_summary.json").write_text(json.dumps(s_old, indent=1))
    pr(f"\n== Yedek: {bk}")

    pr("== 4) BM25 indeksi yeniden kuruluyor (faz4)")
    faz4_ingest.run_model("bm25", None, True)
    rows_pipe, _ = F.score_retriever(F.Retriever(BM, device="cpu"), F.CH, "bm25")   # kalici indeks yolu
    assert [r["top5_chunk_ids"] for r in rows_pipe] == [r["top5_chunk_ids"] for r in new_rows], "bellek ve indeks sonuclari farkli!"

    pr("== 5) results.csv / metrics_summary.json (yalniz bm25 satirlari)")
    allr = [r for r in allr if r["model"] != "bm25"] + rows_pipe
    write_csv(HERE / "results.csv", allr)
    ms = json.loads((HERE / "metrics_summary.json").read_text()); ms["bm25"] = s_new
    (HERE / "metrics_summary.json").write_text(json.dumps(ms, indent=2, ensure_ascii=False))

    pr("== 6) Ablasyon (bm25: 250 karakterlik kisa chunk) guncelleniyor")
    sc = [json.loads(l) for l in (HERE / "chunks_short.jsonl").open(encoding="utf-8")]
    CHs = {c["chunk_id"]: c for c in sc}
    short_rows, _ = F.score_retriever(A.BM25Mem(sc), CHs, "x")
    lab = f"bm25 | kisa chunk (250 kar.)"
    ab = json.loads((HERE / "ablation_summary.json").read_text())
    ar = [r for r in read_csv(HERE / "ablation_results.csv") if not r["model"].startswith("bm25 |")]
    for r in short_rows: r = dict(r); r["model"] = lab; ar.append(r)
    write_csv(HERE / "ablation_results.csv", ar)
    ab["ozet"][lab] = A.summarize(short_rows)
    ab["karsilastirma"]["bm25: 500 -> 250 kar. chunk"] = A.paired(rows_pipe, short_rows)
    (HERE / "ablation_summary.json").write_text(json.dumps(ab, indent=2, ensure_ascii=False))

    pr("== 7) BM25 sorgu gecikmesi yeniden olculuyor (25 soru x 20 tekrar, 5 isinma)")
    ac = "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if not ac: pr("   UYARI: fisten cekili; BM25 gecikmesi pilde olculdu (cok kucuk etki, ama not edildi).")
    r = F.Retriever(BM, device="cpu")
    for _ in range(5): r.top_k(r.embed("isinma sorgusu"))
    emb, sea, raw = [], [], []
    for rep in range(20):
        for t in F.questions:
            t0 = time.perf_counter(); qv = r.embed(t["question"]); t1 = time.perf_counter(); r.top_k(qv); t2 = time.perf_counter()
            emb.append((t1 - t0) * 1e3); sea.append((t2 - t1) * 1e3); raw.append(["bm25", "-", rep, t["id"], round(emb[-1], 3), round(sea[-1], 3)])
    pc = lambda a, p: round(float(np.percentile(a, p)), 3); tot = np.array(emb) + np.array(sea)
    lat = json.loads((HERE / "latency.json").read_text())
    lat["bm25@-"] = {"n": len(tot), "retry_nedeniyle_atlanan": 0, "embed_ms": {"p50": pc(emb, 50), "p95": pc(emb, 95), "max": round(max(emb), 3)},
                     "search_ms": {"p50": pc(sea, 50), "p95": pc(sea, 95), "max": round(max(sea), 3)},
                     "total_ms": {"p50": pc(tot, 50), "p95": pc(tot, 95), "p99": pc(tot, 99), "max": round(float(tot.max()), 3)}, "guc": "AC" if ac else "BATARYA"}
    (HERE / "latency.json").write_text(json.dumps(lat, indent=2))
    lr = [x for x in csv.reader(open(HERE / "latency_raw.csv"))]
    lr = [lr[0]] + [x for x in lr[1:] if x[0] != "bm25"] + raw
    csv.writer(open(HERE / "latency_raw.csv", "w", newline="")).writerows(lr)

    pr("== 8) Faz 7 analizi yeniden uretiliyor (tum eslesmeli karsilastirmalar BM25 satirlarina bagli)")
    subprocess.run([sys.executable, str(HERE / "faz7_analysis.py")], check=True, stdout=subprocess.DEVNULL)
    pr("== 9) Rapor yeniden uretiliyor")
    subprocess.run([sys.executable, str(HERE / "make_report.py")], check=True)
    import hashlib
    m = json.loads((HERE / "MANIFEST.json").read_text()); h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    m["bm25_tokenizer_fix"] = {"results_csv_sha256": h(HERE / "results.csv"), "analysis_json_sha256": h(HERE / "analysis.json"), "report_sha256": h(HERE.parent / "README.tr.md")}
    (HERE / "MANIFEST.json").write_text(json.dumps(m, ensure_ascii=False, indent=2))
    pr("\nBITTI. Yedek: archive/bm25_v1/. Metin/yorum bolumleri (BM25 sayilari) elle gozden gecirilmeli.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    main(a.dry_run); sys.stdout.flush(); os._exit(0)
