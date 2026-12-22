"""Faz 5: degerlendirme. Ayni 25 answerable soru, ayni k=5, TAM (brute-force numpy) cosine.
  uv run python emb_bench/faz5_eval.py --quality    -> results.csv + metrics_summary.json
  uv run python emb_bench/faz5_eval.py --latency    -> latency.json + latency_raw.csv (fiste, bosta calistir)
Olcum cetveli eval/eval_retrieval.py'deki saf fonksiyonlardir (hit/recall/mrr); burada yeniden yazilmadi."""
import argparse, csv, json, os, pickle, re, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from config import load_models, INDEX_DIR
import store
from eval.eval_retrieval import evaluate_question, gold_to_pages, covered_pages

K = 5
manifest = json.loads((HERE / "MANIFEST.json").read_text())
SHA = manifest["chunks_jsonl_sha256"]
chunks = [json.loads(l) for l in (HERE / "chunks.jsonl").open(encoding="utf-8")]
CH = {c["chunk_id"]: c for c in chunks}
questions = [t for t in map(json.loads, (HERE.parent / "eval" / "retrieval_v1.jsonl").open(encoding="utf-8")) if t["answerable"]]
assert len(questions) == 25
from bm25_tok import tok


class Retriever:
    """Bir modelin (kimligi dogrulanmis) indeksini yukler; embed ve arama AYRI olculur."""
    def __init__(self, m, device=None):
        import chromadb
        self.m = m
        d = INDEX_DIR / m["id"]
        if m["kind"] == "bm25":
            p = pickle.load((d / "bm25.pkl").open("rb"))
            assert p["chunks_sha256"] == SHA
            from rank_bm25 import BM25Okapi
            self.ids = p["ids"]
            self.bm = BM25Okapi(p["tokens"], k1=p["k1"], b=p["b"])
        else:
            from embedders import Encoder
            coll = store.open_verified(chromadb.PersistentClient(path=str(d / "chroma")), m, SHA)
            self.ids, self.vecs = store.all_vectors(coll)
            self.enc = Encoder(m, device=device)

    def embed(self, q):
        return tok(q) if self.m["kind"] == "bm25" else self.enc.encode_queries([q])[0]

    def scores(self, qv):
        return self.bm.get_scores(qv) if self.m["kind"] == "bm25" else self.vecs @ qv

    def top_k(self, qv, k=K):  # hizli yol (gecikme icin)
        s = self.scores(qv)
        i = np.argpartition(-s, k)[:k]
        return i[np.argsort(-s[i])]

    def full_ranking(self, qv):
        s = self.scores(qv)
        o = np.argsort(-s, kind="stable")
        return o, s


def score_retriever(r, CHmap, label, qs=None):
    """Bir retriever'i 25 soru uzerinde skorlar. Ablasyonlar da AYNI fonksiyonu kullanir."""
    rows, per = [], []
    for t in (qs or questions):
        order, s = r.full_ranking(r.embed(t["question"]))
        ranked = [CHmap[r.ids[i]] for i in order]
        top = ranked[:K]
        gp = gold_to_pages(t["gold"])
        ev = evaluate_question(top, t["gold"])
        first = next((n for n, c in enumerate(ranked, 1) if any((c["doc_id"], p) in gp for p in covered_pages(c))), None)
        correct = [int(any((c["doc_id"], p) in gp for p in covered_pages(c))) for c in top]
        rows.append({"model": label, "question_id": t["id"], "q_lang": t["q_lang"], "category": t["category"],
                     "gold_doc": t["gold"][0]["doc_id"], "gold_pages": "|".join(map(str, t["gold"][0]["pages"])),
                     "hit": int(ev["hit"]), "recall": round(ev["recall"], 4), "mrr": round(ev["mrr"], 4),
                     "first_correct_rank": first, "n_correct_in_top5": sum(correct),
                     "top5_chunk_ids": "|".join(c["chunk_id"] for c in top),
                     "top5_correct": "".join(map(str, correct)),
                     "top5_scores": "|".join(f"{s[order[j]]:.4f}" for j in range(K))})
        per.append((t["q_lang"], ev))
    return rows, per


def quality():
    rows, summary = [], {}
    for m in load_models():
        r = Retriever(m, device="cpu")
        new_rows, per = score_retriever(r, CH, m["id"])
        rows += new_rows
        def agg(sel):
            e = [x for l, x in per if sel(l)]
            return {"n": len(e), "hit@5": round(float(np.mean([x["hit"] for x in e])), 4),
                    "recall@5": round(float(np.mean([x["recall"] for x in e])), 4), "mrr": round(float(np.mean([x["mrr"] for x in e])), 4)}
        summary[m["id"]] = {"overall": agg(lambda l: True), "tr": agg(lambda l: l == "tr"), "en": agg(lambda l: l == "en")}
        print(m["id"], summary[m["id"]], flush=True)
    with (HERE / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (HERE / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    # Gecis kosulu
    n = {}
    for r_ in rows:
        n[r_["model"]] = n.get(r_["model"], 0) + 1
    assert all(v == 25 for v in n.values()) and len(n) == len(load_models()), n
    print("GECIS KOSULU: results.csv her model icin 25 satir:", n)


def pct(a, p):
    return round(float(np.percentile(a, p)), 3)


def latency(reps=20, warm=5):
    if "AC Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
        sys.exit("HATA: fisten cekili; gecikme olcumu icin fise tak.")
    raw, out = [], {}
    import torch
    for m in load_models():
        devices = ["cpu", "mps"] if m["kind"] == "local" and torch.backends.mps.is_available() else ["-"]
        for dev in devices:
            r = Retriever(m, device=None if dev == "-" else dev)
            for _ in range(warm):                       # isinma: olcume girmez
                qv = r.embed("isinma sorgusu: kisisel verilerin korunmasi"); r.top_k(qv)
            emb, sea, skipped = [], [], 0
            for rep in range(reps):                     # tekrarlar iclice, onbellek etkisi yok
                for t in questions:
                    w0 = getattr(getattr(r, "enc", None), "wait_s", 0)
                    t0 = time.perf_counter(); qv = r.embed(t["question"]); t1 = time.perf_counter()
                    r.top_k(qv); t2 = time.perf_counter()
                    if getattr(getattr(r, "enc", None), "wait_s", 0) != w0:
                        skipped += 1; continue          # API retry beklemesi gecikme sayilmaz
                    emb.append((t1 - t0) * 1e3); sea.append((t2 - t1) * 1e3)
                    raw.append((m["id"], dev, rep, t["id"], round(emb[-1], 3), round(sea[-1], 3)))
            tot = np.array(emb) + np.array(sea)
            out[f"{m['id']}@{dev}"] = {"n": len(tot), "retry_nedeniyle_atlanan": skipped,
                "embed_ms": {"p50": pct(emb, 50), "p95": pct(emb, 95), "max": round(max(emb), 3)},
                "search_ms": {"p50": pct(sea, 50), "p95": pct(sea, 95), "max": round(max(sea), 3)},
                "total_ms": {"p50": pct(tot, 50), "p95": pct(tot, 95), "p99": pct(tot, 99), "max": round(float(tot.max()), 3)}}
            print(f"{m['id']}@{dev}", out[f"{m['id']}@{dev}"], flush=True)
            if m["kind"] == "local":
                del r
                if dev == "mps":
                    torch.mps.empty_cache()
    out["_kosul"] = {"reps": reps, "warmup": warm, "n_soru": 25, "power": "AC", "k": K, "arama": "numpy tam cosine (argpartition top-5)"}
    (HERE / "latency.json").write_text(json.dumps(out, indent=2))
    with (HERE / "latency_raw.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "device", "rep", "question_id", "embed_ms", "search_ms"]); w.writerows(raw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quality", action="store_true"); ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()
    if a.quality: quality()
    if a.latency: latency()
    sys.stdout.flush(); os._exit(0)
