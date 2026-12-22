"""Faz 6: ablasyonlar, her kosuda TEK degisken. Olcum = Faz 5 ile ayni fonksiyon (score_retriever).
  uv run python emb_bench/faz6_ablation.py --run [--mps]
Kontrol kosulari Faz 5 indeksleridir (ayni CPU, ayni chunks.jsonl); once yeniden-uretim dogrulanir."""
import argparse, csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from config import load_models, INDEX_DIR
from embedders import Encoder
import faz5_eval as F
import store

M = {m["id"]: m for m in load_models()}
SEED = 17


class MemRetriever:
    """Bellekte vektor tutan retriever (F.Retriever ile ayni arayuz)."""
    def __init__(self, enc, ids, vecs):
        self.enc, self.ids, self.vecs, self.m = enc, ids, vecs, enc.m
    def embed(self, q): return self.enc.encode_queries([q])[0]
    def full_ranking(self, qv):
        s = self.vecs @ qv
        return np.argsort(-s, kind="stable"), s


class BM25Mem:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm = BM25Okapi([F.tok(c["text"]) for c in chunks], k1=M["bm25"]["k1"], b=M["bm25"]["b"])
    def embed(self, q): return F.tok(q)
    def full_ranking(self, qv):
        s = self.bm.get_scores(qv)
        return np.argsort(-s, kind="stable"), s


def encode_corpus(enc, chunks):
    t0 = time.perf_counter()
    v = np.vstack([enc.encode_passages([c["text"] for c in chunks[i:i + 256]]) for i in range(0, len(chunks), 256)])
    return v, round(time.perf_counter() - t0, 1)


def cos_to_stored(enc, mid, n=64):
    """Yeniden-uretim kontrolu: ayni ayarlarla ilk n chunk'i tekrar encode et, Faz 4 vektorleriyle karsilastir."""
    import chromadb
    coll = store.open_verified(chromadb.PersistentClient(path=str(INDEX_DIR / mid / "chroma")), M[mid], F.SHA)
    got = coll.get(ids=[c["chunk_id"] for c in F.chunks[:n]], include=["embeddings"])
    order = {i: k for k, i in enumerate(got["ids"])}
    stored = np.array([got["embeddings"][order[c["chunk_id"]]] for c in F.chunks[:n]])
    new = enc.encode_passages([c["text"] for c in F.chunks[:n]])
    return float(np.min(np.sum(stored * new, axis=1)))


def paired(a_rows, b_rows):
    """b'nin a'ya gore farki (recall). Kural: >=3 soru VE eslestirilmis bootstrap %95 araligi 0'i icermiyor."""
    A = {r["question_id"]: r for r in a_rows}; B = {r["question_id"]: r for r in b_rows}
    q = sorted(A)
    d = np.array([float(B[x]["recall"]) - float(A[x]["recall"]) for x in q])
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    def sub(l):
        sel = [i for i, x in enumerate(q) if A[x]["q_lang"] == l]
        return round(float(d[sel].sum()), 3)
    return {"delta_recall_sorular": round(float(d.sum()), 3), "delta_recall_ort": round(float(d.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)], "b_kazanir": int((d > 0).sum()), "b_kaybeder": int((d < 0).sum()),
            "delta_TR_soru": sub("tr"), "delta_EN_soru": sub("en"),
            "anlamli_mi": bool(abs(d.sum()) >= 3 and not (lo <= 0 <= hi))}


def summarize(rows):
    h = lambda f: round(float(np.mean([float(r[f]) for r in rows])), 4)
    tr = [r for r in rows if r["q_lang"] == "tr"]; en = [r for r in rows if r["q_lang"] == "en"]
    g = lambda rs, f: round(float(np.mean([float(r[f]) for r in rs])), 4)
    return {"hit@5": h("hit"), "recall@5": h("recall"), "mrr": h("mrr"), "tr_hit": g(tr, "hit"), "en_hit": g(en, "hit"), "tr_mrr": g(tr, "mrr"), "en_mrr": g(en, "mrr")}


def short_chunks():
    """MiniLM'in 128 token'ina sigan chunk'lar: en buyuk karakter boyu secilir ki kirpilan chunk %0 olsun."""
    from chunkers import chunk_fixed
    from pdf_reader import read_pdf_pages, doc_id_for_path
    from sentence_transformers import SentenceTransformer
    tk = SentenceTransformer(M["minilm-l12"]["name"], revision=M["minilm-l12"]["revision"], device="cpu").tokenizer
    pages = {doc_id_for_path(p): read_pdf_pages(p) for p in sorted((HERE.parent / "data").glob("*.pdf"))}
    for size in (350, 300, 250, 200, 150):
        out = []
        for d, pg in pages.items():
            for i, c in enumerate(chunk_fixed(pg, d, size)):
                out.append({"chunk_id": f"{d}#{i:04d}", "doc_id": d, "page_start": c.page_start, "page_end": c.page_end, "token_count": c.token_count, "text": c.text})
        lens = [len(tk(c["text"], truncation=False, add_special_tokens=True)["input_ids"]) for c in out]
        trunc = sum(n > 128 for n in lens)
        print(f"  kisa chunk size={size}: {len(out)} chunk, kirpilan {trunc} ({100 * trunc / len(out):.2f}%)", flush=True)
        if trunc / len(out) <= 0.005:  # %0 ulasilamiyor: birkac sayisal-tablo chunk'i cok token-yogun
            p = HERE / "chunks_short.jsonl"
            with p.open("w", encoding="utf-8") as f:
                for r in out: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            return out, size, hashlib.sha256(p.read_bytes()).hexdigest(), round(float(np.mean(lens)), 1), round(100 * trunc / len(out), 2)
    raise RuntimeError("kirpma <= %0,5 saglayan boyut bulunamadi")


def mps_throughput():
    import torch
    ac = "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if not ac:
        sys.exit("HATA: fisten cekili; MPS/CPU verim olcumu icin fise tak.")
    thr = {}
    for mid in ("minilm-l12", "e5-base", "bge-m3"):
        e = Encoder(M[mid], device="mps"); e.encode_passages([F.chunks[0]["text"]])  # isinma
        v, t = encode_corpus(e, F.chunks)
        thr[mid] = {"mps_s": t, "mps_chunk_per_s": round(len(F.chunks) / t, 1)}
        print(mid, thr[mid], flush=True)
        del e; torch.mps.empty_cache()
    (HERE / "mps_ingest.json").write_text(json.dumps({"power": "AC", "batch": 32, "n_chunks": len(F.chunks), **thr}, indent=2))


def run():
    all_rows, summ, comps, notes = [], {}, {}, {}
    def add(label, rows):
        for r in rows: r = dict(r); r["model"] = label; all_rows.append(r)
        summ[label] = summarize(rows)
        print(label, summ[label], flush=True)
        return rows
    def ctrl(mid):  # Faz 5 indeksiyle kontrol kosusu
        return F.score_retriever(F.Retriever(M[mid], device="cpu"), F.CH, mid)[0]

    # ---- A) e5: onek ac/kapa ----
    base = add("e5-base | KONTROL (onekli)", ctrl("e5-base"))
    m_np = dict(M["e5-base"], query_prefix="", passage_prefix="")
    enc = Encoder(M["e5-base"], device="cpu")
    notes["e5_kontrol_yeniden_uretim_min_cos"] = cos_to_stored(enc, "e5-base")
    enc_np = Encoder(m_np, device="cpu")
    v, t = encode_corpus(enc_np, F.chunks)
    ids = [c["chunk_id"] for c in F.chunks]
    r_np = add("e5-base | onek YOK (sorgu+pasaj)", F.score_retriever(MemRetriever(enc_np, ids, v), F.CH, "x")[0]); notes["e5_noprefix_encode_s"] = t
    comps["e5: onekli -> onek YOK"] = paired(base, r_np)
    # sadece sorgu onegi yok (pasajlar kayitli indeksten, onekli)
    import chromadb
    coll = store.open_verified(chromadb.PersistentClient(path=str(INDEX_DIR / "e5-base" / "chroma")), M["e5-base"], F.SHA)
    sids, svec = store.all_vectors(coll)
    enc_qnp = Encoder(dict(M["e5-base"], query_prefix=""), device="cpu")
    r_qnp = add("e5-base | yalniz SORGU oneki yok", F.score_retriever(MemRetriever(enc_qnp, sids, svec), F.CH, "x")[0])
    comps["e5: onekli -> yalniz sorgu oneksiz"] = paired(base, r_qnp)

    # ---- B) bge-m3: max_seq 128 ----
    base_b = add("bge-m3 | KONTROL (max_seq 8192)", ctrl("bge-m3"))
    enc_b = Encoder(M["bge-m3"], device="cpu")
    enc_b.st.max_seq_length = 128
    v, t = encode_corpus(enc_b, F.chunks)
    r_b = add("bge-m3 | max_seq=128", F.score_retriever(MemRetriever(enc_b, ids, v), F.CH, "x")[0]); notes["bge128_encode_s"] = t
    comps["bge-m3: 8192 -> 128"] = paired(base_b, r_b)
    del enc_b

    # ---- C) MiniLM kirpmasiz (kisa chunk) + kontroller ----
    sc, size, sha, mean_tok, trunc_pct = short_chunks()
    notes["short_chunks"] = {"char_size": size, "n": len(sc), "sha256": sha, "mean_minilm_tokens": mean_tok, "minilm_kirpilan_pct": trunc_pct}
    CHs = {c["chunk_id"]: c for c in sc}; ids_s = [c["chunk_id"] for c in sc]
    base_m = add("minilm | KONTROL (500 kar., %41 kirpilan)", ctrl("minilm-l12"))
    for mid in ("minilm-l12", "e5-base"):
        e = Encoder(M[mid], device="cpu")
        v, t = encode_corpus(e, sc)
        label = f"{mid} | kisa chunk ({size} kar., kirpma %{trunc_pct})"
        rr = add(label, F.score_retriever(MemRetriever(e, ids_s, v), CHs, "x")[0])
        base_ref = base_m if mid == "minilm-l12" else base
        comps[f"{mid}: 500 -> {size} kar. chunk"] = paired(base_ref, rr)
    rb = add(f"bm25 | kisa chunk ({size} kar.)", F.score_retriever(BM25Mem(sc), CHs, "x")[0])
    comps[f"bm25: 500 -> {size} kar. chunk"] = paired(ctrl("bm25"), rb)

    with (HERE / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    (HERE / "ablation_summary.json").write_text(json.dumps({"ozet": summ, "karsilastirma": comps, "notlar": notes}, indent=2, ensure_ascii=False))
    print(json.dumps(comps, indent=1, ensure_ascii=False)); print(json.dumps(notes, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); ap.add_argument("--mps-only", action="store_true")
    a = ap.parse_args()
    if a.run: run()
    if a.mps_only: mps_throughput()
    sys.stdout.flush(); os._exit(0)
