"""Faz 3 pilot: 50 chunk + 3 soru, tum modeller. Tum assert'ler gecmeden tam ingest baslamaz.
Calistirma (repo kokunden): uv run python emb_bench/faz3_pilot.py"""
import json, os, random, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import chromadb
from config import load_models
from embedders import Encoder
from faz2_truncation import locate
import store

PILOT_QS = ["q06", "q02", "q22"]   # EN-EN, TR-TR, TR soru -> EN belge
N_CHUNKS = 50
SEED = 17
manifest = json.loads((HERE / "MANIFEST.json").read_text())
SHA = manifest["chunks_jsonl_sha256"]
chunks = [json.loads(l) for l in (HERE / "chunks.jsonl").open(encoding="utf-8")]
tests = {t["id"]: t for t in map(json.loads, (HERE.parent / "eval" / "retrieval_v1.jsonl").open(encoding="utf-8"))}
anchors = json.loads((HERE / "answer_anchors.json").read_text(encoding="utf-8"))

fails, rows = [], []


def check(model, name, ok, detail=""):
    rows.append((model, name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails.append(f"{model}: {name} {detail}")


def pick_sample():
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    gold = {}
    for q in PILOT_QS:
        t = tests[q]
        parts = locate(anchors[q][0], by_doc[t["gold"][0]["doc_id"]], set(t["gold"][0]["pages"]))
        gold[q] = by_doc[t["gold"][0]["doc_id"]][parts[0][0]]["chunk_id"]
    rng = random.Random(SEED)
    others = [c for c in chunks if c["chunk_id"] not in gold.values()]
    sample_ids = set(gold.values()) | {c["chunk_id"] for c in rng.sample(others, N_CHUNKS - len(gold))}
    return [c for c in chunks if c["chunk_id"] in sample_ids], gold


def main():
    sample, gold = pick_sample()
    assert len(sample) == N_CHUNKS
    texts = [c["text"] for c in sample]
    ids = [c["chunk_id"] for c in sample]
    client = chromadb.EphemeralClient()
    colls = {}
    rng = random.Random(SEED + 1)
    for m in load_models():
        mid = m["id"]
        if m["kind"] == "bm25":
            from rank_bm25 import BM25Okapi
            from bm25_tok import tok
            bm = BM25Okapi([tok(t) for t in texts])
            hits = 0
            probe = rng.sample(range(len(texts)), 8)
            for i in probe:
                sc = bm.get_scores(tok(texts[i]))
                hits += int(ids[int(np.argmax(sc))] == ids[i])
            check(mid, "bilinen-cevap (chunk kendi metniyle ilk sirada)", hits == len(probe), f"{hits}/{len(probe)}")
            for q in PILOT_QS:
                sc = bm.get_scores(tok(tests[q]["question"]))
                rank = [ids[j] for j in np.argsort(-sc)].index(gold[q]) + 1
                rows.append((mid, f"bilgi: {q} altin chunk sirasi", "-", str(rank)))
            continue
        enc = Encoder(m)
        coll = store.create(client, m, SHA)
        vec = enc.encode_passages(texts)
        coll.add(ids=ids, embeddings=vec.tolist(), metadatas=[{"doc_id": c["doc_id"], "page_start": c["page_start"], "page_end": c["page_end"]} for c in sample])
        colls[mid] = (m, coll)
        # --- Assert'ler ---
        sv_ids, sv = store.all_vectors(coll)
        check(mid, "adet = 50", coll.count() == N_CHUNKS, str(coll.count()))
        check(mid, "boyut: koleksiyon = config = modelin bildirdigi", sv.shape[1] == m["dim"] == enc.reported_dim, f"{sv.shape[1]}/{m['dim']}/{enc.reported_dim}")
        norms = np.linalg.norm(sv, axis=1)
        check(mid, "norm ~1 (|n-1|<1e-3, tum vektorler)", bool(np.all(np.abs(norms - 1) < 1e-3)), f"min={norms.min():.5f} max={norms.max():.5f}")
        check(mid, "mesafe uzayi cosine", (coll.metadata or {}).get("hnsw:space") == "cosine", str((coll.metadata or {}).get("hnsw:space")))
        check(mid, "max_seq config = okunan", enc.max_seq == m["max_seq"], f"{enc.max_seq}/{m['max_seq']}")
        # onek logu (sorgu icin)
        qvecs = enc.encode_queries([tests[q]["question"] for q in PILOT_QS])
        fq, fp = enc.first_sent["query"], enc.first_sent["passage"]
        print(f"[{mid}] ilk PASAJ: {fp[:70]!r}\n[{mid}] ilk SORGU: {fq[:70]!r}")
        check(mid, "onek: gonderilen metin onekle basliyor", fq.startswith(m["query_prefix"]) and fp.startswith(m["passage_prefix"]), "")
        if mid.startswith("e5"):
            check(mid, "e5 onek: 'query: ' / 'passage: ' ZORUNLU", fq.startswith("query: ") and fp.startswith("passage: "), "")
        # bilinen cevap testi
        probe = rng.sample(range(len(texts)), 8)
        pv = enc.encode_queries([texts[i] for i in probe])
        ok = sum(store.search(sv_ids, sv, pv[j], 1)[0][0] == ids[i] for j, i in enumerate(probe))
        check(mid, "bilinen-cevap (chunk kendi metniyle ilk sirada)", ok == len(probe), f"{ok}/{len(probe)}")
        # bilgi amacli: altin chunk sirasi
        for j, q in enumerate(PILOT_QS):
            rk = [r[0] for r in store.search(sv_ids, sv, qvecs[j], N_CHUNKS)].index(gold[q]) + 1
            rows.append((mid, f"bilgi: {q} altin chunk sirasi", "-", str(rk)))
        if m["kind"] == "api":
            rows.append((mid, "bilgi: API token (pilot)", "-", str(enc.api_tokens)))
    # --- Koleksiyon kimligi: yanlis model acilirsa HATA vermeli ---
    ms = [x for x in colls.values()]
    for (ma, ca), (mb, _) in zip(ms, ms[1:] + ms[:1]):
        try:
            store.verify(ca, mb, SHA)
            check(ma["id"], f"kimlik: {ma['id']} koleksiyonu {mb['id']} olarak acilinca HATA", False, "hata verilmedi")
        except store.CollectionMismatch:
            check(ma["id"], f"kimlik: {ma['id']} koleksiyonu {mb['id']} olarak acilinca HATA", True)
    # dogru model dogrulamasi gecmeli, hash uyusmazligi hata vermeli
    for mid, (m, c) in colls.items():
        store.verify(c, m, SHA)
        try:
            store.verify(c, m, "0" * 64); check(mid, "kimlik: yanlis chunks hash'i HATA", False)
        except store.CollectionMismatch:
            check(mid, "kimlik: yanlis chunks hash'i HATA", True)
    for r in rows:
        print(f"{r[0]:15} {r[2]:5} {r[1]}  {r[3]}")
    print("\nTUM ASSERT'LER GECTI" if not fails else "\nBASARISIZ:\n" + "\n".join(fails))
    sys.stdout.flush()
    os._exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
