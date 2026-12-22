"""Faz 2: kirpma olcumu. Index'leme yok; sadece tokenizer. Calistirma: repo kokunden
`uv run python emb_bench/faz2_truncation.py`. Cikti: truncation_results.json"""
import json, os, re, statistics, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from config import load_models

chunks = [json.loads(l) for l in (HERE / "chunks.jsonl").open(encoding="utf-8")]
tests = {t["id"]: t for t in map(json.loads, (HERE.parent / "eval" / "retrieval_v1.jsonl").open(encoding="utf-8"))}
anchors = {k: v for k, v in json.load((HERE / "answer_anchors.json").open(encoding="utf-8")).items() if not k.startswith("_")}


def strip_ws(s):
    idx, out = [], []
    for i, ch in enumerate(s):
        if not ch.isspace():
            out.append(ch); idx.append(i)
    return "".join(out), idx


def locate(anchor, doc_chunks, gold_pages):
    """Cipanin (chunk_pozisyonu, orijinal_char_baslangic, bitis) parcalarini dondurur.
    Tek chunk icinde ya da iki ardisik chunk'a tasarak bulunur (bosluk-duyarsiz)."""
    a, _ = strip_ws(anchor)
    cands = []
    for i, c in enumerate(doc_chunks):
        s, idx = strip_ws(c["text"])
        p = s.find(a)
        if p >= 0:
            cands.append([(i, idx[p], idx[p + len(a) - 1] + 1)])
        if i + 1 < len(doc_chunks):
            s2, idx2 = strip_ws(doc_chunks[i + 1]["text"])
            j = (s + s2).find(a)
            if j >= 0 and j < len(s) and j + len(a) > len(s):
                k = j + len(a) - len(s)
                cands.append([(i, idx[j], len(c["text"])), (i + 1, 0, idx2[k - 1] + 1)])
    ok = [p for p in cands if any(gold_pages & set(range(doc_chunks[x[0]]["page_start"], doc_chunks[x[0]]["page_end"] + 1)) for x in p)]
    if not ok:
        raise ValueError(f"cipa gold sayfada bulunamadi: {anchor[:50]}")
    return ok[0]


def make_counter(m):
    if m["kind"] == "api":
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        def count(text):
            toks = enc.encode(text)
            return len(toks)
        def end_tok(text, end_char):
            return len(enc.encode(text[:end_char])) - 1  # son token indeksi
        return count, end_tok, m["max_seq"], {"tokenizer": "tiktoken cl100k_base", "limit_kaynagi": "config (API dokumani)"}
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(m["name"], revision=m["revision"], device="cpu")
    tk = st.tokenizer
    limit = st.max_seq_length
    def count(text):
        return len(tk(m["passage_prefix"] + text, truncation=False, add_special_tokens=True)["input_ids"])
    def end_tok(text, end_char):
        full = m["passage_prefix"] + text
        enc = tk(full, truncation=False, add_special_tokens=True, return_offsets_mapping=True)
        e = end_char + len(m["passage_prefix"])
        last = 0
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            if b > 0 and a < e:
                last = i
        return last
    return count, end_tok, limit, {"tokenizer": type(tk).__name__, "tokenizer_model_max_length": tk.model_max_length, "limit_kaynagi": "SentenceTransformer.max_seq_length"}


def main():
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    results = {}
    for m in load_models():
        if m["kind"] == "bm25":
            continue
        count, end_tok, limit, meta = make_counter(m)
        if limit != m["max_seq"]:
            print(f"UYARI {m['id']}: config max_seq={m['max_seq']} ama okunan={limit}")
        ns = [count(c["text"]) for c in chunks]
        trunc = [n for n in ns if n > limit]
        lost = sum(n - limit for n in trunc)
        # cevap gorunurlugu: son icerik tokeni (max_seq-1) [SEP]/</s> icin ayrilir -> indeks <= limit-2 gorunur
        vis_limit = limit - 1 if m["kind"] == "local" else limit
        per_q, straddle = {}, 0
        for qid, alist in anchors.items():
            t = tests[qid]
            gp = set(t["gold"][0]["pages"])
            doc = by_doc[t["gold"][0]["doc_id"]]
            vis = []
            for a in alist:
                parts = locate(a, doc, gp)
                if len(parts) > 1:
                    straddle += 1
                ok = all(end_tok(doc[i]["text"], e) < vis_limit for i, s, e in parts)
                vis.append(ok)
            per_q[qid] = {"any": any(vis), "all": all(vis), "n_anchor": len(vis)}
        results[m["id"]] = {
            **meta, "max_seq": limit, "n_chunks": len(ns),
            "token_mean": round(statistics.mean(ns), 1), "token_median": statistics.median(ns),
            "token_p95": sorted(ns)[int(0.95 * len(ns))], "token_max": max(ns),
            "kirpilan_chunk_adet": len(trunc), "kirpilan_chunk_pct": round(100 * len(trunc) / len(ns), 2),
            "kaybolan_token_pct": round(100 * lost / sum(ns), 2),
            "ort_kayip_token_kirpilan_chunkta": round(lost / len(trunc), 1) if trunc else 0,
            "cevap_gorunur_any": sum(v["any"] for v in per_q.values()),
            "cevap_gorunur_all": sum(v["all"] for v in per_q.values()),
            "n_soru": len(per_q), "chunk_sinirina_tasan_cipa": straddle, "per_question": per_q,
        }
        print(m["id"], {k: v for k, v in results[m["id"]].items() if k != "per_question"}, flush=True)
    (HERE / "truncation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
