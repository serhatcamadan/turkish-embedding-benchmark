"""Chroma HNSW vs tam (brute-force) arama: secilen model (e5-base) icin. Ayni sorgu vektorleri, ayni koleksiyon.
  uv run python emb_bench/faz9_hnsw_check.py   -> hnsw_check.json"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import chromadb
import faz5_eval as F
import store
from config import INDEX_DIR
from embedders import Encoder
from eval.eval_retrieval import evaluate_question

K = 5
MID = os.environ.get("HNSW_MODEL", "e5-base")
m = next(x for x in __import__("config").load_models() if x["id"] == MID)
coll = store.open_verified(chromadb.PersistentClient(path=str(INDEX_DIR / MID / "chroma")), m, F.SHA)
ids, vecs = store.all_vectors(coll)
enc = Encoder(m, device="cpu")
cfg = str(getattr(coll, "configuration", None))
rows, same_list, same_set = [], 0, 0
overlaps = []
ex_ev, hn_ev = [], []
for t in F.questions:
    qv = enc.encode_queries([t["question"]])[0]
    sims = vecs @ qv
    ex = [ids[i] for i in np.argsort(-sims, kind="stable")[:K]]
    res = coll.query(query_embeddings=[qv.tolist()], n_results=K, include=["distances"])
    hn = res["ids"][0]
    exs = {ids[i]: float(sims[i]) for i in range(len(ids))}
    dist_gap = max(abs((1 - d) - exs[c]) for c, d in zip(hn, res["distances"][0]))
    same_list += ex == hn; same_set += set(ex) == set(hn); overlaps.append(len(set(ex) & set(hn)) / K)
    ex_ev.append(evaluate_question([F.CH[c] for c in ex], t["gold"])); hn_ev.append(evaluate_question([F.CH[c] for c in hn], t["gold"]))
    rows.append({"question_id": t["id"], "ayni_liste": ex == hn, "ayni_kume": set(ex) == set(hn), "ortusme@5": len(set(ex) & set(hn)),
                 "exact": ex, "hnsw": hn, "max_skor_farki": round(dist_gap, 6), "hit_exact": int(ex_ev[-1]["hit"]), "hit_hnsw": int(hn_ev[-1]["hit"])})
mean = lambda ev, k: round(float(np.mean([e[k] for e in ev])), 4)
out = {"model": MID, "n_soru": len(rows), "chunk_sayisi": len(ids), "k": K, "chroma_config": cfg,
       "ayni_top5_liste_sirasiyla": same_list, "ayni_top5_kume": same_set, "ort_ortusme@5": round(float(np.mean(overlaps)), 4),
       "exact": {"hit@5": mean(ex_ev, "hit"), "recall@5": mean(ex_ev, "recall"), "mrr": mean(ex_ev, "mrr")},
       "hnsw": {"hit@5": mean(hn_ev, "hit"), "recall@5": mean(hn_ev, "recall"), "mrr": mean(hn_ev, "mrr")},
       "farkli_sorular": [r for r in rows if not r["ayni_liste"]], "maks_skor_farki": max(r["max_skor_farki"] for r in rows)}
(HERE / "hnsw_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "farkli_sorular"}, indent=1, ensure_ascii=False))
print("farkli soru:", [(r["question_id"], r["ortusme@5"]) for r in out["farkli_sorular"]])
sys.stdout.flush(); os._exit(0)
