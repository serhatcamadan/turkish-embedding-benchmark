"""Faz 4: tam ingest. Her model ayri alt-surecte, SIRAYLA calisir (RAM zirvesi temiz, sure adil).
  uv run python emb_bench/faz4_ingest.py --all            # hepsi sirayla
  uv run python emb_bench/faz4_ingest.py --model e5-base  # tek model
  uv run python emb_bench/faz4_ingest.py --verify         # gecis kosulu
Kaldigi yerden devam: deterministik id (chunk_id) + upsert; mevcut id'ler atlanir.
Fisten cekili ise baslamaz (--allow-battery ile calisir ama sonuc 'BATARYA' etiketlenir)."""
import argparse, json, os, pickle, re, resource, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from config import load_models

OUT = Path(os.environ.get("EMB_OUT", HERE / "index"))   # model basina alt dizin
INGEST_BATCH = 256
manifest = json.loads((HERE / "MANIFEST.json").read_text())
SHA = manifest["chunks_jsonl_sha256"]


def on_ac() -> bool:
    return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def dir_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 2)


def load_chunks(limit=None):
    cs = [json.loads(l) for l in (HERE / "chunks.jsonl").open(encoding="utf-8")]
    return cs[:limit] if limit else cs


def run_model(mid: str, limit, allow_battery: bool):
    m = next(x for x in load_models() if x["id"] == mid)
    ac = on_ac()
    allow_battery = allow_battery or os.environ.get("ALLOW_BATTERY") == "1"
    if not ac and not allow_battery:
        sys.exit("HATA: bilgisayar fisten cekili; adil sure olcumu icin fise tak (veya --allow-battery).")
    chunks = load_chunks(limit)
    d = OUT / mid
    d.mkdir(parents=True, exist_ok=True)
    stats_p = d / "ingest_stats.json"
    st = json.loads(stats_p.read_text()) if stats_p.exists() else {"encode_s": 0.0, "wait_s": 0.0, "api_tokens": 0, "runs": 0, "peak_rss_mb": 0}
    st.update(model_id=mid, device=os.environ.get("EMB_DEVICE", "cpu") if m["kind"] == "local" else "api", power="AC" if ac else "BATARYA",
              batch_size=(int(os.environ.get("EMB_BATCH", "32")) if m["kind"] == "local" else int(os.environ.get("EMB_API_BATCH", "128"))), runs=st["runs"] + 1)

    if m["kind"] == "bm25":
        from rank_bm25 import BM25Okapi
        from bm25_tok import tok
        t0 = time.perf_counter()
        bm = BM25Okapi([tok(c["text"]) for c in chunks], k1=m["k1"], b=m["b"])
        st["encode_s"] = round(time.perf_counter() - t0, 3)
        with (d / "bm25.pkl").open("wb") as f:
            pickle.dump({"ids": [c["chunk_id"] for c in chunks], "tokens": [tok(c["text"]) for c in chunks], "k1": m["k1"], "b": m["b"], "chunks_sha256": SHA}, f)
        st.update(n_chunks=len(chunks), index_mb=dir_mb(d), load_s=0.0)
    else:
        import chromadb
        import store
        from embedders import Encoder
        t0 = time.perf_counter()
        enc = Encoder(m)
        st["load_s"] = round(time.perf_counter() - t0, 2)   # model yukleme AYRI
        client = chromadb.PersistentClient(path=str(d / "chroma"))
        name = store.collection_name(m, SHA)
        coll = store.verify(client.get_or_create_collection(name, metadata=store.identity(m, SHA)), m, SHA)  # devamda kimlik dogrulanir
        done = set(coll.get(include=[])["ids"])
        todo = [c for c in chunks if c["chunk_id"] not in done]
        print(f"[{mid}] {len(done)} hazir, {len(todo)} yapilacak ({st['power']}, {st['device']}, batch={st['batch_size']})", flush=True)
        prev_w, prev_t = 0.0, 0
        for i in range(0, len(todo), INGEST_BATCH):
            b = todo[i:i + INGEST_BATCH]
            t0 = time.perf_counter()
            vec = enc.encode_passages([c["text"] for c in b])
            st["encode_s"] = round(st["encode_s"] + time.perf_counter() - t0, 3)
            coll.upsert(ids=[c["chunk_id"] for c in b], embeddings=vec.tolist(),
                        metadatas=[{"doc_id": c["doc_id"], "page_start": c["page_start"], "page_end": c["page_end"], "token_count": c["token_count"]} for c in b])
            st["wait_s"] = round(st["wait_s"] + enc.wait_s - prev_w, 2)
            st["api_tokens"] += enc.api_tokens - prev_t
            prev_w, prev_t = enc.wait_s, enc.api_tokens
            print(f"  {min(i + INGEST_BATCH, len(todo))}/{len(todo)}", flush=True)
            stats_p.write_text(json.dumps(st, indent=2))
        st["n_chunks"] = coll.count()
        st["index_mb"] = dir_mb(d / "chroma")
        st["vektor_mb_teorik"] = round(len(chunks) * m["dim"] * 4 / 1e6, 2)
    st["peak_rss_mb"] = max(st["peak_rss_mb"], round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 0))  # macOS: bayt
    net = max(st["encode_s"] - st["wait_s"], 1e-9)
    st["chunk_per_s_net"] = round(st["n_chunks"] / net, 2)
    st["chunk_per_s_toplam"] = round(st["n_chunks"] / max(st["encode_s"], 1e-9), 2)
    if m["kind"] == "api":
        st["maliyet_usd"] = round(st["api_tokens"] / 1e6 * m["price_per_1m_tokens"], 5)
    stats_p.write_text(json.dumps(st, indent=2))
    print(f"[{mid}] BITTI", json.dumps(st), flush=True)


def verify():
    import chromadb
    import store
    chunks = load_chunks()
    want = {c["chunk_id"] for c in chunks}
    counts = {}
    for m in load_models():
        d = OUT / m["id"]
        if m["kind"] == "bm25":
            ids = set(pickle.load((d / "bm25.pkl").open("rb"))["ids"])
        else:
            coll = store.open_verified(chromadb.PersistentClient(path=str(d / "chroma")), m, SHA)
            ids = set(coll.get(include=[], limit=coll.count())["ids"])
            _, vec = store.all_vectors(coll)
            assert vec.shape == (len(want), m["dim"]), (m["id"], vec.shape)
        counts[m["id"]] = len(ids)
        assert ids == want, f"{m['id']}: chunk id kumesi esit degil"
    assert len(set(counts.values())) == 1, counts
    print("GECIS KOSULU SAGLANDI: tum koleksiyonlarda chunk sayisi esit ve id kumeleri ayni:", counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--all", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int); ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()
    if a.verify:
        verify(); sys.stdout.flush(); os._exit(0)
    if a.all:
        for m in load_models():
            r = subprocess.run([sys.executable, __file__, "--model", m["id"]] + (["--allow-battery"] if (a.allow_battery or os.environ.get("ALLOW_BATTERY") == "1") else []))
            if r.returncode:
                sys.exit(f"{m['id']} basarisiz (kod {r.returncode}); tekrar --all calistirirsan kaldigi yerden devam eder")
    else:
        run_model(a.model, a.limit, a.allow_battery)
        sys.stdout.flush(); os._exit(0)
