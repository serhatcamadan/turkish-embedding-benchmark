"""Koleksiyon katmani: kimlik metadata'si yazar, acarken DOGRULAR (uyusmazlik = hata)."""
import numpy as np

CONFIG_KEYS = ["model_id", "model_name", "revision", "dim", "max_seq", "query_prefix", "passage_prefix", "normalize_in_code"]


class CollectionMismatch(RuntimeError):
    pass


def collection_name(m: dict, chunks_sha: str) -> str:
    rev = m["revision"][:8] if m["kind"] == "local" else "api"
    return f"emb_{m['id'].replace('-', '_')}_{rev}_{chunks_sha[:8]}"


def identity(m: dict, chunks_sha: str) -> dict:
    return {"model_id": m["id"], "model_name": m["name"], "revision": m["revision"], "dim": m["dim"],
            "max_seq": m["max_seq"], "query_prefix": m["query_prefix"] or "-", "passage_prefix": m["passage_prefix"] or "-",
            "normalize_in_code": m["normalize_in_code"], "chunks_sha256": chunks_sha, "hnsw:space": "cosine"}


def create(client, m: dict, chunks_sha: str):
    name = collection_name(m, chunks_sha)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name, metadata=identity(m, chunks_sha))


def verify(coll, m: dict, chunks_sha: str):
    """Koleksiyonun kimligi beklenen modelle/chunks hash'iyle birebir uymazsa HATA."""
    want, got = identity(m, chunks_sha), coll.metadata or {}
    bad = {k: (want[k], got.get(k)) for k in want if got.get(k) != want[k]}
    if bad:
        raise CollectionMismatch(f"{m['id']}: koleksiyon kimligi uyusmuyor: {bad}")
    return coll


def open_verified(client, m: dict, chunks_sha: str):
    return verify(client.get_collection(collection_name(m, chunks_sha)), m, chunks_sha)


def all_vectors(coll):
    r = coll.get(include=["embeddings"], limit=coll.count())
    return r["ids"], np.array(r["embeddings"], dtype=np.float32)


def search(ids, vecs, qvec, k):
    """Kesin (brute-force) cosine; vektorler normalize ise dot = cosine."""
    sims = vecs @ qvec
    top = np.argsort(-sims)[:k]
    return [(ids[i], float(sims[i])) for i in top]
