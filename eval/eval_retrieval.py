"""Retrieval olcum betigi.

Kullanim:
    python eval/eval_retrieval.py --collection rag_fixed_500_0 --test-set eval/retrieval_v1.jsonl --k 5

Metrik fonksiyonlari (asagidaki saf/pure fonksiyonlar) `tests/test_eval_retrieval.py`
icinde Chroma/embedding olmadan dogrudan test edilir. CLI akisi (main) bu
fonksiyonlari Chroma'dan okunan gercek verilerle besler.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

THIS_DIR = Path(__file__).parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class MissingDocIdError(ValueError):
    """Test setinde, ingest edilen koleksiyonda bulunmayan bir doc_id var."""


# ---------------------------------------------------------------------------
# Saf (pure) metrik fonksiyonlari - chroma/embedding bagimliligi yok.
# ---------------------------------------------------------------------------

def covered_pages(chunk: dict) -> set[int]:
    """Bir chunk'in page_start..page_end araligindaki tum sayfalari dondurur."""
    return set(range(chunk["page_start"], chunk["page_end"] + 1))


def gold_to_pages(gold: list[dict]) -> set[tuple[str, int]]:
    """gold = [{"doc_id": ..., "pages": [1,2]}, ...] -> {(doc_id, page), ...}"""
    pages: set[tuple[str, int]] = set()
    for g in gold:
        for p in g["pages"]:
            pages.add((g["doc_id"], p))
    return pages


def hit_at_k(retrieved: list[dict], gold_pages: set[tuple[str, int]]) -> float:
    """G icindeki en az bir sayfa ilk k sonucta varsa 1.0, yoksa 0.0."""
    for chunk in retrieved:
        for page in covered_pages(chunk):
            if (chunk["doc_id"], page) in gold_pages:
                return 1.0
    return 0.0


def recall_at_k(retrieved: list[dict], gold_pages: set[tuple[str, int]]) -> float:
    """Ilk k sonucta yakalanan benzersiz G elemani sayisi / len(G)."""
    if not gold_pages:
        return 0.0
    found: set[tuple[str, int]] = set()
    for chunk in retrieved:
        for page in covered_pages(chunk):
            key = (chunk["doc_id"], page)
            if key in gold_pages:
                found.add(key)
    return len(found) / len(gold_pages)


def dedupe_rank_sequence(retrieved: list[dict]) -> list[dict]:
    """Ranked chunk listesini, ayni (doc_id, page_start, page_end) ucluisune
    sahip tekrarlanan chunk'lari atarak benzersizlestirir; sira (ilk
    goruldugu rank) korunur. Her chunk tek bir sira (rank) slotu kaplar -
    cok sayfali bir chunk, kapsadigi sayfa sayisi kadar degil."""
    seen: set[tuple[str, int, int]] = set()
    sequence: list[dict] = []
    for chunk in retrieved:
        key = (chunk["doc_id"], chunk["page_start"], chunk["page_end"])
        if key not in seen:
            seen.add(key)
            sequence.append(chunk)
    return sequence


def mrr(retrieved: list[dict], gold_pages: set[tuple[str, int]]) -> float:
    """Ilk dogru sonucun tekillestirilmis sirasi r ise 1/r, yoksa 0.

    'Dogru' = chunk'in page_start..page_end araligindaki herhangi bir sayfa
    gold_pages icinde (bkz. covered_pages / hit kriteriyle tutarli)."""
    sequence = dedupe_rank_sequence(retrieved)
    for rank, chunk in enumerate(sequence, start=1):
        if any((chunk["doc_id"], page) in gold_pages for page in covered_pages(chunk)):
            return 1.0 / rank
    return 0.0


def validate_gold_doc_ids(test_set: list[dict], indexed_doc_ids: set[str]) -> None:
    """Test setindeki gold[*].doc_id degerleri koleksiyonda yoksa ValueError
    (MissingDocIdError) firlatir - sessizce 0 saymak yerine fail-fast."""
    missing: set[str] = set()
    for q in test_set:
        for g in q.get("gold", []):
            if g["doc_id"] not in indexed_doc_ids:
                missing.add(g["doc_id"])
    if missing:
        raise MissingDocIdError(
            f"Test setindeki su doc_id'ler koleksiyon index'inde yok: {sorted(missing)}. "
            "Ingest adimini ve test setindeki doc_id'leri kontrol edin."
        )


def evaluate_question(retrieved: list[dict], gold: list[dict]) -> dict:
    """Tek bir soru icin hit/recall/mrr + top_k token toplami hesaplar."""
    gold_pages = gold_to_pages(gold)
    top_k_tokens = sum(c["token_count"] for c in retrieved)
    return {
        "hit": hit_at_k(retrieved, gold_pages),
        "recall": recall_at_k(retrieved, gold_pages),
        "mrr": mrr(retrieved, gold_pages),
        "top_k_tokens": top_k_tokens,
    }


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def aggregate_metrics(per_question: list[dict]) -> dict:
    """per_question: her biri {"answerable", "category", "q_lang", "hit",
    "recall", "mrr", "top_k_tokens", "top1_similarity"} iceren dict listesi.

    answerable=false olan sorular hit/recall/mrr ortalamalarina KESINLIKLE
    dahil edilmez; bunlar icin ayrica top1_similarity dagilimi raporlanir.
    """
    answerable = [q for q in per_question if q["answerable"]]
    unanswerable = [q for q in per_question if not q["answerable"]]

    overall = {
        "hit@k": _mean([q["hit"] for q in answerable]),
        "recall@k": _mean([q["recall"] for q in answerable]),
        "mrr": _mean([q["mrr"] for q in answerable]),
        "avg_top_k_tokens": _mean([q["top_k_tokens"] for q in per_question]),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
    }

    def sim_stats(qs: list[dict]) -> dict:
        sims = [q["top1_similarity"] for q in qs]
        if not sims:
            return {"mean": 0.0, "min": 0.0, "max": 0.0}
        return {"mean": _mean(sims), "min": min(sims), "max": max(sims)}

    overall["top1_similarity_answerable"] = sim_stats(answerable)
    overall["top1_similarity_unanswerable"] = sim_stats(unanswerable)

    by_category: dict[str, dict] = {}
    for cat in sorted({q["category"] for q in answerable}):
        cat_qs = [q for q in answerable if q["category"] == cat]
        by_category[cat] = {
            "hit@k": _mean([q["hit"] for q in cat_qs]),
            "recall@k": _mean([q["recall"] for q in cat_qs]),
            "mrr": _mean([q["mrr"] for q in cat_qs]),
            "n": len(cat_qs),
        }
    weakest_category = min(by_category, key=lambda c: (by_category[c]["hit@k"], by_category[c]["recall@k"])) if by_category else None

    by_lang: dict[str, dict] = {}
    for lang in sorted({q["q_lang"] for q in answerable}):
        lang_qs = [q for q in answerable if q["q_lang"] == lang]
        by_lang[lang] = {
            "hit@k": _mean([q["hit"] for q in lang_qs]),
            "recall@k": _mean([q["recall"] for q in lang_qs]),
            "mrr": _mean([q["mrr"] for q in lang_qs]),
            "n": len(lang_qs),
        }

    return {
        "overall": overall,
        "by_category": by_category,
        "by_lang": by_lang,
        "weakest_category": weakest_category,
    }


# ---------------------------------------------------------------------------
# CLI akisi - Chroma'ya bagimli IO burada.
# ---------------------------------------------------------------------------

def load_test_set(path: Path) -> list[dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def collection_doc_ids(collection) -> set[str]:
    got = collection.get(include=["metadatas"])
    return {m["doc_id"] for m in got["metadatas"]}


def collection_avg_chunk_tokens(collection) -> tuple[float, int]:
    got = collection.get(include=["metadatas"])
    token_counts = [m["token_count"] for m in got["metadatas"]]
    return _mean(token_counts), len(token_counts)


def retrieve_top_k(collection_name: str, query: str, k: int) -> tuple[list[dict], float]:
    """Gercek sorgu yolunu vectorstore.py'ye delege eder.

    ONEMLI: bu fonksiyon artik embedding/query mantigini kendi icinde
    yapmiyor - `vectorstore.similarity_search_with_score` cagiriyor. Boylece
    iki farkli vectorstore uygulamasi arasinda bu dosya BIREBIR AYNI kalirken,
    her projenin KENDI vectorstore.py'si (ham chromadb vs gercek LangChain
    Chroma.similarity_search_with_score -> embed_query) gercekten farkli
    kod yollarindan calisir - yani sadece ingest degil, SORGU tarafi da
    olculmus olur.
    """
    from vectorstore import similarity_search_with_score

    return similarity_search_with_score(collection_name, query, k)


def run_eval(collection_name: str, test_set_path: Path, k: int) -> dict:
    from vectorstore import get_collection

    collection = get_collection(collection_name)
    test_set = load_test_set(test_set_path)

    indexed_doc_ids = collection_doc_ids(collection)
    validate_gold_doc_ids(test_set, indexed_doc_ids)

    avg_chunk_tokens, chunk_count = collection_avg_chunk_tokens(collection)

    per_question = []
    for q in test_set:
        retrieved, top1_similarity = retrieve_top_k(collection_name, q["question"], k)
        metrics = evaluate_question(retrieved, q.get("gold", []))
        per_question.append(
            {
                "id": q["id"],
                "answerable": q["answerable"],
                "category": q["category"],
                "q_lang": q["q_lang"],
                "top1_similarity": top1_similarity,
                **metrics,
            }
        )

    report = aggregate_metrics(per_question)
    report["collection"] = collection_name
    report["k"] = k
    report["chunk_count"] = chunk_count
    report["avg_chunk_tokens"] = avg_chunk_tokens
    report["per_question"] = per_question
    return report


def print_report(report: dict) -> None:
    o = report["overall"]
    print(f"Koleksiyon: {report['collection']} (k={report['k']})")
    print(f"chunk_count: {report['chunk_count']}  avg_chunk_tokens: {report['avg_chunk_tokens']:.1f}")
    print(f"hit@{report['k']}: {o['hit@k']:.3f}  recall@{report['k']}: {o['recall@k']:.3f}  MRR: {o['mrr']:.3f}")
    print(f"avg_top_k_tokens: {o['avg_top_k_tokens']:.1f}")
    print(f"n_answerable={o['n_answerable']}  n_unanswerable={o['n_unanswerable']}")
    print(
        "top1_similarity (answerable):   "
        f"mean={o['top1_similarity_answerable']['mean']:.3f} "
        f"min={o['top1_similarity_answerable']['min']:.3f} "
        f"max={o['top1_similarity_answerable']['max']:.3f}"
    )
    print(
        "top1_similarity (unanswerable): "
        f"mean={o['top1_similarity_unanswerable']['mean']:.3f} "
        f"min={o['top1_similarity_unanswerable']['min']:.3f} "
        f"max={o['top1_similarity_unanswerable']['max']:.3f}"
    )
    print("\nKategori kirilimi:")
    for cat, m in report["by_category"].items():
        marker = "  <- EN ZAYIF" if cat == report["weakest_category"] else ""
        print(f"  {cat:14s} hit@k={m['hit@k']:.3f} recall@k={m['recall@k']:.3f} mrr={m['mrr']:.3f} n={m['n']}{marker}")
    print("\nDil kirilimi:")
    for lang, m in report["by_lang"].items():
        print(f"  {lang:6s} hit@k={m['hit@k']:.3f} recall@k={m['recall@k']:.3f} mrr={m['mrr']:.3f} n={m['n']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Retrieval olcum betigi")
    p.add_argument("--collection", required=True)
    p.add_argument("--test-set", type=Path, default=THIS_DIR / "retrieval_v1.jsonl")
    p.add_argument("--k", type=int, default=5)
    p.add_argument(
        "--json",
        action="store_true",
        help="Insan-okunur rapor yerine, per_question dahil tam raporu JSON olarak stdout'a yaz (karsilastirma araclari icin).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_eval(args.collection, args.test_set, args.k)
    except MissingDocIdError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
