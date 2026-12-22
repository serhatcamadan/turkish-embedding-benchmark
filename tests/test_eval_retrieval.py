import pytest

from eval.eval_retrieval import (
    MissingDocIdError,
    aggregate_metrics,
    dedupe_rank_sequence,
    evaluate_question,
    gold_to_pages,
    hit_at_k,
    mrr,
    recall_at_k,
    validate_gold_doc_ids,
)


def chunk(doc_id="doc1", page_start=1, page_end=None, token_count=100):
    return {
        "doc_id": doc_id,
        "page_start": page_start,
        "page_end": page_end if page_end is not None else page_start,
        "token_count": token_count,
    }


# 1. Ilk 5 sonucun hicbiri dogru degil -> hit=0, recall=0, MRR=0.
def test_no_correct_result_in_top_k():
    retrieved = [chunk(page_start=p) for p in [10, 11, 12, 13, 14]]
    gold_pages = gold_to_pages([{"doc_id": "doc1", "pages": [1]}])

    assert hit_at_k(retrieved, gold_pages) == 0.0
    assert recall_at_k(retrieved, gold_pages) == 0.0
    assert mrr(retrieved, gold_pages) == 0.0


# 2. Ayni sayfadan 3 chunk, dogru sayfa 4. chunk'ta -> dedupe sonrasi dogru
#    sayfanin tekillestirilmis sirasi 2 olmali (3 tekrar -> 1 benzersiz giris).
def test_duplicate_pages_deduped_before_ranking():
    retrieved = [
        chunk(page_start=5),
        chunk(page_start=5),
        chunk(page_start=5),
        chunk(page_start=9),  # dogru sayfa
    ]
    gold_pages = gold_to_pages([{"doc_id": "doc1", "pages": [9]}])

    sequence = dedupe_rank_sequence(retrieved)
    assert [c["page_start"] for c in sequence] == [5, 9]
    assert mrr(retrieved, gold_pages) == pytest.approx(1 / 2)


# 3. Beklenen sayfasi 2 olan bir soruda yalnizca 1'i bulunuyor
#    -> recall@5=0.5, hit@5=1.0.
def test_partial_recall_when_only_one_of_two_gold_pages_found():
    retrieved = [chunk(page_start=3), chunk(page_start=20)]
    gold_pages = gold_to_pages([{"doc_id": "doc1", "pages": [3, 7]}])

    assert hit_at_k(retrieved, gold_pages) == 1.0
    assert recall_at_k(retrieved, gold_pages) == pytest.approx(0.5)


# 4. answerable:false olan bir soru genel hit@5/recall@5/MRR ortalamasina girmiyor.
def test_unanswerable_questions_excluded_from_overall_averages():
    per_question = [
        {
            "answerable": True,
            "category": "simple",
            "q_lang": "tr",
            "hit": 1.0,
            "recall": 1.0,
            "mrr": 1.0,
            "top_k_tokens": 500,
            "top1_similarity": 0.9,
        },
        {
            "answerable": False,
            "category": "unanswerable",
            "q_lang": "tr",
            "hit": 0.0,
            "recall": 0.0,
            "mrr": 0.0,
            "top_k_tokens": 500,
            "top1_similarity": 0.2,
        },
    ]

    report = aggregate_metrics(per_question)

    assert report["overall"]["hit@k"] == 1.0
    assert report["overall"]["recall@k"] == 1.0
    assert report["overall"]["mrr"] == 1.0
    assert report["overall"]["n_answerable"] == 1
    assert report["overall"]["n_unanswerable"] == 1
    # unanswerable kategorisi hic bir by_category girdisine girmemeli
    assert "unanswerable" not in report["by_category"]
    assert report["overall"]["top1_similarity_unanswerable"]["mean"] == pytest.approx(0.2)


# 5. Test setinde index'te olmayan bir doc_id var -> ValueError firlatir,
#    sessizce 0 donmuyor.
def test_missing_doc_id_raises_instead_of_silently_scoring_zero():
    test_set = [
        {"id": "q1", "gold": [{"doc_id": "doc_not_indexed", "pages": [1]}]},
    ]
    indexed_doc_ids = {"doc1", "doc2"}

    with pytest.raises((ValueError, MissingDocIdError)):
        validate_gold_doc_ids(test_set, indexed_doc_ids)


# 6. Sayfa araligina yayilan chunk (page_start=4, page_end=5) ve beklenen
#    sayfa 5 -> isabet sayiliyor.
def test_multi_page_chunk_matches_gold_page_within_range():
    retrieved = [chunk(page_start=4, page_end=5)]
    gold_pages = gold_to_pages([{"doc_id": "doc1", "pages": [5]}])

    assert hit_at_k(retrieved, gold_pages) == 1.0
    assert recall_at_k(retrieved, gold_pages) == 1.0
    assert mrr(retrieved, gold_pages) == 1.0


def test_evaluate_question_combines_hit_recall_mrr_and_tokens():
    retrieved = [chunk(page_start=1, token_count=50), chunk(page_start=9, token_count=70)]
    gold = [{"doc_id": "doc1", "pages": [1]}]

    result = evaluate_question(retrieved, gold)

    assert result["hit"] == 1.0
    assert result["recall"] == 1.0
    assert result["mrr"] == 1.0
    assert result["top_k_tokens"] == 120
