# Turkish/English embedding benchmark on a small RAG corpus

> Turkish version: [README.tr.md](README.tr.md)
> Blog post (Turkish): [25 soruyla dört embedding modelini yarıştırdım — birinci çıkmadı](https://medium.com/@serhatcamadan/25-soruyla-d%C3%B6rt-embedding-modelini-yar%C4%B1%C5%9Ft%C4%B1rd%C4%B1m-birinci-%C3%A7%C4%B1kmad%C4%B1-4d7d7c55f345)

**Question.** Which embedding model should a small Turkish/English RAG system use, and can a tiny, honest test set tell the candidates apart?

**TL;DR**
- On a 25-question test (16 Turkish, 9 English) over 12 public documents, the *paraphrase* model `paraphrase-multilingual-MiniLM-L12-v2` is **clearly behind** `multilingual-e5-base`, `bge-m3` and OpenAI `text-embedding-3-small` (+6 to +8.5 questions in recall@5, paired bootstrap), mostly on Turkish questions.
- Among e5-base, bge-m3, OpenAI **and BM25** (no embeddings) **no difference could be found**: all gaps are within 1-3 questions of noise (one question = 4 points overall). "No difference found" is a result of this study; it does not prove the models are equal.
- Following a decision rule written *before* seeing results: **`multilingual-e5-base`** (OpenAI is rejected on p95 latency, 610 ms vs a pre-set 500 ms limit; e5 and bge-m3 are tied, the tie-break picks the lower latency, and the practical advantage is RAM, 2.1 GB vs 3.4 GB). `bge-m3` is the close alternative.
- This is a small-n, single-domain, single-chunking study. Read the [limitations](#limitations).

## Setup
- **Corpus:** 12 public PDFs (Turkish personal-data-protection law (KVKK) and 3 KVKK Authority publications, the Central Bank of Turkey Inflation Report 2026-IV, 7 English ML papers), extracted with `pypdf`, 2867 chunks (fixed 500 characters, no overlap). The PDFs and chunk text are **not** distributed (copyright); see [sources.yaml](sources.yaml) and [Reproduce](#reproduce).
- **Questions:** 25 answerable questions (16 TR / 9 EN; 11 are cross-lingual) in [eval/retrieval_v1.jsonl](eval/retrieval_v1.jsonl) (+5 unanswerable questions used only for the score-threshold analysis). Gold label = (document, page). Questions were written from the document text without looking at retrieval output.
- **Search:** exact (brute-force) cosine, k=5, no HNSW; every model embeds its own queries (model-required prefixes are used, e.g. e5 `query: ` / `passage: `).
- **Hardware:** MacBook Air M4, 16 GB, plugged in; local models on CPU, batch 32. Versions and hashes: [emb_bench/MANIFEST.json](emb_bench/MANIFEST.json) (chunks.jsonl sha256 `7df8c4f6ab871fbf...`).
- **Decision rule, written before the results:** [emb_bench/DECISION_RULE.md](emb_bench/DECISION_RULE.md) (hash recorded in the manifest). "Real difference" = at least 3 questions in recall@5 **and** the 95% interval of a paired bootstrap (10,000 resamples, seed 17) excludes 0. Ties are broken by p95 latency, then cost, then local model, then smaller vectors. Latency limit: p95 <= 100 ms local / <= 500 ms API.

## Results
Cells show n. One question moves hit@5 by 4 points overall, 6.25 (TR), 11.1 (EN).

| Model | hit@5 all (n=25) | hit@5 TR (n=16) | hit@5 EN (n=9) | MRR all | MRR TR | MRR EN |
|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | 0.36 (9/25) | 0.25 (4/16) | 0.56 (5/9) | 0.220 | 0.156 | 0.333 |
| multilingual-e5-base | 0.60 (15/25) | 0.62 (10/16) | 0.56 (5/9) | 0.359 | 0.332 | 0.407 |
| bge-m3 (dense only) | 0.72 (18/25) | 0.75 (12/16) | 0.67 (6/9) | 0.508 | 0.542 | 0.448 |
| text-embedding-3-small (API) | 0.60 (15/25) | 0.44 (7/16) | 0.89 (8/9) | 0.383 | 0.224 | 0.667 |
| BM25 (no embeddings, reference) | 0.56 (14/25) | 0.56 (9/16) | 0.56 (5/9) | 0.423 | 0.380 | 0.500 |

recall@5 equals hit@5 everywhere except bge-m3 on q10 (0.5, a two-page gold label). That is why differences in the text are quoted in recall@5 (the decision rule's primary metric; e.g. +8.5 vs MiniLM, +2.5 vs e5) while the table cells count hits (18, 15, 9; differences +9 and +3).

| Model | Dim | max_seq | License | Query latency p50 / p95 (ms, n=500) | Truncated chunks (n=2867) | Ingest time | Peak RAM | Index | Cost (2867 chunks) |
|---|---|---|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | 384 | 128 | Apache-2.0 | 5.4 / 6.8 | 41.1% chunks / 8.1% tokens | 18.8 s | 1210 MB | 7.0 MB | 0 |
| multilingual-e5-base | 768 | 512 | MIT | 15.3 / 19.5 | 0.0% chunks / 0.0% tokens | 75.5 s | 2068 MB | 12.2 MB | 0 |
| bge-m3 (dense only) | 1024 | 8192 | MIT | 47.1 / 62.4 | 0.0% chunks / 0.0% tokens | 244.3 s | 3435 MB | 14.8 MB | 0 |
| text-embedding-3-small (API) | 1536 | 8191 | OpenAI API terms | 338.3 / 610.4 | 0.0% chunks / 0.0% tokens | 18.7 s | 225 MB | 22.7 MB | $0.0098 |
| BM25 (no embeddings, reference) | - | - | Apache-2.0 (rank-bm25) | 2.5 / 4.6 | - | 0.1 s | 96 MB | 2.0 MB | 0 |

Latency = embedding + search (search: < 0.5 ms for local models, 1.2-1.5 ms OpenAI, 2-5 ms BM25; OpenAI includes the network). 5 warm-up calls excluded, 25 questions x 20 repetitions, single run. BM25 latency was re-measured on battery after the tokenizer fix; other rows were plugged in.

### Paired comparison (recall@5, 25 questions)
| A -> B | delta recall@5 (questions) | B wins / loses / ties | 95% CI (mean) | Real? |
|---|---|---|---|---|
| minilm-l12 -> e5-base | +6.0 | 6 / 0 / 19 | [0.080, 0.400] | **YES** |
| minilm-l12 -> bge-m3 | +8.5 | 9 / 1 / 15 | [0.140, 0.560] | **YES** |
| minilm-l12 -> openai-3-small | +6.0 | 7 / 1 / 17 | [0.040, 0.440] | **YES** |
| minilm-l12 -> bm25 | +5.0 | 6 / 1 / 18 | [0.000, 0.400] | no (noise) |
| e5-base -> bge-m3 | +2.5 | 3 / 1 / 21 | [-0.020, 0.240] | no (noise) |
| e5-base -> openai-3-small | +0.0 | 4 / 4 / 17 | [-0.240, 0.240] | no (noise) |
| e5-base -> bm25 | -1.0 | 2 / 3 / 20 | [-0.200, 0.120] | no (noise) |
| bge-m3 -> openai-3-small | -2.5 | 3 / 5 / 17 | [-0.320, 0.100] | no (noise) |
| bge-m3 -> bm25 | -3.5 | 3 / 6 / 16 | [-0.360, 0.080] | no (noise) |
| openai-3-small -> bm25 | -1.0 | 4 / 5 / 16 | [-0.280, 0.200] | no (noise) |

10 pairs were tested without multiple-comparison correction; the 3 "real" pairs all involve MiniLM.

### Ablations (one variable at a time, same 25 questions, same rule)
| Model | Condition | hit@5 (n=25) | MRR | delta recall (questions) | 95% CI (mean) | Significant? |
|---|---|---|---|---|---|---|
| e5-base | CONTROL: prefixes on (`query: ` / `passage: `) | 0.60 (15/25) | 0.359 | - | - | - |
| e5-base | **no prefix on either side** (query and passage) | 0.60 (15/25) | 0.377 | +0.0 | [-0.12, 0.12] | no |
| e5-base | no prefix on the query only (passages prefixed) | 0.52 (13/25) | 0.357 | -2.0 | [-0.20, 0.00] | no |
| bge-m3 | CONTROL: max_seq 8192 | 0.72 (18/25) | 0.508 | - | - | - |
| bge-m3 | max_seq = 128 (same chunks) | 0.72 (18/25) | 0.471 | +0.0 | [0.00, 0.00] | no |
| MiniLM | CONTROL: 500-char chunks (41% truncated) | 0.36 (9/25) | 0.220 | - | - | - |
| MiniLM | 250-char chunks (0.28% truncated) | 0.40 (10/25) | 0.227 | +0.5 | [-0.06, 0.12] | no |
| e5-base | 250-char chunks (control for the effect of shortening alone) | 0.52 (13/25) | 0.368 | -2.0 | [-0.28, 0.12] | no |
| BM25 | 250-char chunks (control) | 0.52 (13/25) | 0.329 | -1.0 | [-0.12, 0.00] | no |

No ablation passed the decision rule.

## Findings
1. **MiniLM's gap is real** and concentrated in Turkish questions (TR hit@5 0.25 (4/16)).
2. **Truncation does not explain it.** 41% of chunks exceed MiniLM's 128-token limit, but only 1 of 25 answers lies in a truncated region. Restricting bge-m3 to 128 tokens changed hit/recall for **0/25** questions (top-5 lists differ for 16/25; MRR 0.508 -> 0.471, driven by two numeric-table questions).
3. **The other four cannot be ranked.** bge-m3 is numerically ahead (hit@5 0.72) and best on cross-lingual questions (table below) and on separating unanswerable questions (AUC 0.94 vs 0.65 for e5; only 5 unanswerable questions, very uncertain), but its lead over e5 is +2.5 questions in recall@5 (below the 3-question threshold) and +3 in hit@5 (18 vs 15), where the first condition is met but the 95% interval [0.000, 0.280] has its lower bound exactly at 0 - a borderline case that the rule does not count as real. On the secondary metric MRR, bge-m3 beats e5 (+0.149, 95% CI [0.025, 0.290]); MRR is not the primary metric and was not corrected for multiple comparisons, so this is a hint, not a tie-breaker.
4. **OpenAI** is best on English questions (8/9) but weak on Turkish (7/16), and its p95 latency (610 ms) exceeds the pre-set API limit.
5. **BM25 is competitive** (hit@5 0.56) on a corpus full of article numbers and legal terms.
6. **e5 prefixes:** dropping them on *both* sides changed nothing; forgetting only the *query* prefix cost 2 questions (0.60 -> 0.52; below the evidence threshold but directionally consistent).
7. **Cross-lingual questions are the main failure mode** (hits):

| Model | cross-lingual questions (query language != document language) | same-language questions |
|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | 2/11 | 7/14 |
| multilingual-e5-base | 4/11 | 11/14 |
| bge-m3 (dense only) | 7/11 | 11/14 |
| text-embedding-3-small (API) | 6/11 | 9/14 |
| BM25 (no embeddings, reference) | 3/11 | 11/14 |

8. **Our own labels are imperfect.** For q17/q19 the same statute text also appears in a second KVKK document, so a correct answer from that document counts as a miss. Adding it as an alternative gold raises e5/bge-m3/OpenAI by 1-2 questions (e5 0.60 -> 0.68, bge-m3 0.72 -> 0.80) and does not change the ranking. This is reported as a post-hoc sensitivity analysis only; primary numbers use the original labels. v2 labels will add an "acceptable alternative source" field.

## Decision (pre-registered flow)
1. Is the gap to the baseline above the noise limit? **Yes** for e5-base, bge-m3, OpenAI (not BM25).
2. Latency / RAM / data permission? **OpenAI rejected** (p95 610 ms > 500 ms). e5-base and bge-m3 pass (local, p95 < 100 ms, public data).
3. e5-base vs bge-m3 is noise (recall@5 +2.5 questions < 3; hit@5 +3 but the interval's lower bound is exactly 0, a borderline case), so the written tie-break applies: lower p95 latency -> **`intfloat/multilingual-e5-base`** (19.5 ms vs 62.4 ms).

The rule broke the tie by latency; the practical advantage is RAM (2.1 GB vs 3.4 GB peak), relevant for a small VPS. Use prefixes consistently. `bge-m3` is a reasonable *deliberate deviation* if cross-lingual quality or hybrid sparse+dense retrieval matters more.

## Checks and errata
- **BM25 tokenizer bug (fixed):** Python's `"İ".lower()` yields `i` + a combining dot, which `\w` treats as a word boundary, so `İlgili` became `i` + `lgili` (610/2867 chunks affected). After the fix hit@5 is unchanged (0.56); MRR 0.397 -> 0.423. The fix was made after seeing results, with no parameter tuning; old results are kept in [archive/bm25_v1/](archive/bm25_v1). See [emb_bench/ERRATA.md](emb_bench/ERRATA.md).
- **Exact vs Chroma HNSW (e5-base):** hit/recall/MRR identical; top-5 lists identical for 24/25 questions; on 1 question HNSW returned only 1 of the exact top-5, and this varied between runs (4 of 5 runs). Exact search is used for all results. ([emb_bench/hnsw_check.json](emb_bench/hnsw_check.json))
- **Reproduction check:** `run_all.sh` was rerun from scratch twice (clean index directories, the second time from a clean copy of this repository with freshly downloaded sources). All local-model and BM25 results, truncation, ablation and analysis outputs were identical. **OpenAI rows are not bit-reproducible:** the API returns vectors that differ in the 4th decimal between calls, which can flip near-ties in the ranking (e.g. q16: chunk scores 0.6588 / 0.6586 / 0.6586; first-correct-rank 3 -> 4). In the second rerun this moved OpenAI MRR from 0.383 to 0.380 (hit@5 / recall@5 unchanged). Treat OpenAI MRR as +/-0.005.
- **TR-MTEB consistency was not checked.** Do not read this study as agreeing or disagreeing with TR-MTEB.

## Limitations
- **Small n:** 25 questions (16 TR / 9 EN); intervals are wide. The set can resolve roughly 6-question (about 24 point) differences; a 2.5-question gap (e5 vs bge-m3) or even 5 questions (MiniLM vs BM25) is not resolved.
- **One domain, one corpus** (law + central bank report + ML papers); not a general Turkish embedding benchmark.
- **One chunking strategy** (fixed 500 characters, cut mid-word, noisy PDF tables). Whether structure/heading-aware chunking changes the ranking was **not tested**.
- **Labels** are page-level and single-document; error labelling is heuristic (3 questions read by hand). q17/q19 labels will be fixed in v2.
- **Latency/throughput:** one machine, one run; OpenAI latency depends on the network. Only 5 unanswerable questions, so score thresholds are indicative.
- No multiple-comparison correction across 10 pairs.

## Reproduce
```bash
uv sync
cp .env.example .env                                  # add OPENAI_API_KEY (only needed for the OpenAI row)
uv run python scripts/download_sources.py             # downloads + verifies 11/12 PDFs; 1 must be placed in data/ by hand
bash emb_bench/run_all.sh                             # ~20 min, ~$0.01; ALLOW_BATTERY=1 if unplugged, SKIP_LATENCY=1 to skip latency
```
- OpenAI results are reproducible only up to the API's non-determinism (see "Reproduction check").
- **One document is manual:** `kvkk_mobil_iletisim_rehberi.pdf` (no stable official URL could be verified; it is a distractor document, but part of the corpus). Its sha256 is in `sources.yaml`. The Turkish law text (`kvkk_kanun_6698.pdf`) is downloaded from [mevzuat.gov.tr](https://www.mevzuat.gov.tr/MevzuatMetin/1.5.6698.pdf) and matched the reference file byte for byte; since that site serves the *current* consolidated text, the checksum will stop matching if the law is amended again. Gold labels are page numbers, so the files must match; `run_all.sh` stops at a chunk-hash check otherwise.
- `emb_bench/*.md` (FAZ*.md, DECISION_RULE.md, ...) are the working logs of this study, written in Turkish; they mention an earlier harness and course "days" from the author's own repository, which is not part of this repo.
- Regenerate this README: `uv run python emb_bench/make_readme.py` (Turkish: `make_report.py`).

## Repository layout
- `emb_bench/` - code (`faz0_build.py` ... `faz9_hnsw_check.py`), `models.toml` (all model differences live in config), results (`results.csv`, `latency.json`, `ablation_results.csv`, `analysis.json`), `MANIFEST.json`, `DECISION_RULE.md`
- `eval/` - test set and the metric functions (`hit@k`, `recall@k`, MRR); `tests/` - unit tests for the metrics
- `chunkers.py`, `pdf_reader.py` - chunking and PDF text extraction; `scripts/download_sources.py`, `sources.yaml` - corpus acquisition

## License and data
Code, questions and labels: MIT ([LICENSE](LICENSE)). The source documents keep their publishers' copyright and are not redistributed. Models: MiniLM Apache-2.0, multilingual-e5-base MIT, bge-m3 MIT (per their Hugging Face cards); OpenAI `text-embedding-3-small` is a commercial API (only public documents were sent; no personal data). `emb_bench/answer_anchors.json` contains 25 short verbatim excerpts used for the truncation analysis.
