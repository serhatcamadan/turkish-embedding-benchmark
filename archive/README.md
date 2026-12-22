# archive/

Results from **before** the BM25 tokenizer fix (see [emb_bench/ERRATA.md](../emb_bench/ERRATA.md), E1), kept for traceability.
`bm25_v1/` holds the old `results.csv`, `ablation_*`, `analysis.json`, `latency*` and `MANIFEST.json`. Nothing in the pipeline reads these files;
only the BM25 numbers differ from the current results (hit@5 unchanged, MRR 0.397 -> 0.423).
