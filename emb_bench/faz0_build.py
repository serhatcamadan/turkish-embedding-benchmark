"""Faz 0: chunks.jsonl uretir, hash'leri ve ortami kaydeder, etiketleri denetler.
Calistirma: uv run python emb_bench/faz0_build.py (repo kokunden)."""
import hashlib, json, platform, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from chunkers import chunk_fixed
from pdf_reader import read_pdf_pages, doc_id_for_path

SIZE = 500
TEST_SET = ROOT / "eval" / "retrieval_v1.jsonl"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    rows = []
    for pdf in sorted((ROOT / "data").glob("*.pdf")):
        doc_id = doc_id_for_path(pdf)
        for i, c in enumerate(chunk_fixed(read_pdf_pages(pdf), doc_id, SIZE)):
            rows.append({"chunk_id": f"{doc_id}#{i:04d}", "doc_id": doc_id,
                         "page_start": c.page_start, "page_end": c.page_end,
                         "token_count": c.token_count, "text": c.text})
    out = HERE / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    # EK1: etiket erisilebilirligi (altin sayfayi kapsayan chunk var mi?)
    tests = [json.loads(l) for l in TEST_SET.open(encoding="utf-8")]
    unreachable = []
    for t in tests:
        if not t["answerable"]:
            continue
        for g in t["gold"]:
            ok = any(r["doc_id"] == g["doc_id"] and any(r["page_start"] <= p <= r["page_end"] for p in g["pages"]) for r in rows)
            if not ok:
                unreachable.append(t["id"])
    answerable = [t for t in tests if t["answerable"]]
    langs = {l: sum(t["q_lang"] == l for t in answerable) for l in ("tr", "en")}

    def ver(pkg):
        from importlib.metadata import version
        return version(pkg)

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "ram_bytes": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout),
        "device_plan": "mps (Apple GPU) varsa, aksi halde cpu; gecikme cpu ve mps ayri raporlanir",
        "libs": {p: ver(p) for p in ["sentence-transformers", "torch", "transformers", "chromadb", "tiktoken", "pypdf", "numpy"]},
    }
    manifest = {
        "chunks_jsonl_sha256": sha256(out), "chunk_count": len(rows), "chunk_size_chars": SIZE,
        "chunker": "chunk_fixed (overlap=0)", "k": 5,
        "test_set_sha256": sha256(TEST_SET), "n_answerable": len(answerable), "answerable_by_lang": langs,
        "unreachable_gold_questions": sorted(set(unreachable)),
        "pdf_sha256": {p.name: sha256(p) for p in sorted((ROOT / "data").glob("*.pdf"))},
        "env": env,
    }
    old = HERE / "MANIFEST.json"
    if old.exists():
        prev = json.loads(old.read_text(encoding="utf-8"))
        assert prev["chunks_jsonl_sha256"] == manifest["chunks_jsonl_sha256"], "chunks.jsonl hash'i degisti!"
        for k in ("decision_rule_sha256", "decision_rule_written_utc", "model_revisions"):
            if k in prev:
                manifest[k] = prev[k]
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["chunks_jsonl_sha256", "chunk_count", "answerable_by_lang", "unreachable_gold_questions"]}, indent=2))


if __name__ == "__main__":
    main()
