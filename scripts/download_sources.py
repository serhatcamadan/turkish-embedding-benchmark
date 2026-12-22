"""Download and verify the source PDFs listed in sources.yaml into data/.

  uv run python scripts/download_sources.py              # download what is missing, verify everything
  uv run python scripts/download_sources.py --verify-only

Verification: sha256 of the file bytes; if that differs, sha256 of the normalized per-page text
(pdf_reader.read_pdf_pages joined with "\\n\\f\\n"). Page numbering is what the gold labels depend on, so a text
match is accepted (with a note), anything else is rejected. Entries with `url: null` must be placed in data/ manually.
Exit code 0 only if all sources verified."""
import argparse, hashlib, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pdf_reader import read_pdf_pages  # noqa: E402

DATA = ROOT / "data"
# Keep the User-Agent simple: kvkk.gov.tr answers HTTP 500 to UA strings containing parentheses/semicolons.
UA = {"User-Agent": "turkish-embedding-benchmark/1.0"}


def sha256_bytes(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_text(p: Path) -> str:
    pages = read_pdf_pages(p)
    return hashlib.sha256("\n\f\n".join(t for _, t in pages).encode()).hexdigest()


def verify(p: Path, src: dict) -> str | None:
    """None = ok; otherwise an error string."""
    if sha256_bytes(p) == src["bytes_sha256"]:
        return None
    try:
        if sha256_text(p) == src["text_sha256"]:
            print(f"    note: bytes differ but extracted text is identical ({p.name}); accepted")
            return None
    except Exception as e:  # unreadable PDF
        return f"unreadable PDF: {e}"
    return "checksum mismatch (bytes and text); page numbering may differ, results would not be comparable"


def fetch(url: str, dest: Path):
    try:
        req = urllib.request.Request(url, headers=UA)
        dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    except (urllib.error.URLError, OSError) as e:
        # Some servers (e.g. kvkk.gov.tr) send an incomplete TLS chain that Python's CA bundle rejects; curl uses the OS store.
        if shutil.which("curl") is None:
            raise
        print(f"    python fetch failed ({type(e).__name__}); retrying with curl")
        try:
            subprocess.run(["curl", "-sS", "-L", "--fail", "-m", "180", "-A", UA["User-Agent"], "-o", str(dest), url], check=True)
        except subprocess.CalledProcessError as ce:
            raise RuntimeError(f"curl exited with status {ce.returncode} (HTTP error or network problem)") from None
    if dest.read_bytes()[:4] != b"%PDF":
        raise ValueError("response is not a PDF")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="do not download, only verify files already in data/")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "sources.yaml").read_text(encoding="utf-8"))["sources"]
    DATA.mkdir(exist_ok=True)
    ok, bad, manual = [], [], []
    for src in cfg:
        p = DATA / src["file"]
        print(f"- {src['file']}")
        if p.exists():
            err = verify(p, src)
            if err is None:
                ok.append(src["file"])
            else:
                bad.append(f"{src['file']}: {err}")
            print("    verified" if err is None else f"    FAILED: {err}")
            continue
        if a.verify_only or not src.get("url"):
            print("    MISSING" + ("" if src.get("url") else " (manual): " + src.get("manual_hint", "")))
            (bad if src.get("url") else manual).append(src["file"])
            continue
        tmp = Path(tempfile.mkdtemp()) / src["file"]
        try:
            print(f"    downloading {src['url'][:80]}")
            fetch(src["url"], tmp)
            err = verify(tmp, src)
            if err:
                bad.append(f"{src['file']}: {err}"); print(f"    FAILED: {err}")
            else:
                shutil.move(str(tmp), p); ok.append(src["file"]); print("    verified")
        except Exception as e:
            bad.append(f"{src['file']}: download failed ({type(e).__name__}: {e})"); print(f"    FAILED: {e}")
        if "arxiv.org" in src["url"]:
            time.sleep(3)  # be polite to arXiv
    print(f"\n{len(ok)}/{len(cfg)} verified.")
    for m in manual:
        print(f"MANUAL: place {m} in data/ (see manual_hint in sources.yaml)")
    for b in bad:
        print(f"PROBLEM: {b}")
    if bad or manual:
        print("\nExact reproduction needs all 12 files (the chunk hash in emb_bench/MANIFEST.json is checked).")
        sys.exit(1)


if __name__ == "__main__":
    main()
