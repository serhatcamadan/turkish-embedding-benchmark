"""pypdf ile PDF okuma: her sayfayi (sayfa_no, metin) ciftleri halinde dondurur.

doc_id, dosya adinin uzantisiz halidir (ornek: data/kvkk.pdf -> doc_id="kvkk").
Sayfa numaralari 1'den baslar.

NORMALIZASYON (onemli): Ham `pypdf.extract_text()` ile LangChain'in
`PyPDFLoader`'i (02-rag-with-langchain) ayni PDF icin KOZMETIK OLARAK
FARKLI metin uretebiliyor - orn. pypdf cogu sayfanin basina/sonuna fazladan
bir bosluk birakirken PyPDFLoader bunu kirpiyor (bkz. 02-rag-with-langchain/
README.md, "Bulgu" bolumu: bu tek karakterlik fark, `fixed` chunker'in
500-karakterlik pencere sinirlarini kaydirip 1 chunk'lik bir sapmaya yol
acmisti). `normalize_page_text()` bu tur farklari (bas/son bosluk, satir
ici coklu bosluk, satir sonu tirelemesi) giderir, boylece HANGI
kutuphaneyle okunursa okunsun ayni normalize metin elde edilir ve iki
proje arasindaki karsilastirma gercekten sadece embedding/vectorstore
katmanini olcer, PDF-okuma kutuphanesinin kozmetik farklarini degil.
"""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_page_text(text: str) -> str:
    """Sayfa metnini normalize eder (bkz. modul docstring'i)."""
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def read_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """PDF'i sayfa sayfa okur: [(page_no, text), ...]. page_no 1-indexli."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = normalize_page_text(page.extract_text() or "")
        pages.append((i, text))
    return pages


def doc_id_for_path(path: Path) -> str:
    return path.stem


def check_paragraph_breaks(pages: list[tuple[int, str]]) -> dict:
    """On kontrol: pypdf ciktisinda gercekten '\\n\\n' paragraf sonu geliyor mu?

    Gorev 2. maddedeki on kontrol gereksinimi icin: PDF metin katmanindan
    cikan ham metinde paragraflar genelde tek '\\n' ile ayrilir (sayfa
    duzeni/satir kirma yuzunden), cift '\\n\\n' nadiren bulunur. Bu fonksiyon
    bulguyu olcup rapor eder; chunkers.py bu bulguya gore ayirici sirasini
    yorumlar (bkz. README "Recursive chunker on kontrol bulgusu").
    """
    double_count = 0
    single_count = 0
    for _, text in pages:
        double_count += text.count("\n\n")
        single_count += text.count("\n")
    return {
        "double_newline_count": double_count,
        "single_newline_count": single_count,
        "has_real_paragraph_breaks": double_count > 0,
    }
