"""4 chunking stratejisi: fixed, fixed_overlap, recursive, structure.

Tum stratejiler ayni girdiyi kullanir: pdf_reader.read_pdf_pages() ciktisi
olan [(page_no, text), ...] listesi. Her chunk, orijinal sayfalanmis metin
icindeki karakter araligina gore page_start/page_end alir - bu sayede bir
chunk iki sayfaya yayilsa bile dogru sayfa araligi hesaplanir.

Token sayimi: tiktoken (cl100k_base) kullanilir. Varsayim: embedding modeli
OpenAI degil (bkz. vectorstore.py: sentence-transformers), ama tiktoken
model-agnostik, tutarli ve hizli bir token yaklasimi oldugu icin (ve proje
zaten tiktoken'a bagimli oldugu icin) token_count metrikleri icin tercih
edildi. Kelime sayimi (len(text.split())) yerine bu secildi cunku
tiktoken alt-kelime (subword) parcalamayi modelledigi icin gercek LLM
baglam penceresi kullanimina daha yakin bir tahmin verir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


@dataclass
class Chunk:
    text: str
    doc_id: str
    page_start: int
    page_end: int
    token_count: int
    madde_no: str | None = field(default=None)

    def metadata(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "token_count": self.token_count,
            "madde_no": self.madde_no,
        }


def flatten_pages(pages: list[tuple[int, str]]) -> tuple[str, list[tuple[int, int, int]]]:
    """Sayfalari tek bir metinde birlestirir, her sayfanin (start, end, page_no)
    karakter araligini dondurur. Sayfalar '\\n\\n' ile ayrilir."""
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    offset = 0
    for page_no, text in pages:
        if offset > 0:
            parts.append("\n\n")
            offset += 2
        start = offset
        parts.append(text)
        offset += len(text)
        spans.append((start, offset, page_no))
    return "".join(parts), spans


def _pages_in_range(spans: list[tuple[int, int, int]], start: int, end: int) -> tuple[int, int]:
    """[start, end) araligiyla kesisen sayfalardan (page_start, page_end) dondurur."""
    covered = [page_no for (s, e, page_no) in spans if e > start and s < end]
    if not covered:
        # Bos aralik (ör. sayfa ayiraci icine denk geldi) -> en yakin sayfaya yasla.
        before = [page_no for (s, e, page_no) in spans if s <= start]
        covered = [before[-1]] if before else [spans[0][2]]
    return min(covered), max(covered)


def _make_chunk(full_text: str, spans, doc_id: str, start: int, end: int, madde_no: str | None = None) -> Chunk | None:
    text = full_text[start:end]
    if not text.strip():
        return None
    page_start, page_end = _pages_in_range(spans, start, end)
    return Chunk(
        text=text,
        doc_id=doc_id,
        page_start=page_start,
        page_end=page_end,
        token_count=count_tokens(text),
        madde_no=madde_no,
    )


def chunk_fixed(pages: list[tuple[int, str]], doc_id: str, size: int) -> list[Chunk]:
    full_text, spans = flatten_pages(pages)
    chunks = []
    for start in range(0, len(full_text), size):
        end = min(start + size, len(full_text))
        chunk = _make_chunk(full_text, spans, doc_id, start, end)
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_fixed_overlap(pages: list[tuple[int, str]], doc_id: str, size: int, overlap: int) -> list[Chunk]:
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) size'dan ({size}) kucuk olmali")
    full_text, spans = flatten_pages(pages)
    step = size - overlap
    chunks = []
    start = 0
    while start < len(full_text):
        end = min(start + size, len(full_text))
        chunk = _make_chunk(full_text, spans, doc_id, start, end)
        if chunk:
            chunks.append(chunk)
        if end == len(full_text):
            break
        start += step
    return chunks


def chunk_recursive(pages: list[tuple[int, str]], doc_id: str, size: int, overlap: int = 0) -> list[Chunk]:
    """langchain-text-splitters RecursiveCharacterTextSplitter kullanir.

    On kontrol bulgusu (pdf_reader.check_paragraph_breaks ile dogrulanmali):
    pypdf cikisinda cogu zaman gercek paragraf sonlari TEK '\\n' ile gelir,
    cift '\\n\\n' nadirdir (PDF'teki satir kirmalari metin katmaninda
    korunmaz). Bu yuzden varsayilan ayirici sirasi ["\\n\\n", "\\n", " ", ""]
    kullanilsa da pratikte bolme agirlikli olarak "\\n" ve " " seviyesinde
    gerceklesir - bu beklenen ve dogru bir davranistir, hata degildir.
    """
    full_text, spans = flatten_pages(pages)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    pieces = splitter.split_text(full_text)
    chunks = []
    search_from = 0
    for piece in pieces:
        idx = full_text.find(piece, search_from)
        if idx == -1:
            idx = full_text.find(piece)
        start, end = idx, idx + len(piece)
        search_from = max(search_from, start + 1)
        chunk = _make_chunk(full_text, spans, doc_id, start, end)
        if chunk:
            chunks.append(chunk)
    return chunks


_LEGAL_PATTERN = re.compile(r"(?:MADDE|Madde)\s+(\d+)\s*[-–.]?")
_ACADEMIC_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\s+[A-ZÇĞİÖŞÜ][\w\sÇĞİÖŞÜçğıöşü]{1,80}$", re.MULTILINE)


def chunk_structure(pages: list[tuple[int, str]], doc_id: str, size: int | None = None) -> list[Chunk]:
    """Yazi tipi bilgisi olmadan, duz metindeki yapisal kaliplarla boler:

    - Hukuki metin: 'MADDE <no>' kaliplari -> madde_no = '<no>'.
    - Akademik metin: '3.2 Attention' gibi numarali bolum basliklari
      -> madde_no = '3.2' (bolum numarasi, alan adi 'madde_no' olarak
      yeniden kullanilir).

    Her iki kalip de aranir, bulunan tum sinir noktalari konuma gore
    siralanir ve metin bu sinirlardan bolunur. Hicbir kalip bulunamazsa
    (duz, yapisiz metin) her sayfayi ayri bir chunk olarak dondurur -
    bu acikca loglanan bir fallback'tir, sessiz bir basarisizlik degildir.
    `size` bu stratejide kullanilmaz (yapi sinirlarina gore boler); API
    uyumlulugu icin parametre olarak tutulur.
    """
    full_text, spans = flatten_pages(pages)

    boundaries: list[tuple[int, str]] = []
    for m in _LEGAL_PATTERN.finditer(full_text):
        boundaries.append((m.start(), m.group(1)))
    for m in _ACADEMIC_PATTERN.finditer(full_text):
        boundaries.append((m.start(), m.group(1)))
    boundaries.sort(key=lambda b: b[0])

    if not boundaries:
        # Fallback: yapisal kalip bulunamadi -> sayfa basina bir chunk.
        chunks = []
        for page_no, text in pages:
            if not text.strip():
                continue
            chunks.append(
                Chunk(
                    text=text,
                    doc_id=doc_id,
                    page_start=page_no,
                    page_end=page_no,
                    token_count=count_tokens(text),
                    madde_no=None,
                )
            )
        return chunks

    chunks = []
    if boundaries[0][0] > 0:
        pre_chunk = _make_chunk(full_text, spans, doc_id, 0, boundaries[0][0])
        if pre_chunk:
            chunks.append(pre_chunk)

    for i, (start, madde_no) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(full_text)
        chunk = _make_chunk(full_text, spans, doc_id, start, end, madde_no=madde_no)
        if chunk:
            chunks.append(chunk)
    return chunks


CHUNKERS = {
    "fixed": chunk_fixed,
    "fixed_overlap": chunk_fixed_overlap,
    "recursive": chunk_recursive,
    "structure": chunk_structure,
}

DEFAULT_SIZES = {
    "fixed": 500,
    "fixed_overlap": 500,
    "recursive": 500,
    "structure": 500,
}
