"""BM25 tokenizer'i (tek kaynak). Turkce buyuk/kucuk harf duzeltmesi:
Python'da 'İ'.lower() = 'i' + U+0307 (birlestirici nokta); \\w bu isareti token disi sayar ve 'İlgili' -> ['i','lgili'] olur.
Cozum: NFC, 'İ' -> 'i', lower, 'ı' -> 'i' (Isı/ısı, IRK/ırk tek token). Ingilizce metni bozmaz (ASCII'de 'ı' yok)."""
import re
import unicodedata

_W = re.compile(r"\w+")


def tok(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s).replace("İ", "i").lower().replace("ı", "i")
    return _W.findall(s)
