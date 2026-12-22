"""models.toml yukleyici + dogrulayici. Zorunlu alanlar eksikse hata verir."""
import os
import tomllib
from pathlib import Path

REQUIRED = ["id", "kind", "name", "revision", "dim", "max_seq", "query_prefix",
            "passage_prefix", "normalize_in_code", "price_per_1m_tokens"]
NUM_CHUNKS = 2867
INDEX_DIR = Path(os.environ.get("EMB_OUT", Path(__file__).parent / "index"))


def load_models(path: Path = Path(__file__).parent / "models.toml") -> list[dict]:
    models = tomllib.loads(path.read_text(encoding="utf-8"))["model"]
    ids = set()
    for m in models:
        missing = [k for k in REQUIRED if k not in m]
        if missing:
            raise ValueError(f"{m.get('id', '?')}: eksik alan {missing}")
        if m["id"] in ids:
            raise ValueError(f"tekrarlanan id: {m['id']}")
        ids.add(m["id"])
        if m["kind"] not in ("local", "api", "bm25"):
            raise ValueError(f"{m['id']}: gecersiz kind")
        if m["kind"] == "local" and len(m["revision"]) != 40:
            raise ValueError(f"{m['id']}: yerel modelin revision'i 40 karakterlik commit olmali")
    return models


if __name__ == "__main__":
    for m in load_models():
        mb = NUM_CHUNKS * m["dim"] * 4 / 1e6
        print(f"{m['id']:15} dim={m['dim']:5} max_seq={m['max_seq']:5} prefix={bool(m['query_prefix'])!s:5} index~{mb:.1f} MB")
