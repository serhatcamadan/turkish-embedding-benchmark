"""Config-guduml encoder. Model farki yalniz models.toml'da; burada model adi yok.
Gonderilen METIN (onekli) `first_sent`'e kaydedilir (onek logu)."""
import os
import time
import numpy as np

DEVICE = os.environ.get("EMB_DEVICE", "cpu")


class Encoder:
    def __init__(self, m: dict, device: str | None = None):
        self.m = m
        self.device = device or DEVICE
        self.first_sent = {"query": None, "passage": None}
        self.api_tokens = 0
        self.wait_s = 0.0
        self.batch_size = int(os.environ.get("EMB_BATCH", "32"))
        self.api_batch = int(os.environ.get("EMB_API_BATCH", "128"))
        if m["kind"] == "local":
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer(m["name"], revision=m["revision"], device=self.device)
            self.reported_dim = self.st.get_embedding_dimension()
            self.max_seq = self.st.max_seq_length
        elif m["kind"] == "api":
            from dotenv import load_dotenv
            from openai import OpenAI
            load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))  # repo koku; yoksa ortam degiskeni kullanilir
            self.client = OpenAI(max_retries=0)  # retry kodda: artan beklemeli, bekleme suresi olculur
            self.reported_dim = None  # ilk cagrida olculur
            self.max_seq = m["max_seq"]
        else:
            raise ValueError("BM25 vektor uretmez")

    def _api_call(self, batch):
        import openai
        delay = 2.0
        for attempt in range(9):
            try:
                return self.client.embeddings.create(model=self.m["name"], input=batch)
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                if attempt == 8:
                    raise
                print(f"  [retry {attempt + 1}] {type(e).__name__}; {delay:.0f}s bekleniyor", flush=True)
                time.sleep(delay)
                self.wait_s += delay
                delay = min(delay * 2, 60.0)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.m["kind"] == "local":
            v = self.st.encode(texts, batch_size=self.batch_size, normalize_embeddings=False, convert_to_numpy=True, show_progress_bar=False)
        else:
            out = []
            for i in range(0, len(texts), self.api_batch):
                r = self._api_call(texts[i:i + self.api_batch])
                self.api_tokens += r.usage.total_tokens
                out += [d.embedding for d in r.data]
            v = np.array(out, dtype=np.float32)
            self.reported_dim = v.shape[1]
        v = v.astype(np.float32)
        if self.m["normalize_in_code"]:
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return v

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        sent = [self.m["query_prefix"] + t for t in texts]
        self.first_sent["query"] = self.first_sent["query"] or sent[0]
        return self._encode(sent)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        sent = [self.m["passage_prefix"] + t for t in texts]
        self.first_sent["passage"] = self.first_sent["passage"] or sent[0]
        return self._encode(sent)
