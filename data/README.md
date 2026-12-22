# data/

Source PDFs go here. They are **not** distributed with this repository (copyright of their publishers).

```bash
uv run python scripts/download_sources.py            # downloads and verifies what it can
uv run python scripts/download_sources.py --verify-only
```

11 of the 12 documents are downloaded from their official URLs (listed with checksums in `sources.yaml`).
1 must be placed here manually (`kvkk_mobil_iletisim_rehberi.pdf`); the script verifies it by checksum.
