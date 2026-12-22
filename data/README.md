# data/

Source PDFs go here. They are **not** distributed with this repository (copyright of their publishers).

```bash
uv run python scripts/download_sources.py            # downloads and verifies what it can
uv run python scripts/download_sources.py --verify-only
```

10 of the 12 documents are downloaded from their official URLs (listed with checksums in `sources.yaml`).
2 must be placed here manually (`kvkk_kanun_6698.pdf`, `kvkk_mobil_iletisim_rehberi.pdf`); the script verifies them by checksum.
