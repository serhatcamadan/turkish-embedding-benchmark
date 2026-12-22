#!/usr/bin/env bash
# Tek komutla yeniden calistirma (repo kokunden veya herhangi bir yerden):
#   bash emb_bench/run_all.sh
# Gerekenler: data/*.pdf (12 PDF; dagitilmaz, bkz. data/README.md), proje kokunde .env icinde OPENAI_API_KEY,
#   `uv sync`. Fisten cekiliyken: ALLOW_BATTERY=1 (sure olcumleri adil olmaz). Gecikme olcumunu atla: SKIP_LATENCY=1.
#   Indeks dizini: EMB_OUT=/baska/yol  (varsayilan emb_bench/index; ham indeksler git'e girmez). Maliyet: ~0,01 USD (OpenAI).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
E="emb_bench"
run() { echo "=== $*"; uv run python "$E/$@"; }
echo "=== scripts/download_sources.py"; uv run python scripts/download_sources.py   # PDF'ler indirilir/dogrulanir (2 tanesi elle)
run faz0_build.py                      # chunks.jsonl + MANIFEST (hash dogrulanir)
run faz2_truncation.py                 # kirpma olcumu
run faz3_pilot.py                      # pilot assert'leri (gecmezse durur)
run faz4_ingest.py --all               # tam ingest (kaldigi yerden devam eder)
run faz4_ingest.py --verify            # her koleksiyonda esit chunk sayisi
run faz5_eval.py --quality             # results.csv + metrics_summary.json
[ -n "${SKIP_LATENCY:-}" ] || run faz5_eval.py --latency
run faz6_ablation.py --run             # ablasyonlar
run faz7_analysis.py                   # analysis.json
run make_report.py                    # README.tr.md (yayinlanan istatistiklerle)
echo "BITTI. Rapor: README.tr.md (Ingilizce README.md elle yazilir/uretilir: emb_bench/make_readme.py)"
