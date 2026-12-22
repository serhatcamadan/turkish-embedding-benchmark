"""Faz 7: analiz. Girdi: results.csv (Faz 5), truncation_results.json (Faz 2), answer_anchors.json.
  uv run python emb_bench/faz7_analysis.py   -> analysis.json (+ stdout)"""
import csv, itertools, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import faz5_eval as F
from config import load_models

MODELS = [m["id"] for m in load_models()]
R = list(csv.DictReader((HERE / "results.csv").open(encoding="utf-8")))
by = {m: {r["question_id"]: r for r in R if r["model"] == m} for m in MODELS}
QS = sorted(by[MODELS[0]])
LANG = {q: by[MODELS[0]][q]["q_lang"] for q in QS}
TRUNC = json.load((HERE / "truncation_results.json").open())
ANCH = {k: v for k, v in json.load((HERE / "answer_anchors.json").open(encoding="utf-8")).items() if not k.startswith("_")}
CH = F.CH
SEED = 17
doc_lang = lambda d: "tr" if d.startswith(("kvkk", "tcmb")) else "en"


def boot(d, n=10000):
    rng = np.random.default_rng(SEED)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def pairwise(metric):
    out = {}
    for a, b in itertools.combinations(MODELS, 2):
        d = np.array([float(by[b][q][metric]) - float(by[a][q][metric]) for q in QS])
        lo, hi = boot(d)
        sub = lambda l: round(float(sum(d[i] for i, q in enumerate(QS) if LANG[q] == l)), 3)
        out[f"{a} -> {b}"] = {"delta_soru": round(float(d.sum()), 3), "b_kazanir": int((d > 0).sum()), "b_kaybeder": int((d < 0).sum()),
                              "berabere": int((d == 0).sum()), "ci95_ort": [lo, hi], "delta_TR": sub("tr"), "delta_EN": sub("en"),
                              "gercek": bool(abs(d.sum()) >= 3 and not (lo <= 0 <= hi))}
    return out


def toks(s):
    return set(F.tok(s))


def error_labels(model, q, row):
    """Kurala dayali, cok-etiketli sezgisel hata siniflamasi (elle dogrulama gerekir)."""
    t = next(x for x in F.questions if x["id"] == q)
    gdoc = t["gold"][0]["doc_id"]
    top = [CH[c] for c in row["top5_chunk_ids"].split("|")]
    labels = []
    # 1) kirpma: yalniz modelin sinirini asan cevap
    if model == "minilm-l12" and not TRUNC["minilm-l12"]["per_question"][q]["any"]:
        labels.append("kirpma")
    # 2) alternatif cevap-iceren chunk top5'te (etiket/yinelenen icerik sorunu)
    a_toks = [toks(a) for a in ANCH[q]]
    for c in top:
        ct = toks(c["text"])
        if any(len(at & ct) / max(len(at), 1) >= 0.8 for at in a_toks):
            labels.append("cevap-iceren-chunk-top5te(yanlis/eksik etiket veya yinelenen icerik)")
            break
    # 3) capraz dil
    if LANG[q] != doc_lang(gdoc):
        labels.append("dil(capraz-dilli)")
    # 4) tablo / sayisal PDF gurultusu: anchor sayisal agirlikli
    anchor = " ".join(ANCH[q])
    digit_ratio = sum(ch.isdigit() for ch in anchor) / max(len(anchor), 1)
    if t["category"] == "table" or digit_ratio > 0.2:
        labels.append("tablo/sayisal-PDF-gurultusu")
    # 5) terim uyusmazligi: soru ile cevap-chunk'i arasinda dusuk sozcuk ortusmesi
    gold_chunks = [c for c in CH.values() if c["doc_id"] == gdoc and any(c["page_start"] <= p <= c["page_end"] for p in t["gold"][0]["pages"]) and any(a.replace(" ", "")[:40] in c["text"].replace("\n", "").replace(" ", "") for a in ANCH[q])]
    qt = toks(t["question"])
    if gold_chunks:
        ov = max(len(qt & toks(c["text"])) / max(len(qt), 1) for c in gold_chunks)
        if ov < 0.25:
            labels.append(f"terim-uyusmazligi(soru-cevap sozcuk ortusmesi {ov:.2f})")
    if not labels:
        same = sum(c["doc_id"] == gdoc for c in top)
        labels.append(f"belirsiz({'dogru belge, yanlis sayfa' if same else 'yanlis belge'})")
    return labels


def main():
    A = {}
    A["gurultu_siniri_puan"] = {"genel(25)": 4.0, "TR(16)": 6.25, "EN(9)": 11.11, "kategori n=5": 20.0}
    A["eslesmeli_recall"] = pairwise("recall")
    A["eslesmeli_mrr"] = {}
    for a, b in itertools.combinations(MODELS, 2):
        d = np.array([float(by[b][q]["mrr"]) - float(by[a][q]["mrr"]) for q in QS])
        A["eslesmeli_mrr"][f"{a} -> {b}"] = {"delta_ort": round(float(d.mean()), 4), "ci95": boot(d)}
    # hata analizi
    err = {}
    for m in MODELS:
        err[m] = {q: error_labels(m, q, by[m][q]) for q in QS if int(by[m][q]["hit"]) == 0}
    A["hata_analizi"] = err
    A["tum_modellerin_kacirdigi"] = [q for q in QS if all(int(by[m][q]["hit"]) == 0 for m in MODELS)]
    A["hicbir_modelin_kacirmadigi"] = [q for q in QS if all(int(by[m][q]["hit"]) == 1 for m in MODELS)]
    A["en_az_biri_buldu"] = [q for q in QS if any(int(by[m][q]["hit"]) for m in MODELS)]
    A["oracle_hit"] = round(len(A["en_az_biri_buldu"]) / len(QS), 3)
    # skor esigi: 25 answerable + 5 unanswerable icin top1 skoru
    un = [t for t in map(json.loads, (HERE.parent / "eval" / "retrieval_v1.jsonl").open(encoding="utf-8")) if not t["answerable"]]
    sc = {}
    for m in load_models():
        if m["kind"] == "bm25":
            continue
        r = F.Retriever(m, device="cpu")
        ans = [float(by[m["id"]][q]["top5_scores"].split("|")[0]) for q in QS]
        unans = [float(r.full_ranking(r.embed(t["question"]))[1].max()) for t in un]
        hits = [int(by[m["id"]][q]["hit"]) for q in QS]
        pos, neg = np.array(ans), np.array(unans)
        auc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
        thr = float(neg.max())  # tum cevapsizlari reddeden en dusuk esik
        sc[m["id"]] = {"answerable_top1": {"min": round(min(ans), 3), "ort": round(float(np.mean(ans)), 3), "maks": round(max(ans), 3)},
                       "unanswerable_top1": {"min": round(float(neg.min()), 3), "ort": round(float(neg.mean()), 3), "maks": round(float(neg.max()), 3)},
                       "AUC_answerable_vs_unanswerable": round(auc, 3), "esik_tum_cevapsizlari_reddeden": round(thr, 3),
                       "esik_ustunde_kalan_answerable": int((pos > thr).sum()), "esik_ustunde_kalan_HIT_olan": int(sum(h for p, h in zip(pos, hits) if p > thr))}
        del r
    A["skor_esigi"] = sc
    (HERE / "analysis.json").write_text(json.dumps(A, indent=1, ensure_ascii=False))
    print(json.dumps({k: A[k] for k in ["tum_modellerin_kacirdigi", "hicbir_modelin_kacirmadigi", "oracle_hit"]}, ensure_ascii=False))
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
