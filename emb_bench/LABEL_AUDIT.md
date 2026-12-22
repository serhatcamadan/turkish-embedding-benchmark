# Etiket denetimi (EK 1)

- Etiket biçimi: `(doc_id, sayfa)` = konum. Chunk ID kullanılmıyor; bu yüzden chunk ID'leri
  `chunks.jsonl` ile yeniden üretilince bile etiketler geçerli kalır.
- Etiketler PDF metnini sayfa sayfa okuyarak yazıldı; retrieval sonuçlarına bakılmadı.
- Erişilebilirlik: answerable 25 sorunun hepsinde altın sayfayı kapsayan en az bir chunk var
  (`unreachable_gold_questions = []`, MANIFEST.json). Yani 0 skor "etiket imkansız" yüzünden değil.
- MiniLM'e torpil kanıtı: MiniLM'in bu sette hit@5'i yalnızca 0,36. MiniLM sonuçlarına bakılarak
  seçilmiş bir set bundan çok daha yüksek skor verirdi. Torpil emaresi yok.
- Kalan riskler (gizlenmiyor): (1) sayfa düzeyi etiket kaba; bir sayfada birden çok pasaj varsa
  yanlış pasaj da "isabet" sayılabilir. (2) Sorular pasajdaki terimleri kullandığı için sözcüksel
  örtüşme avantajı olabilir; bu tüm modelleri eşit değil, kelime-eşleşmesine yakın modelleri daha
  çok kayırabilir. (3) 4 çok-sayfalı soruda recall==hit (kısmi skor yok).
- Yapılacak (Faz 1 öncesi isteğe bağlı): 25 sorudan rastgele 5'i ikinci bir okumayla (insan) doğrulansın.
