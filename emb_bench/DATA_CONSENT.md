# Veri izni (EK 4)

Korpus (12 PDF) yalnızca kamuya açık belgelerdir: 6698 sayılı Kanun ve KVKK Kurumu yayınları,
TCMB Enflasyon Raporu 2026-IV, arXiv makaleleri. Belgelerde ve 30 test sorusunda gerçek bir kişiye
ait kişisel veri (ad, TC kimlik no, telefon, e-posta vb.) yok; sorular belge içeriği hakkındadır.
Dolayısıyla KVKK açısından bu korpusu bir API'ye göndermek engel değil.

Yine de kural: kişisel veri içeren herhangi bir belge (ileride kullanılacak gerçek müşteri/çalışan verisi dahil)
API modeline gönderilmez; o durumda API yuvası açık/yerel bir modelle doldurulur.

API durumu: `OPENAI_API_KEY` bu ortamda tanımlı değil. Anahtar sağlanana kadar API modeline hiçbir
metin gönderilmez. Sağlanmazsa API yuvasına yedek olarak yerel `Qwen3-Embedding-0.6B` (önbellekte var)
konur ve rapor bunu açıkça "API yok, yerel yedek" diye etiketler.
