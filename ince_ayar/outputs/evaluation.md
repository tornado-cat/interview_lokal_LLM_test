# Değerlendirme: Qwen/Qwen2.5-0.5B-Instruct

Donanım: NVIDIA GeForce RTX 4060 Laptop GPU, bf16, açgözlü üretim, batch 8. Süre = toplu üretimde örnek başına ortalama.

| Model | Test seti | n | Geçerli JSON | Satırlar | Tarih | Soru | Tam doğru | Prompt token | sn/örnek |
|---|---|---|---|---|---|---|---|---|---|
| Temel model + uzun prompt | sentetik | 60 | 83% | 5% | 18% | 48% | **3%** | 1320 | 2.93 |
| Temel model + uzun prompt + doğrulayıcı | sentetik | 60 | 83% | 5% | 83% | 32% | **5%** | 1320 | 2.93 |
| Temel model + uzun prompt | demo | 12 | 92% | 25% | 42% | 75% | **8%** | 1352 | 3.60 |
| Temel model + uzun prompt + doğrulayıcı | demo | 12 | 92% | 25% | 83% | 67% | **25%** | 1352 | 3.60 |
| İnce ayarlı + kısa prompt | sentetik | 60 | 100% | 90% | 73% | 95% | **62%** | 108 | 2.42 |
| İnce ayarlı + kısa prompt + doğrulayıcı | sentetik | 60 | 100% | 95% | 100% | 100% | **95%** | 108 | 2.42 |
| İnce ayarlı + kısa prompt | demo | 12 | 100% | 100% | 67% | 92% | **58%** | 140 | 3.23 |
| İnce ayarlı + kısa prompt + doğrulayıcı | demo | 12 | 100% | 100% | 100% | 100% | **100%** | 140 | 3.23 |

- Satırlar: katalog kodu + miktar kümesi ve katalog dışı ürün sayısı birebir aynı.
- Soru: netleştirme sorusu gerektiğinde soruldu mu, gerekmediğinde sorulmadı mı.
- + doğrulayıcı: aynı model çıktısı, demo_ordini/ordine.py dogrula() sonrası (katalog kontrolü, eksik miktar sorusu, takvimle tarih).
- demo: demo_ordini'deki elle yazılmış 12 mesaj, bugün = 2026-12-07; eğitim üreticisinden gelmez.
