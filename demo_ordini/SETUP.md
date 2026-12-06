# Kurulum: llama.cpp + Qwen ile yerel sipariş demosu

Bu demo, İtalyanca bir sipariş mesajını yerel bir LLM ile yapılandırılmış JSON'a çevirir.
Model senin bilgisayarında çalışır. Bulut yok, internet gerekmez (sadece modeli ilk indirirken gerekir).

```
Mesaj  ──►  app.py (Python, port 8000)  ──►  llama-server (Qwen, port 8080)
                    ▲                                 │
                    └──── JSON + kod doğrulaması ◄────┘
```

Gereken: Python 3.10+ (ek paket yok) ve llama.cpp.

---

## 0. Önce donanımına bak

| Donanım | Önerilen model | Mesaj başına süre (tahmini) |
|---|---|---|
| NVIDIA GPU, 8 GB+ VRAM | Qwen2.5-7B-Instruct Q4_K_M (~4,7 GB) | 2–5 sn |
| NVIDIA GPU, 4–6 GB VRAM | Qwen2.5-3B-Instruct Q4_K_M (~2 GB) veya 7B'yi kısmen GPU'da | 3–8 sn |
| Sadece CPU, 16 GB RAM | Qwen2.5-3B-Instruct Q4_K_M | 10–30 sn |

Süreler kaba tahmindir, gerçek sayıyı `run_tests.py` ölçecek. Görüşmede **o sayıyı** söyle.

GPU'nu öğrenmek için (Windows): `nvidia-smi` komutu. Çalışmazsa Görev Yöneticisi → Performans → GPU.

---

## 1. llama.cpp kurulumu

### Windows

**En kolay yol:**
```powershell
winget install llama.cpp
```
Yeni bir terminal aç ve `llama-server --version` ile kontrol et.

**Alternatif:** https://github.com/ggml-org/llama.cpp/releases sayfasından hazır zip indir:
- NVIDIA ekran kartı → adında `win-cuda` geçen zip (ayrıca `cudart` zip'ini de aynı klasöre aç)
- AMD veya Intel ekran kartı → `win-vulkan`
- GPU yok → `win-cpu`

Zip'i örneğin `C:\llama` klasörüne aç, komutları o klasörde çalıştır.

### Linux

- Releases sayfasından `ubuntu-x64` (CPU) veya `ubuntu-vulkan-x64` zip'ini indir, ya da
- Kaynaktan derle:
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON      # NVIDIA yoksa -DGGML_CUDA=ON kısmını sil
cmake --build build --config Release -j
# program: build/bin/llama-server
```

---

## 2. Modeli indir ve sunucuyu başlat

Tek komut. Model ilk çalıştırmada Hugging Face'ten otomatik iner ve önbelleğe alınır:

```powershell
llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --jinja -c 8192 -ngl 99 --port 8080
```

- `-ngl 99`: tüm katmanları GPU'ya yükler. GPU yoksa bu parametreyi sil.
- VRAM yetmezse (`out of memory` hatası): `-ngl 20` gibi daha küçük bir sayı dene ya da 3B modele geç:
  `llama-server -hf bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M --jinja -c 8192 -ngl 99 --port 8080`
- Qwen3 denemek istersen: `-hf Qwen/Qwen3-8B-GGUF:Q4_K_M --reasoning-budget 0` (düşünme modunu kapatır, daha hızlı). Demo için Qwen2.5 daha sade ve öngörülebilir.

**Kontrol:** Tarayıcıda http://127.0.0.1:8080 aç. llama.cpp'nin kendi sohbet ekranı görünüyorsa sunucu çalışıyor.

---

## 3. Demoyu çalıştır

Bu klasörde ikinci bir terminal aç:

```powershell
python run_tests.py      # 10 testlik bataryayı çalıştırır
python app.py            # web arayüzü: http://127.0.0.1:8000
```

- `run_tests.py` sonucu `results/report.html` (beklenen ve model çıktısı yan yana) ve `results/risultati.json` dosyalarına yazar.
- Testler "bugün" tarihini sabit **2026-12-07** kabul eder. Böylece "domani" her zaman 2026-12-08 olur ve sonuçlar tekrarlanabilir.
- Web arayüzü gerçek bugünün tarihini kullanır.

Windows'ta tek tıkla başlatmak için: `start.bat`. Linux'ta: `bash start.sh`.

---

## 4. Yedek: Ollama ile çalıştırma

Bilgisayarında Ollama zaten var. llama.cpp'de sorun çıkarsa:

```powershell
ollama pull qwen2.5:7b
$env:LLM_API="http://127.0.0.1:11434/v1"
$env:LLM_MODEL="qwen2.5:7b"
python app.py
```

Linux'ta `export LLM_API=...` ile aynı şekilde. Kod değişmez, ikisi de OpenAI uyumlu API sunar.
Görüşmede Ollama kullanırsan "llama.cpp" yerine "Ollama (llama.cpp tabanlı)" de.

---

## 5. B planı (demo çökerse)

Görüşmeden **önceki gün** yap:

1. `python run_tests.py` çalıştır, `results/report.html` dosyasını tarayıcıda aç.
2. Ekran görüntüleri al ve `yedek/` klasörüne kaydet:
   - `report.html` sayfasının tamamı
   - Web arayüzünde T02 (yazım hataları), T07 (belirsiz ürün), T08 (katalog dışı ürün) ve T04 ("il solito") sonuçları
3. `results` klasörünü kopyala. Bir sonraki çalıştırma eski sonuçların üzerine yazar.
4. Görüşmede demo takılırsa şunu söyle: *"Let me show you the results from the full run I did yesterday"*, ve rapor sekmesine geç.

---

## 6. Görüşme günü kontrol listesi

- [ ] Görüşmeden 30 dk önce `llama-server`'ı başlat.
- [ ] Bir ısınma isteği gönder (ilk istek modeli belleğe yüklediği için yavaştır).
- [ ] Tarayıcıda 3 sekme hazır olsun: demo (8000), report.html, yedek ekran görüntüleri.
- [ ] Zoom'da tüm ekranı değil **sadece tarayıcı penceresini** paylaş.
- [ ] Ağır programları kapat (oyun, çok sekmeli Chrome, Docker).
- [ ] `.env` dosyalarını ve müşteri verisi olan klasörleri hiçbir yerde açık bırakma.

---

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| `Connection refused` veya `URLError` | `llama-server` çalışmıyor ya da port farklı. `LLM_API` ayarını kontrol et. |
| `out of memory` | `-ngl` sayısını düşür ya da 3B modele geç. |
| Çok yavaş | GPU kullanılmıyor olabilir. Sunucu açılış logunda `offloaded 29/29 layers to GPU` gibi bir satır ara. |
| JSON bozuk | Sunucuyu `--jinja` ile başlattığından emin ol. Kod zaten JSON şemasıyla zorlar ve hatalı çıktıyı ayıklamaya çalışır. |
| Model bir testte yanlış yapıyor | Normal. Rapor bunu gösterir. Görüşmede "Burada hata yaptı, şöyle düzeltirim" demek gerçekçi ve güçlü bir cevaptır. |

---

## Dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `ordine.py` | Çekirdek: prompt, LLM çağrısı (JSON şeması), kodla doğrulama |
| `app.py` | Web arayüzü (port 8000) |
| `run_tests.py` | Test bataryası ve HTML rapor |
| `catalog.csv` | 20 ürünlük örnek Ho.Re.Ca. kataloğu (kod, ad, birim, eş anlamlılar) |
| `ordini_abituali.json` | "Il solito" için müşterilerin her zamanki siparişleri |
| `test_messages.txt` | 10 zorlayıcı test mesajı |
| `expected.json` | Her testin beklenen sonucu |
