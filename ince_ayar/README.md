# İtalyanca sipariş mesajı → JSON: Qwen2.5-0.5B LoRA ince ayarı

Ho.Re.Ca. müşterilerinin WhatsApp/e-posta siparişlerini (`demo_ordini` şeması) yapılandırılmış JSON'a çeviren
küçük bir modeli yerelde eğitir, temel modelle karşılaştırır ve ağırlıkları inceler.

Fikir: temel model katalog + kuralları her istekte ~1300 token'lık promptta okur; ince ayarlı model bunları
ağırlıklarında taşır, ~108 token'lık kısa prompt yeter.

## Kurulum (Windows, PowerShell)

```powershell
# CUDA'lı PyTorch (RTX 40xx için cu118 veya cu121 wheel'i)
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

`demo_ordini` klasörü bu klasörün yanında olmalı (`..\demo_ordini`): katalog, sık siparişler ve uzun prompt oradan okunur.

## Adımlar

| Adım | Komut | Çıktı |
|---|---|---|
| 1. Sentetik veri | `python generate_data.py` | `data/train.jsonl` (1500), `data/test.jsonl` (150) |
| 2. Duman testi | `python train.py --hizli` | 40 adım, ~40 sn |
| 3. Eğitim | `python train.py` | `outputs/lora/`, `outputs/loss_curve.png` |
| 4. Değerlendirme | `python evaluate.py --n 60` | `outputs/evaluation.md`, `outputs/predictions.jsonl` |
| 5. Ağırlıklar | `python analyze_weights.py [--ablasyon]` | `outputs/lora_heatmap.png`, `lora_scale_sweep.png`, `attention_map.png` |
| 6. Birleştirme | `python merge_lora.py` | `outputs/merged/` |

## Dosyalar

- `common.py`: model adı, yollar, uzun/kısa prompt, JSON ayıklama, puanlama
- `generate_data.py`: yazım hatası, kısaltma, "anzi" düzeltmesi, "il solito", göreli tarih, katalog dışı ürün, belirsiz ürün, eksik miktar, İngilizce karışık mesajlar
- `train.py`: elle yazılmış döngü; prompt token'ları maskelenir, bf16 autocast, gradyan biriktirme (8 GB VRAM için mikro-batch 2)
- `evaluate.py`: sentetik test + `demo_ordini`'nin elle yazılmış 10 testi
- `analyze_weights.py`: yapı, ||ΔW||/||W|| ısı haritası, LoRA ölçek taraması, katman ablasyonu, "anzi" dikkat haritası
- `merge_lora.py`: LoRA'yı temel ağırlıklara gömer (GGUF/Ollama için)

## GGUF (llama.cpp)

Test edilen kurulum: `..\llama_cpp\bin` = `llama-b13032-bin-win-vulkan-x64.zip`, `..\llama_cpp\kaynak` = aynı etiketin
seyrek klonu (`*.py`, `conversion/`, `gguf-py/`).

```powershell
$env:PYTHONPATH = "..\llama_cpp\kaynak\gguf-py"
python ..\llama_cpp\kaynak\convert_hf_to_gguf.py outputs\merged --outtype q8_0 --outfile outputs\qwen2.5-0.5b-orders-q8_0.gguf
..\llama_cpp\bin\llama-server.exe -m outputs\qwen2.5-0.5b-orders-q8_0.gguf --jinja -c 4096 -ngl 99 --port 8081
```

Demoyu ince ayarlı modelle çalıştırma (bu makinede 8080 portu bağlanamadığı için 8081):

```powershell
cd ..\demo_ordini
$env:KISA_PROMPT = "1"; $env:LLM_API = "http://127.0.0.1:8081/v1"
python run_tests.py   # veya: python app.py
```

## Bilinen sınırlar

- Test verisi eğitimle aynı üreticiden geliyor; asıl genelleme ölçüsü `demo` satırıdır (n=12, küçük).
- Göreli gün hesabı ("per martedì") modelin en zayıf yeri (ham modelde %73). Tarihi `demo_ordini/ordine.py` içindeki `tarih_coz()` takvimle hesaplar.
- Eksik miktarda model bazen soru yazmıyor ve katalog dışı ürünlere kod uyduruyor; `dogrula()` ikisini de düzeltiyor.
- `evaluate.py` her çıktıyı iki kez puanlar: ham model ve `dogrula()` sonrası.
