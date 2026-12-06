#!/usr/bin/env bash
# Yerel LLM sunucusunu ve demo arayüzünü başlatır. GPU yoksa "-ngl 99" kısmını sil.
cd "$(dirname "$0")"
llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --jinja -c 8192 -ngl 99 --port 8080 > llama.log 2>&1 &
echo "Model yükleniyor, 30 saniye bekleniyor..."
sleep 30
(xdg-open http://127.0.0.1:8000 >/dev/null 2>&1 &)
python3 app.py
