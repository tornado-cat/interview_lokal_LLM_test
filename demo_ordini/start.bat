@echo off
REM Yerel LLM sunucusunu ve demo arayuzunu baslatir.
REM GPU yoksa asagidaki satirdan "-ngl 99" kismini sil.
cd /d %~dp0
start "llama-server" cmd /k llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --jinja -c 8192 -ngl 99 --port 8080
echo Model yukleniyor, 30 saniye bekleniyor...
timeout /t 30 /nobreak >nul
start "" http://127.0.0.1:8000
python app.py
