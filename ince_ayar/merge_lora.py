"""LoRA adaptörünü temel modele birleştirir (W + B·A·ölçek), tek bir HF modeli olarak kaydeder.

Çıktı GGUF'a çevrilip llama.cpp / Ollama ile çalıştırılabilir:
  python <llama.cpp>/convert_hf_to_gguf.py outputs/merged --outtype q8_0 --outfile outputs/qwen2.5-0.5b-orders-q8_0.gguf
Kullanım: python merge_lora.py
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BIRLESIK_KLASORU, LORA_KLASORU, MODEL_ADI

# Birleştirme bf16 yerine float32'de yapılır, yuvarlama hatası birikmesin; kayıt bf16
temel = AutoModelForCausalLM.from_pretrained(MODEL_ADI, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(temel, LORA_KLASORU).merge_and_unload()
model.to(torch.bfloat16).save_pretrained(BIRLESIK_KLASORU, safe_serialization=True)
AutoTokenizer.from_pretrained(MODEL_ADI).save_pretrained(BIRLESIK_KLASORU)
print(f"birleşik model -> {BIRLESIK_KLASORU}")
