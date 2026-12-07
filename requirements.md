# Requirements

What you need to run each part of the project, and the exact versions it was tested with.

## Tested environment

Every result in the README was measured on this setup.

| Component | Version |
|---|---|
| OS | Windows 11 |
| CPU | Intel Core i7-13700H |
| RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8 GB VRAM |
| Python | 3.10.0 |
| PyTorch | 2.7.0+cu118 (CUDA 11.8) |
| transformers | 4.55.2 |
| peft | 0.14.0 |
| accelerate | 1.10.0 |
| safetensors | 0.5.3 |
| numpy | 1.26.4 |
| matplotlib | 3.10.0 |
| llama.cpp | build b13032 (Windows Vulkan binaries) |

Linux and macOS should work, but they were not tested.

## Per part

### 1. Demo and validator (`demo_ordini/`)

| Need | Notes |
|---|---|
| Python 3.10+ | Standard library only, no `pip install` |
| An OpenAI-compatible LLM server | `llama-server` (llama.cpp) or Ollama |
| A model | The fine-tuned GGUF from Option B, or a ready-made model such as `Qwen2.5-7B-Instruct-GGUF:Q4_K_M` (~4.7 GB download) |

`test_ordine.py` (validator unit tests) needs no LLM at all.

Hardware for the model server:

| Model | Minimum | Speed measured |
|---|---|---|
| Fine-tuned Qwen2.5-0.5B, GGUF q8_0 (531 MB) | Any recent CPU or GPU | 0.2–1.0 s per message, ~260 tokens/s on the RTX 4060 |
| Qwen2.5-7B-Instruct Q4_K_M (~4.7 GB) | 8 GB VRAM for full GPU offload, or 16 GB RAM on CPU | Not measured in this repo |

### 2. Fine-tuning (`ince_ayar/`)

| Need | Notes |
|---|---|
| NVIDIA GPU with CUDA | 8 GB VRAM is enough with the default micro-batch of 2 (`--mikro 2`) |
| PyTorch with CUDA | Install separately, before the other packages, so you get the CUDA build: `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| Python packages | `pip install -r ince_ayar/requirements.txt` |
| Disk | ~3 GB: base model ~1 GB (Hugging Face cache), merged model ~1 GB, GGUF 531 MB, LoRA adapter ~50 MB |
| Internet | Once, to download `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face |

`ince_ayar/requirements.txt`:

```
transformers==4.55.2
peft==0.14.0
accelerate==1.10.0
matplotlib==3.10.0
numpy==1.26.4
safetensors>=0.5
```

Memory note: Qwen's vocabulary has 151,936 tokens, so the logits tensor is large. With 8 GB VRAM, keep `--mikro 2`. A larger micro-batch spilled into shared memory on Windows and made each step 6–15 s instead of ~0.9 s.

### 3. GGUF conversion and serving

| Need | Notes |
|---|---|
| llama.cpp binaries | `llama-server`, from https://github.com/ggml-org/llama.cpp/releases (pick CUDA, Vulkan or CPU) or `winget install llama.cpp` |
| llama.cpp source | Only for `convert_hf_to_gguf.py` and `gguf-py`; same build tag as the binaries (tested: `b13032`) |

### 4. Optional

| Need | Used for |
|---|---|
| Ollama | Alternative model server for the demo (`LLM_API=http://127.0.0.1:11434/v1`) |
| Playwright + Microsoft Edge | Only for regenerating the screenshots in `docs/images` |

## Ports

| Service | Default | Change with |
|---|---|---|
| Demo web app | 8000 | `PORT` environment variable |
| LLM server | 8080 | `LLM_API` environment variable (and `--port` on `llama-server`) |

If a port is taken (for example by Apache on 8000), pick another one with the variables above.
