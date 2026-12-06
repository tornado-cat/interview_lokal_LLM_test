# Local LLM order extraction: interview project

Italian Ho.Re.Ca. order messages to structured JSON with a fine-tuned local model.

- `ince_ayar/`: synthetic data, LoRA fine-tune of Qwen2.5-0.5B-Instruct, evaluation and weight analysis. See `ince_ayar/README.md` and `ince_ayar/ARCHITECTURE.md`.
- `demo_ordini/`: demo web app (`app.py`), validator (`ordine.py`) and test battery (`run_tests.py`). See `demo_ordini/SETUP.md`.

Model weights are not in the repo. Rebuild them:

```
cd ince_ayar
python generate_data.py
python train.py
python merge_lora.py
```

Then convert to GGUF with llama.cpp `convert_hf_to_gguf.py --outtype q8_0` and serve with `llama-server --jinja`.
