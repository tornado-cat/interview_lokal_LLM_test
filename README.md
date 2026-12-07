# Local LLM order parsing: Italian food orders → JSON

Bars, restaurants and hotels in Italy order supplies by WhatsApp or e-mail, in free text full of typos and abbreviations. This project turns those messages into structured JSON orders with a **small language model that runs entirely on your own machine**: no cloud API, no data leaves the computer.

- **Model:** Qwen2.5-0.5B-Instruct, fine-tuned with **LoRA** (8.8 M trainable parameters, 1.75%, 8 minutes on an 8 GB laptop GPU).
- **Serving:** llama.cpp `llama-server`, 531 MB GGUF (q8_0), output constrained by a JSON schema, 0.2–1.0 s per message.
- **Validator:** a deterministic Python layer that checks every model output: catalog codes, look-alike products, ambiguity, missing quantities, delivery dates, notes.

All data (catalog, customers, messages) is **synthetic**.

![Demo: an out-of-catalog product is caught](docs/images/demo_not_in_catalog.png)

*The model coded "caviale" (caviar) as coffee beans. The validator removes the code and asks for a human check; the water line stays.*

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Screenshots](#screenshots)
- [Installation](#installation)
- [Option A: run the demo with a ready-made model](#option-a-run-the-demo-with-a-ready-made-model-no-training)
- [Option B: train, convert and serve the fine-tuned model](#option-b-train-convert-and-serve-the-fine-tuned-model)
- [Tests](#tests)
- [Inside the weights](#inside-the-weights)
- [Repository layout](#repository-layout)
- [Limits](#limits)

## How it works

![Serving and training pipelines](docs/images/architecture_flow.png)

1. **Serving (every message).**
   - `app.py` takes the message from the web page.
   - `ordine.py` builds the prompt: ~108 tokens for the fine-tuned model, ~1,320 tokens (whole catalog + rules) for a base model.
   - `llama-server` produces JSON that must match the schema.
   - `dogrula()` validates and corrects it.
2. **Training (once, when the catalog changes).** Synthetic messages → LoRA fine-tune → merge → GGUF.

Output format (field names are Italian on purpose):

```json
{
  "cliente": "Hotel Adriatico",
  "righe": [
    {"testo_originale": "4 kg di parmigiano", "codice_prodotto": "PAR-REG",
     "prodotto": "Parmigiano Reggiano 24 mesi", "quantita": 4, "unita": "kg", "in_catalogo": true}
  ],
  "data_consegna": "2026-12-12",
  "note": "Consegna prima delle 9; il cancello apre alle 8:30",
  "domanda_chiarimento": null,
  "avvisi": ["Delivery date computed from the message: 2026-12-12 (model said 2026-12-14)."]
}
```

## Results

Measured on an Intel i7-13700H laptop with an RTX 4060 Laptop GPU (8 GB). "Fully correct" means every product code, quantity, delivery date and clarifying question is right. Each output is scored twice: the raw model, and after the validator.

![Measured results](docs/images/architecture_results.png)

| Model | Test set | Raw model | Model + validator | Prompt tokens |
|---|---|---|---|---|
| Qwen2.5-0.5B, long prompt, no fine-tuning | synthetic, n=60 | 3% | 5% | ~1,320 |
| Qwen2.5-0.5B + LoRA, short prompt | synthetic, n=60 | 62% | 95% | ~108 |
| Qwen2.5-0.5B, long prompt, no fine-tuning | hand-written, n=12 | 1/12 | 3/12 | ~1,350 |
| Qwen2.5-0.5B + LoRA, short prompt | hand-written, n=12 | 7/12 | 12/12 | ~140 |

These numbers come from `ince_ayar/evaluate.py`. They were measured before the latest validator update (look-alike products, ambiguity rule, question templates). After that update the demo battery (`demo_ordini/run_tests.py`, 16 hand-written messages) passes **16/16**, 0.5 s per message on average. Its report is in [`demo_ordini/results/report.html`](demo_ordini/results/report.html).

## Screenshots

| Ambiguous product | Delivery note + date computed by code |
|---|---|
| ![Ambiguous product](docs/images/demo_ambiguous.png) | ![Delivery note](docs/images/demo_delivery_note.png) |

The web app also has an **Architecture** tab (IT/EN) with the components, design decisions and charts:

![Components](docs/images/architecture_components.png)

## Installation

Full requirements, tested versions and hardware notes: **[requirements.md](requirements.md)**.

There are two ways to run the project:

| | Option A: demo only | Option B: full pipeline |
|---|---|---|
| What you get | The web demo and test battery with a ready-made Qwen model and the long prompt | The fine-tuned 0.5B model from this project |
| Needs | Python 3.10+, llama.cpp (or Ollama) | + NVIDIA GPU with 8 GB VRAM, PyTorch with CUDA |
| Time | ~10 minutes + model download | ~30 minutes |

```powershell
git clone https://github.com/tornado-cat/interview_lokal_LLM_test.git
cd interview_lokal_LLM_test
```

The two folders must stay side by side: `ince_ayar` reads the catalog and the prompt from `../demo_ordini`.

### Option A: run the demo with a ready-made model (no training)

`demo_ordini` uses only the Python standard library. It talks to any OpenAI-compatible server.

1. Install llama.cpp: `winget install llama.cpp` on Windows, or a release zip from https://github.com/ggml-org/llama.cpp/releases.
2. Start a model server. The model downloads from Hugging Face on the first run:

   ```powershell
   llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --jinja -c 8192 -ngl 99 --port 8080
   ```

   Remove `-ngl 99` if you have no GPU. With less than 8 GB of VRAM, use `Qwen2.5-3B-Instruct-GGUF:Q4_K_M`.
3. Start the demo in a second terminal:

   ```powershell
   cd demo_ordini
   python app.py          # http://127.0.0.1:8000
   python run_tests.py    # test battery, writes results/report.html
   ```

With Ollama instead of llama.cpp:

```powershell
ollama pull qwen2.5:7b
$env:LLM_API = "http://127.0.0.1:11434/v1"; $env:LLM_MODEL = "qwen2.5:7b"
python app.py
```

The results above were measured with Option B. Option A uses a different model and the long prompt; run `run_tests.py` to measure it on your machine.

### Option B: train, convert and serve the fine-tuned model

**1. Python environment**

```powershell
cd ince_ayar
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

**2. Data, training, evaluation**

| Step | Command | Output | Time on RTX 4060 8 GB |
|---|---|---|---|
| Synthetic data | `python generate_data.py` | `data/train.jsonl` (1,500), `data/test.jsonl` (150) | seconds |
| Smoke test | `python train.py --hizli` | 40 steps | ~40 s |
| Training | `python train.py` | `outputs/lora/`, `outputs/loss_curve.png` | ~8 min |
| Evaluation | `python evaluate.py --n 60` | `outputs/evaluation.md`, `outputs/predictions.jsonl` | a few minutes |
| Weight analysis | `python analyze_weights.py` | heatmap, scale sweep, attention map | a few minutes |
| Merge | `python merge_lora.py` | `outputs/merged/` | ~1 min |

The base model (`Qwen/Qwen2.5-0.5B-Instruct`, ~1 GB) downloads from Hugging Face on the first run.

**3. Convert to GGUF**

`convert_hf_to_gguf.py` comes from the llama.cpp source. Tested with build `b13032`:

```powershell
git clone --depth 1 --branch b13032 https://github.com/ggml-org/llama.cpp ..\..\llama.cpp-src
$env:PYTHONPATH = "..\..\llama.cpp-src\gguf-py"
python ..\..\llama.cpp-src\convert_hf_to_gguf.py outputs\merged --outtype q8_0 --outfile outputs\qwen2.5-0.5b-orders-q8_0.gguf
```

**4. Serve and run the demo**

```powershell
llama-server -m outputs\qwen2.5-0.5b-orders-q8_0.gguf --jinja -c 4096 -ngl 99 --port 8080
```

In a second terminal:

```powershell
cd ..\demo_ordini
$env:KISA_PROMPT = "1"        # short prompt: the catalog is in the weights
python run_tests.py
python app.py                 # http://127.0.0.1:8000
```

`KISA_PROMPT=1` is required for the fine-tuned model: it was trained with the short prompt.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint (llama-server, Ollama, …) |
| `LLM_MODEL` | `qwen` | Model name sent to the server |
| `KISA_PROMPT` | off | `1` = short prompt for the fine-tuned model |
| `PORT` | `8000` | Port of the demo web app |

## Tests

```powershell
cd demo_ordini
python test_ordine.py     # validator unit tests, no LLM needed
python run_tests.py       # 16 messages through the real model
```

- `test_ordine.py` covers:
  - date resolution (domani, dopodomani, weekday names, no date)
  - correct matches that must stay correct
  - look-alike products, ambiguity, missing quantities, notes, non-order messages
- `run_tests.py` uses a fixed "today" (2026-12-07) so results are reproducible. It writes `results/report.html` and `results/risultati.json`.

What the validator does, and why:

| Model weakness (seen in raw outputs) | Code fix |
|---|---|
| Wrong weekday dates (wrote 2026-12-14 for "giovedì", "martedì" and "sabato") | `tarih_coz()` computes the date from the message with the calendar |
| Unknown products mapped to the nearest code (caviale → coffee, salmone → salame) | Word similarity (`difflib`) between the customer's words and the chosen product; below 0.8 the code is removed |
| Guessing between similar products ("prosciutto" → crudo) | Word shared by several product names + no distinguishing word → code removed, question built from the names |
| Ungrammatical or incomplete questions | Questions built from fixed templates |
| Invented question on a non-order message (prompt injection) | Empty order → fixed question |

## Inside the weights

| Training loss | Where LoRA changed the weights |
|---|---|
| ![Loss](docs/images/loss_curve.png) | ![Heatmap](docs/images/lora_heatmap.png) |

| LoRA scale sweep | Attention on a self-correction ("anzi … 2 invece di 3") |
|---|---|
| ![Scale sweep](docs/images/lora_scale_sweep.png) | ![Attention](docs/images/attention_map.png) |

- **Loss:** 1.69 → 0.004 in 376 steps (491 s); validation loss on 40 unseen messages 0.006.
- **Where weights changed:** most in the last layers (layer 22 q_proj 3.4%). The last third of the network changed 2.19% on average, the first third 1.75%.
- **Scale sweep:** scaling the adapter by 0 gives 0% fully correct, ×1 gives 50% (raw model, 24 messages), ×2 gives 0%.
- **Attention:** while writing the quantity, the fine-tuned model looks mostly at the corrected "2" (0.32); the base model at the original "3" (0.18).

## Repository layout

```
demo_ordini/              web demo, validator and tests (standard library only)
  app.py                  web UI (IT/EN), Demo + Architecture tabs
  ordine.py               prompt, LLM call with JSON schema, validator dogrula()
  run_tests.py            test battery + HTML report
  test_ordine.py          validator unit tests
  catalog.csv             20-product sample catalog with synonyms
  ordini_abituali.json    customers' usual orders ("il solito")
  test_messages.txt       16 test messages
  expected.json           expected result for each test
  architecture.html       Architecture tab content
ince_ayar/                fine-tuning ("ince ayar" = fine-tuning in Turkish)
  common.py               paths, prompts, scoring, chart style
  generate_data.py        synthetic order messages
  train.py                LoRA training loop
  evaluate.py             base vs fine-tuned, raw vs validator
  analyze_weights.py      weight change heatmap, scale sweep, attention map
  merge_lora.py           merge LoRA into the base weights
  ARCHITECTURE.md         design decisions
  outputs/                charts, evaluation, logs (no weights)
docs/images/              screenshots and charts used in this README
```

Code comments and some identifiers are in Turkish; the model output and the UI are Italian/English.

## Limits

- **Synthetic data only.** Real messages will contain cases the generator never produced. With a real company, the first step would be a few hundred anonymized real messages as a test set.
- **One training run.** No repeated seeds, so the variance of the results is unknown.
- **Small catalog.** 20 products. A real catalog with thousands of products would need retrieval of candidate products before the model.
- **Simple date rules.** Italian weekday names, *domani*, *dopodomani*, *tomorrow* and day/month dates only.
- **Hand-tuned threshold.** The similarity threshold (0.8) was tuned on a small set. Known miss: "acqua tonica" is treated as ambiguous water instead of out-of-catalog.
- **No model weights in the repo.** The scripts rebuild them (Option B).
