# Architecture: local LLM that turns Ho.Re.Ca. order messages into structured orders

Customers (bars, restaurants, hotels) send free-text orders on WhatsApp or e-mail, in Italian, sometimes mixed
with English, with typos, abbreviations and self-corrections. The system turns each message into a JSON order
that can be checked by a person and loaded into the ERP. Everything runs on one local machine: no cloud, no data
leaves the company.

## 1. Overview

```
                    OFFLINE (training, once per catalog change)
  ┌──────────────┐   ┌────────────┐   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐
  │ generate_data.py │──►│  train.py   │──►│merge_lora.py │──►│convert_hf_to_│──►│ siparis-     │
  │ synthetic    │   │ LoRA on    │   │ merge LoRA  │   │ gguf.py      │   │ q8_0.gguf    │
  │ messages +   │   │ Qwen2.5-   │   │ into base   │   │ (llama.cpp)  │   │ 531 MB       │
  │ target JSON  │   │ 0.5B       │   │ weights     │   │              │   │              │
  └──────────────┘   └─────┬──────┘   └─────────────┘   └──────────────┘   └──────┬───────┘
         ▲                 │ evaluate.py (test battery)                         │
         │                 │ analyze_weights.py  (weight analysis)                      │
   catalog.csv             ▼                                                       │
   ordini_abituali.json  outputs/evaluation.md                                    │
                                                                                   ▼
                    ONLINE (serving)                                   ┌───────────────────────┐
  ┌─────────────┐  HTTP  ┌────────────┐  OpenAI-compatible API        │ llama-server          │
  │ Browser UI  │───────►│  app.py    │──────────────────────────────►│ (llama.cpp, Vulkan)   │
  │ (IT / EN)   │◄───────│  ordine.py │◄──────────────────────────────│ JSON-schema grammar   │
  └─────────────┘  JSON  │  validator │   raw JSON                    └───────────────────────┘
                         └────────────┘
  run_tests.py ── same path, fixed date, 12 hand-written messages ──► results/report.html
```

## 2. Components

| Component | File | Role |
|---|---|---|
| Synthetic data generator | `ince_ayar/generate_data.py` | Produces message/target pairs from the real catalog: typos, abbreviations ("nat.", "cs"), "anzi" corrections, "il solito" (usual order), relative dates, unknown products, ambiguous products, missing quantities, mixed English. No real customer data. |
| Shared definitions | `ince_ayar/common.py` | Model name, prompts, JSON extraction, scoring. |
| Trainer | `ince_ayar/train.py` | Hand-written LoRA loop (no `Trainer`), loss only on answer tokens. |
| Test battery | `ince_ayar/evaluate.py` | Base model + long prompt vs fine-tuned model + short prompt, on two test sets. |
| Weight analysis | `ince_ayar/analyze_weights.py` | Where the weights changed, LoRA scale sweep, attention on a correction example. |
| Export | `ince_ayar/merge_lora.py` + llama.cpp `convert_hf_to_gguf.py` | Merge adapter, convert to GGUF q8_0. |
| Inference server | `llama-server` (llama.cpp b13032) | Serves the model with an OpenAI-compatible API. |
| Order service | `demo_ordini/ordine.py` | Builds the prompt, calls the model, validates the answer. |
| UI / tests | `demo_ordini/app.py`, `run_tests.py` | Web demo (Italian/English) and regression battery. |

## 3. Design decisions

**1. Put the catalog in the weights, not in the prompt.**
The base model receives the full catalog and 11 rules: about 1,320 prompt tokens per message. The fine-tuned
model receives only today's date, the customer and the customer's usual order: about 108 tokens. The catalog,
synonyms and rules are learned from examples. A shorter prompt means less compute per message on small hardware.
Trade-off: when the catalog changes, the model must be retrained (about 8 minutes on the test machine).

**2. One prompt definition for training and serving.**
`ordine.kisa_promptu()` is the single source of the short prompt; the trainer imports it. A small difference
between the training prompt and the serving prompt would silently lower accuracy (train/serve skew).

**3. Constrain the output format at decoding time.**
`ordine.py` sends the JSON schema in `response_format`; llama.cpp turns it into a grammar, so the model can only
produce valid JSON with the expected keys.

**4. Never trust the model: validate in code.**
`dogrula()` checks every product code against the catalog and removes invented codes, forces the catalog unit,
flags products that are not in the catalog for a human, adds a clarifying question when a quantity is missing,
and clears the delivery date when there is no order. The model proposes; deterministic code decides what can
enter an order.

**5. Let code do the calendar.**
The model recognises date expressions ("per giovedì", "dopodomani", "il solito di martedì") but a 0.5B model is
unreliable at calendar arithmetic: in the evaluation the raw model got the date right in 73% of synthetic
messages. `tarih_coz()` resolves the expression deterministically from the message and today's date and overrides
the model's value (with a warning in `avvisi`). With it, date accuracy is 100% on both test sets.

**6. Teach the model when there is no order.**
The first version was trained only on messages that contained an order, so a plain "Buongiorno" from a customer
with a usual order returned that usual order. The generator now adds greetings and thank-you messages with an
empty order (103 of 1,500 training examples), and the test battery has two regression tests for it (T11, T12).

**7. Backend behind a standard API.**
The order service only knows an OpenAI-compatible URL (`LLM_API`). The same code runs against llama.cpp,
Ollama, or an MLX server on Apple Silicon; switching the backend is a configuration change, not a code change.
`KISA_PROMPT=1` selects the fine-tuned model's short prompt.

**8. Measure the model and the system separately.**
Two test sets: 60 held-out synthetic messages (same generator, unseen messages) and 12 hand-written messages with
a fixed reference date (2026-12-07) so that results are reproducible. Every model output is scored twice: raw,
and after the validator. The raw score shows what the model learned; the validated score is what a user sees.

## 4. Output format

Italian keys, one line per product:

```json
{"cliente": "Bar Roma",
 "righe": [{"testo_originale": "2 casse di acqua naturale", "codice_prodotto": "ACQ-NAT",
            "prodotto": "Acqua naturale 1L (cassa da 12)", "quantita": 2, "unita": "cassa", "in_catalogo": true}],
 "data_consegna": "2026-12-08", "note": null, "domanda_chiarimento": null, "avvisi": []}
```

## 5. Results (measured)

Test machine: laptop, Intel i7-13700H, 32 GB RAM, NVIDIA RTX 4060 Laptop 8 GB. One training run.

| Model | Test set | Fully correct, raw model | Fully correct, with validator | Prompt tokens |
|---|---|---|---|---|
| Qwen2.5-0.5B, long prompt (no fine-tuning) | synthetic, n=60 | 3% | 5% | 1,320 |
| Qwen2.5-0.5B, long prompt (no fine-tuning) | hand-written, n=12 | 1/12 | 3/12 | 1,352 |
| Qwen2.5-0.5B + LoRA, short prompt | synthetic, n=60 | 62% | **95%** | 108 |
| Qwen2.5-0.5B + LoRA, short prompt | hand-written, n=12 | 7/12 | **12/12** | 140 |
| Same model as GGUF q8_0 in llama-server (`run_tests.py`) | hand-written, n=12 | | **12/12** | 140 |

- Raw fine-tuned model, by field (synthetic): valid JSON 100%, products and quantities 90%, date 73%, question 95%.
  The validator mainly fixes dates and missing questions, and removes invented product codes.
- Training: LoRA r=16 on all attention and MLP projections, 8.8 M trainable parameters (1.75%), 1,500 examples,
  2 epochs, 376 steps, 491 s. Training loss 1.69 to 0.004; validation loss 0.006.
- Serving: 0.2 to 1.1 s per message after the model is loaded (average 0.6 s over the 12 tests).
- Weight analysis: the relative change is larger in the last third of the layers (2.19% on average) than in the
  first third (1.75%); the largest single changes are layer 22 `q_proj` (3.41%) and layer 21 `gate_proj` (3.31%);
  `down_proj` changes least (1.01%). On a correction example ("... 3 latte di pelati ... Anzi, di pomodori pelati
  mettine 2 invece di 3") the fine-tuned model, when writing the quantity, attends most to the corrected "2"
  (0.32 of its attention inside the message); the base model attends most to the original "3" (0.18).

## 6. Why a 0.5B model

The model has to run on an ordinary office PC and be trained on the available hardware: one 8 GB laptop GPU.
On this GPU 0.5B trains in bf16 in about 8 minutes; by memory estimate (not measured) 1.5B also fits, while a 7B
model needs 4-bit QLoRA and does not fit cleanly (about 8 GB needed, about 6.7 GB free).
The 0.5B result is the lower bound: the same pipeline, unchanged, can be run on a bigger model when more memory is
available (for example Apple Silicon with 32 GB or more unified memory, using MLX or Ollama). The next step is to
run the same test battery on 1.5B and larger models and pick the smallest model that meets the target accuracy.

## 7. Known limits and next steps

| Limit | Planned fix |
|---|---|
| Raw model invents product codes for unknown products (e.g. "VIR-RED" for "vino rosso") | Validator already removes them; add more off-catalog examples to the data |
| Date resolver knows only Italian weekdays, domani/dopodomani/tomorrow and d/m | Extend the rules as new expressions appear in real messages |
| Test data comes from the same generator as training data | Collect and anonymise real messages for a held-out test set |
| One training run per configuration; run-to-run variance not measured | Repeat training with several seeds |
| Catalog change needs retraining | Retrain automatically (about 8 min), or hybrid: retrieve the relevant catalog rows into the prompt |
