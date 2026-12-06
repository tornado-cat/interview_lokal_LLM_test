"""Ağırlık deneyleri: LoRA ince ayarı modelin neresini, ne kadar değiştirdi?

  yapi     : mimari ve parametre sayıları
  harita   : katman x modül bazında göreli değişim ||B·A·ölçek|| / ||W||  -> outputs/lora_heatmap.png
  olcek    : LoRA etkisini 0..2 ile çarp, doğruluğu ölç               -> outputs/lora_scale_sweep.png
  ablasyon : tek tek katmanların LoRA'sını kapat (yavaş, --ablasyon ile) -> outputs/layer_ablation.png
  dikkat   : "anzi" düzeltmesinde yeni miktarı üretirken model mesajın neresine bakıyor -> outputs/attention_map.png
Kullanım: python analyze_weights.py [--ablasyon] [--n 24]
"""
import argparse
import json

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import uret
from common import CIKTI, LORA_KLASORU, MAVI, MODEL_ADI, VERI, grafik_stili, hedef_metni, json_ayikla, mesajlar, puanla

plt, SIRALI_HARITA = grafik_stili()

MODULLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_katmanlari(model):
    """{(katman_no, modül_adı): LoraLayer}"""
    sonuc = {}
    for ad, m in model.named_modules():
        if isinstance(m, LoraLayer) and ".layers." in ad:
            sonuc[(int(ad.split(".layers.")[1].split(".")[0]), ad.split(".")[-1])] = m
    return sonuc


def yapi(model, katmanlar):
    c = model.config
    print(f"\n== YAPI: {MODEL_ADI}")
    print(f"katman {c.num_hidden_layers}, gizli boyut {c.hidden_size}, MLP {c.intermediate_size}, "
          f"dikkat başı {c.num_attention_heads} (KV başı {c.num_key_value_heads}, GQA), sözlük {c.vocab_size}, "
          f"gömme paylaşımlı: {c.tie_word_embeddings}")
    gruplar = {"gömme": 0, "dikkat": 0, "mlp": 0, "norm": 0, "lora": 0}
    for ad, p in model.named_parameters():
        g = "lora" if "lora_" in ad else "gömme" if "embed" in ad else "dikkat" if "self_attn" in ad else "mlp" if "mlp" in ad else "norm"
        gruplar[g] += p.numel()
    temel = sum(v for k, v in gruplar.items() if k != "lora")
    for k, v in gruplar.items():
        print(f"  {k:7s} {v / 1e6:8.2f} M  ({100 * v / temel:.2f}% temel modele göre)")
    m = katmanlar[(0, "q_proj")]
    print(f"LoRA: r={m.r['default']}, ölçek alpha/r={m.scaling['default']}, {len(katmanlar)} modül")


def harita(katmanlar, n_katman):
    oran = torch.zeros(n_katman, len(MODULLER))
    for (i, ad), m in katmanlar.items():
        A = m.lora_A["default"].weight.float()
        B = m.lora_B["default"].weight.float()
        delta = (B @ A) * m.scaling["default"]
        oran[i, MODULLER.index(ad)] = (delta.norm() / m.base_layer.weight.float().norm()).item()
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(100 * oran.numpy(), aspect="auto", cmap=SIRALI_HARITA, vmin=0)
    fig.colorbar(im, ax=ax, label="relative change ||ΔW|| / ||W||  (%)", shrink=0.8)
    ax.set_xticks(range(len(MODULLER)), MODULLER, rotation=45)
    ax.set_yticks(range(0, n_katman, 2))
    ax.set_ylabel("transformer layer (0 = closest to input)")
    ax.grid(False)
    ax.set_title("Where LoRA changed the weights", loc="left")
    fig.savefig(CIKTI / "lora_heatmap.png")
    plt.close(fig)
    sirali = sorted(((oran[i, j].item(), i, MODULLER[j]) for i in range(n_katman) for j in range(len(MODULLER))), reverse=True)
    print("\n== HARİTA: en çok değişen 5 (katman, modül)")
    for v, i, ad in sirali[:5]:
        print(f"  katman {i:2d} {ad:9s} {100 * v:.2f}%")
    print("  katman ortalaması (ilk/orta/son üçte bir):",
          [round(100 * oran[s].mean().item(), 2) for s in (slice(0, n_katman // 3), slice(n_katman // 3, 2 * n_katman // 3), slice(2 * n_katman // 3, None))])
    print("  modül ortalaması:", {ad: round(100 * oran[:, j].mean().item(), 2) for j, ad in enumerate(MODULLER)})
    return oran


def dogruluk(model, tok, ornekler, cihaz):
    metinler, _, _ = uret(model, tok, ornekler, True, 8, cihaz)
    return 100 * sum(puanla(json_ayikla(m), o["hedef"])["tam"] for o, m in zip(ornekler, metinler)) / len(ornekler)


def olcek_ayarla(katmanlar, carpan, orijinal, sadece=None):
    for k, m in katmanlar.items():
        m.scaling["default"] = orijinal[k] * (carpan if sadece is None or k[0] == sadece else 1.0)


def olcek(model, tok, katmanlar, ornekler, cihaz):
    orijinal = {k: m.scaling["default"] for k, m in katmanlar.items()}
    carpanlar = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    sonuc = []
    print("\n== ÖLÇEK: LoRA çarpanı -> tam doğru (kısa prompt)")
    for c in carpanlar:
        olcek_ayarla(katmanlar, c, orijinal)
        sonuc.append(dogruluk(model, tok, ornekler, cihaz))
        print(f"  x{c}: {sonuc[-1]:.0f}%")
    olcek_ayarla(katmanlar, 1.0, orijinal)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(carpanlar, sonuc, "o-", color=MAVI, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for c, v in zip(carpanlar, sonuc):
        ax.annotate(f"{v:.0f}%", (c, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#191919")
    ax.axvline(1.0, color="#c2c2c2", linewidth=1, linestyle="--")
    ax.set_xlabel("LoRA scale multiplier (0 = base model, 1 = as trained)")
    ax.set_ylabel("fully correct, raw model (%)")
    ax.set_ylim(0, max(sonuc) + 15)
    ax.set_title(f"Turning the adapter up and down (n={len(ornekler)} test messages)", loc="left")
    fig.savefig(CIKTI / "lora_scale_sweep.png")
    plt.close(fig)


def ablasyon(model, tok, katmanlar, ornekler, cihaz, n_katman):
    orijinal = {k: m.scaling["default"] for k, m in katmanlar.items()}
    sonuc = []
    print("\n== ABLASYON: tek katmanın LoRA'sı kapalı -> tam doğru")
    for i in range(n_katman):
        olcek_ayarla(katmanlar, 0.0, orijinal, sadece=i)
        sonuc.append(dogruluk(model, tok, ornekler, cihaz))
        print(f"  katman {i}: {sonuc[-1]:.0f}%")
    olcek_ayarla(katmanlar, 1.0, orijinal)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(n_katman), sonuc, color=MAVI, width=0.8)
    ax.set_xlabel("layer whose LoRA is switched off")
    ax.set_ylabel("fully correct, raw model (%)")
    fig.savefig(CIKTI / "layer_ablation.png")
    plt.close(fig)


def anzi_ornegi(test):
    """Testte 'anzi' ile miktarı değişen ilk satırı bulur."""
    for o in test:
        if "anzi" not in o["mesaj"].lower():
            continue
        for s in o["hedef"]["righe"]:
            if s["quantita"] is not None and s["testo_originale"] != "il solito" and str(s["quantita"]) not in s["testo_originale"].split():
                return o, s
    raise RuntimeError("testte anzi örneği yok")


@torch.no_grad()
def dikkat(tok, test, cihaz, dtype):
    o, s = anzi_ornegi(test)
    prompt = tok.apply_chat_template(mesajlar(o, kisa=True), tokenize=False, add_generation_prompt=True)
    hedef = hedef_metni(o["hedef"])
    tam = prompt + hedef
    # Düzeltilmiş miktarın hedefteki yeri: o satırın "quantita":N kısmı
    satir_bas = len(prompt) + hedef.index(json.dumps(s["testo_originale"], ensure_ascii=False))
    rakam_kar = tam.index(f'"quantita":{s["quantita"]}', satir_bas) + len('"quantita":')
    mesaj_bas = prompt.rindex(o["mesaj"])
    mesaj_son = mesaj_bas + len(o["mesaj"])

    kod = tok(tam, return_offsets_mapping=True, add_special_tokens=False)
    ofs = kod["offset_mapping"]
    rakam_tok = next(i for i, (a, b) in enumerate(ofs) if a <= rakam_kar < b)
    sorgu = rakam_tok - 1  # bu konumdaki dikkat, rakamı tahmin eder
    mesaj_tok = [i for i, (a, b) in enumerate(ofs) if a >= mesaj_bas and b <= mesaj_son]
    etiketler = [tam[ofs[i][0] : ofs[i][1]] for i in mesaj_tok]

    # Dikkat ağırlıklarını almak için "eager" dikkat gerekir (sdpa ağırlık döndürmez)
    temel = AutoModelForCausalLM.from_pretrained(MODEL_ADI, torch_dtype=dtype, attn_implementation="eager").to(cihaz)
    model = PeftModel.from_pretrained(temel, LORA_KLASORU).eval()
    ids = torch.tensor([kod["input_ids"]], device=cihaz)
    haritalar = {}
    with model.disable_adapter():
        haritalar["base model (LoRA off)"] = model(input_ids=ids, output_attentions=True).attentions
    haritalar["fine-tuned (LoRA on)"] = model(input_ids=ids, output_attentions=True).attentions

    fig, eksen = plt.subplots(2, 1, figsize=(max(8, len(mesaj_tok) * 0.3), 8))
    print(f"\n== DİKKAT: mesaj: {o['mesaj']!r}")
    print(f"  satır {s['testo_originale']!r} -> doğru miktar {s['quantita']}; sorgu token {tam[ofs[sorgu][0]:ofs[sorgu][1]]!r}")
    for ax, (ad, att) in zip(eksen, haritalar.items()):
        # katman x mesaj token'ı, başlar üzerinden ortalama
        m = torch.stack([a[0, :, sorgu, mesaj_tok].float().mean(0) for a in att]).cpu()
        m = m / m.sum(1, keepdim=True)  # her katmanda mesaj içi dağılım
        ax.imshow(m.numpy(), aspect="auto", cmap=SIRALI_HARITA, vmin=0)
        ax.grid(False)
        ax.set_xticks(range(len(etiketler)))
        ax.set_xticklabels([e.replace("\n", "⏎") for e in etiketler], rotation=90, fontsize=8)
        ax.set_ylabel("layer")
        ax.set_title(f"{ad}: attention over the message while writing quantita = {s['quantita']}", loc="left")
        son = m[len(att) // 2 :].mean(0)  # ikinci yarı katmanlar
        en = son.topk(5).indices.tolist()
        # Qwen rakamları tek tek böler; hangi "0" olduğu bağlamla gösterilir
        baglam = lambda i: "".join(etiketler[max(0, i - 3) : i]) + "[" + etiketler[i] + "]" + "".join(etiketler[i + 1 : i + 3])
        print(f"  {ad}: ikinci yarı katmanlarda en çok bakılan:")
        for i in en:
            print(f"    {son[i].item():.3f}  {baglam(i)!r}")
    fig.savefig(CIKTI / "attention_map.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablasyon", action="store_true", help="katman ablasyonu (yavaş)")
    ap.add_argument("--n", type=int, default=24, help="ölçek/ablasyon için test örneği")
    a = ap.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if cihaz == "cuda" else torch.float32
    CIKTI.mkdir(exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ADI)
    temel = AutoModelForCausalLM.from_pretrained(MODEL_ADI, torch_dtype=dtype).to(cihaz)
    model = PeftModel.from_pretrained(temel, LORA_KLASORU).eval()
    katmanlar = lora_katmanlari(model)
    n_katman = model.config.num_hidden_layers
    with open(VERI / "test.jsonl", encoding="utf-8") as f:
        test = [json.loads(l) for l in f]

    yapi(model, katmanlar)
    harita(katmanlar, n_katman)
    olcek(model, tok, katmanlar, test[: a.n], cihaz)
    if a.ablasyon:
        ablasyon(model, tok, katmanlar, test[: a.n], cihaz, n_katman)
    del model, temel
    torch.cuda.empty_cache() if cihaz == "cuda" else None
    dikkat(tok, test, cihaz, dtype)
    print("\nPNG'ler:", sorted(p.name for p in CIKTI.glob("*.png")))


if __name__ == "__main__":
    main()
