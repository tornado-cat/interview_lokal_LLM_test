"""Elle yazılmış LoRA eğitim döngüsü (Trainer kullanılmaz, her adım görünür).

Model kısa prompt + mesajdan hedef JSON'u üretmeyi öğrenir. Kayıp sadece cevap token'larında hesaplanır.
Çıktı: outputs/lora (adaptör), outputs/loss_curve.png, outputs/loss_history.json
Kullanım: python train.py [--hizli] [--epok 2] [--lr 2e-4] [--rank 16]
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CIKTI, LORA_KLASORU, MAVI, MODEL_ADI, TURUNCU, VERI, grafik_stili, hedef_metni, mesajlar


def oku(yol):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def kodla(tok, ornek):
    """Prompt token'ları -100 ile maskelenir; model sadece cevaptan öğrenir."""
    prompt = tok.apply_chat_template(mesajlar(ornek, kisa=True), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(hedef_metni(ornek["hedef"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def yigin(parcalar, pad_id, cihaz):
    uzun = max(len(i) for i, _ in parcalar)
    ids = torch.full((len(parcalar), uzun), pad_id)
    etiket = torch.full((len(parcalar), uzun), -100)
    maske = torch.zeros((len(parcalar), uzun), dtype=torch.long)
    for j, (i, e) in enumerate(parcalar):
        ids[j, : len(i)] = torch.tensor(i)
        etiket[j, : len(e)] = torch.tensor(e)
        maske[j, : len(i)] = 1
    return ids.to(cihaz), etiket.to(cihaz), maske.to(cihaz)


@torch.no_grad()
def dogrulama_kaybi(model, parcalar, pad_id, cihaz, bs):
    model.eval()
    toplam, say = 0.0, 0
    for k in range(0, len(parcalar), bs):
        ids, et, ms = yigin(parcalar[k : k + bs], pad_id, cihaz)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cihaz == "cuda"):
            toplam += model(input_ids=ids, attention_mask=ms, labels=et).loss.item()
        say += 1
    model.train()
    return toplam / say


def kayip_grafigi(kayit, rank):
    """loss_history.json içeriğinden kayıp eğrisini çizer (yeniden eğitmeden: python train.py --grafik)."""
    plt, _ = grafik_stili()
    k = kayit["egitim"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k, color=MAVI, alpha=0.25, linewidth=1, label="training loss (per step)")
    p = 10
    ort = [sum(k[i - p : i]) / p for i in range(p, len(k) + 1)]
    ax.plot(range(p - 1, len(k)), ort, color=MAVI, label=f"training loss ({p}-step average)")
    if kayit["dogrulama"]:
        ax.plot([x - 1 for x, _ in kayit["dogrulama"]], [y for _, y in kayit["dogrulama"]], "o-", color=TURUNCU,
                markersize=6, markeredgecolor="white", markeredgewidth=1.5, label="validation loss (40 held-out messages)")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (log scale)")
    ax.set_title(f"LoRA r={rank} on Qwen2.5-0.5B: {kayit['adim']} steps, {kayit['sure_sn'] / 60:.1f} min on {kayit['cihaz']}", loc="left")
    ax.legend()
    fig.savefig(CIKTI / "loss_curve.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true", help="40 adım, duman testi")
    ap.add_argument("--epok", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--mikro", type=int, default=2, help="GPU'ya tek seferde giren örnek; bs/mikro adım gradyan biriktirilir")
    ap.add_argument("--grafik", action="store_true", help="eğitmeden, loss_history.json'dan grafiği yeniden çiz")
    a = ap.parse_args()
    if a.grafik:
        kayip_grafigi(json.loads((CIKTI / "loss_history.json").read_text(encoding="utf-8")), a.rank)
        return

    torch.manual_seed(0)
    random.seed(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 sadece destekleyen GPU'da; CPU'da float32
    dtype = torch.bfloat16 if cihaz == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"cihaz: {cihaz}, dtype: {dtype}, torch {torch.__version__}")

    tok = AutoTokenizer.from_pretrained(MODEL_ADI)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ADI, torch_dtype=dtype).to(cihaz)
    yap = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, yap)
    model.print_trainable_parameters()

    train = [kodla(tok, o) for o in oku(VERI / "train.jsonl")]
    dog = [kodla(tok, o) for o in oku(VERI / "test.jsonl")[:40]]  # doğrulama kaybı için küçük dilim
    print(f"train: {len(train)} örnek, en uzun {max(len(i) for i, _ in train)} token")

    adim_epok = math.ceil(len(train) / a.bs)
    toplam_adim = 40 if a.hizli else adim_epok * a.epok
    isinma = max(1, toplam_adim // 20)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    oran = lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / max(1, toplam_adim - isinma)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, oran)

    model.train()
    kayiplar, dog_kayiplar = [], []
    t0 = time.time()
    adim = 0
    while adim < toplam_adim:
        random.shuffle(train)
        for k in range(0, len(train), a.bs):
            if adim >= toplam_adim:
                break
            # 8 GB VRAM'de 151k'lık sözlük logit'leri büyük; Windows taşan belleği RAM'e atıp çok yavaşlıyor.
            # Bu yüzden batch mikro parçalara bölünür, gradyan biriktirilir (efektif batch değişmez).
            parca = train[k : k + a.bs]
            kayip = 0.0
            for m in range(0, len(parca), a.mikro):
                ids, et, ms = yigin(parca[m : m + a.mikro], tok.pad_token_id, cihaz)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cihaz == "cuda"):
                    k_m = model(input_ids=ids, attention_mask=ms, labels=et).loss * len(ids) / len(parca)
                k_m.backward()
                kayip += k_m.detach()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            kayiplar.append(kayip.item())
            adim += 1
            if adim % 10 == 0 or adim == 1:
                print(f"adım {adim}/{toplam_adim}  kayıp {kayip.item():.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
            if adim % 50 == 0 or adim == toplam_adim:
                dk = dogrulama_kaybi(model, dog, tok.pad_token_id, cihaz, a.mikro)
                dog_kayiplar.append((adim, dk))
                print(f"  doğrulama kaybı: {dk:.4f}", flush=True)

    sure = time.time() - t0
    CIKTI.mkdir(exist_ok=True)
    model.save_pretrained(LORA_KLASORU)
    tok.save_pretrained(LORA_KLASORU)
    with open(CIKTI / "loss_history.json", "w", encoding="utf-8") as f:
        json.dump({"egitim": kayiplar, "dogrulama": dog_kayiplar, "sure_sn": round(sure, 1), "adim": toplam_adim,
                   "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu"}, f)

    kayip_grafigi(json.loads((CIKTI / "loss_history.json").read_text(encoding="utf-8")), a.rank)
    print(f"bitti: {sure:.0f}s, ilk kayıp {kayiplar[0]:.4f}, son 10 ort. {sum(kayiplar[-10:]) / len(kayiplar[-10:]):.4f} -> {LORA_KLASORU}")


if __name__ == "__main__":
    main()
