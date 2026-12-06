"""Temel model (uzun prompt: katalog + kurallar) ile ince ayarlı model (kısa prompt) karşılaştırması.

İki test seti:
  1. data/test.jsonl  (sentetik, eğitimle aynı üretici, görülmemiş mesajlar)
  2. demo_ordini/test_messages.txt + expected.json (elle yazılmış 10 mesaj, üretici dışı)
Çıktı: outputs/evaluation.md, outputs/predictions.jsonl
Kullanım: python evaluate.py [--n 60] [--bs 8]
"""
import argparse
import json
import time
from datetime import date

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CIKTI, DEMO, LORA_KLASORU, MODEL_ADI, VERI, json_ayikla, mesajlar, ordine, puanla

ALANLAR = ["json_gecerli", "satirlar", "tarih", "soru", "tam"]


def demo_testleri():
    """Demo test mesajlarını sentetik örnek biçimine çevirir (bugün sabit: 2026-12-07)."""
    beklenen = json.loads((DEMO / "expected.json").read_text(encoding="utf-8"))
    ornekler = []
    for l in (DEMO / "test_messages.txt").read_text(encoding="utf-8").splitlines():
        if l[:1] != "T":
            continue
        tid, musteri, mesaj = [x.strip() for x in l.split("|", 2)]
        ornekler.append({"id": tid, "cliente": musteri, "bugun": date(2026, 12, 7).isoformat(), "mesaj": mesaj, "beklenen": beklenen[tid]})
    return ornekler


def demo_puanla(tahmin, b):
    """expected.json kuralları: miktarı olan katalog satırları, tarih, soru (null = bakılmaz), katalog dışı ürünler."""
    if not isinstance(tahmin, dict):
        return {"json_gecerli": False, "satirlar": False, "tarih": False, "soru": False, "tam": False}
    righe = [s for s in tahmin.get("righe") or [] if isinstance(s, dict)]
    satir = {s["codice_prodotto"]: float(s["quantita"]) for s in righe if s.get("codice_prodotto") and isinstance(s.get("quantita"), (int, float))}
    disari = " ".join(str(s.get("prodotto") or s.get("testo_originale") or "").lower() for s in righe if not s.get("codice_prodotto"))
    p = {
        "json_gecerli": True,
        "satirlar": satir == {k: float(v) for k, v in b["satirlar"].items()} and all(w in disari for w in b["katalog_disi"]),
        "tarih": tahmin.get("data_consegna") == b["data_consegna"],
        "soru": b["netlestirme"] is None or bool(tahmin.get("domanda_chiarimento")) == b["netlestirme"],
    }
    p["tam"] = all(p.values())
    return p


@torch.no_grad()
def uret(model, tok, ornekler, kisa, bs, cihaz):
    """Sol dolgu ile toplu, açgözlü (greedy) üretim. Döner: (metinler, prompt token ort., saniye)."""
    tok.padding_side = "left"
    promptlar = [tok.apply_chat_template(mesajlar(o, kisa), tokenize=False, add_generation_prompt=True) for o in ornekler]
    ciktilar, uzunluk = [], []
    t0 = time.time()
    for k in range(0, len(promptlar), bs):
        g = tok(promptlar[k : k + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(cihaz)
        uzunluk += g["attention_mask"].sum(1).tolist()
        o = model.generate(**g, max_new_tokens=600, do_sample=False, pad_token_id=tok.pad_token_id)
        ciktilar += tok.batch_decode(o[:, g["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"  {min(k + bs, len(promptlar))}/{len(promptlar)}", flush=True)
    if cihaz == "cuda":
        torch.cuda.synchronize()
    return ciktilar, sum(uzunluk) / len(uzunluk), time.time() - t0


def ozet(puanlar):
    return {a: 100 * sum(p[a] for p in puanlar) / len(puanlar) for a in ALANLAR}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if cihaz == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(MODEL_ADI)
    temel = AutoModelForCausalLM.from_pretrained(MODEL_ADI, torch_dtype=dtype).to(cihaz)
    model = PeftModel.from_pretrained(temel, LORA_KLASORU).eval()

    with open(VERI / "test.jsonl", encoding="utf-8") as f:
        sentetik = [json.loads(l) for l in f][: a.n]
    demo = demo_testleri()

    sonuc, kayitlar = {}, []
    for ad, kisa in [("Temel model + uzun prompt", False), ("İnce ayarlı + kısa prompt", True)]:
        print(ad)
        for set_adi, ornekler in [("sentetik", sentetik), ("demo", demo)]:
            if kisa:
                metinler, uzun, sure = uret(model, tok, ornekler, True, a.bs, cihaz)
            else:
                with model.disable_adapter():  # aynı ağırlıklar, LoRA kapalı = temel model
                    metinler, uzun, sure = uret(model, tok, ornekler, False, a.bs, cihaz)
            puanlar, dogrulanmis = [], []
            for o, m in zip(ornekler, metinler):
                t = json_ayikla(m)
                pf = (lambda x: demo_puanla(x, o["beklenen"])) if set_adi == "demo" else (lambda x: puanla(x, o["hedef"]))
                p = pf(t)
                # Aynı çıktı, demodaki doğrulayıcıdan geçmiş hali (kod kontrolü + takvimle tarih)
                d = ordine.dogrula(json.loads(json.dumps(t)), ordine.katalog_yukle(), o["mesaj"], date.fromisoformat(o["bugun"])) if isinstance(t, dict) else None
                puanlar.append(p)
                dogrulanmis.append(pf(d))
                kayitlar.append({"model": ad, "set": set_adi, "id": o.get("id"), "cliente": o["cliente"], "bugun": o["bugun"],
                                 "mesaj": o["mesaj"], "hedef": o.get("hedef") or o.get("beklenen"), "ham_cikti": m, "puan": p, "puan_dogrulayici": dogrulanmis[-1]})
            sonuc[(ad, set_adi)] = {**ozet(puanlar), "prompt_token": uzun, "sn_ornek": sure / len(ornekler), "n": len(ornekler)}
            sonuc[(ad + " + doğrulayıcı", set_adi)] = {**ozet(dogrulanmis), "prompt_token": uzun, "sn_ornek": sure / len(ornekler), "n": len(ornekler)}

    CIKTI.mkdir(exist_ok=True)
    with open(CIKTI / "predictions.jsonl", "w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")

    gpu = torch.cuda.get_device_name(0) if cihaz == "cuda" else "CPU"
    satirlar = [f"# Değerlendirme: {MODEL_ADI}", "",
                f"Donanım: {gpu}, bf16, açgözlü üretim, batch {a.bs}. Süre = toplu üretimde örnek başına ortalama.", "",
                "| Model | Test seti | n | Geçerli JSON | Satırlar | Tarih | Soru | Tam doğru | Prompt token | sn/örnek |",
                "|---|---|---|---|---|---|---|---|---|---|"]
    for (ad, set_adi), s in sonuc.items():
        satirlar.append(f"| {ad} | {set_adi} | {s['n']} | {s['json_gecerli']:.0f}% | {s['satirlar']:.0f}% | {s['tarih']:.0f}% | "
                        f"{s['soru']:.0f}% | **{s['tam']:.0f}%** | {s['prompt_token']:.0f} | {s['sn_ornek']:.2f} |")
    satirlar += ["", "- Satırlar: katalog kodu + miktar kümesi ve katalog dışı ürün sayısı birebir aynı.",
                 "- Soru: netleştirme sorusu gerektiğinde soruldu mu, gerekmediğinde sorulmadı mı.",
                 "- + doğrulayıcı: aynı model çıktısı, demo_ordini/ordine.py dogrula() sonrası (katalog kontrolü, eksik miktar sorusu, takvimle tarih).",
                 "- demo: demo_ordini'deki elle yazılmış 12 mesaj, bugün = 2026-12-07; eğitim üreticisinden gelmez."]
    (CIKTI / "evaluation.md").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    print("\n".join(satirlar))


if __name__ == "__main__":
    main()
