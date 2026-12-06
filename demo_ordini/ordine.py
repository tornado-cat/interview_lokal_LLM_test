"""Yerel LLM ile İtalyanca sipariş mesajını yapılandırılmış JSON'a çeviren çekirdek modül.

Model llama.cpp (llama-server) ile yerelde çalışır; OpenAI uyumlu /v1/chat/completions
uç noktası kullanılır. Bulut yok, veri makineden çıkmaz.
Sadece Python standart kütüphanesi kullanılır.
"""
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
API = os.environ.get("LLM_API", "http://127.0.0.1:8080/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen")
KISA_PROMPT = os.environ.get("KISA_PROMPT") == "1"  # 1 = ince ayarlı model, kısa prompt
GUNLER = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]

SEMA = {
    "type": "object",
    "properties": {
        "cliente": {"type": "string"},
        "righe": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "testo_originale": {"type": "string"},
                    "codice_prodotto": {"type": ["string", "null"]},
                    "prodotto": {"type": "string"},
                    "quantita": {"type": ["number", "null"]},
                    "unita": {"type": ["string", "null"]},
                    "in_catalogo": {"type": "boolean"},
                },
                "required": ["testo_originale", "codice_prodotto", "prodotto", "quantita", "unita", "in_catalogo"],
            },
        },
        "data_consegna": {"type": ["string", "null"]},
        "note": {"type": ["string", "null"]},
        "domanda_chiarimento": {"type": ["string", "null"]},
    },
    "required": ["cliente", "righe", "data_consegna", "note", "domanda_chiarimento"],
}


def katalog_yukle(yol=KLASOR / "catalog.csv"):
    with open(yol, encoding="utf-8") as f:
        return {r["codice"]: r for r in csv.DictReader(f)}


def abituali_yukle(yol=KLASOR / "ordini_abituali.json"):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def sistem_promptu(katalog, musteri, abituali, bugun):
    satirlar = "\n".join(
        f"- {k} | {r['prodotto']} | unità: {r['unita']} | sinonimi: {r['sinonimi']}"
        for k, r in katalog.items()
    )
    gecmis = abituali.get(musteri)
    gecmis_metni = json.dumps(gecmis, ensure_ascii=False) if gecmis else "nessuno"
    gun = GUNLER[bugun.weekday()]
    return f"""You turn order messages from Ho.Re.Ca. customers (bars, restaurants, hotels) of an Italian food distributor into structured JSON.
Messages are mostly Italian, sometimes mixed with English, with typos, abbreviations and casual language.

Today is {bugun.isoformat()} ({gun}). Customer: {musteri}.
This customer's usual orders (ordini abituali): {gecmis_metni}

PRODUCT CATALOG (code | name | unit | synonyms):
{satirlar}

RULES
1. One item in "righe" for each product requested. "testo_originale" = the exact words used by the customer.
2. Match each product to the catalog, tolerating typos and abbreviations (e.g. "mozarela" = MOZ-FDL, "nat." = naturale, "frizz." = frizzante, "cs" = cassa).
   Set "codice_prodotto" to the catalog code and "prodotto" to the catalog name, "in_catalogo": true.
3. If a product is NOT in the catalog, never invent a code: "codice_prodotto": null, "prodotto" = the customer's words, "in_catalogo": false.
4. "quantita" is a number. Use the catalog unit for "unita". If the quantity is not stated, "quantita": null.
5. If the customer corrects himself ("anzi", "invece di", "no, metti..."), keep ONLY the final quantity.
6. "il solito" / "come sempre" means the usual order above for that weekday: copy those items.
7. Convert relative dates to YYYY-MM-DD using today's date ("domani" = tomorrow, "giovedì" = next Thursday). If no date is given, null.
8. "note": delivery times, gate, access or other instructions, in short Italian. Otherwise null.
9. If something essential is ambiguous (which product, missing quantity), DO NOT guess: write a short polite question in Italian in "domanda_chiarimento". Otherwise null.
   Example: "un po' di prosciutto" is ambiguous (crudo or cotto? how many kg?).
10. "cliente" = the customer name given above.
11. If the message contains no order (only a greeting or a thank-you), "righe" is empty. Never add the usual order unless the customer asks for it.
Answer with JSON only."""


def kisa_promptu(musteri, abituali, bugun):
    """İnce ayarlı model için (KISA_PROMPT=1): katalog ve kurallar ağırlıklarda.
    Eğitimdeki prompt ile birebir aynı olmalı (ince_ayar/common.py bu fonksiyonu kullanır)."""
    gecmis = abituali.get(musteri)
    gecmis_metni = json.dumps(gecmis, ensure_ascii=False) if gecmis else "nessuno"
    return f"Ordine -> JSON. Oggi: {bugun.isoformat()} ({GUNLER[bugun.weekday()]}). Cliente: {musteri}. Abituali: {gecmis_metni}"


def _istek(govde, zaman_asimi):
    req = urllib.request.Request(
        API.rstrip("/") + "/chat/completions",
        data=json.dumps(govde).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=zaman_asimi) as r:
        return json.loads(r.read().decode("utf-8"))


def llm_cagir(mesajlar, zaman_asimi=180):
    govde = {"model": MODEL, "messages": mesajlar, "temperature": 0, "max_tokens": 900}
    denemeler = [
        {"response_format": {"type": "json_schema", "json_schema": {"name": "ordine", "schema": SEMA}}},
        {"response_format": {"type": "json_object", "schema": SEMA}},
        {"response_format": {"type": "json_object"}},
    ]
    son_hata = None
    for ek in denemeler:
        try:
            return _istek({**govde, **ek}, zaman_asimi)
        except urllib.error.HTTPError as e:  # sunucu bu formatı desteklemiyorsa sıradakini dene
            son_hata = e
            continue
    raise RuntimeError(f"LLM sunucusu isteği kabul etmedi: {son_hata}")


def _json_ayikla(metin):
    metin = metin.strip()
    if metin.startswith("```"):
        metin = metin.strip("`").split("\n", 1)[1] if "\n" in metin else metin
    bas, son = metin.find("{"), metin.rfind("}")
    return json.loads(metin[bas : son + 1])


def tarih_coz(mesaj, bugun):
    """Mesajdaki teslim ifadesini takvimle hesaplar; ifade yoksa None.
    Model gün aritmetiğinde zayıf: hangi gün olduğunu kod hesaplar.
    shortcut: sadece İtalyanca gün adları, domani/dopodomani/tomorrow ve g/a biçimi; yeni ifadeler gelirse buraya ekle."""
    m = mesaj.lower()
    t = re.search(r"\b(\d{1,2})/(\d{1,2})\b", m)
    if t:
        try:
            d = date(bugun.year, int(t[2]), int(t[1]))
            return (d if d >= bugun else d.replace(year=bugun.year + 1)).isoformat()
        except ValueError:
            return None
    if "dopodomani" in m:
        return (bugun + timedelta(days=2)).isoformat()
    if re.search(r"\b(domani|tomorrow)\b", m):
        return (bugun + timedelta(days=1)).isoformat()
    for i, g in enumerate(GUNLER):
        kalip = g[:-1] + "[iì]" if g.endswith("ì") else g  # "venerdi" yazımı da kabul
        if re.search(r"\b" + kalip + r"\b", m):
            ileri = (i - bugun.weekday()) % 7 or 7  # bugünün adı geçerse bir hafta sonrası
            return (bugun + timedelta(days=ileri)).isoformat()
    return None


def dogrula(sonuc, katalog, mesaj=None, bugun=None):
    """Model çıktısını kodla kontrol eder. Modele körü körüne güvenmeyiz."""
    uyarilar = []
    for s in sonuc.get("righe", []):
        kod = s.get("codice_prodotto")
        if kod and kod not in katalog:
            uyarilar.append(f"Model returned a code that is not in the catalog ({kod}); code removed.")
            s["codice_prodotto"], s["in_catalogo"] = None, False
        elif kod:
            s["prodotto"] = katalog[kod]["prodotto"]
            s["in_catalogo"] = True
            if s.get("unita") != katalog[kod]["unita"]:
                s["unita"] = katalog[kod]["unita"]
        else:
            s["in_catalogo"] = False
            metin = (s.get("testo_originale") or s.get("prodotto") or "").lower()
            adaylar = [k for k, r in katalog.items() if any(w in r["prodotto"].lower() for w in metin.split() if len(w) > 4)]
            s["codici_possibili"] = adaylar[:3]
        if s.get("quantita") is not None:
            try:
                s["quantita"] = float(s["quantita"])
                if s["quantita"].is_integer():
                    s["quantita"] = int(s["quantita"])
            except (TypeError, ValueError):
                s["quantita"] = None
        if s["in_catalogo"] is False:
            uyarilar.append(f"Not in catalog: \"{s.get('testo_originale') or s.get('prodotto')}\" (not added to the order, needs a human check).")
        if s.get("quantita") is None:
            uyarilar.append(f"Quantity missing: {s.get('prodotto')}.")
    if any(s.get("quantita") is None for s in sonuc.get("righe", [])) and not sonuc.get("domanda_chiarimento"):
        sonuc["domanda_chiarimento"] = "Potrebbe indicarci le quantità mancanti? Grazie!"
        uyarilar.append("Quantity was missing and the model asked nothing; the validator added a question.")
    if not sonuc.get("righe"):
        sonuc["data_consegna"] = None  # sipariş yoksa teslim de yok
    elif mesaj is not None and bugun is not None:
        hesap = tarih_coz(mesaj, bugun)
        if hesap and hesap != sonuc.get("data_consegna"):
            uyarilar.append(f"Delivery date computed from the message: {hesap} (model said {sonuc.get('data_consegna')}).")
        if hesap:
            sonuc["data_consegna"] = hesap
    sonuc["avvisi"] = uyarilar
    return sonuc


def analiz_et(mesaj, musteri="Cliente", bugun=None, katalog=None, abituali=None):
    katalog = katalog or katalog_yukle()
    abituali = abituali if abituali is not None else abituali_yukle()
    bugun = bugun or date.today()
    mesajlar = [
        {"role": "system", "content": kisa_promptu(musteri, abituali, bugun) if KISA_PROMPT else sistem_promptu(katalog, musteri, abituali, bugun)},
        {"role": "user", "content": mesaj},
    ]
    t0 = time.perf_counter()
    yanit = llm_cagir(mesajlar)
    sure = time.perf_counter() - t0
    metin = yanit["choices"][0]["message"]["content"]
    ham = _json_ayikla(metin)
    sonuc = dogrula(json.loads(json.dumps(ham)), katalog, mesaj, bugun)
    sonuc["cliente"] = musteri
    kullanim = yanit.get("usage", {}) or {}
    cikti_token = kullanim.get("completion_tokens")
    return {
        "sonuc": sonuc,
        "ham_model_ciktisi": ham,
        "sure_sn": round(sure, 2),
        "token_sn": round(cikti_token / sure, 1) if cikti_token and sure > 0 else None,
        "model": yanit.get("model", MODEL),
    }


if __name__ == "__main__":
    import sys

    musteri = os.environ.get("MUSTERI", "Bar Roma")
    mesaj = " ".join(sys.argv[1:]) or "Per domani 2 casse di acqua naturale e 5 kg di mozzarella"
    print(json.dumps(analiz_et(mesaj, musteri), ensure_ascii=False, indent=2))
