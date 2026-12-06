"""Sentetik İtalyanca sipariş mesajları + hedef JSON üretir.

Gerçek müşteri verisi kullanılmaz. Her örnek: musteri, bugun, mesaj, hedef (demo_ordini şeması).
Çıktı: data/train.jsonl, data/test.jsonl
Kullanım: python generate_data.py [--train 1500] [--test 150] [--tohum 42]
"""
import argparse
import json
import random
from datetime import date, timedelta

from common import ABITUALI, GUNLER, KATALOG, VERI

# Müşterinin ürün için kullandığı adlar (yazım hatası ayrıca eklenir)
ADLAR = {
    "ACQ-NAT": ["acqua naturale", "acqua nat.", "acqua liscia", "naturale"],
    "ACQ-FRZ": ["acqua frizzante", "acqua frizz.", "acqua gassata", "frizzante"],
    "COC-033": ["coca cola", "coca", "coca-cola"],
    "BIR-MOR": ["birra moretti", "moretti"],
    "CAF-GRA": ["caffè in grani", "caffe in grani", "caffè"],
    "ZUC-BUS": ["zucchero in bustine", "bustine di zucchero", "zucchero"],
    "LAT-INT": ["latte intero", "latte"],
    "PAN-CUC": ["panna da cucina", "panna"],
    "BUR-001": ["burro"],
    "MOZ-FDL": ["mozzarella", "fior di latte", "mozza"],
    "PAR-REG": ["parmigiano", "parmigiano reggiano", "grana"],
    "PRC-CRU": ["prosciutto crudo", "crudo di parma"],
    "PRC-COT": ["prosciutto cotto", "cotto"],
    "SAL-MIL": ["salame milano", "salame"],
    "POM-PEL": ["pomodori pelati", "pelati"],
    "TON-OLI": ["tonno", "tonno all'olio"],
    "OLI-EVO": ["olio evo", "olio extravergine", "olio"],
    "FAR-00": ["farina 00", "farina"],
    "PAT-SUR": ["patatine surgelate", "patatine fritte"],
    "GEL-VAN": ["gelato alla vaniglia", "gelato vaniglia"],
}
ADLAR_EN = {"COC-033": "Coca Cola", "CAF-GRA": "coffee beans", "LAT-INT": "milk", "BUR-001": "butter", "OLI-EVO": "olive oil", "PAT-SUR": "frozen fries", "MOZ-FDL": "mozzarella"}

# Birim -> (tekil, çoğul, kısaltmalar)
BIRIMLER = {
    "cassa": ("cassa", "casse", ["cs"]),
    "cartone": ("cartone", "cartoni", ["ct"]),
    "kg": ("kg", "kg", ["kili", "chili"]),
    "confezione": ("confezione", "confezioni", ["conf."]),
    "litro": ("litro", "litri", ["lt"]),
    "latta": ("latta", "latte", []),
    "tanica": ("tanica", "taniche", []),
    "sacco": ("sacco", "sacchi", []),
    "vaschetta": ("vaschetta", "vaschette", []),
}
BIRIMLER_EN = {"cassa": "cases", "cartone": "boxes", "kg": "kg", "litro": "liters", "tanica": "cans", "sacco": "bags"}

KATALOG_DISI = [("tartufo nero", "kg"), ("rucola", "kg"), ("mascarpone", "kg"), ("limoni", "kg"), ("uova", "cartone"),
                ("vino rosso", "cassa"), ("gorgonzola", "kg"), ("basilico", "kg"), ("ghiaccio", "sacco"), ("pane", "kg")]
# Belirsiz ürünler: hangi ürün olduğu açık değil, satıra eklenmez, soru sorulur
BELIRSIZ = [("un po' di prosciutto", "Prosciutto crudo o cotto? E quanti kg?"),
            ("dell'acqua", "Acqua naturale o frizzante? Quante casse?"),
            ("del formaggio", "Quale formaggio desidera e in che quantità?"),
            ("un po' di salumi", "Quali salumi desidera e in che quantità?")]
NOTLAR = ["consegna prima delle 9", "il cancello apre alle 8:30", "suonare al retro", "consegnare dopo le 15",
          "entrata da via Garibaldi", "lasciare la merce in cucina", "chiamare prima di arrivare", "siamo chiusi dopo le 14"]
MUSTERILER = ["Bar Roma", "Ristorante Da Gino", "Hotel Adriatico", "Pizzeria Bella Napoli", "Pub The Anchor", "Gelateria Polo",
              "Bar Centrale", "Trattoria Il Portico", "Caffè Garibaldi", "Hotel Delta", "Osteria del Ponte", "Pasticceria Dolce Vita"]
SELAM = ["", "", "Buongiorno, ", "Ciao, ", "Salve, ", "Buongiorno! ", "Ciao! "]
KAPANIS = ["", "", " Grazie!", " Grazie mille", " Saluti", " grazie", " Buona giornata"]


def yazim_hatasi(kelime, r):
    """Tek bir harf düşür, çiftle veya yer değiştir."""
    if len(kelime) < 5:
        return kelime
    i = r.randrange(1, len(kelime) - 1)
    islem = r.choice(["dus", "cift", "takas"])
    if islem == "dus":
        return kelime[:i] + kelime[i + 1 :]
    if islem == "cift":
        return kelime[:i] + kelime[i] + kelime[i:]
    return kelime[:i - 1] + kelime[i] + kelime[i - 1] + kelime[i + 1 :]


def bozuk(metin, r, olasilik=0.15):
    return " ".join(yazim_hatasi(k, r) if r.random() < olasilik else k for k in metin.split())


def birim_yaz(birim, miktar, r):
    tekil, cogul, kisa = BIRIMLER[birim]
    if kisa and r.random() < 0.25:
        return r.choice(kisa)
    return tekil if miktar == 1 else cogul


def kalem_metni(kod, miktar, r, ingilizce=False):
    birim = KATALOG[kod]["unita"]
    if ingilizce and kod in ADLAR_EN and birim in BIRIMLER_EN:
        return f"{miktar} {BIRIMLER_EN[birim]} of {ADLAR_EN[kod]}"
    ad = bozuk(r.choice(ADLAR[kod]), r)
    b = birim_yaz(birim, miktar, r)
    kalip = r.choice(["{m} {b} di {a}", "{m} {b} di {a}", "{m} {b} {a}", "{a} {m} {b}"])
    return kalip.format(m=miktar, b=b, a=ad)


def satir(kod, miktar, metin):
    return {"testo_originale": metin, "codice_prodotto": kod, "prodotto": KATALOG[kod]["prodotto"], "quantita": miktar,
            "unita": KATALOG[kod]["unita"], "in_catalogo": True}


def gelecek_gun(bugun, gun_no):
    """Bugünden sonraki ilk o gün (bugün aynı günse bir hafta sonrası)."""
    ileri = (gun_no - bugun.weekday()) % 7 or 7
    return bugun + timedelta(days=ileri)


def tarih_sec(bugun, r):
    """(mesajdaki ifade, YYYY-MM-DD veya None)"""
    tur = r.choices(["yok", "domani", "dopodomani", "gun", "acik"], weights=[3, 4, 1, 3, 1])[0]
    if tur == "yok":
        return "", None
    if tur == "domani":
        return r.choice(["per domani", "x domani", "domani"]), (bugun + timedelta(days=1)).isoformat()
    if tur == "dopodomani":
        return "per dopodomani", (bugun + timedelta(days=2)).isoformat()
    if tur == "gun":
        g = r.randrange(6)  # pazar hariç
        return r.choice(["per ", "x ", "entro "]) + GUNLER[g], gelecek_gun(bugun, g).isoformat()
    t = bugun + timedelta(days=r.randint(2, 10))
    return f"per il {t.day}/{t.month}", t.isoformat()


# Siparişsiz mesajlar: model "her mesajda sipariş var" diye öğrenmesin ve "il solito"yu kendiliğinden kopyalamasın
SELAMLAR = ["Buongiorno", "Buongiorno!", "Ciao", "Ciao!", "Salve", "Buonasera", "Hi!", "Hello", "Buongiorno a tutti"]
KAPANISLAR = ["Grazie mille", "Ok grazie, a presto", "Perfetto, grazie!", "Ricevuto, grazie", "Grazie, buona giornata",
              "Tutto arrivato, grazie", "Thanks!", "Ok perfetto"]
SIPARISSIZ_SORU = "Buongiorno! Cosa desidera ordinare?"


def siparissiz_ornek(r, bugun, musteri):
    if r.random() < 0.5:
        mesaj, soru = r.choice(SELAMLAR), SIPARISSIZ_SORU  # sadece selam: ne istediğini sor
    else:
        mesaj, soru = r.choice(KAPANISLAR), None  # teşekkür/onay: sipariş yok, soru da yok
    hedef = {"cliente": musteri, "righe": [], "data_consegna": None, "note": None, "domanda_chiarimento": soru}
    return {"cliente": musteri, "bugun": bugun.isoformat(), "mesaj": mesaj, "hedef": hedef}


def ornek_uret(r):
    bugun = date(2026, 1, 1) + timedelta(days=r.randrange(730))
    musteri = r.choice(MUSTERILER)
    if r.random() < 0.06:
        # sık siparişi olan müşteriler ağırlıklı: kopyalama hatası en çok onlarda olur
        return siparissiz_ornek(r, bugun, r.choice(list(ABITUALI)) if r.random() < 0.6 else musteri)
    ingilizce = r.random() < 0.1
    tarih_ifade, teslim = tarih_sec(bugun, r)
    righe, parcalar, soru, notlar = [], [], None, None

    # "il solito": sadece sık siparişi olan müşterilerde
    if musteri in ABITUALI and r.random() < 0.35:
        gun = r.choice(list(ABITUALI[musteri]))
        ifade = r.choice([f"il solito di {gun}", f"come sempre, il solito del {gun}", f"Il solito di {gun}"])
        for k in ABITUALI[musteri][gun]:
            righe.append(satir(k["codice_prodotto"], k["quantita"], "il solito"))
        parcalar.append(ifade)
        tarih_ifade, teslim = "", gelecek_gun(bugun, GUNLER.index(gun)).isoformat()

    # Normal kalemler
    adet = r.choice([1, 2, 2, 3, 3, 4]) if not righe else r.choice([0, 0, 1])
    secilen = r.sample([k for k in KATALOG if k not in {s["codice_prodotto"] for s in righe}], adet)
    eksik_miktar = r.random() < 0.08
    for i, kod in enumerate(secilen):
        if eksik_miktar and i == 0:
            ad = bozuk(r.choice(ADLAR[kod]), r)
            metin = r.choice([f"anche {ad}", f"il {ad}", f"un po' di {ad}"])
            righe.append(satir(kod, None, metin))
            soru = f"Quanto {ADLAR[kod][0]} desidera? Grazie!"
        else:
            m = r.choice([1, 1, 2, 2, 3, 4, 5, 6, 10, 12])
            metin = kalem_metni(kod, m, r, ingilizce)
            righe.append(satir(kod, m, metin))
        parcalar.append(metin)

    # Katalog dışı ürün
    if r.random() < 0.12:
        ad, birim = r.choice(KATALOG_DISI)
        m = r.choice([1, 2, 3])
        metin = f"{m} {birim_yaz(birim, m, r) if birim in BIRIMLER else birim} di {ad}"
        righe.append({"testo_originale": metin, "codice_prodotto": None, "prodotto": ad, "quantita": m, "unita": birim, "in_catalogo": False})
        parcalar.append(metin)

    # Belirsiz ürün: satıra eklenmez, soru sorulur
    if r.random() < 0.08:
        ifade, s = r.choice(BELIRSIZ)
        parcalar.append(ifade)
        soru = s

    if not parcalar:  # hiç kalem yoksa en az bir tane ekle
        kod = r.choice(list(KATALOG))
        metin = kalem_metni(kod, 2, r)
        righe.append(satir(kod, 2, metin))
        parcalar.append(metin)

    baglac = r.choice([", ", ", ", " e ", " + ", "\n"])
    if baglac == ", " and len(parcalar) > 1:
        govde = ", ".join(parcalar[:-1]) + " e " + parcalar[-1]
    else:
        govde = baglac.join(parcalar)

    # "anzi" düzeltmesi: miktarı belli rastgele bir kataloğun ürününe uygulanır
    duzeltilebilir = [s for s in righe if s["in_catalogo"] and s["quantita"] is not None and s["testo_originale"] != "il solito"]
    if duzeltilebilir and r.random() < 0.2:
        s = r.choice(duzeltilebilir)
        eski, yeni = s["quantita"], r.choice([x for x in [1, 2, 3, 4, 5, 6, 8, 10] if x != s["quantita"]])
        ad = r.choice(ADLAR[s["codice_prodotto"]])
        govde += r.choice([f". Anzi, di {ad} mettine {yeni} invece di {eski}.",
                           f". Anzi no, {ad}: {yeni} {birim_yaz(KATALOG[s['codice_prodotto']]['unita'], yeni, r)}.",
                           f". Scusate, per {ad} metti {yeni} invece di {eski}."])
        s["quantita"] = yeni

    # Teslimat notu
    if r.random() < 0.2:
        notlar = r.choice(NOTLAR)
        govde += f". {notlar.capitalize()}."
        notlar = notlar.capitalize()

    if ingilizce:
        bas = r.choice(["Hi! ", "Hello, ", ""])
        tarih_ifade = {"per domani": "for tomorrow", "x domani": "for tomorrow", "domani": "tomorrow"}.get(tarih_ifade, tarih_ifade)
        mesaj = f"{bas}{tarih_ifade + ' we need ' if tarih_ifade else 'we need '}{govde}, thanks"
    elif tarih_ifade and r.random() < 0.5:
        mesaj = f"{r.choice(SELAM)}{tarih_ifade.capitalize() if r.random() < 0.5 else tarih_ifade}: {govde}.{r.choice(KAPANIS)}"
    else:
        mesaj = f"{r.choice(SELAM)}{govde}{' ' + tarih_ifade if tarih_ifade else ''}.{r.choice(KAPANIS)}"
    mesaj = mesaj.replace("..", ".").replace(" .", ".").strip()

    hedef = {"cliente": musteri, "righe": righe, "data_consegna": teslim, "note": notlar, "domanda_chiarimento": soru}
    return {"cliente": musteri, "bugun": bugun.isoformat(), "mesaj": mesaj, "hedef": hedef}


def yaz(yol, ornekler):
    with open(yol, "w", encoding="utf-8") as f:
        for o in ornekler:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--tohum", type=int, default=42)
    a = ap.parse_args()
    r = random.Random(a.tohum)
    gorulen, ornekler = set(), []
    while len(ornekler) < a.train + a.test:  # aynı mesaj train ve test'e iki kez girmesin
        o = ornek_uret(r)
        if o["mesaj"] not in gorulen or not o["hedef"]["righe"]:
            gorulen.add(o["mesaj"])
            ornekler.append(o)
    VERI.mkdir(exist_ok=True)
    yaz(VERI / "train.jsonl", ornekler[: a.train])
    yaz(VERI / "test.jsonl", ornekler[a.train :])
    print(f"train: {a.train}, test: {a.test} -> {VERI}")


if __name__ == "__main__":
    main()
