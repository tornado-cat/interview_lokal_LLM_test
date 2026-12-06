"""Ortak ayarlar: model adı, yollar, promptlar, JSON ayıklama ve puanlama.

Uzun prompt (katalog + kurallar) doğrudan demo_ordini/ordine.py'den alınır,
böylece temel model demo ile birebir aynı prompt ile ölçülür.
"""
import json
import sys
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
VERI = KLASOR / "data"
CIKTI = KLASOR / "outputs"
LORA_KLASORU = CIKTI / "lora"
BIRLESIK_KLASORU = CIKTI / "merged"
DEMO = KLASOR.parent / "demo_ordini"

MODEL_ADI = "Qwen/Qwen2.5-0.5B-Instruct"

sys.path.insert(0, str(DEMO))
import ordine  # noqa: E402  (demo_ordini/ordine.py: katalog, sık siparişler, uzun prompt)

KATALOG = ordine.katalog_yukle()
ABITUALI = ordine.abituali_yukle()
GUNLER = ordine.GUNLER


# Grafik stili: referans paletten (dataviz) mavi = ana seri, turuncu = ikinci seri; sıralı = tek ton mavi
MAVI, TURUNCU = "#257de0", "#f47230"
SIRALI = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def grafik_stili():
    """Ortak matplotlib ayarları; (plt, sıralı renk haritası) döndürür. Grafik metinleri İngilizce (görüşme için)."""
    import matplotlib

    matplotlib.use("Agg")  # ekran olmadan PNG yaz
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": "#191919",
        "axes.labelcolor": "#666666", "axes.titlecolor": "#191919", "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
        "xtick.color": "#666666", "ytick.color": "#666666", "lines.linewidth": 2,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    return plt, LinearSegmentedColormap.from_list("sirali", SIRALI)


def uzun_prompt(musteri, bugun):
    """Temel model için: tüm katalog ve kurallar promptta."""
    return ordine.sistem_promptu(KATALOG, musteri, ABITUALI, bugun)


def kisa_prompt(musteri, bugun):
    """İnce ayarlı model için: katalog ve kurallar ağırlıklarda, promptta sadece değişkenler."""
    return ordine.kisa_promptu(musteri, ABITUALI, bugun)  # demo ile tek kaynak


def mesajlar(ornek, kisa):
    from datetime import date

    bugun = date.fromisoformat(ornek["bugun"])
    sistem = kisa_prompt(ornek["cliente"], bugun) if kisa else uzun_prompt(ornek["cliente"], bugun)
    return [{"role": "system", "content": sistem}, {"role": "user", "content": ornek["mesaj"]}]


def hedef_metni(hedef):
    # Tek satır JSON: daha az token, eğitim ve üretim daha hızlı
    return json.dumps(hedef, ensure_ascii=False, separators=(",", ":"))


def json_ayikla(metin):
    """Model çıktısından ilk {...} bloğunu çözer; olmazsa None."""
    bas, son = metin.find("{"), metin.rfind("}")
    if bas < 0 or son <= bas:
        return None
    try:
        return json.loads(metin[bas : son + 1])
    except json.JSONDecodeError:
        return None


def _satirlar(sonuc):
    """Katalogdaki satırları {kod: miktar}, katalog dışı satır sayısını döndürür."""
    katalogda, disarida = {}, 0
    for s in sonuc.get("righe") or []:
        if not isinstance(s, dict):
            continue
        kod = s.get("codice_prodotto")
        if kod:
            m = s.get("quantita")
            try:
                m = float(m) if m is not None else None
            except (TypeError, ValueError):
                m = "hatali"
            katalogda[kod] = m
        else:
            disarida += 1
    return katalogda, disarida


def puanla(tahmin, hedef):
    """Alan bazında doğru/yanlış. tahmin None ise JSON geçersiz demektir."""
    if not isinstance(tahmin, dict):
        return {"json_gecerli": False, "satirlar": False, "tarih": False, "soru": False, "tam": False}
    t_kat, t_dis = _satirlar(tahmin)
    h_kat, h_dis = _satirlar(hedef)
    p = {
        "json_gecerli": True,
        "satirlar": t_kat == h_kat and t_dis == h_dis,
        "tarih": tahmin.get("data_consegna") == hedef.get("data_consegna"),
        "soru": bool(tahmin.get("domanda_chiarimento")) == bool(hedef.get("domanda_chiarimento")),
    }
    p["tam"] = all(p.values())
    return p


if __name__ == "__main__":
    # Puanlama öz-kontrolü
    h = {"righe": [{"codice_prodotto": "ACQ-NAT", "quantita": 2}, {"codice_prodotto": None, "quantita": 1}], "data_consegna": "2026-12-08", "domanda_chiarimento": None}
    assert puanla(h, h)["tam"]
    assert not puanla({**h, "data_consegna": None}, h)["tam"]
    assert not puanla(None, h)["json_gecerli"]
    assert puanla({**h, "righe": [{"codice_prodotto": "ACQ-NAT", "quantita": "2"}, {"codice_prodotto": None}]}, h)["satirlar"]
    # Tarih hesabı öz-kontrolü (bugün 2026-12-07 pazartesi)
    from datetime import date as _d
    b = _d(2026, 12, 7)
    for m, bek in [("x giovedì", "2026-12-10"), ("per lunedi", "2026-12-14"), ("per domani", "2026-12-08"),
                   ("per dopodomani", "2026-12-09"), ("per il 3/1", "2027-01-03"), ("Il solito di martedì", "2026-12-08"),
                   ("2 casse di acqua", None), ("prima delle 8:30", None)]:
        assert ordine.tarih_coz(m, b) == bek, (m, ordine.tarih_coz(m, b))
    print("common.py öz-kontrol tamam")
