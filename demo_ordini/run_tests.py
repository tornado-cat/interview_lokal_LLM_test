"""Test bataryası: her test mesajını modele verir, beklenen çıktıyla karşılaştırır.

Çıktılar:
  results/risultati.json  -> ham sonuçlar
  results/report.html      -> beklenen / model çıktısı yan yana tablo (B planı için de kullanılır)

Kullanım:  python run_tests.py
"""
import html
import json
import sys
from datetime import date, datetime
from pathlib import Path

import ordine

KLASOR = Path(__file__).resolve().parent
TEST_TARIHI = date(2026, 12, 7)  # sabit "bugün": sonuçlar tekrarlanabilir olsun


def testleri_oku():
    testler = []
    for satir in (KLASOR / "test_messages.txt").read_text(encoding="utf-8").splitlines():
        if not satir.strip() or satir.startswith("#"):
            continue
        tid, musteri, mesaj = [p.strip() for p in satir.split("|", 2)]
        testler.append((tid, musteri, mesaj))
    return testler


def onayli_satirlar(sonuc):
    """Kodlu ve miktarlı satırlar: siparişe gerçekten girecek olanlar."""
    toplam = {}
    for s in sonuc.get("righe", []):
        if s.get("codice_prodotto") and s.get("quantita") is not None:
            toplam[s["codice_prodotto"]] = toplam.get(s["codice_prodotto"], 0) + s["quantita"]
    return toplam


def puanla(sonuc, beklenen):
    kontroller = {}
    kontroller["products & quantities"] = onayli_satirlar(sonuc) == beklenen["satirlar"]
    if beklenen.get("data_consegna"):
        kontroller["delivery date"] = sonuc.get("data_consegna") == beklenen["data_consegna"]
    if beklenen.get("netlestirme") is not None:
        kontroller["clarifying question"] = bool(sonuc.get("domanda_chiarimento")) == beklenen["netlestirme"]
    for kelime in beklenen.get("katalog_disi", []):
        kontroller[f"flags '{kelime}'"] = any(
            not s.get("in_catalogo") and kelime in (s.get("testo_originale", "") + s.get("prodotto", "")).lower()
            for s in sonuc.get("righe", [])
        )
    if beklenen.get("not_icerir"):
        parcalar = beklenen["not_icerir"] if isinstance(beklenen["not_icerir"], list) else [beklenen["not_icerir"]]
        kontroller["delivery note"] = all(p in (sonuc.get("note") or "") for p in parcalar)
    if beklenen.get("domanda_icerir"):
        kontroller["question text"] = beklenen["domanda_icerir"] in (sonuc.get("domanda_chiarimento") or "")
    return all(kontroller.values()), kontroller


def satir_metni(satirlar):
    return "<br>".join(f"{m} × {k}" for k, m in satirlar.items()) or "<i>no confirmed lines</i>"


def rapor_yaz(kayitlar, model, ozet):
    satirlar = []
    for k in kayitlar:
        b, s = k["beklenen"], k.get("sonuc") or {}
        beklenen_metin = satir_metni(b["satirlar"])
        if b.get("data_consegna"):
            beklenen_metin += f"<br>📅 {b['data_consegna']}"
        if b.get("netlestirme"):
            beklenen_metin += "<br>❓ asks a question"
        for w in b.get("katalog_disi", []):
            beklenen_metin += f"<br>⚠️ flags “{html.escape(w)}”"
        if k.get("hata"):
            model_metin = f"<span class=err>ERROR: {html.escape(k['hata'])}</span>"
        else:
            model_metin = satir_metni(onayli_satirlar(s))
            if s.get("data_consegna"):
                model_metin += f"<br>📅 {html.escape(str(s['data_consegna']))}"
            for r in s.get("righe", []):
                if r.get("ambiguo"):
                    model_metin += f"<br>❔ ambiguous: “{html.escape(r.get('testo_originale') or '')}” ({', '.join(r.get('codici_possibili', []))})"
                elif not r.get("in_catalogo"):
                    model_metin += f"<br>⚠️ not in catalog: “{html.escape(r.get('testo_originale') or r.get('prodotto', ''))}”"
            if s.get("domanda_chiarimento"):
                model_metin += f"<br>❓ “{html.escape(s['domanda_chiarimento'])}”"
            if s.get("note"):
                model_metin += f"<br>📝 {html.escape(s['note'])}"
        durum = "✅" if k.get("gecti") else "❌"
        satirlar.append(
            f"<tr><td>{k['id']}<br><small>{html.escape(b['tur'])}</small></td>"
            f"<td><small>{html.escape(k['cliente'])}</small><br>{html.escape(k['mesaj'])}</td>"
            f"<td>{beklenen_metin}</td><td>{model_metin}</td>"
            f"<td class=c>{durum}</td><td class=c>{k.get('sure_sn', '–')} s</td></tr>"
        )
    sayfa = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Order parsing test results</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;color:#1d1d1d}} h1{{margin:0 0 4px;font-size:22px}}
.sub{{color:#555;margin-bottom:16px}} .kpi{{display:flex;gap:16px;margin:12px 0 18px}}
.kpi div{{background:#f3f5f7;border-radius:10px;padding:10px 16px}} .kpi b{{display:block;font-size:24px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border-bottom:1px solid #e2e2e2;padding:8px;vertical-align:top;text-align:left}}
th{{background:#fafafa}} td.c{{text-align:center;white-space:nowrap}} .err{{color:#b00020}} small{{color:#666}}
</style></head><body>
<h1>Local LLM order parsing — test battery</h1>
<div class=sub>Model: {html.escape(model)} · running locally with llama.cpp · no cloud · reference date {TEST_TARIHI.isoformat()} · run {datetime.now():%Y-%m-%d %H:%M}</div>
<div class=kpi><div><b>{ozet['gecen']}/{ozet['toplam']}</b>tests passed</div><div><b>{ozet['ort_sure']} s</b>avg. time per message</div><div><b>{ozet['token_sn'] or '–'}</b>tokens / s</div><div><b>{ozet['uydurma']}</b>invented product codes</div></div>
<table><tr><th>Test</th><th>Customer message</th><th>Expected</th><th>Model output (after validation)</th><th>Pass</th><th>Time</th></tr>
{''.join(satirlar)}</table></body></html>"""
    (KLASOR / "results").mkdir(exist_ok=True)
    (KLASOR / "results" / "report.html").write_text(sayfa, encoding="utf-8")


def main():
    katalog = ordine.katalog_yukle()
    abituali = ordine.abituali_yukle()
    beklenenler = json.loads((KLASOR / "expected.json").read_text(encoding="utf-8"))
    kayitlar, model, hizlar = [], ordine.MODEL, []
    for tid, musteri, mesaj in testleri_oku():
        kayit = {"id": tid, "cliente": musteri, "mesaj": mesaj, "beklenen": beklenenler[tid]}
        try:
            c = ordine.analiz_et(mesaj, musteri, TEST_TARIHI, katalog, abituali)
            gecti, kontroller = puanla(c["sonuc"], beklenenler[tid])
            kayit.update(sonuc=c["sonuc"], ham=c["ham_model_ciktisi"], sure_sn=c["sure_sn"], gecti=gecti, kontroller=kontroller)
            model = c["model"]
            if c["token_sn"]:
                hizlar.append(c["token_sn"])
        except Exception as e:  # bir test çökerse diğerleri devam etsin
            kayit.update(hata=str(e), gecti=False)
        print(f"{tid} {'PASS' if kayit['gecti'] else 'FAIL'}  {kayit.get('sure_sn', '-')} s  {kayit.get('kontroller', kayit.get('hata'))}")
        kayitlar.append(kayit)
    sureler = [k["sure_sn"] for k in kayitlar if "sure_sn" in k]
    ozet = {
        "gecen": sum(k["gecti"] for k in kayitlar),
        "toplam": len(kayitlar),
        "ort_sure": round(sum(sureler) / len(sureler), 1) if sureler else "–",
        "token_sn": round(sum(hizlar) / len(hizlar), 1) if hizlar else None,
        "uydurma": sum(
            1 for k in kayitlar for r in (k.get("ham") or {}).get("righe", [])
            if r.get("codice_prodotto") and r["codice_prodotto"] not in katalog
        ),
    }
    (KLASOR / "results").mkdir(exist_ok=True)
    (KLASOR / "results" / "risultati.json").write_text(
        json.dumps({"model": model, "ozet": ozet, "testler": kayitlar}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rapor_yaz(kayitlar, model, ozet)
    print(f"\n{ozet['gecen']}/{ozet['toplam']} geçti · ort. {ozet['ort_sure']} s · rapor: results/report.html")
    return 0 if ozet["gecen"] == ozet["toplam"] else 1


if __name__ == "__main__":
    sys.exit(main())
