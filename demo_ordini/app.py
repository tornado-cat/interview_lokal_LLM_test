"""Demo web arayüzü: mesajı yaz, yerel modelin çıkardığı siparişi gör.

Kullanım:  python app.py   ->  tarayıcıda http://127.0.0.1:8000
Sadece Python standart kütüphanesi kullanır.
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ordine

KATALOG = ordine.katalog_yukle()
ABITUALI = ordine.abituali_yukle()
# Mimari sekmesindeki grafikler: ince ayar projesinin çıktıları. Sadece bu dosyalar sunulur (yol gezintisi yok).
GORSEL_KLASORU = ordine.KLASOR.parent / "ince_ayar" / "outputs"
GORSELLER = {"loss_curve.png", "lora_heatmap.png", "lora_scale_sweep.png", "attention_map.png"}
MUSTERILER = ["Bar Roma", "Ristorante Da Gino", "Hotel Adriatico", "Pizzeria Bella Napoli", "Pub The Anchor", "Gelateria Polo"]
ORNEKLER = [l.split("|", 2)[2].strip() for l in open(ordine.KLASOR / "test_messages.txt", encoding="utf-8") if l[:1] == "T"]

SAYFA = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Order → JSON · local LLM</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box} body{font-family:Arial,sans-serif;margin:0;background:#f4f6f8;color:#1d1d1d}
header{background:#14365c;color:#fff;padding:14px 24px;display:flex;justify-content:space-between;align-items:center}
header b{font-size:18px} .badge{background:#2e7d32;border-radius:20px;padding:4px 12px;font-size:13px}
main{display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 24px}
.card{background:#fff;border-radius:12px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
label{font-size:13px;color:#555} select,textarea{width:100%;font-size:16px;padding:8px;border:1px solid #ccd;border-radius:8px;margin:4px 0 10px}
textarea{height:110px} button{background:#14365c;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:16px;cursor:pointer}
button:disabled{opacity:.5} .es{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px} .es span{background:#eef2f7;border-radius:14px;padding:4px 10px;font-size:12px;cursor:pointer}
table{width:100%;border-collapse:collapse;font-size:15px} td,th{padding:6px;border-bottom:1px solid #eee;text-align:left}
.warn{background:#fff4e5;border-radius:8px;padding:8px;margin:8px 0;font-size:14px} .q{background:#e8f1fb;border-radius:8px;padding:8px;margin:8px 0}
pre{background:#0f1720;color:#d6e2ef;padding:12px;border-radius:8px;font-size:12px;max-height:300px;overflow:auto} .meta{color:#666;font-size:13px}
.no{color:#b00020}
.dil{display:flex;gap:4px} .dil button{background:transparent;border:1px solid #8fa8c4;color:#fff;padding:3px 10px;font-size:13px;border-radius:14px}
.dil button.on{background:#fff;color:#14365c}
[hidden]{display:none!important}
nav.sekmeler{background:#0f2a48;padding:0 24px;display:flex;gap:4px}
nav.sekmeler a{color:#c9d6e5;text-decoration:none;padding:10px 16px;font-size:15px;border-bottom:3px solid transparent}
nav.sekmeler a.on{color:#fff;border-bottom-color:#7fb3ff}
body[data-dil=it] [data-l=en],body[data-dil=en] [data-l=it]{display:none}
#mimari{padding:18px 24px;display:grid;gap:18px;max-width:1200px} #mimari h2{margin:0 0 8px;font-size:20px;color:#14365c} #mimari h3{font-size:16px;margin:18px 0 8px}
.akis{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px} .akis>i{align-self:center;font-style:normal;font-size:22px;color:#7a8ca3}
.kutu{background:#eef2f7;border:1px solid #d5dee9;border-radius:10px;padding:10px 12px;min-width:140px;flex:1;display:flex;flex-direction:column;gap:3px}
.kutu b{font-size:14px} .kutu small{font-size:12px;color:#555} .kutu.model{background:#e6f0ff;border-color:#9dbcf0} .kutu.son{background:#e8f5e9;border-color:#a5d6a7}
.kararlar li{margin:8px 0} .kararlar li b{display:block} code{background:#eef2f7;border-radius:4px;padding:1px 5px;font-size:13px}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px} .kpi div{background:#f4f6f8;border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:28px;color:#14365c} .kpi small{color:#555;font-size:13px}
.lejant{display:flex;gap:18px;font-size:13px;color:#666;margin:4px 0 10px} .lejant i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.ham{background:#257de0} .dog{background:#f47230}
.cubuklar{max-width:900px} .cubuklar .satir{display:grid;grid-template-columns:220px 1fr;gap:12px;align-items:center;margin:8px 0}
.cubuklar .etiket{font-size:13px;color:#191919;text-align:right} .izler{display:flex;flex-direction:column;gap:2px}
.iz{display:flex;align-items:center;gap:6px;height:16px;padding-right:48px} .iz i{display:block;flex:none;height:14px;border-radius:0 4px 4px 0} .iz em{font-style:normal;font-size:12px;color:#191919;font-variant-numeric:tabular-nums}
.iz:hover i{filter:brightness(.9)} .cubuklar .eksen{display:flex;justify-content:space-between;margin-left:232px;margin-right:48px;font-size:11px;color:#666;border-top:1px solid #c2c2c2;padding-top:3px}
#mimari .card{min-width:0;overflow-x:auto}
.gorseller{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:18px} figure{margin:0}
figure img{width:100%;border:1px solid #e7e7e7;border-radius:8px;background:#fff} figcaption{font-size:13px;color:#444;margin-top:6px;line-height:1.45} figcaption b{display:block;color:#14365c;margin-bottom:2px}
@media (max-width:800px){main{grid-template-columns:1fr} .akis{flex-direction:column} .akis>i{transform:rotate(90deg)}}
</style></head><body>
<header><b data-t=baslik></b><span style="display:flex;gap:12px;align-items:center"><span class=badge data-t=rozet></span><span class=dil><button id=dil-it onclick="dil('it')">IT</button><button id=dil-en onclick="dil('en')">EN</button></span></span></header>
<nav class=sekmeler><a href="#demo" id=sk-demo>Demo</a><a href="#mimari" id=sk-mimari data-t=sekme_mimari></a></nav>
<main id=demo>
<div class=card>
<label data-t=musteri></label><select id=c>__MUSTERI__</select>
<label data-t=mesaj></label><textarea id=m>Buongiorno, per domani mi servono 2 casse di acqua naturale e 5 kg di mozzarella. Grazie!</textarea>
<button id=b onclick=vai() data-t=gonder></button> <span id=s class=meta></span>
<div class=es>__ORNEK__</div>
</div>
<div class=card><div id=o class=meta data-t=bos></div></div>
</main>
<section id=mimari hidden>__MIMARI__</section>
<script>
// Arayüz dili (IT/EN). Model çıktısı ve sunucu uyarıları çevrilmez.
const L={
 en:{baslik:'Customer order message → JSON',rozet:'🔒 Local LLM · no cloud · data stays in-house',musteri:'Customer',mesaj:'Message (WhatsApp / e-mail)',
  gonder:'Parse order',bos:'The result will appear here.',okuyor:'The local model is reading…',urun:'Product',kod:'Code',miktar:'Qty',birim:'Unit',
  disarida:'(not in catalog)',belirsiz:'(ambiguous)',teslim:'Delivery',yok:'not given',not:'Note',soru:'Question back to the customer',hata:'Error',sekme_mimari:'Architecture'},
 it:{baslik:'Messaggio d’ordine del cliente → JSON',rozet:'🔒 LLM locale · niente cloud · i dati restano in azienda',musteri:'Cliente',mesaj:'Messaggio (WhatsApp / e-mail)',
  gonder:'Analizza ordine',bos:'Il risultato apparirà qui.',okuyor:'Il modello locale sta leggendo…',urun:'Prodotto',kod:'Codice',miktar:'Qtà',birim:'Unità',
  disarida:'(non in catalogo)',belirsiz:'(ambiguo)',teslim:'Consegna',yok:'non indicata',not:'Nota',soru:'Domanda da fare al cliente',hata:'Errore',sekme_mimari:'Architettura'}};
let D=localStorage.getItem('dil')||'en', son=null;
const t=k=>L[D][k];
function dil(d){D=d;localStorage.setItem('dil',d);document.documentElement.lang=d;document.body.dataset.dil=d;
  document.querySelectorAll('[data-t]').forEach(e=>{if(!(e.id==='o'&&son))e.textContent=t(e.dataset.t)});
  document.getElementById('dil-it').classList.toggle('on',d==='it');document.getElementById('dil-en').classList.toggle('on',d==='en');
  if(son)ciz(son)}
function esc(t){return String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function vai(){
  const b=document.getElementById('b'),s=document.getElementById('s'),o=document.getElementById('o');
  b.disabled=true;s.textContent=t('okuyor');
  try{
    const r=await fetch('/api/analizza',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({musteri:document.getElementById('c').value,mesaj:document.getElementById('m').value})});
    const d=await r.json(); if(d.hata) throw new Error(d.hata);
    son=d; ciz(d); s.textContent='';
  }catch(e){o.innerHTML='<div class=warn>'+t('hata')+': '+esc(e.message)+'</div>';s.textContent=''}
  b.disabled=false;
}
function ciz(d){
    const o=document.getElementById('o'), x=d.sonuc; let h=`<table><tr><th>${t('urun')}</th><th>${t('kod')}</th><th>${t('miktar')}</th><th>${t('birim')}</th></tr>`;
    for(const r of x.righe){h+=`<tr><td>${esc(r.prodotto)}${r.in_catalogo?'':` <span class=no>${t(r.ambiguo?'belirsiz':'disarida')}</span>`}</td><td>${esc(r.codice_prodotto||'—')}</td><td>${esc(r.quantita??'?')}</td><td>${esc(r.unita||'')}</td></tr>`}
    h+='</table>';
    h+=`<p>📅 ${t('teslim')}: <b>${esc(x.data_consegna||t('yok'))}</b> · 👤 ${esc(x.cliente)}</p>`;
    if(x.note) h+=`<p>📝 ${t('not')}: ${esc(x.note)}</p>`;
    if(x.domanda_chiarimento) h+=`<div class=q>❓ ${t('soru')}: <b>${esc(x.domanda_chiarimento)}</b></div>`;
    for(const u of x.avvisi||[]) h+=`<div class=warn>⚠️ ${esc(u)}</div>`;
    h+=`<p class=meta>${d.sure_sn} s · ${d.token_sn??'–'} token/s · model: ${esc(d.model)}</p><pre>${esc(JSON.stringify(x,null,2))}</pre>`;
    o.innerHTML=h;
}
dil(D);
// Sekmeler: #demo / #mimari (adres çubuğundan doğrudan açılabilir)
function sekme(){const m=location.hash==='#mimari';document.getElementById('demo').hidden=m;document.getElementById('mimari').hidden=!m;
  document.getElementById('sk-demo').classList.toggle('on',!m);document.getElementById('sk-mimari').classList.toggle('on',m)}
window.onhashchange=sekme;sekme();
document.querySelectorAll('.es span').forEach(e=>e.onclick=()=>{document.getElementById('m').value=e.dataset.m});
</script></body></html>"""


def sayfa():
    secenekler = "".join(f"<option>{m}</option>" for m in MUSTERILER)
    ornek = "".join(
        f'<span data-m="{o.replace(chr(34), "&quot;")}">{o[:28]}…</span>' for o in ORNEKLER
    )
    # Mimari sekmesi her istekte dosyadan okunur: düzenlemek için sunucuyu yeniden başlatmak gerekmez
    mimari = (ordine.KLASOR / "architecture.html").read_text(encoding="utf-8")
    mimari = mimari.replace("__PORT__", os.environ.get("PORT", "8000")).replace("__API__", ordine.API).replace("__KISA__", "KISA_PROMPT=1" if ordine.KISA_PROMPT else "off")
    return SAYFA.replace("__MUSTERI__", secenekler).replace("__ORNEK__", ornek).replace("__MIMARI__", mimari)


class Isleyici(BaseHTTPRequestHandler):
    def _gonder(self, kod, govde, tur="application/json; charset=utf-8"):
        veri = govde if isinstance(govde, bytes) else govde.encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(veri)))
        self.end_headers()
        self.wfile.write(veri)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._gonder(200, sayfa(), "text/html; charset=utf-8")
        elif self.path.startswith("/gorsel/") and self.path[8:] in GORSELLER and (GORSEL_KLASORU / self.path[8:]).exists():
            self._gonder(200, (GORSEL_KLASORU / self.path[8:]).read_bytes(), "image/png")
        else:
            self._gonder(404, '{"hata":"bulunamadı"}')

    def do_POST(self):
        if self.path != "/api/analizza":
            return self._gonder(404, '{"hata":"bulunamadı"}')
        try:
            uzunluk = int(self.headers.get("Content-Length", 0))
            istek = json.loads(self.rfile.read(min(uzunluk, 20000)).decode("utf-8"))
            sonuc = ordine.analiz_et(istek.get("mesaj", "")[:2000], istek.get("musteri", "Cliente"), katalog=KATALOG, abituali=ABITUALI)
            self._gonder(200, json.dumps(sonuc, ensure_ascii=False))
        except Exception as e:
            self._gonder(500, json.dumps({"hata": str(e)}, ensure_ascii=False))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))  # 8000 doluysa (ör. XAMPP/Apache) PORT=8001
    print(f"Demo hazır: http://127.0.0.1:{port}  (LLM: {ordine.API}, kısa prompt: {ordine.KISA_PROMPT})")
    ThreadingHTTPServer(("127.0.0.1", port), Isleyici).serve_forever()
