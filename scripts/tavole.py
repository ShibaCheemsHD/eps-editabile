"""Un solo EPS Illustrator con PIU' TAVOLE (artboard) e IMMAGINI RASTER incorporate.

Usato per il calendario 2027 (12 tavole 330x480 mm, una foto + sfondo per tavola) e aperto correttamente
dall'Illustrator dell'utente. Ogni pagina si costruisce come un normale `epsbuilder.Document` (stesse misure e
stessi livelli per tutte); `salva_tavole` le affianca in un unico documento.

    from tavole import salva_tavole, verifica, anteprime, pacchetto
    pagine = [{"doc": d1, "nome": "01 Gennaio", "immagini": [(img, -5, -5, 340, 490)]}, {"doc": d2, ...}]
    report = salva_tavole("out/Progetto.eps", pagine, dpi=300)
    print(verifica("out/Progetto.eps"))
    anteprime("out/Progetto.eps", pagine, "out/anteprime", dpi=60)
    pacchetto("out/Progetto.zip", pagine, "out/Progetto.eps", report, previews=[...])

- `immagini`: tuple (immagine PIL, x, y, larghezza, altezza) in mm dall'angolo alto-sinistra del rifilato della
  sua pagina (x, y negativi = abbondanza). Un'immagine che arriva al taglio deve coprire tutti i 5 mm.
  Le immagini vanno nel livello `livello_immagini`, che deve essere il PRIMO (il piu' in basso).
- Dati nativi (cio' che Illustrator apre): tavole affiancate a `gap_mm`, ognuna col suo nome e il suo righello;
  immagini CMYK a `dpi`.
- Parte PostScript (stampa diretta, anteprime, inserimento in altri programmi): immagini CMYK Flate binarie a
  `ps_dpi` (piu' basso = file piu' leggero) e font liberi incorporati Type 42.
- Ogni pagina passa prima TUTTI i controlli di epsbuilder (salvataggio di prova strict): niente strict=False
  nelle consegne. Il documento unico si salva poi senza ricontrollare (le tavole 2..N sono fuori dalla tavola 1
  per costruzione).
"""
import base64, copy, io, math, os, re, subprocess, tempfile, uuid, zlib
from PIL import Image, ImageDraw
import zstandard
from epsbuilder import Document, MM
from immagini import in_cmyk, raster_nativo, ps_immagine, profilo_cmyk
from type42 import type42

Image.MAX_IMAGE_PIXELS = None
CANVAS = 16383.0                                    # lato massimo della tela di Illustrator, in pt


def _pagina(p):
    if isinstance(p, Document):
        return {"doc": p, "nome": None, "immagini": []}
    return {"doc": p["doc"], "nome": p.get("nome"), "immagini": list(p.get("immagini", []))}


def _a85_righe(fh, data, chunk=4 << 20):
    """ASCII85 a righe di 100 caratteri con '%' davanti (come Illustrator), scritto a pezzi."""
    resto = b""
    for k in range(0, len(data), chunk):
        enc = base64.a85encode(data[k:k + chunk], adobe=False)
        if k + chunk >= len(data):
            enc += b"~>"
        buf = resto + enc
        n = len(buf) // 100 * 100
        for q in range(0, n, 100):
            fh.write(b"%" + buf[q:q + 100] + b"\r")
        resto = buf[n:]
    if resto:
        fh.write(b"%" + resto + b"\r")


def _nativo_a_pezzi(path, chunk=8 << 20):
    """Decomprime i dati nativi di un EPS anche enorme senza caricarli tutti in memoria.
    Attenzione: '%' e' anche un carattere ASCII85 valido (si toglie solo il prefisso di riga) e i gruppi 'z'
    rompono l'allineamento a 5 (si espandono prima di tagliare)."""
    dz = zstandard.ZstdDecompressor().decompressobj()
    parti, n_parti, resto, dentro, fine = [], 0, b"", False, False
    with open(path, "rb") as fh:
        for riga in _righe(fh):
            if not dentro:
                dentro = riga.startswith(b"%AI24_DataStream")
                continue
            if riga.startswith(b"%AI9_PrivateDataEnd"):
                break
            r = (riga[1:] if riga.startswith(b"%") else riga).strip()
            if b"~>" in r:
                r, fine = r[:r.find(b"~>")], True
            r = r.replace(b"z", b"!!!!!")
            parti.append(r)
            n_parti += len(r)
            if n_parti >= chunk or fine:
                buf = resto + b"".join(parti)
                n = len(buf) if fine else len(buf) // 5 * 5
                yield dz.decompress(base64.a85decode(buf[:n], adobe=False))
                resto, parti, n_parti = buf[n:], [], 0
            if fine:
                break


def _righe(fh, blk=16 << 20):
    resto = b""
    while True:
        b = fh.read(blk)
        if not b:
            break
        parti = (resto + b).replace(b"\n", b"\r").split(b"\r")
        resto = parti.pop()
        yield from parti
    if resto:
        yield resto


def _griglia(n, colonne):
    c = max(1, min(n, colonne or 4))
    return c, math.ceil(n / c)


def salva_tavole(path, pagine, dpi=300, ps_dpi=None, gap_mm=40.0, livello_immagini="Immagini",
                 incorpora_font=True, tac=300, colonne=None):
    pagine = [_pagina(p) for p in pagine]
    if not pagine:
        raise SystemExit("Nessuna pagina")
    ps_dpi = ps_dpi or dpi
    d0 = pagine[0]["doc"]
    W, H, b = d0.W, d0.H, d0.bleed
    livelli = list(d0.layers)
    report, errori = [], []
    tmp = tempfile.mkdtemp(prefix="tavole_")

    # ---------------------------------------------------- 1. controlli pagina per pagina (come una consegna singola)
    for k, p in enumerate(pagine):
        d, nome = p["doc"], p["nome"] or f"Tavola {k + 1}"
        p["nome"] = nome
        if (d.W, d.H, d.bleed) != (W, H, b):
            errori.append(f"{nome}: misure diverse dalla prima tavola")
        if list(d.layers) != livelli:
            errori.append(f"{nome}: livelli {list(d.layers)} diversi da {livelli}")
        try:
            avvisi = d.save(os.path.join(tmp, f"prova{k}.eps"))
            report += [f"{nome}: {a}" for a in avvisi]
        except SystemExit as e:
            errori.append(f"{nome}: {e}")
        for (img, x, y, w, h) in p["immagini"]:
            for lato, a, lim, bordo in (("sinistro", x, 0, -b), ("alto", y, 0, -b)):
                if a < lim and a > bordo + 0.05:
                    errori.append(f"{nome}: immagine oltre il taglio {lato} ma senza i {b:g} mm di abbondanza")
            for lato, a, lim, bordo in (("destro", x + w, W, W + b), ("basso", y + h, H, H + b)):
                if a > lim and a < bordo - 0.05:
                    errori.append(f"{nome}: immagine oltre il taglio {lato} ma senza i {b:g} mm di abbondanza")
            eff = min(img.size[0] / (w / 25.4), img.size[1] / (h / 25.4))
            if eff < dpi * 0.8:
                report.append(f"{nome}: immagine a {eff:.0f} dpi effettivi (ingrandita a {dpi:g}): verificarne la nitidezza")
    if any(p["immagini"] for p in pagine) and livelli[0] != livello_immagini:
        errori.append(f"Le immagini richiedono il livello '{livello_immagini}' come PRIMO livello (ora: {livelli})")
    if errori:
        raise SystemExit("EPS NON salvato, correggere:\n  - " + "\n  - ".join(errori))

    # ---------------------------------------------------- 2. documento unico con le pagine affiancate
    n = len(pagine)
    cols, rows = _griglia(n, colonne)
    stx, sty = W + gap_mm, H + gap_mm
    pos = [((k % cols) * stx, (k // cols) * sty) for k in range(n)]     # spostamento in mm (x, y verso il basso)
    master = Document(W, H, bleed_mm=b, safe_mm=d0.safe, title=os.path.basename(path), template=d0.template)
    master.fonts, master.fonts_dir, master._metrics = d0.fonts, d0.fonts_dir, d0._metrics
    for ln in livelli:
        master.layer(ln, printable=d0.layer_props.get(ln, {}).get("print", True))
    testo = {}
    for k, p in enumerate(pagine):
        dx, dy = pos[k]
        for f in p["doc"].used_fonts:
            if f not in master.used_fonts:
                master.used_fonts.append(f)
        for ln, items in p["doc"].layers.items():
            for it in items:
                it = copy.deepcopy(it)
                it["dx"] = it.get("dx", 0) + dx
                it["dy"] = it.get("dy", 0) + dy
                if it["kind"] == "path":
                    it["cmds"] = [(c[0],) + tuple(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(c[1:]))
                                  for c in it["cmds"]]
                else:
                    it["x"] += dx
                    it["y"] += dy
                    testo.setdefault(it["font"], set()).update("".join(it["paras"]))
                master.layers[ln].append(it)

    Wp, Hp, bp = W * MM, H * MM, b * MM
    art_w = (cols - 1) * stx * MM + Wp
    art_h = (rows - 1) * sty * MM + Hp
    tot, Hb = art_w + 2 * bp, art_h + 2 * bp
    # Origine dei righelli INVARIATA (tavola 1 al centro della tela, come un documento singolo): spostarla per
    # centrare una fila lunga non funziona, Illustrator mise le ultime tavole fuori dalla tela (calendario 2027).
    # Le altre tavole vanno a destra e in basso: devono stare nella meta' di tela disponibile.
    ro_x, ro_y0 = master._geometry()[5]
    if ro_x + tot > CANVAS - 100 or ro_y0 + Hb > CANVAS - 100:
        raise SystemExit(f"Griglia di {cols}x{rows} tavole ({tot / MM:.0f}x{Hb / MM:.0f} mm) troppo grande per la tela "
                         "di Illustrator: cambiare colonne, ridurre gap_mm o dividere in piu' file.")
    base = os.path.join(tmp, "base.eps")
    master.save(base, strict=False)

    dd = open(base, "rb").read()
    pi = dd.find(b"%AI9_PrivateDataBegin")
    ps, priv = dd[:pi], dd[pi + len(b"%AI9_PrivateDataBegin\r"):]
    i = priv.find(b"%AI24_DataStream")
    head = re.sub(rb"%%Title: \([^)]*\)", b"%%Title: (" + os.path.basename(path).encode() + b")", priv[:i])
    nat = b"".join(_nativo_a_pezzi(base))
    del dd, priv

    # ---------------------------------------------------- 3. dati nativi: tavole, poi immagini in fondo al livello
    bb = (-bp, Hp - art_h - bp, art_w + bp, Hp + bp)
    nat = re.sub(rb"%%BoundingBox:[^\r]*", f"%%BoundingBox: {math.floor(bb[0])} {math.floor(bb[1])} "
                 f"{math.ceil(bb[2])} {math.ceil(bb[3])}".encode(), nat, count=1)
    nat = re.sub(rb"%%HiResBoundingBox:[^\r]*", f"%%HiResBoundingBox: {bb[0]:.4f} {bb[1]:.4f} {bb[2]:.4f} "
                 f"{bb[3]:.4f}".encode(), nat, count=1)
    a = nat.find(b"%_; (ArtboardArray) ,")
    s0 = nat.rfind(b"%_/Dictionary :\r", 0, a)
    if a < 0 or s0 < 0:
        raise SystemExit("Modello: ArtboardArray non trovato")
    voce = nat[s0:a].decode("latin-1")
    ro_y = re.search(r"%_[-\d.]+ ([-\d.]+) /RealPoint\r%_ \(RulerOrigin\)", voce).group(1)
    voci = []
    for k, p in enumerate(pagine):
        dxp, dyp = pos[k][0] * MM, pos[k][1] * MM
        nome = p["nome"].replace("\\", "").replace("(", "[").replace(")", "]")
        v = re.sub(r"%_\([^)]*\) /UnicodeString \(Name\)", lambda m: f"%_({nome}) /UnicodeString (Name)", voce)
        v = re.sub(r"%_[-\d.]+ [-\d.]+ /RealPoint\r%_ \(RulerOrigin\)", f"%_{ro_x + dxp:g} {float(ro_y) + dyp:g} /RealPoint\r%_ (RulerOrigin)", v)
        v = re.sub(r"%_[-\d.]+ [-\d.]+ /RealPointRelToROrigin\r%_ \(PositionPoint2\)",
                   f"%_{dxp + Wp:.4f} {-dyp:.4f} /RealPointRelToROrigin\r%_ (PositionPoint2)", v)
        v = re.sub(r"%_[-\d.]+ [-\d.]+ /RealPointRelToROrigin\r%_ \(PositionPoint1\)",
                   f"%_{dxp:.4f} {Hp - dyp:.4f} /RealPointRelToROrigin\r%_ (PositionPoint1)", v)
        v = re.sub(r"%_\([^)]*\) /String \(ArtboardUUID\)", f"%_({uuid.uuid4()}) /String (ArtboardUUID)", v)
        v = re.sub(r"%_\d /Bool \(IsArtboardSelected\)", f"%_{1 if k == 0 else 0} /Bool (IsArtboardSelected)", v)
        v = re.sub(r"%_\d /Bool \(IsArtboardDefaultName\)", "%_0 /Bool (IsArtboardDefaultName)", v)
        voci.append(v)
    nat = nat[:s0] + "".join(voci).encode("latin-1") + nat[a:]

    # immagini -> CMYK, ricampionate ai dpi richiesti, parcheggiate su disco (file grandi)
    raster = []
    for k, p in enumerate(pagine):
        for (img, x, y, w, h) in p["immagini"]:
            px = (max(1, round(w / 25.4 * dpi)), max(1, round(h / 25.4 * dpi)))
            c = in_cmyk(img.resize(px, Image.LANCZOS) if img.size != px else img, tac)
            rp = os.path.join(tmp, f"r{len(raster)}.raw")
            open(rp, "wb").write(c.tobytes())
            raster.append((rp, px, (x + pos[k][0]) * MM, (H - y - pos[k][1]) * MM, w * MM, h * MM))
            del c
    if raster:
        li = nat.find(f"\r({livello_immagini}) Ln\r".encode("latin-1"))
        cut = nat.find(b"\r0 Xw\r", li) + len(b"\r0 Xw\r")
    else:
        cut = len(nat)
    prima, dopo = nat[:cut], nat[cut:]
    del nat
    params = zstandard.ZstdCompressionParameters.from_level(19, window_log=23, write_content_size=False,
                                                            write_checksum=False, threads=-1)
    co = zstandard.ZstdCompressor(compression_params=params).compressobj()
    comp = io.BytesIO()
    comp.write(co.compress(prima))
    for rp, px, x_pt, y_top, _, _ in raster:
        comp.write(co.compress(raster_nativo(Image.frombytes("CMYK", px, open(rp, "rb").read()), x_pt, y_top, dpi)))
    comp.write(co.compress(dopo))
    comp.write(co.flush())
    native_z = comp.getvalue()
    del comp, prima, dopo

    # ---------------------------------------------------- 4. parte PostScript
    ps = ps.decode("latin-1")
    ps = re.sub(r"%%BoundingBox:[^\r]*", f"%%BoundingBox: 0 0 {math.ceil(tot)} {math.ceil(Hb)}", ps, count=1)
    ps = re.sub(r"%%HiResBoundingBox:[^\r]*", f"%%HiResBoundingBox: 0 0 {tot:.4f} {Hb:.4f}", ps, count=1)
    ps = re.sub(r"%%CropBox:[^\r]*", f"%%CropBox: 0 0 {tot:.4f} {Hb:.4f}", ps, count=1)
    if raster:
        ps = ps.replace("%%DocumentData: Clean7Bit", "%%DocumentData: Binary", 1)
    if incorpora_font and master.used_fonts:
        risorse, dati, richiesti = [], [], []
        for f in master.used_fonts:
            info = master.fonts.get(f) or {}
            r = type42(os.path.join(master.fonts_dir, info["file"]), f, "".join(testo.get(f, ()))) \
                if info.get("file") else None
            (risorse if r else richiesti).append(f)
            if r:
                dati.append(r)
        righe = ""
        if risorse:
            righe += "%%DocumentSuppliedResources: font " + "\r%%+ font ".join(risorse) + "\r"
        if richiesti:
            righe += "%%DocumentNeededFonts: " + "\r%%+ ".join(richiesti) + "\r"
            report.append("Font non incorporati nella parte di stampa (a licenza o CFF): " + ", ".join(richiesti))
        ps = re.sub(r"%%DocumentNeededFonts:[^\r]*\r(?:%%\+[^\r]*\r)*", lambda m: righe, ps, count=1)
        if dati:
            ps = ps.replace("%%BeginSetup\r", "%%BeginSetup\r" + "\r".join(dati) + "\r", 1)
    tr = re.search(r"\r%%Page: 1 1\rsave\r[-\d.]+ [-\d.]+ translate\r", ps)
    ps = ps[:tr.start()] + f"\r%%Page: 1 1\rsave\r{bp:.4f} {bp + art_h - Hp:.4f} translate\r" + ps[tr.end():]
    tr = re.search(r"\r%%Page: 1 1\rsave\r[-\d.]+ [-\d.]+ translate\r", ps)
    ps_a, ps_b = ps[:tr.end()].encode("latin-1"), ps[tr.end():].encode("latin-1")
    del ps

    with open(path, "wb") as fh:
        fh.write(ps_a)
        for rp, px, x_pt, y_top, w_pt, h_pt in raster:
            img = Image.frombytes("CMYK", px, open(rp, "rb").read())
            if ps_dpi != dpi:
                img = img.resize((max(1, round(px[0] * ps_dpi / dpi)), max(1, round(px[1] * ps_dpi / dpi))), Image.LANCZOS)
            fh.write(ps_immagine(img, x_pt, y_top - h_pt, w_pt, h_pt))
            os.remove(rp)
        fh.write(ps_b)
        fh.write(b"%AI9_PrivateDataBegin\r" + head + b"%AI24_DataStream\r")
        _a85_righe(fh, native_z)
        fh.write(b"%AI9_PrivateDataEnd\r")
    mb = os.path.getsize(path) / (1 << 20)
    if raster:
        report.append(f"Immagini: {len(raster)} a {dpi:g} dpi nei dati di Illustrator, {ps_dpi:g} dpi nella copia di stampa; "
                      f"profilo {profilo_cmyk()[1]}, copertura max {tac}%")
    report.append(f"File: {n} tavole, {mb:.0f} MB")
    if mb > 450:
        report.append("ATTENZIONE: oltre 450 MB non si puo' inviare in chat (limite 500 MB, file da ~420 MB gia' rifiutati): "
                      "zippare (-15/20%), abbassare ps_dpi (es. 100) o dpi (254 per la stampa offset va bene).")
    return report


def verifica(path):
    """Rilegge i dati nativi (in streaming) e restituisce cosa vedra' Illustrator."""
    pat = {"tavole": rb"%_\(([^)]*)\) /UnicodeString \(Name\)", "livelli": rb"\r\(([^)\r]*)\) Ln\r",
           "raster": rb"%AI5_BeginRaster", "testi": rb"/AI11Text :"}
    trovati = {k: [] for k in pat}
    coda, ultimo = b"", b""
    pezzi = _nativo_a_pezzi(path)
    for pezzo in pezzi:
        s = coda + pezzo
        lim = len(s) - 300                       # i match che iniziano nella coda si contano al giro dopo
        for k, r in pat.items():
            trovati[k] += [m.group(m.lastindex or 0) for m in re.finditer(r, s) if m.start() < lim]
        coda = s[max(lim, 0):]
        ultimo = s[-64:]
    for k, r in pat.items():
        trovati[k] += [m.group(m.lastindex or 0) for m in re.finditer(r, coda)]
    return {"tavole": [t.decode("latin-1") for t in trovati["tavole"]],
            "livelli": [l.decode("latin-1") for l in trovati["livelli"]],
            "immagini": len(trovati["raster"]) - open_template_raster(), "testi": len(trovati["testi"]),
            "fine_dati": ultimo.rstrip().endswith(b"%%EOF")}


def open_template_raster():
    """Quanti raster contiene gia' il modello (pennelli): non sono immagini del progetto."""
    d = Document(100, 100)
    return d._load_template()[1].count(b"%AI5_BeginRaster")


def anteprime(path, pagine, cartella, dpi=60, guides=True, gap_mm=40.0, colonne=None):
    """Renderizza la parte PostScript con Ghostscript e ritaglia una PNG per tavola (con abbondanza).
    guides=True: rosso = taglio, azzurro = area di sicurezza."""
    os.makedirs(cartella, exist_ok=True)
    pagine = [_pagina(p) for p in pagine]
    d0 = pagine[0]["doc"]
    W, H, b, safe = d0.W, d0.H, d0.bleed, d0.safe
    striscia = os.path.join(cartella, "_striscia.png")
    subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=png16m", f"-r{dpi}",
                    "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={striscia}", path], check=True)
    im = Image.open(striscia).convert("RGB")
    s = dpi / 25.4
    out = []
    for k, p in enumerate(pagine):
        cols, _ = _griglia(len(pagine), colonne)
        x0, y0 = (k % cols) * (W + gap_mm) * s, (k // cols) * (H + gap_mm) * s
        t = im.crop((round(x0), round(y0), round(x0 + (W + 2 * b) * s), round(y0 + (H + 2 * b) * s)))
        if guides:
            g = ImageDraw.Draw(t)
            g.rectangle([b * s, b * s, (W + b) * s, (H + b) * s], outline=(230, 0, 0), width=max(1, dpi // 50))
            g.rectangle([(b + safe) * s, (b + safe) * s, (W + b - safe) * s, (H + b - safe) * s],
                        outline=(0, 160, 230), width=1)
        nome = re.sub(r"[^\w-]+", "_", p["nome"] or f"tavola_{k + 1}")
        f = os.path.join(cartella, f"{k + 1:02d}_{nome}{'_guide' if guides else ''}.png")
        t.save(f)
        out.append(f)
    os.remove(striscia)
    return out


class _Insieme:
    """Le pagine viste come un solo documento, per package()."""

    def __init__(self, pagine, report):
        d0 = pagine[0]["doc"]
        self.fonts, self.fonts_dir, self._report = d0.fonts, d0.fonts_dir, report
        self.used_fonts = []
        for p in pagine:
            self.used_fonts += [f for f in p["doc"].used_fonts if f not in self.used_fonts]

    def report(self):
        return list(self._report)


def pacchetto(zip_path, pagine, eps_path, report, previews=(), extra_notes=()):
    """Zip di consegna (EPS, anteprime, font liberi, LEGGIMI con `report` di salva_tavole)."""
    from package import package
    return package(zip_path, _Insieme([_pagina(p) for p in pagine], report), eps_path, previews, extra_notes)
