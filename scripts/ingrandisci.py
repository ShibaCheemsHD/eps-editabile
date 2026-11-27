"""Ingrandisci per la stampa — upscaler ibrido di graficami.

Un'immagine troppo piccola per la misura di stampa viene divisa in due tipi di zona:
- zone PIATTE (pochi colori, bordi netti: scritte, loghi, campiture) -> tracciati vettoriali con colori CMYK puliti,
  perfetti a qualsiasi misura (livello `Vettoriali`);
- zone FOTOGRAFICHE (sfumature, texture) -> ingrandimento gratuito senza IA: riduzione dei blocchi JPEG,
  Lanczos e "controllore" (retroproiezione iterativa: il risultato, rimpicciolito, deve coincidere con l'originale,
  quindi niente dettagli inventati). Livello `Immagini`.
Sotto i vettori la foto ingrandita e' riempita con gli stessi CMYK: se si spegne il livello Vettoriali resta
comunque un'immagine pulita, e tra due forme non si vedono mai filetti di colore sbagliato.

Uso tipico (due passi, la mappa va mostrata all'utente prima del secondo):

    import sys; sys.path.insert(0, "/home/claude/graficami/scripts")
    from ingrandisci import valuta, analizza, costruisci
    v = valuta("logo.jpg", larghezza_mm=210)          # pixel necessari: se basta gia' -> v["basta"] True, fermarsi
    a = analizza("logo.jpg", larghezza_mm=210, mappa="out/mappa_zone.png")
    r = costruisci(a, "Volantino Bar", cartella="out")  # EPS + anteprime + TIFF + zip
"""
import os, re, subprocess, tempfile, math
import numpy as np
import cv2
from PIL import Image, ImageCms, ImageDraw

from epsbuilder import Document, nome_file
from immagini import in_cmyk, profilo_cmyk
from tavole import salva_tavole, verifica, anteprime, pacchetto

Image.MAX_IMAGE_PIXELS = None
BLEED = 5.0          # abbondanza di graficami (mm)
PAD_MM = 6.5         # margine aggiunto attorno all'immagine (oltre l'abbondanza, poi tagliato da una maschera singola)


CROMA = 0.4          # peso della crominanza nelle distanze: il JPEG la salva a meta' risoluzione e la "sporca"
                     # attorno ai bordi (testo scuro su giallo: a e b sballati di +-20, la luminosita' giusta)


def _dist(lab, c, croma=CROMA):
    """Distanza di colore con la crominanza pesata meno (vedi CROMA)."""
    dd = lab - np.asarray(c, np.float32)
    return np.sqrt(dd[..., 0] ** 2 + (croma * dd[..., 1]) ** 2 + (croma * dd[..., 2]) ** 2)


# ----------------------------------------------------------------------------------------------- 1. quanto serve
def dpi_consigliati(w_mm, h_mm):
    return 150 if max(w_mm, h_mm) > 500 else 300


def _apri_rgb(path):
    im = Image.open(path)
    if im.mode == "CMYK":
        prof = ImageCms.getOpenProfile(profilo_cmyk()[0])
        im = ImageCms.profileToProfile(im, prof, ImageCms.createProfile("sRGB"), outputMode="RGB")
    elif im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def valuta(path, larghezza_mm=None, altezza_mm=None, dpi=None):
    """Misura finale e pixel necessari. Se l'immagine basta gia', `basta` e' True: non serve ingrandire."""
    im = Image.open(path)
    w0, h0 = im.size
    if larghezza_mm is None and altezza_mm is None:
        raise SystemExit("Serve almeno la larghezza o l'altezza di stampa in mm")
    if larghezza_mm and altezza_mm:
        if abs((larghezza_mm / altezza_mm) / (w0 / h0) - 1) > 0.01:
            raise SystemExit(f"Proporzioni diverse dall'immagine ({w0}x{h0} px): mai deformare. "
                             "Dai una sola misura, oppure ritaglia prima l'immagine alle proporzioni giuste.")
    W = round(float(larghezza_mm or altezza_mm * w0 / h0), 1)     # misura calcolata arrotondata al decimo di mm:
    H = round(float(altezza_mm or larghezza_mm * h0 / w0), 1)     # la differenza (<0,05 mm) sparisce nell'abbondanza
    dpi = dpi or dpi_consigliati(W, H)
    need = (round(W / 25.4 * dpi), round(H / 25.4 * dpi))
    eff = w0 / (W / 25.4)
    S = need[0] / w0
    return {"W": W, "H": H, "dpi": dpi, "px": (w0, h0), "necessari": need, "dpi_effettivi": eff,
            "fattore": S, "basta": eff >= dpi * 0.9,
            "testo": f"{w0}x{h0} px a {W:.0f}x{H:.0f} mm = {eff:.0f} dpi effettivi; per {dpi} dpi ne servono "
                     f"{need[0]}x{need[1]} (ingrandimento {S:.1f}x)."}


# ----------------------------------------------------------------------------------------------- 2. zone
def _lab(rgb_u8):
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _palette(lab, flat, k_max, merge_de=8.0, min_px=8):
    pts = lab[flat]
    if len(pts) < 50:
        return np.zeros((0, 3), np.float32)
    rng = np.random.default_rng(0)
    if len(pts) > 200000:
        pts = pts[rng.choice(len(pts), 200000, replace=False)]
    k = int(min(k_max, max(2, len(pts) // 50)))
    _, lab_k, cent = cv2.kmeans(pts.astype(np.float32), k, None,
                                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2), 4,
                                cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab_k.ravel(), minlength=k).astype(float)
    order = np.argsort(-cnt)
    out, wts = [], []
    for i in order:                                 # unisce i centri troppo vicini (stesso colore con rumore JPEG)
        c = cent[i]
        for j, o in enumerate(out):
            if np.linalg.norm(o - c) < merge_de:
                out[j] = (o * wts[j] + c * cnt[i]) / (wts[j] + cnt[i])
                wts[j] += cnt[i]
                break
        else:
            out.append(c.copy())
            wts.append(cnt[i])
    # anche i colori rari restano (un testo grigio sottile su un logo piccolo erano 0,1% dei pixel piatti)
    return np.array([o for o, w in zip(out, wts) if w >= max(min_px, 1e-4 * len(pts))], np.float32)


def _classifica(lab, lab_orig, grad, pal, croma, sigma, vietata=None):
    """Forme piatte e zone fotografiche per una tavolozza data.

    Una forma grafica ha colore uniforme e BORDO NETTO; le macchie di colore dentro una foto (fasce di una
    sfumatura, ombre) hanno bordi morbidi. Misure sul volantino di prova (distanza piena): grafica = scarto
    mediano <= 2,6 e bordo >= 10; foto = scarto >= 3 e bordo 1,5-6. Il testo scuro su colori saturi ha la
    crominanza sporcata dal JPEG: per questo il 2o passaggio pesa meno la crominanza e accetta scarti fino a 4,5
    se il bordo e' molto netto, ma non dentro le foto gia' trovate (`vietata`)."""
    d = np.stack([_dist(lab, c, croma) for c in pal], -1)
    lbl = d.argmin(2)
    dmin = d.min(2)
    N = lbl.size
    flat = np.zeros(lbl.shape, bool)
    comps = []
    k3 = np.ones((3, 3), np.uint8)
    for k in range(len(pal)):
        m = ((lbl == k) & (dmin < 7)).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 6:
                continue
            x, y, w, h = st[i, :4]
            y0, y1, x0, x1 = max(0, y - 2), y + h + 2, max(0, x - 2), x + w + 2
            sub = cc[y0:y1, x0:x1] == i
            if vietata is not None and vietata[y0:y1, x0:x1][sub].mean() > 0.5:
                continue
            ring = cv2.dilate(sub.astype(np.uint8), k3).astype(bool) & ~sub
            dev = np.minimum(_dist(lab[y0:y1, x0:x1][sub], pal[k], croma),
                             _dist(lab_orig[y0:y1, x0:x1][sub], pal[k], croma))
            gr = grad[y0:y1, x0:x1][ring]
            dm, d90, gm, g75 = np.median(dev), np.percentile(dev, 90), np.median(gr), np.percentile(gr, 75)
            netto = gm > 8 or g75 > 15
            if (dm < 2.8 and d90 < 7.5 and netto) or (vietata is not None and dm < 4.5 and d90 < 8 and gm > 10):
                comps.append((k, (y0, y1, x0, x1), sub))      # ritaglio, non la maschera intera (memoria)
                flat[y0:y1, x0:x1] |= sub
    # zone fotografiche = il resto, se "spesso" (via i bordi tra due colori), con dentro colori diversi e fatto
    # soprattutto di superfici, non di bordi. Una lettera spessa non riconosciuta (col suo alone sporcato dal JPEG)
    # ha variazione locale mediana 22-35, la foto di prova 2,1.
    rest = (~flat).astype(np.uint8)
    core = cv2.morphologyEx(rest, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    photo = np.zeros(lbl.shape, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < max(300, N * 1e-3):
            continue
        x, y, w, h = st[i, :4]
        sub = cc[y:y + h, x:x + w] == i
        sd = lab[y:y + h, x:x + w][sub].std(0)
        if sd[0] + CROMA * (sd[1] + sd[2]) > 12 and np.median(sigma[y:y + h, x:x + w][sub]) < 15:
            photo[y:y + h, x:x + w] |= sub
    # recupera 1 px di bordo della foto tolto dall'apertura (di piu' si mangiava il passaggio verso lo sfondo)
    photo = cv2.dilate(photo.astype(np.uint8), k3).astype(bool) & rest.astype(bool) | photo
    if vietata is not None:
        photo |= vietata
    return comps, flat & ~photo, photo, lbl, dmin


def _rett_px(r, mmpp, p):
    """Rettangolo in mm (x0, y0, x1, y1 dall'angolo alto-sinistra del formato) -> pixel dell'immagine allargata."""
    return [int(round(v / mmpp + p)) for v in r]


def analizza(path, larghezza_mm=None, altezza_mm=None, dpi=None, colori_max=16, forza_foto=(), forza_piatto=(),
             mappa=None):
    """Divide l'immagine in zone piatte e fotografiche. `forza_foto` / `forza_piatto`: rettangoli in mm sul
    formato finito per correggere la mappa a mano. `mappa`: PNG di controllo da mostrare all'utente."""
    v = valuta(path, larghezza_mm, altezza_mm, dpi)
    src = np.asarray(_apri_rgb(path))
    h0, w0 = src.shape[:2]
    mmpp = v["W"] / w0
    p = int(math.ceil(PAD_MM / mmpp)) + 1
    srcp = cv2.copyMakeBorder(src, p, p, p, p, cv2.BORDER_REPLICATE)
    liscia = cv2.bilateralFilter(srcp, 5, 25, 3)        # toglie il rumore JPEG ma tiene bordi e tratti sottili
    lab = _lab(liscia)
    lw = lab * np.array([1, CROMA, CROMA], np.float32)    # variazione locale, crominanza pesata meno
    m1 = cv2.blur(lw, (5, 5))
    var = cv2.blur(lw * lw, (5, 5)) - m1 * m1
    sigma = np.sqrt(np.clip(var, 0, None).sum(2))
    lab_orig = _lab(srcp)
    gxy = [np.stack([cv2.Sobel(lab[..., c], cv2.CV_32F, dx, dy, ksize=3) for c in range(3)], -1)
           for dx, dy in ((1, 0), (0, 1))]
    grad = np.sqrt((gxy[0] ** 2 + gxy[1] ** 2).sum(2)) / 8
    # 1o passaggio: tavolozza da tutta l'immagine -> dove sono le foto
    m3 = cv2.blur(lw, (3, 3))                              # finestra piccola: trova anche i colori dei tratti sottili
    sigma3 = np.sqrt(np.clip(cv2.blur(lw * lw, (3, 3)) - m3 * m3, 0, None).sum(2))
    pal = _palette(lab, (sigma < 2.5) | (sigma3 < 1.5), colori_max)
    if len(pal) == 0:                                   # tutta fotografia: niente vettori, solo ingrandimento
        pal = np.zeros((1, 3), np.float32) - 1000
    _, _, photo1, _, _ = _classifica(lab, lab_orig, grad, pal, 1.0, sigma)
    # 2o passaggio: tavolozza solo dalla grafica (i colori delle foto spezzavano le lettere scure in piu' colori)
    fuori = ~cv2.dilate(photo1.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    pal2 = _palette(lab, ((sigma < 2.5) | (sigma3 < 1.5)) & fuori, colori_max, merge_de=10.0)
    if len(pal2):
        pal = pal2
    comps, flat, photo, lbl, dmin = _classifica(lab, lab_orig, grad, pal, CROMA, sigma, vietata=photo1)
    for r in forza_foto:
        x0, y0, x1, y1 = _rett_px(r, mmpp, p)
        photo[max(0, y0):y1, max(0, x0):x1] = True
    for r in forza_piatto:
        x0, y0, x1, y1 = _rett_px(r, mmpp, p)
        photo[max(0, y0):y1, max(0, x0):x1] = False
    flat_zone = ~photo
    # colori ammessi in ogni punto: solo quelli delle forme piatte vicine (niente puntini di colori estranei)
    present = np.zeros(lbl.shape + (len(pal),), bool)
    for k, (y0, y1, x0, x1), sub in comps:
        present[y0:y1, x0:x1, k] |= sub
    if forza_piatto:                                 # nelle zone forzate valgono tutti i colori della tavolozza
        for r in forza_piatto:
            x0, y0, x1, y1 = _rett_px(r, mmpp, p)
            present[max(0, y0):y1, max(0, x0):x1, :] = True
    usati = sorted({c[0] for c in comps})
    resto = ~flat & ~photo
    if usati:
        du = np.stack([_dist(lab, pal[k]) for k in usati], -1)
        vic = np.array(usati)[du.argmin(2)]
        ok = resto & (du.min(2) < 12)
        # un pixel che e' solo il miscuglio di due colori vicini (es. il punto d'incontro arancio/blu, piu' scuro
        # per il JPEG, che somigliava al grigio di una scritta lontana) non e' un colore a se'
        rgb = liscia.astype(np.float32)
        prgb = (cv2.cvtColor(pal[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0] * 255)
        vicini = np.zeros(lbl.shape + (len(pal),), bool)
        for k, (y0, y1, x0, x1), sub in comps:
            vicini[y0:y1, x0:x1, k] |= sub
        for k in usati:
            vicini[..., k] = cv2.dilate(vicini[..., k].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        dk = np.linalg.norm(rgb - prgb[vic], axis=2)
        mix = np.full(lbl.shape, np.inf, np.float32)
        for i in usati:
            for j in usati:
                if j <= i:
                    continue
                ab = prgb[j] - prgb[i]
                t = np.clip(((rgb - prgb[i]) @ ab) / max(float(ab @ ab), 1e-6), 0.05, 0.95)
                dm = np.linalg.norm(rgb - (prgb[i] + t[..., None] * ab), axis=2)
                both = vicini[..., i] & vicini[..., j] & (vic != i) & (vic != j)
                mix = np.where(both, np.minimum(mix, dm), mix)
        ok &= ~(mix < dk)
        for k in usati:
            present[..., k] |= ok & (vic == k)
    for k in range(len(pal)):
        present[..., k] = cv2.dilate(present[..., k].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    present &= flat_zone[..., None]
    # rete di sicurezza: dove i colori piatti non somigliano all'originale (un colore sfuggito alla tavolozza, un
    # dettaglio) quel punto resta foto, cosi' nessun contenuto sparisce. I bordi sottili tra due colori (1-2 px)
    # non contano: li toglie l'apertura.
    if len(pal) and pal[0, 0] > -999:
        dz = np.stack([np.where(present[..., k], _dist(lab, pal[k]), 1e9) for k in range(len(pal))], -1).min(2)
        male = (flat_zone & (dz > 20)).astype(np.uint8)
        male = cv2.morphologyEx(male, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        male = cv2.dilate(male, np.ones((3, 3), np.uint8)).astype(bool)
        if male.any():
            photo |= male
            flat_zone = ~photo
            present &= flat_zone[..., None]
    if photo[p:p + h0, p:p + w0].mean() > 0.9:         # quasi tutta foto: le poche "forme" sono macchie della foto
        photo[:] = True
        present[:] = False
    used = [k for k in range(len(pal)) if present[..., k].any()]
    a = {"src": src, "srcp": srcp, "liscia": liscia, "p": p, "mmpp": mmpp, "valuta": v, "pal": pal, "colori": used,
         "foto": photo, "presenti": present, "path": path}
    a["quota_foto"] = photo[p:p + h0, p:p + w0].sum() / (w0 * h0)
    if mappa:
        mappa_zone(a, mappa)
    return a


def mappa_zone(a, out_png, lato=900):
    """Mappa di controllo: a sinistra l'originale, a destra zone fotografiche in azzurro e zone vettoriali
    con il colore piatto assegnato."""
    p, src = a["p"], a["src"]
    h0, w0 = src.shape[:2]
    ph = a["foto"][p:p + h0, p:p + w0]
    pal_rgb = (cv2.cvtColor(a["pal"][None].astype(np.float32), cv2.COLOR_LAB2RGB)[0] * 255).clip(0, 255)
    lab = _lab(src)
    pres = a["presenti"][p:p + h0, p:p + w0]
    d = np.stack([np.where(pres[..., k], _dist(lab, c), 1e9) for k, c in enumerate(a["pal"])], -1)
    flat_rgb = pal_rgb[d.argmin(2)]
    vis = np.where(ph[..., None], src * 0.35 + np.array([60, 170, 230]) * 0.65, flat_rgb)
    s = lato / max(w0, h0)
    sz = (max(1, round(w0 * s)), max(1, round(h0 * s)))
    L = Image.fromarray(src).resize(sz, Image.LANCZOS)
    R = Image.fromarray(vis.astype(np.uint8)).resize(sz, Image.NEAREST)
    canvas = Image.new("RGB", (sz[0] * 2 + 30, sz[1] + 40), (255, 255, 255))
    canvas.paste(L, (10, 30))
    canvas.paste(R, (sz[0] + 20, 30))
    g = ImageDraw.Draw(canvas)
    g.text((10, 8), "Originale", fill=(0, 0, 0))
    g.text((sz[0] + 20, 8), f"Azzurro = foto ({a['quota_foto'] * 100:.0f}%)  |  colori pieni = vettoriali", fill=(0, 0, 0))
    canvas.save(out_png)
    return out_png


# ----------------------------------------------------------------------------------------------- 3. foto
def _up(a, size, m=Image.LANCZOS):
    return np.stack([np.asarray(Image.fromarray(a[..., c]).resize(size, m)) for c in range(a.shape[2])], -1)


def ingrandisci_foto(rgb_u8, size, giri=8, pulizia_jpeg=True):
    """Ingrandimento gratuito senza IA: pulizia leggera dei blocchi JPEG, Lanczos, poi il controllore
    (retroproiezione iterativa) che corregge l'ingrandimento finche', rimpicciolito, coincide con l'originale.
    Ritorna (immagine RGB uint8, errore medio residuo in livelli 0-255)."""
    orig = rgb_u8.astype(np.float32)
    pulita = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(rgb_u8), None, 3, 3, 5, 15) if pulizia_jpeg \
        else rgb_u8
    # obiettivo a meta' tra originale e versione pulita: la pulizia piena rende la foto "di plastica" (perde i
    # puntini della crema nel test), l'originale puro ingrandisce i blocchi del JPEG
    s = (orig + pulita.astype(np.float32)) / 2
    lo = (s.shape[1], s.shape[0])
    hr = _up(pulita.astype(np.float32), size)
    k3 = np.ones((3, 3), np.uint8)
    vmin = _up(cv2.erode(s, k3), size, Image.BILINEAR)
    vmax = _up(cv2.dilate(s, k3), size, Image.BILINEAR)
    for _ in range(giri):
        hr = hr + _up(s - _up(hr, lo), size, Image.BICUBIC)
        hr = np.clip(hr, vmin, vmax)            # anti-alone: niente bordi chiari/scuri che nell'originale non ci sono
    err = float(np.abs(s - _up(hr, lo)).mean())
    return np.clip(hr + 0.5, 0, 255).astype(np.uint8), err


# ----------------------------------------------------------------------------------------------- 4. colori
_K_L = None


def _l_del_nero():
    """Luminosita' L* di K 0..100 (solo nero) nel profilo di stampa: per i grigi in solo K."""
    global _K_L
    if _K_L is None:
        prof = ImageCms.getOpenProfile(profilo_cmyk()[0])
        t = ImageCms.buildTransform(prof, ImageCms.createProfile("sRGB"), "CMYK", "RGB",
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                    flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
        ks = np.zeros((1, 101, 4), np.uint8)
        ks[0, :, 3] = np.round(np.arange(101) * 2.55).astype(np.uint8)
        rgb = np.asarray(ImageCms.applyTransform(Image.fromarray(ks, "CMYK"), t))
        _K_L = _lab(rgb)[0, :, 0]
    return _K_L


def cmyk_pulito(lab):
    """Colore piatto (Lab) -> CMYK di stampa pulito. Neri e quasi neri = K100 (testi neri); grigi neutri in solo K
    con la stessa luminosita' (un grigio 60/60/60 resta grigio K83 circa, non diventa nero)."""
    L, A, B = (float(x) for x in lab)
    chroma = math.hypot(A, B)
    if chroma < 10 and L < 18:
        return (0, 0, 0, 100)
    if chroma < 2.5:                                 # neutro davvero (il crema 250/247/240 ha croma 3,7)
        kl = _l_del_nero()                           # decrescente con K
        k = int(round(np.interp(-L, -kl, np.arange(101))))
        if 90 <= k < 100:                            # graficami tratta K>=90 come nero (K100): un grigio scuro
            k = 89                                   # resta grigio
        return (0, 0, 0, 0 if k <= 2 else k)
    rgb = (cv2.cvtColor(np.array([[[L, A, B]]], np.float32), cv2.COLOR_LAB2RGB)[0, 0] * 255).clip(0, 255)
    c = np.asarray(in_cmyk(Image.fromarray(np.array([[rgb + 0.5]], np.uint8).reshape(1, 1, 3), "RGB")))[0, 0]
    out = []
    for v in c / 2.55:
        v = int(round(v))
        out.append(0 if v <= 2 else 100 if v >= 98 else v)
    return tuple(out)


# ----------------------------------------------------------------------------------------------- 5. vettori
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _svg_paths(svg_text, h_px):
    """Tracciati di potrace (unita' 0.1 px, y verso l'alto) -> liste di sottotracciati in px, y verso il basso."""
    out = []
    for d in re.findall(r'<path d="([^"]+)"', svg_text):
        toks = re.findall(r"[MmLlCcZz]|" + _NUM.pattern, d)
        subs, cur, cmd, i = [], [], None, 0
        x = y = sx = sy = 0.0
        while i < len(toks):
            t = toks[i]
            if t in "MmLlCcZz":
                cmd = t
                i += 1
                if t in "Zz":
                    cur.append(("Z",))
                    subs.append(cur)
                    cur = []
                    x, y = sx, sy
                continue
            n = 2 if cmd in "MmLl" else 6
            v = [float(q) for q in toks[i:i + n]]
            i += n
            rel = cmd.islower()
            if cmd in "Mm":
                x, y = (x + v[0], y + v[1]) if rel else (v[0], v[1])
                sx, sy = x, y
                if cur:
                    subs.append(cur)
                cur = [("M", x, y)]
                cmd = "l" if rel else "L"
            elif cmd in "Ll":
                x, y = (x + v[0], y + v[1]) if rel else (v[0], v[1])
                cur.append(("L", x, y))
            else:
                p = [(x + v[j], y + v[j + 1]) if rel else (v[j], v[j + 1]) for j in (0, 2, 4)]
                x, y = p[2]
                cur.append(("C",) + tuple(c for q in p for c in q))
        if cur:
            subs.append(cur)
        conv = []
        for sp in subs:
            cs = []
            for c in sp:
                if c[0] == "Z":
                    cs.append(c)
                else:
                    vv = c[1:]
                    cs.append((c[0],) + tuple(vv[j] * 0.1 if j % 2 == 0 else h_px - vv[j] * 0.1 for j in range(len(vv))))
            conv.append(cs)
        out.append(conv)
    return out


def _traccia(mask, turd, liscia_px=0.0):
    """Maschera booleana -> tracciati potrace (gruppi esterno + buchi) in px. `liscia_px`: sfocatura della
    maschera prima della soglia, toglie le "gobbe" dei bordi JPEG senza arrotondare troppo gli angoli."""
    if liscia_px > 0:
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), liscia_px) > 0.5
    with tempfile.TemporaryDirectory() as t:
        pbm, svg = os.path.join(t, "m.pbm"), os.path.join(t, "m.svg")
        Image.fromarray(~mask).convert("1").save(pbm)
        subprocess.run(["potrace", "-b", "svg", "-a", "0.8", "-O", "0.4", "-t", str(int(turd)), "-u", "10",
                        "-o", svg, pbm], check=True)
        return _svg_paths(open(svg).read(), mask.shape[0])


def _area_mm2(cmds):
    """Superficie di un tracciato composto (somma con segno dei sottotracciati: i buchi girano al contrario).
    Usa i punti di arrivo delle curve: approssimazione sufficiente per decidere nero K100 / nero ricco."""
    tot, pts = 0.0, []
    for c in list(cmds) + [("M",)]:
        if c[0] in ("M", "Z") and pts:
            xs, ys = np.array([q[0] for q in pts]), np.array([q[1] for q in pts])
            tot += 0.5 * float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
            pts = []
        if c[0] in ("M", "L", "C"):
            pts.append(c[-2:])
    return abs(tot)


def _etichette_alte(a, g_size):
    """Mappa dei colori piatti sulla griglia fine (-1 = foto)."""
    srcp, pres, pal = a["liscia"], a["presenti"], a["pal"]
    gw, gh = g_size
    up = cv2.resize(srcp.astype(np.float32), (gw, gh), interpolation=cv2.INTER_CUBIC).clip(0, 255)
    lab = cv2.cvtColor(up / 255.0, cv2.COLOR_RGB2LAB)
    fz = cv2.resize((~a["foto"]).astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR) > 0.5
    out = np.full((gh, gw), -1, np.int16)
    best = np.full((gh, gw), np.inf, np.float32)
    for k in a["colori"]:
        pk = cv2.resize(pres[..., k].astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).astype(bool) & fz
        dk = _dist(lab, pal[k], 1.0)                 # crominanza piena: il bordo arancio/blu ha quasi la stessa L*
        sel = pk & (dk < best)
        best[sel] = dk[sel]
        out[sel] = k
    return out


# ----------------------------------------------------------------------------------------------- 6. tutto insieme
def costruisci(a, progetto, cartella="out", versione=1, griglia_max=6.0, tiff=True):
    v = a["valuta"]
    W, H, dpi, S = v["W"], v["H"], v["dpi"], v["fattore"]
    srcp, p, mmpp = a["srcp"], a["p"], a["mmpp"]
    hp, wp = srcp.shape[:2]
    os.makedirs(cartella, exist_ok=True)
    qf = a["quota_foto"]
    report = [v["testo"], "Zone fotografiche: nessuna, e' tutto vettoriale." if qf < 0.005 else
              "Zone fotografiche: tutta l'immagine (nessuna zona piatta da vettorializzare)." if qf > 0.995 else
              f"Zone fotografiche: {qf * 100:.0f}% dell'immagine; il resto e' vettoriale."]

    # --- griglia fine per i vettori
    g = max(2.0, min(S, griglia_max))
    gsize = (int(round(wp * g)), int(round(hp * g)))
    gx = gsize[0] / wp
    lbl = _etichette_alte(a, gsize)
    colori = {k: cmyk_pulito(a["pal"][k]) for k in a["colori"]}
    areas = {k: int((lbl == k).sum()) for k in a["colori"]}
    ordine = [k for k in sorted(areas, key=lambda k: -areas[k]) if areas[k] > 0]
    later = np.zeros(lbl.shape, bool)
    masks = {}
    r = max(2, int(round(g / 2)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for k in reversed(ordine):                       # ogni forma si allarga un po' SOTTO quelle disegnate dopo
        m = lbl == k
        masks[k] = m | (cv2.dilate(m.astype(np.uint8), ker).astype(bool) & later)
        later |= m

    tracce = {k: _traccia(masks[k], max(2, int((0.6 * g) ** 2)), 0.45 * g) for k in ordine}
    d = Document(W, H, title=progetto)
    d.layer("Immagini", printable=True)
    d.layer("Vettoriali", printable=True)
    n_forme, vicino = 0, []
    b = BLEED
    for k in ordine:
        for sub in tracce[k]:
            cmds = []
            for sp in sub:
                for c in sp:
                    if c[0] == "Z":
                        cmds.append(c)
                    else:
                        vv = c[1:]
                        cmds.append((c[0],) + tuple((vv[j] / gx - p) * mmpp for j in range(len(vv))))
            xs = [c[j] for c in cmds if c[0] != "Z" for j in range(1, len(c), 2)]
            ys = [c[j] for c in cmds if c[0] != "Z" for j in range(2, len(c), 2)]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            if x1 < -b or y1 < -b or x0 > W + b or y0 > H + b:
                continue                             # tutto fuori dall'abbondanza
            esce = x0 < 0 or y0 < 0 or x1 > W or y1 > H
            if not esce:
                m = min(x0, y0, W - x1, H - y1)
                if m < d.safe:
                    vicino.append(m)
            # superficie vera (esterno meno buchi): decide K100 o nero ricco come in graficami, ma senza che una
            # lettera grande diventi nero ricco solo perche' il suo riquadro supera 20 cm2
            d.path(cmds, fill=colori[k], bleed=True, label=f"colore {k + 1}", layer="Vettoriali",
                   area=_area_mm2(cmds))
            n_forme += 1
    if n_forme:
        report.append(f"Vettoriali: {n_forme} forme in {len(ordine)} colori: " +
                      ", ".join(f"C{c[0]} M{c[1]} Y{c[2]} K{c[3]}" for c in (colori[k] for k in ordine)) + ".")
    if n_forme and S > 8:
        report.append(f"Ingrandimento forte ({S:.0f}x): le forme vettoriali vengono da pochi pixel, quindi angoli un po' "
                      "smussati e piccole ondulazioni sulle curve. Per un logo da insegna o furgone conviene "
                      "ridisegnarlo (graficami: 'Rifare un logo da un'immagine').")
    if vicino:
        report.append(f"ATTENZIONE: {len(vicino)} forme stanno a meno di {d.safe:g} mm dal taglio (la piu' vicina a "
                      f"{min(vicino):.1f} mm), come nell'originale: controllale o riduci un po' l'immagine.")

    # --- foto: ingrandimento + controllore sull'immagine allargata a specchio
    src = a["src"]
    srcr = cv2.copyMakeBorder(src, p, p, p, p, cv2.BORDER_REFLECT_101)
    Ssize = (int(round(wp * S)), int(round(hp * S)))
    foto, _ = ingrandisci_foto(srcr, Ssize)
    err = float(np.abs(srcr.astype(np.float32) - _up(foto.astype(np.float32), (wp, hp))).mean())
    sx = Ssize[0] / wp
    # ritaglio esatto formato + 5 mm di abbondanza, ai dpi richiesti
    px = (round((W + 2 * b) / 25.4 * dpi), round((H + 2 * b) / 25.4 * dpi))
    bx = (p - b / mmpp, p - b / mmpp, p + (W + b) / mmpp, p + (H + b) / mmpp)   # in px dell'immagine allargata
    box_S = tuple(v_ * sx for v_ in bx)
    foto_f = Image.fromarray(foto).resize(px, Image.LANCZOS, box=box_S)
    box_g = tuple(v_ * gx for v_ in bx)
    lbl_f = np.asarray(Image.fromarray(lbl.astype(np.int32)).resize(px, Image.NEAREST, box=box_g))
    cm = np.asarray(in_cmyk(foto_f)).copy()
    for k in ordine:
        cm[lbl_f == k] = np.array(colori[k], np.float32) * 2.55 + 0.5
    raster = Image.fromarray(cm, "CMYK")
    if qf >= 0.005:
        report.append(f"Foto: ingrandita {S:.1f}x senza IA (pulizia JPEG + Lanczos + controllore). Rimpicciolita torna "
                      f"all'originale con uno scarto medio di {err:.1f} livelli su 255 (la sola pulizia del JPEG): "
                      "nessun dettaglio inventato.")
    if a["quota_foto"] > 0.05 and S > 2.5:
        report.append("Se la foto non e' abbastanza nitida: Magnific upscale in modo 'ultra-sublime' (fedele) solo "
                      "sulla foto; controllare prima il prezzo con simulate_cost.")

    name = nome_file(progetto, W, H, versione)
    eps = os.path.join(cartella, name + ".eps")
    pag = [{"doc": d, "nome": progetto, "immagini": [(raster, -b, -b, W + 2 * b, H + 2 * b)]}]
    rep = salva_tavole(eps, pag, dpi=dpi, ps_dpi=min(dpi, 150), colonne=1)
    ver = verifica(eps)
    prev_dir = os.path.join(cartella, "anteprime")
    pv = anteprime(eps, pag, prev_dir, dpi=150, colonne=1) + anteprime(eps, pag, prev_dir, dpi=150, guides=False, colonne=1)
    files = list(pv)
    if tiff:
        tf = os.path.join(cartella, name + "_immagine_CMYK.tif")
        raster.save(tf, compression="tiff_lzw", dpi=(dpi, dpi))
        files.append(tf)
        report.append(f"{os.path.basename(tf)}: l'immagine ingrandita con le zone piatte gia' pulite, "
                      "da usare in InDesign se non serve l'EPS (abbondanza 5 mm compresa).")
    notes = ["INGRANDIMENTO", "-------------"] + report + [""]
    zp = pacchetto(os.path.join(cartella, name + ".zip"), pag, eps, list(rep) if isinstance(rep, list) else [str(rep)],
                   files, notes)
    return {"eps": eps, "zip": zp, "anteprime": pv, "report": report, "verifica": ver, "salvataggio": rep,
            "raster": raster, "etichette": lbl_f, "foto_rgb": foto_f}
