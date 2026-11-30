"""Vettorializzazione pulita di illustrazioni (acquerello, pennello) per la stampa.

Principio: tutto si decide in MILLIMETRI DI STAMPA, non in pixel della sorgente.
  - si traccia a 1200 ppi alla misura finale (dettagli più fini non si stampano né si vedono);
  - forme e buchi più piccoli di A_MIN spariscono (inghiottiti dal colore vicino);
  - i confini tra toni dentro una stessa macchia si ammorbidiscono (sono sfumature: la loro forma
    esatta non si vede), il contorno esterno resta netto;
  - due toni si fondono quando la differenza di colore (ΔE2000) non si vedrebbe in stampa.
Poi si misura la fedeltà (vettoriale ridisegnato contro sorgente) e si contano i tracciati.

Uso tipico (ritaglio di un'immagine ingrandita U volte con Magnific, coordinate del ritaglio in px 1x):
    layers, rep = traccia_ritaglio(img, 4, (x0, y0, x1, y1), larghezza_mm, "tmp", "nome", carta=(246, 246, 245))
    # rep: toni, sottotracciati, punti, dE_medio/dE_p95 (colore), contorno_mm/area_diversa_% (forma)
    for i, l in enumerate(layers):            # l["groups"]: forme con i loro buchi; l["rgb"]: colore
        ...  # disegna i gruppi (tracciati composti piccoli) con il colore convertito in CMYK
Richiede: potrace, opencv-python-headless, scikit-image, scikit-learn, scipy, pycairo (solo per i controlli).
"""
import os, re, subprocess, json
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import deltaE_ciede2000, rgb2lab, lab2rgb
from sklearn.cluster import MiniBatchKMeans

# ------------------------------------------------------------------ soglie (mm di stampa, ΔE2000)
SOGLIE = dict(
    ppi=2400,          # risoluzione di tracciatura alla misura finale (mai oltre quella della sorgente)
    a_min=0.006,       # mm²: forme/buchi più piccoli (≈ puntino da 0,09 mm, il minimo che la stampa digitale tiene) spariscono
    sigma_bordo=0.012, # mm: lisciatura minima del contorno esterno (resta fedele all'originale)
    sigma_toni=0.10,   # mm: lisciatura dei confini fra toni dentro la macchia (sono sfumature)
    de_fondi=8.0,      # ΔE00 sotto cui due toni si fondono sempre (≈ tolleranza fra due tirature della stessa stampa)
    de_piccoli=10.0,   # ΔE00 sotto cui si fonde un tono che copre poco
    l_scuri=35.0,      # toni più scuri di L 35: l'aumento del punto in stampa li avvicina...
    de_scuri=14.0,     # ...quindi si fondono fino a ΔE00 14
    quota_piccoli=0.04,  # "poco" = meno del 4% dell'elemento
    croma_neutro=10.0, # sotto questo croma un colore è inchiostro/grigio (famiglia separata)
    k_iniziale=8,      # toni di partenza per famiglia (poi si fondono)
    tol_mm=0.03,       # semplificazione finale: scarto massimo dal contorno tracciato (mm) — invisibile in stampa
    angolo=70.0,       # deviazione (gradi) oltre cui un punto è uno spigolo vero e non si arrotonda
    opt_mm=0.015,      # tolleranza di semplificazione delle curve di potrace (mm)
    copertura=0.5,     # dove l'inchiostro copre almeno questa frazione è "pieno" (0,5 = contorno a metà sfumatura)
    de_morbido=15.0,   # ΔE00: sotto è una sfumatura (confine da ammorbidire), sopra è un segno netto (si conserva)
    ricco=0.6,         # mm²·ΔE: una macchia si vede solo se ΔE00 verso ciò che la circonda × area >= ricco
    de_carta=10.0,     # ΔE00 dal bianco sotto cui un pixel è carta
    a_velatura=3.0,    # mm²: velature chiare più grandi di così restano colore (sotto: striature = carta)
    filtro_mm=0.08,    # filtro che conserva i bordi: toglie la grana più fine, tiene striature e contorni
    filtro_colore=22,  # forza del filtro sul colore (0–255)
)

def _lab(rgb_u8):
    return rgb2lab(rgb_u8.astype(np.float32) / 255.0).astype(np.float32)

def _de(a, b):
    return float(deltaE_ciede2000(np.array(a, float)[None], np.array(b, float)[None])[0])

def _relabel_small(lbl, valid, a_px, bg=-1):
    """componenti (per tono) più piccole di a_px: prendono il tono più vicino; se intorno c'è solo fondo, spariscono"""
    out = lbl.copy()
    for t in np.unique(lbl[valid]):
        m = lbl == t
        cc, n = ndi.label(m)
        if n == 0: continue
        s = ndi.sum(m, cc, range(1, n + 1))
        small = np.isin(cc, np.where(s < a_px)[0] + 1)
        out[small] = -2
    unk = out == -2
    if unk.any():
        _, (iy, ix) = ndi.distance_transform_edt(unk, return_indices=True)
        out[unk] = out[iy[unk], ix[unk]]
    return out

def _visibilita(lbl, C, mm_px, K, a_min_px, passes=4):
    """Legge di Riccò: una macchia piccola si vede solo se contrasto × area supera una soglia.
    Ogni isola di un tono (anche le isole di carta = buchi, e le isole di colore sulla carta) con
    ΔE00(verso il vicino prevalente) × area_mm² < K viene assorbita dal vicino. Mai sotto a_min."""
    PAPER = np.array([100., 0, 0])
    col = lambda t: PAPER if t < 0 else np.asarray(C[t])
    px2 = mm_px ** 2
    out = lbl.copy()
    for _ in range(passes):
        changed = 0
        for t in list(np.unique(out)):
            m = out == t
            cc, n = ndi.label(m)
            if n == 0: continue
            sl = ndi.find_objects(cc)
            sizes = ndi.sum(m, cc, range(1, n + 1))
            for i in range(n):
                area = sizes[i] * px2
                if area * 5 >= K and sizes[i] >= a_min_px:    # abbastanza grande da vedersi anche col contrasto minimo fra toni: resta
                    continue
                sy, sx = sl[i]
                y0, y1 = max(0, sy.start - 2), min(out.shape[0], sy.stop + 2)
                x0, x1 = max(0, sx.start - 2), min(out.shape[1], sx.stop + 2)
                comp = cc[y0:y1, x0:x1] == i + 1
                ring = ndi.binary_dilation(comp, iterations=1) & ~comp
                nb = out[y0:y1, x0:x1][ring]
                if nb.size == 0: continue
                vals, cnt = np.unique(nb, return_counts=True)
                v = int(vals[cnt.argmax()])
                if v == t: continue
                de = _de(col(t), col(v))
                if sizes[i] < a_min_px or de * area < K:
                    out[y0:y1, x0:x1][comp] = v; changed += 1
        if not changed: break
    return out

def _merge_tones(cent, area, fam):
    """fonde i toni troppo simili: restituisce mappa vecchio->nuovo e i nuovi centri (Lab)"""
    groups = [[i] for i in range(len(cent))]
    C = [np.array(c, float) for c in cent]; A = [float(a) for a in area]; F = list(fam)
    tot = sum(A)
    while True:
        best = None
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                if F[i] != F[j]: continue
                de = _de(C[i], C[j])
                small = min(A[i], A[j]) / tot < SOGLIE["quota_piccoli"]
                lim = SOGLIE["de_piccoli"] if small else SOGLIE["de_fondi"]
                if max(C[i][0], C[j][0]) < SOGLIE["l_scuri"]:
                    lim = max(lim, SOGLIE["de_scuri"])      # i toni molto scuri in stampa si schiacciano
                if de < lim and (best is None or de < best[0]): best = (de, i, j)
        if not best: break
        _, i, j = best
        w = A[i] + A[j]
        C[i] = (C[i] * A[i] + C[j] * A[j]) / w; A[i] = w; groups[i] += groups[j]
        del C[j], A[j], F[j], groups[j]
    mapping = {}
    for g, members in enumerate(groups):
        for m in members: mapping[m] = g
    return mapping, C, F

def _potrace(mask, path, turd, opt):
    pbm = path[:-4] + ".pbm"
    Image.fromarray(((~mask) * 255).astype(np.uint8)).convert("1").save(pbm)
    subprocess.run(["potrace", pbm, "-s", "-t", str(int(turd)), "-a", "1.0", "-O", f"{opt:.3f}", "-u", "10", "-o", path], check=True)
    os.remove(pbm)

def parse_svg_path(d):
    toks = re.findall(r'[MmLlCcZz]|-?\d*\.?\d+(?:e-?\d+)?', d)
    i = 0; cmd = None; cur = (0.0, 0.0); start = cur; subs = []; sp = []
    def num():
        nonlocal i
        v = float(toks[i]); i += 1; return v
    while i < len(toks):
        t = toks[i]
        if re.fullmatch(r'[MmLlCcZz]', t):
            cmd = t; i += 1
            if cmd in 'Zz':
                sp.append(('Z',)); subs.append(sp); sp = []; cur = start; continue
        if cmd in 'Mm':
            x, y = num(), num()
            if cmd == 'm': x, y = cur[0] + x, cur[1] + y
            if sp: subs.append(sp)
            sp = [('M', x, y)]; cur = start = (x, y); cmd = 'L' if cmd == 'M' else 'l'
        elif cmd in 'Ll':
            x, y = num(), num()
            if cmd == 'l': x, y = cur[0] + x, cur[1] + y
            sp.append(('L', x, y)); cur = (x, y)
        elif cmd in 'Cc':
            v = [num() for _ in range(6)]
            if cmd == 'c':
                v = [cur[0] + v[0], cur[1] + v[1], cur[0] + v[2], cur[1] + v[3], cur[0] + v[4], cur[1] + v[5]]
            sp.append(('C',) + tuple(v)); cur = (v[4], v[5])
    if sp: subs.append(sp)
    return subs


def _parse_svg(path, ox, oy, mm_per_px):
    t = open(path).read()
    hh = float(re.search(r'height="([\d.]+)pt"', t).group(1))
    groups = []
    for d_ in re.findall(r'<path d="([^"]+)"', t):
        g = []
        for sp in parse_svg_path(d_):
            n = []
            for c in sp:
                if c[0] == 'Z': n.append(c); continue
                v = c[1:]
                n.append((c[0],) + tuple(val for j in range(0, len(v), 2) for val in (
                    ox + v[j] * 0.1 * mm_per_px, oy + (hh - v[j + 1] * 0.1) * mm_per_px)))
            g.append(n)
        groups.append(g)
    return groups

def vettorializza(rgb, fg, larghezza_mm, workdir, nome, soglie=None, famiglie=True, zona=None):
    """rgb: HxWx3 uint8 su carta bianca; fg: maschera dell'elemento (stessa misura) o None;
    larghezza_mm: larghezza a cui verrà stampato il ritaglio. Coordinate in uscita: mm dal ritaglio."""
    S = dict(SOGLIE); S.update(soglie or {})
    os.makedirs(workdir, exist_ok=True)
    H, W = rgb.shape[:2]
    px_mm = S["ppi"] / 25.4
    scale = larghezza_mm * px_mm / W
    if scale < 1:
        rgb = cv2.resize(rgb, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
        if fg is not None: fg = cv2.resize(fg.astype(np.uint8) * 255, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA) > 127
    h, w = rgb.shape[:2]
    mm_px = larghezza_mm / w
    a_px = S["a_min"] / mm_px ** 2
    # 1) SAGOMA dalla sorgente non filtrata: il contorno sta dove l'inchiostro copre il 50%
    #    (come lo vede l'occhio); le striature chiare del pennello restano buchi; restano piene
    #    solo le velature chiare grandi (>= a_velatura), che sono volute.
    L0 = _lab(rgb)
    if zona is not None and zona.shape != rgb.shape[:2]:
        zona = cv2.resize(zona.astype(np.uint8) * 255, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA) > 127
    if fg is None:
        de0 = np.linalg.norm((L0 - np.array([100., 0, 0])).astype(np.float32), axis=2)   # ΔE76: basta per carta/inchiostro
        ink = de0 > S["de_carta"]
        if zona is not None: ink &= zona
        # copertura LOCALE: distanza dalla carta rispetto al colore pieno più vicino (entro 0,15 mm).
        # Così una velatura chiara di cotto resta piena (è lontana dalla carta come i suoi vicini),
        # mentre il bordo sfumato di un tratto e le striature bianche restano fuori.
        win = max(3, int(round(0.15 / mm_px)) | 1)
        dmax = ndi.maximum_filter(np.where(ink, de0, 0), size=win)
        cov = de0 / np.maximum(dmax, S["de_carta"])
        cov = ndi.gaussian_filter(cov, S["sigma_bordo"] / mm_px)
        core = (cov > S["copertura"]) & (de0 > S["de_carta"])
        pale = ink & ~core
        cc, n = ndi.label(pale)
        if n:
            s_ = ndi.sum(pale, cc, range(1, n + 1)); big = np.zeros(n + 1, bool); big[1:] = s_ >= S["a_velatura"] / mm_px ** 2
            core = core | big[cc]
        fg = core
    if zona is not None:
        fg &= zona
    fg = _clean_mask(fg, a_px)
    fg_src = fg.copy()
    # 2) "smescolare" i pixel di bordo e delle linee sottili: sono inchiostro + carta mescolati dal
    #    campionamento e sembrano più chiari di quello che sono. Si riporta ogni pixel al colore pieno
    #    del tratto vicino (copertura stimata rispetto al punto più scuro entro 0,1 mm).
    dE = np.linalg.norm((L0 - np.array([100., 0, 0])).astype(np.float32), axis=2)
    win = max(3, int(round(0.1 / mm_px)) | 1)
    dmx = ndi.maximum_filter(np.where(fg, dE, 0), size=win)
    cov = np.clip(dE / np.maximum(dmx, 1e-3), 0.05, 1.0)
    f_ = rgb.astype(np.float32)
    pure = 255 - (255 - f_) / cov[..., None]
    # solo vicino alla carta (entro 0,04 mm): dentro una macchia le striature chiare sono vere, non miscugli
    vicino = fg & ~ndi.binary_erosion(fg, iterations=max(1, round(0.04 / mm_px)))
    rgb = np.where(vicino[..., None], np.clip(pure, 0, 255), f_).astype(np.uint8)
    # 3) TONI dall'immagine filtrata (toglie la grana sotto la soglia di visibilità, conserva i bordi)
    if S["filtro_mm"] > 0:
        sp = S["filtro_mm"] / mm_px
        for _ in range(2):
            rgb_f = cv2.bilateralFilter(rgb if _ == 0 else rgb_f, d=int(2 * round(2 * sp) + 1), sigmaColor=S["filtro_colore"], sigmaSpace=sp)
    else:
        rgb_f = rgb
    L = _lab(rgb_f)
    # famiglie: inchiostro/neutri e colori
    if zona is not None:
        fg &= zona
    chroma = np.hypot(L[..., 1], L[..., 2])
    # famiglie di colore: 2 = cotto/caldi, 1 = verdi/freddi, 0 = inchiostro e grigi (sopra a tutto)
    # un nero leggermente caldo o verdognolo resta "inchiostro": la soglia di croma cresce coi toni scuri
    neutro = chroma < S["croma_neutro"] + 0.15 * (100 - L[..., 0])
    famv = np.where(neutro, 0, np.where(L[..., 1] > 6, 2, 1)) if famiglie else np.ones(fg.shape, int)
    # toni di partenza
    cent, area, fam, lbl = [], [], [], np.full(fg.shape, -1, np.int32)
    # i pixel del bordo sono un misto inchiostro+carta: i CENTRI dei toni si calcolano solo sull'interno
    # (così non nascono toni "alone" chiari lungo i contorni); poi ogni pixel, bordo compreso e linee
    # sottili comprese, prende il tono più vicino DELLA SUA famiglia.
    bordo_px = max(1, round(0.04 / mm_px))
    interno = ndi.binary_erosion(fg, iterations=bordo_px)
    for f in (2, 1, 0):
        m = fg & (famv == f)
        if m.sum() < a_px: continue
        mi = m & interno
        if mi.sum() < 200: mi = m
        X = L[mi]; k = min(S["k_iniziale"], max(1, len(X) // 500))
        smp = X[np.random.default_rng(0).choice(len(X), min(len(X), 200000), replace=False)]
        km = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=8192).fit(smp)
        lab_ = km.predict(L[m])
        base = len(cent)
        lbl[m] = lab_ + base
        for i in range(k):
            cent.append(km.cluster_centers_[i]); area.append(int((lab_ == i).sum())); fam.append(f)
    mapping, C, F = _merge_tones(cent, area, fam)
    if lbl.max() >= 0:
        lut = np.array([mapping.get(v, -1) for v in range(lbl.max() + 1)], np.int32)
        lbl = np.where(lbl >= 0, lut[np.maximum(lbl, 0)], -1).astype(np.int32)
    # confini fra toni: maggioranza morbida (sigma_toni), solo dentro la macchia
    n = len(C)
    if n > 1:
        sig = S["sigma_toni"] / mm_px
        # maggioranza morbida SOLO fra toni della stessa famiglia: una linea d'inchiostro sottile
        # sopra il cotto non può essere "mangiata" dal cotto
        # e solo fra toni VICINI di colore (ΔE00 < de_morbido): si ammorbidiscono le sfumature
        # dell'acquerello, mai le striature e i segni netti (una striatura chiara nel tronco resta)
        DE = np.array([[_de(C[i], C[j]) if F[i] == F[j] else 999 for j in range(n)] for i in range(n)])
        ok = DE < S["de_morbido"]
        lb = np.maximum(lbl, 0)
        best = np.full(lbl.shape, -1.0, np.float32); arg = lbl.copy()
        for t in range(n):
            g = ndi.gaussian_filter((lbl == t).astype(np.float32), sig)
            up = (g > best) & ok[lb, t] & (lbl >= 0); best[up] = g[up]; arg[up] = t
        lbl = np.where(fg, arg, -1)
    else:
        lbl = np.where(fg, 0, -1)
    lbl[~fg] = -1
    lbl = _visibilita(lbl, C, mm_px, S["ricco"], a_px)
    fg = lbl >= 0
    # ricalcola i colori come media reale dei pixel del tono
    C = [L[lbl == t].mean(0) if (lbl == t).any() else C[t] for t in range(n)]
    # ordine di sovrapposizione: per famiglia (colori sotto, inchiostro sopra), dal chiaro allo scuro
    RANK = {2: 0, 1: 1, 0: 2}                      # cotto sotto, verdi, inchiostro sopra
    sotto_px = max(1, round(0.04 / mm_px))          # le famiglie sotto passano 0,04 mm sotto quelle sopra: niente fessure
    # per ogni famiglia: il tono più esteso fa da FONDO e copre tutta la sagoma della famiglia (un solo
    # contorno esterno); gli altri toni sono solo le loro macchie, appoggiate sopra. Ogni confine fra
    # toni è tracciato una volta sola (prima veniva tracciato da entrambi i lati).
    area_t = {t: int((lbl == t).sum()) for t in range(n)}
    order = []
    for f in sorted(set(F), key=lambda f: RANK[f]):
        ts = [t for t in range(n) if F[t] == f and area_t[t] > 0]
        if not ts: continue
        base = max(ts, key=lambda t: area_t[t])
        order += [base] + sorted([t for t in ts if t != base], key=lambda t: -C[t][0])
    basi = {order[0]} | {order[i] for i in range(1, len(order)) if F[order[i]] != F[order[i - 1]]}
    layers = []
    for pos, t in enumerate(order):
        if t in basi:
            m = np.isin(lbl, [u for u in range(n) if F[u] == F[t]])
            alte = [u for u in order if RANK[F[u]] > RANK[F[t]]]
            if alte:
                m = m | (ndi.binary_dilation(m, iterations=sotto_px) & np.isin(lbl, alte))
        else:
            m = lbl == t
        m = _clean_mask(m, a_px)
        if not m.any(): continue
        svg = f"{workdir}/{nome}_{pos:02d}.svg"
        _potrace(m, svg, a_px, S["opt_mm"] / mm_px)
        rgbc = (np.clip(lab2rgb(np.array(C[t])[None, None])[0, 0], 0, 1) * 255).round().astype(int).tolist()
        layers.append({"rgb": rgbc, "lab": [float(v) for v in C[t]], "family": {0: "ink", 1: "green", 2: "terra"}[F[t]],
                       "groups": _parse_svg(svg, 0, 0, mm_px)})
    if S["tol_mm"] > 0:
        import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from semplifica import semplifica
        for l in layers:
            l["groups"] = [[semplifica(sp, tol=S["tol_mm"], angolo=S["angolo"]) for sp in g] for g in l["groups"]]
    for l in layers: l["subs"] = [sp for g in l["groups"] for sp in g]
    rep = report(layers)
    rep.update(fedelta(layers, rgb, fg, mm_px))
    rep.update(sagoma(layers, fg_src, mm_px))
    rep["mm_px"] = mm_px
    return layers, rep

def _clean_mask(m, a_px):
    cc, n = ndi.label(m)
    if n:
        s = ndi.sum(m, cc, range(1, n + 1)); keep = np.zeros(n + 1, bool); keep[1:] = s >= a_px; m = keep[cc]
    holes = ndi.binary_fill_holes(m) & ~m
    cc, n = ndi.label(holes)
    if n:
        s = ndi.sum(holes, cc, range(1, n + 1)); small = np.zeros(n + 1, bool); small[1:] = s < a_px; m = m | small[cc]
    return m

def report(layers):
    sub = sum(len(l["subs"]) for l in layers)
    anc = sum(1 for l in layers for sp in l["subs"] for c in sp if c[0] in "MLC")
    return {"toni": len(layers), "sottotracciati": sub, "punti": anc}

def render(layers, w, h, mm_px):
    import cairo
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h); c = cairo.Context(s)
    c.set_source_rgb(1, 1, 1); c.paint(); c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    k = 1 / mm_px
    for l in layers:
        c.new_path()
        for sp in l["subs"]:
            for cm in sp:
                if cm[0] == 'M': c.move_to(cm[1] * k, cm[2] * k)
                elif cm[0] == 'L': c.line_to(cm[1] * k, cm[2] * k)
                elif cm[0] == 'C': c.curve_to(*[v * k for v in cm[1:]])
                elif cm[0] == 'Z': c.close_path()
        r, g, b = l["rgb"]; c.set_source_rgb(r / 255, g / 255, b / 255); c.fill()
    a = np.frombuffer(s.get_data(), np.uint8).reshape(h, s.get_stride() // 4, 4)[:, :w, :3][..., ::-1]
    return a.copy()

def fedelta(layers, rgb, fg, mm_px):
    """ΔE00 fra sorgente e vettoriale ridisegnato, guardati alla distanza di lettura (sfocatura 0,1 mm)"""
    h, w = rgb.shape[:2]
    vec = render(layers, w, h, mm_px)
    f = max(1, int(np.ceil(max(h, w) / 2500)))           # confronto a risoluzione ridotta (memoria)
    if f > 1:
        rgb = cv2.resize(rgb, (w // f, h // f), interpolation=cv2.INTER_AREA); vec = cv2.resize(vec, (w // f, h // f), interpolation=cv2.INTER_AREA)
        fg = cv2.resize(fg.astype(np.uint8), (w // f, h // f), interpolation=cv2.INTER_NEAREST) > 0; mm_px = mm_px * f
    sig = 0.1 / mm_px
    a = ndi.gaussian_filter(rgb.astype(np.float32), (sig, sig, 0)); b = ndi.gaussian_filter(vec.astype(np.float32), (sig, sig, 0))
    de = deltaE_ciede2000(rgb2lab(a / 255), rgb2lab(b / 255))
    zone = ndi.binary_dilation(fg, iterations=max(1, int(0.2 / mm_px)))
    v = de[zone]
    return {"dE_medio": round(float(v.mean()), 2), "dE_p95": round(float(np.percentile(v, 95)), 2)}

def sagoma(layers, fg, mm_px):
    """scostamento medio del contorno tracciato da quello della sorgente (mm) e area sbagliata (%)"""
    h, w = fg.shape
    v = render(layers, w, h, mm_px).mean(2) < 250
    xor = (v ^ fg).sum()
    per = max(1, (fg ^ ndi.binary_erosion(fg)).sum())
    return {"contorno_mm": round(float(xor / per * mm_px), 4), "area_diversa_%": round(float(xor / max(1, fg.sum()) * 100), 2)}

def traccia_ritaglio(img, U, box, larghezza_mm, workdir, nome, carta=None, zona_fn=None, soglie=None):
    """img: immagine PIL ingrandita U volte; box: (x0, y0, x1, y1) in px dell'originale 1x;
    larghezza_mm: a che larghezza verrà stampato il ritaglio. Ritorna i livelli in coordinate 1x."""
    x0, y0, x1, y1 = box
    S_ = dict(SOGLIE); S_.update(soglie or {})
    tw = round(larghezza_mm * S_["ppi"] / 25.4)
    pc = img.crop((int(x0 * U), int(y0 * U), int(x1 * U), int(y1 * U))).convert("RGB")
    Ue = U
    if tw < pc.width:                                 # subito alla risoluzione di lavoro (memoria e tempo)
        pc = pc.resize((tw, round(pc.height * tw / pc.width)), Image.BOX); Ue = tw / (x1 - x0)
    a = np.asarray(pc).astype(np.float32)
    if carta is not None:
        a = a * 255 / np.asarray(carta, np.float32)
    a = np.clip(a, 0, 255).astype(np.uint8)
    zona = zona_fn(a, Ue, box) if zona_fn else None
    layers, rep = vettorializza(a, None, larghezza_mm, workdir, nome, soglie=soglie, zona=zona)
    k = (x1 - x0) / larghezza_mm                      # px 1x per mm
    tf = lambda sp: [c if c[0] == 'Z' else (c[0],) + tuple((x0 + v * k) if i % 2 == 0 else (y0 + v * k) for i, v in enumerate(c[1:])) for c in sp]
    for l in layers:
        l["groups"] = [[tf(sp) for sp in g] for g in l["groups"]]
        l["subs"] = [sp for g in l["groups"] for sp in g]
    return layers, rep
