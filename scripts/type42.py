"""Font TrueType/OpenType-TT -> risorsa PostScript Type 42 (font incorporato nella parte di stampa dell'EPS,
cosi' anteprime, stampa diretta e inserimento in altri programmi non dipendono dai font installati).
Il font viene ridotto ai soli caratteri usati; CharStrings contiene sia i nomi dei glifi del font sia i nomi
standard Adobe (AGL) ricavati dalla cmap, cosi' la ricodifica cp1252 del documento trova sempre il glifo giusto
(anche per i font senza nomi dei glifi, tabella post 3.0, come Kalam)."""
import io
from fontTools.ttLib import TTFont
from fontTools import subset
from fontTools.agl import UV2AGL

MAX = 65534


def type42(path, ps_name, testo):
    """Risorsa %%BeginResource ... %%EndResource con i soli glifi di `testo` (piu' ASCII). I font CFF (.otf con
    contorni PostScript) non sono Type 42: per quelli restituisce None e il font resta tra quelli richiesti."""
    tt = TTFont(path)
    if "glyf" not in tt:
        return None
    opts = subset.Options()
    opts.glyph_names = True
    opts.notdef_outline = True
    opts.name_IDs = ["*"]
    opts.layout_features = []
    opts.drop_tables += ["GSUB", "GPOS", "GDEF", "DSIG", "kern"]
    opts.hinting = True
    s = subset.Subsetter(options=opts)
    s.populate(unicodes=sorted({ord(c) for c in testo} | set(range(32, 127)) | {0xA0}))
    s.subset(tt)
    upm = tt["head"].unitsPerEm
    order = tt.getGlyphOrder()
    gid = {n: i for i, n in enumerate(order)}
    cs = dict(gid)
    for uv, gn in tt.getBestCmap().items():
        n = UV2AGL.get(uv, f"uni{uv:04X}")
        cs.setdefault(n, gid[gn])
        cs.setdefault(f"uni{uv:04X}", gid[gn])
    if tt["post"].formatType == 3.0:
        tt["post"].formatType = 2.0; tt["post"].extraNames = []; tt["post"].mapping = {}
    for t in ("GSUB", "GPOS", "GDEF"):
        if t in tt:
            del tt[t]
    b = io.BytesIO(); tt.save(b); data = b.getvalue()
    tt2 = TTFont(io.BytesIO(data))
    # punti di taglio ammessi: inizio di ogni tabella e, dentro glyf, inizio di ogni glifo
    tagli = set()
    for tag, entry in tt2.reader.tables.items():
        tagli.add(entry.offset)
        if tag == "glyf":
            loca = tt2["loca"]
            for off in loca.locations:
                tagli.add(entry.offset + off)
    tagli = sorted(t for t in tagli if 0 < t < len(data)) + [len(data)]
    pezzi, start, prev = [], 0, 0
    for t in tagli:
        if t - start > MAX:
            if prev == start:
                raise ValueError(f"{ps_name}: blocco indivisibile oltre 64 KB")
            pezzi.append(data[start:prev]); start = prev
        prev = t
    pezzi.append(data[start:])
    hd = tt2["head"]
    bbox = [hd.xMin / upm, hd.yMin / upm, hd.xMax / upm, hd.yMax / upm]
    righe = [f"%%BeginResource: font {ps_name}", "%!PS-TrueTypeFont-1.0-1.0", "11 dict begin",
             f"/FontName /{ps_name} def", "/FontType 42 def", "/PaintType 0 def",
             "/FontMatrix [1 0 0 1 0 0] def", "/FontBBox [" + " ".join(f"{v:.4f}" for v in bbox) + "] def",
             "/Encoding StandardEncoding def",
             f"/CharStrings {len(cs) + 1} dict dup begin"]
    riga = ""
    for n, g in sorted(cs.items(), key=lambda kv: kv[1]):
        it = f"/{n} {g} def "
        if len(riga) + len(it) > 200:
            righe.append(riga.rstrip()); riga = ""
        riga += it
    if riga:
        righe.append(riga.rstrip())
    righe.append("end readonly def")
    righe.append("/sfnts [")
    for p in pezzi:
        h = p.hex()
        righe.append("<")
        righe += [h[k:k + 128] for k in range(0, len(h), 128)]
        righe.append(">")
    righe += ["] def", "FontName currentdict end definefont pop", "%%EndResource"]
    return "\r".join(righe)
