"""Immagini raster incorporate negli EPS di eps-editabile.

- in_cmyk(): sRGB -> CMYK FOGRA39 (colorimetrico relativo + compensazione del punto nero), copertura max 300%.
- raster_nativo(): blocco raster per i dati nativi di Illustrator, con la sintassi clonata dai pennelli raster
  del modello (%AI5_BeginRaster / Xh / XI, CMYK interlacciato 8 bit + piano alfa).
- ps_immagine(): la stessa immagine per la parte PostScript (stampa diretta, anteprime): CMYK grezzo compresso
  Flate, dati binari. MAI JPEG CMYK: Ghostscript lo vuole con /Decode invertito e Illustrator lo mostra in negativo.
"""
import glob, os, zlib
import numpy as np
from PIL import Image, ImageCms

Image.MAX_IMAGE_PIXELS = None
MM = 72 / 25.4
FOGRA = "/usr/share/texlive/texmf-dist/tex/generic/colorprofiles/FOGRA39L_coated.icc"


def profilo_cmyk():
    """Profilo FOGRA39 (pacchetto texlive-base); se manca prova a installarlo, poi ripiega su quello di Ghostscript."""
    if not os.path.exists(FOGRA):
        os.system("apt-get install -y -qq texlive-base >/dev/null 2>&1 || "
                  "(apt-get update -qq && apt-get install -y -qq texlive-base) >/dev/null 2>&1")
    if os.path.exists(FOGRA):
        return FOGRA, "FOGRA39 (ISO Coated v2)"
    alt = sorted(glob.glob("/usr/share/ghostscript/*/iccprofiles/default_cmyk.icc"))
    if alt:
        return alt[-1], "CMYK generico di Ghostscript (FOGRA39 non disponibile: segnalarlo nel LEGGIMI)"
    raise SystemExit("Nessun profilo CMYK disponibile")


def in_cmyk(img, tac=300.0):
    """Immagine PIL (RGB/RGBA/L/CMYK) -> CMYK di stampa. Un'immagine gia' CMYK viene solo limitata a `tac`."""
    if img.mode == "CMYK":
        c = np.asarray(img).astype(np.float32)
    else:
        prof, _ = profilo_cmyk()
        t = ImageCms.buildTransform(ImageCms.createProfile("sRGB"), ImageCms.getOpenProfile(prof), "RGB", "CMYK",
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                    flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bianco = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bianco, img)
        c = np.asarray(ImageCms.applyTransform(img.convert("RGB"), t)).astype(np.float32)
    over = c.sum(2) / 2.55 > tac
    if over.any():                                   # riduce C, M e Y in proporzione, il nero resta
        cmy = c[..., :3]
        room = np.clip(tac * 2.55 - c[..., 3], 0, None)
        f = np.where(over, room / np.maximum(cmy.sum(2), 1e-6), 1.0)
        c[..., :3] = cmy * np.minimum(f, 1.0)[..., None]
    return Image.fromarray(np.clip(c + 0.5, 0, 255).astype(np.uint8), "CMYK")


def raster_nativo(img_cmyk, x_pt, y_top_pt, dpi):
    """Blocco raster nei dati nativi (coordinate in pt di Illustrator, origine in basso a sinistra della tavola 1).
    Matrice: arte = (tx + a*u - c*v, ty + b*u - d*v), v = riga di pixel dall'alto (verificato con ai-file sui file
    di Illustrator). Con d = +s e ty = bordo ALTO l'immagine e' dritta e scende da (tx, ty).
    Il conteggio di %%BeginData esclude il piano alfa; nessun a capo prima di %%EndData."""
    w, h = img_cmyk.size
    s = 72.0 / dpi
    m = f"[ {s:.6g} 0 0 {s:.6g} {x_pt:.4f} {y_top_pt:.4f} ]"
    cmyk = img_cmyk.tobytes()                        # interlacciato C M Y K, righe dall'alto
    head = ("0 1 0 0 1 Xy\r%AI5_File:\r%AI5_BeginRaster\r() 1 XG\r/DeviceCMYK XN\r"
            f"{m} {w} {h} 0 Xh\r"
            f"{m} 0 0 {w} {h} {w} {h} 8 4 1 18 1 0 4 4 0 0\r"
            f"%%BeginData: {3 + len(cmyk)}\rXI\n").encode("latin-1")
    return head + cmyk + b"\xff" * (w * h) + b"%%EndData\rXH\r%AI5_EndRaster\rN\r"


def ps_immagine(img_cmyk, x_pt, y_pt, w_pt, h_pt):
    """Immagine per la parte PostScript: (x_pt, y_pt) = angolo in BASSO a sinistra. Restituisce bytes binari:
    l'intestazione dell'EPS deve dire %%DocumentData: Binary."""
    w, h = img_cmyk.size
    z = zlib.compress(img_cmyk.tobytes(), 6)
    return (f"gsave\r{x_pt:.4f} {y_pt:.4f} translate {w_pt:.4f} {h_pt:.4f} scale\r"
            "/DeviceCMYK setcolorspace\r"
            f"<< /ImageType 1 /Width {w} /Height {h} /BitsPerComponent 8 /Decode [0 1 0 1 0 1 0 1]\r"
            f"/ImageMatrix [{w} 0 0 -{h} 0 {h}] /DataSource currentfile /FlateDecode filter >>\r"
            f"%%BeginData: {len(z) + 6} Binary Bytes\rimage\n").encode("latin-1") + z + b"\r%%EndData\rgrestore\r"
