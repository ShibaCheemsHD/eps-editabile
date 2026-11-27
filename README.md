# eps-editabile

File di supporto della skill **graficami** di Claude (prima si chiamava eps-editabile), che genera progetti di stampa come EPS nativi di Illustrator: testo vivo, livelli, abbondanza 5 mm e controlli di stampa.

- `modello/modello_illustrator.eps`: il modello Illustrator da cui vengono clonate le strutture native (solo dati privati, anonimizzati).
- `scripts/`: generatore (`epsbuilder.py`, `tedoc.py`), download dei font Google (`fetch_fonts.py`), pacchetto di consegna (`package.py`).
- `scripts/tavole.py`: un solo EPS con più tavole (artboard) e immagini raster incorporate; usa `immagini.py` (CMYK FOGRA39, blocco raster nativo, immagine PostScript Flate) e `type42.py` (font incorporati nella parte di stampa). Provato sul calendario 2027 (12 tavole 330×480 mm con foto), aperto correttamente in Illustrator.

- `scripts/ingrandisci.py`: "Ingrandisci per la stampa", upscaler ibrido. Divide un'immagine piccola in zone piatte (scritte, loghi, campiture → tracciati vettoriali con CMYK puliti) e zone fotografiche (ingrandimento gratuito senza IA con controllore: rimpicciolito torna all'originale) e consegna un EPS con livelli `Immagini` + `Vettoriali`, piu' un TIFF CMYK. Richiede `potrace` e `opencv-contrib-python-headless<5`.

La skill scarica questi file all'inizio di ogni lavoro. Non serve fare nulla qui a mano.
