"""Semplificazione dei tracciati (come "Semplifica" di Illustrator, ma con tolleranza in mm):
il contorno viene campionato, ripulito dal tremolio del bordo pixel, diviso agli angoli veri
e ri-approssimato con il minor numero di curve di Bézier che restano entro la tolleranza
(algoritmo di Schneider, "An Algorithm for Automatically Fitting Digitized Curves", 1990)."""
import numpy as np
from scipy import ndimage as ndi

def _bez(P, t):
    t = t[:, None]; m = 1 - t
    return m**3 * P[0] + 3 * m * m * t * P[1] + 3 * m * t * t * P[2] + t**3 * P[3]

def _bez_d(P, t):
    t = t[:, None]; m = 1 - t
    return 3 * m * m * (P[1] - P[0]) + 6 * m * t * (P[2] - P[1]) + 3 * t * t * (P[3] - P[2])

def _bez_dd(P, t):
    t = t[:, None]
    return 6 * (1 - t) * (P[2] - 2 * P[1] + P[0]) + 6 * t * (P[3] - 2 * P[2] + P[1])

def campiona(sp, passo):
    """sottotracciato [('M',x,y),('L'|'C',...),...,('Z',)] -> punti densi (chiuso)"""
    pts = []; cur = None; start = None
    for c in sp:
        if c[0] == 'M': cur = np.array(c[1:3]); start = cur; pts.append(cur)
        elif c[0] == 'L':
            p = np.array(c[1:3]); n = max(1, int(np.hypot(*(p - cur)) / passo))
            for i in range(1, n + 1): pts.append(cur + (p - cur) * i / n)
            cur = p
        elif c[0] == 'C':
            P = np.array([cur, c[1:3], c[3:5], c[5:7]], float)
            L = sum(np.hypot(*(P[i + 1] - P[i])) for i in range(3))
            n = max(2, int(L / passo)); pts += list(_bez(P, np.linspace(0, 1, n + 1)[1:]))
            cur = P[3]
    pts = np.array(pts)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]): pts = pts[:-1]
    return pts

def _ricampiona(pts, passo):
    q = np.vstack([pts, pts[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(8, int(d[-1] / passo))
    s = np.linspace(0, d[-1], n, endpoint=False)
    return np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])]

def _angoli(pts, win, soglia_deg):
    n = len(pts)
    a = pts - np.roll(pts, win, 0); b = np.roll(pts, -win, 0) - pts
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.hypot(*a.T) * np.hypot(*b.T) + 1e-12), -1, 1)))
    cand = ang > soglia_deg
    # un solo angolo per gruppo: il massimo locale
    idx = [i for i in range(n) if cand[i] and ang[i] >= ang[(i - 1) % n] and ang[i] >= ang[(i + 1) % n]]
    out = []
    for i in idx:
        if not out or i - out[-1] > win: out.append(i)
    if len(out) > 1 and out[0] + n - out[-1] <= win: out.pop()
    return out

def _fit(pts, t1, t2, tol, depth=0):
    if len(pts) == 2:
        d = np.hypot(*(pts[1] - pts[0])) / 3
        return [np.array([pts[0], pts[0] + t1 * d, pts[1] + t2 * d, pts[1]])]
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; u = u / u[-1]
    P = _gen(pts, u, t1, t2)
    err, split = _err(pts, P, u)
    if err < tol: return [P]
    if err < 4 * tol:
        for _ in range(8):
            u = _repar(P, pts, u); P = _gen(pts, u, t1, t2); err, split = _err(pts, P, u)
            if err < tol: return [P]
    if depth > 40 or len(pts) < 4: return [P]
    split = min(max(split, 1), len(pts) - 2)
    tc = pts[split - 1] - pts[split + 1]; tc = tc / (np.hypot(*tc) + 1e-12)
    return _fit(pts[:split + 1], t1, tc, tol, depth + 1) + _fit(pts[split:], -tc, t2, tol, depth + 1)

def _gen(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    A1 = (3 * (1 - u) ** 2 * u)[:, None] * t1; A2 = (3 * (1 - u) * u * u)[:, None] * t2
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    tmp = pts - _bez(np.array([p0, p0, p3, p3]), u)
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] ** 2
    seg = np.hypot(*(p3 - p0))
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - C[0, 1] * X[1]) / det; a2 = (C[0, 0] * X[1] - X[0] * C[1, 0]) / det
    else: a1 = a2 = seg / 3
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg or a1 > 2 * seg or a2 > 2 * seg: a1 = a2 = seg / 3
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])

def _err(pts, P, u):
    d = np.hypot(*(_bez(P, u) - pts).T); i = int(d.argmax()); return d[i], i

def _repar(P, pts, u):
    q = _bez(P, u) - pts; q1 = _bez_d(P, u); q2 = _bez_dd(P, u)
    num = (q * q1).sum(1); den = (q1 * q1).sum(1) + (q * q2).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        step = np.where(np.abs(den) > 1e-12, num / den, 0)
    return np.clip(u - np.nan_to_num(step), 0, 1)

def _tan(pts, i, j):
    v = pts[j] - pts[i]; return v / (np.hypot(*v) + 1e-12)

def semplifica(sp, tol=0.02, passo=0.008, liscia=0.012, angolo=55.0, win_mm=0.04):
    """tol: scarto massimo dal contorno (mm); liscia: tremolio tolto prima (mm);
    angolo: deviazione sopra cui un punto è uno spigolo vero (non si arrotonda)."""
    pts = campiona(sp, passo / 2)
    if len(pts) < 6: return sp
    per = np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T).sum()
    if per < 6 * passo: return sp
    pts = _ricampiona(pts, passo)
    sig = liscia / passo
    if sig > 0.3:
        pts = np.c_[ndi.gaussian_filter1d(pts[:, 0], sig, mode='wrap'), ndi.gaussian_filter1d(pts[:, 1], sig, mode='wrap')]
    n = len(pts); win = max(2, int(round(win_mm / passo)))
    cs = _angoli(pts, win, angolo)
    if not cs:   # nessuno spigolo: due metà lisce con tangente continua
        cs = [0, n // 2]; smooth = True
    else: smooth = False
    out = [('M', *pts[cs[0]])]
    k = len(cs)
    for a in range(k):
        i, j = cs[a], cs[(a + 1) % k]
        seg = pts[i:j + 1] if j > i else np.vstack([pts[i:], pts[:j + 1]])
        if len(seg) < 2: continue
        w = min(3, len(seg) - 1)
        if smooth:
            t1 = _tan(pts, (i - 1) % n, (i + 1) % n); t2 = -_tan(pts, (j - 1) % n, (j + 1) % n)
        else:
            t1 = _tan(seg, 0, w); t2 = _tan(seg, -1, -1 - w)
        for P in _fit(seg, t1, t2, tol):
            out.append(('C', *P[1], *P[2], *P[3]))
    out.append(('Z',))
    return out
