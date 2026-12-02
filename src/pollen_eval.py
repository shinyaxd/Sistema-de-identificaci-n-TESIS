
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import (adjusted_rand_score, completeness_score, homogeneity_score, roc_auc_score,
                             roc_curve)


def nombre_limpio(s: str) -> str:
    import re
    import unicodedata
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).strip()


def es_codigo(especie: str) -> bool:
    t = nombre_limpio(especie).split(" ")
    return bool(t and t[0]) and t[0].isupper() and len(t[0]) > 1


def genero(especie: str) -> str:
    t = nombre_limpio(especie).split(" ")
    if not (t and t[0]):
        return ""
    return t[0] if es_codigo(especie) else t[0].capitalize()


def agregar_taxonomia(meta: pd.DataFrame, taxonomia_csv=None) -> pd.DataFrame:
    m = meta.copy()
    m["genus"] = m["species"].map(genero).replace("", np.nan)
    if "family" not in m:
        m["family"] = None
    from pathlib import Path
    if taxonomia_csv is not None and Path(taxonomia_csv).exists():
        t = pd.read_csv(taxonomia_csv, dtype=str, encoding="utf-8-sig")
        t.columns = [c.strip().lower() for c in t.columns]
        if {"genus", "family"} <= set(t.columns):
            mapa = {genero(g): f.strip() for g, f in zip(t["genus"], t["family"]) if isinstance(f, str) and f.strip()}
            fam = m["genus"].map(mapa)
        elif {"species", "family"} <= set(t.columns):
            mapa = {nombre_limpio(sp).lower(): f.strip() for sp, f in zip(t["species"], t["family"])
                    if isinstance(f, str) and f.strip()}
            fam = m["species"].map(lambda x: mapa.get(nombre_limpio(x).lower()))
        else:
            raise ValueError("taxonomia.csv debe tener columnas genus,family o species,family")
        m["family"] = m["family"].where(m["family"].notna(), fam)
    return m


def _l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)

def rlsim_scores(Xs: np.ndarray, q: np.ndarray, g: np.ndarray, k: int = 5, lam: int = 100) -> np.ndarray:
    Xn = _l2(Xs)
    S = Xn[q] @ Xn[g].T
    S[q[:, None] == g[None, :]] = -np.inf
    G = Xn[g] @ Xn[g].T
    np.fill_diagonal(G, -np.inf)
    nn = np.argsort(-G, axis=1)[:, : k + 1]                  # vecinos de cada imagen de la galería (posiciones en g)
    pos_en_g = {int(x): i for i, x in enumerate(g)}
    out = np.empty_like(S)
    lam = min(lam, S.shape[1])
    for a, qi in enumerate(q):
        pq = pos_en_g.get(int(qi), -1)                        # en leave-one-out la consulta está en la galería
        orden = np.argsort(-S[a], kind="stable")
        Lq = ["q"] + [int(x) for x in orden[: k - 1]]
        nuevo = 1.0 + (1.0 - S[a])                            # 1 + distancia coseno (resto de la lista)
        for j in orden[:lam]:
            if not np.isfinite(S[a, j]):
                continue
            vec = [int(x) for x in nn[j] if x != pq][:k]
            sims = G[j, vec]
            ins = int(np.sum(sims > S[a, j]))                 # dónde entra la consulta en la lista de j
            Lj = [int(j)] + (vec[:ins] + ["q"] + vec[ins:])[: k - 1]
            psi = sum(len(set(Lq[:kc]) & set(Lj[:kc])) for kc in range(1, k + 1)) / k
            nuevo[j] = 1.0 / (1.0 + psi) - 1e-6 * S[a, j]     # desempate por coseno original
        sc = -nuevo
        sc[~np.isfinite(S[a])] = -np.inf
        out[a] = sc
    return out


def _hits(meta, Xs, ks, query_idx, gallery_idx, level, rerank: dict | None = None, S=None):
    n = len(meta)
    q = np.arange(n) if query_idx is None else np.asarray(query_idx)
    g = np.arange(n) if gallery_idx is None else np.asarray(gallery_idx)
    labels = meta[level].to_numpy()
    valid = pd.notna(labels)
    if S is None:
        q, g = q[valid[q]], g[valid[g]]
        if rerank:
            S = rlsim_scores(Xs, q, g, **rerank)
        else:
            Xn = _l2(Xs)
            S = Xn[q] @ Xn[g].T
            S[q[:, None] == g[None, :]] = -np.inf
    elif not (valid[q].all() and valid[g].all()):
        raise ValueError("S precalculada requiere etiquetas completas en el nivel pedido")
    # Ranking POR ESPECIE, cada especie puntúa con su mejor imagen y el Top-K
    # contiene K especies distintas.
    codes, _ = pd.factorize(meta["species"].to_numpy()[g])
    perm = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[perm])) + 1]
    S_sp = np.maximum.reduceat(S[:, perm], starts, axis=1)          # (consultas, especies)
    sp_label = labels[g][perm][starts]                              # etiqueta de `level` de cada especie
    order = np.argsort(-S_sp, axis=1)
    lq, lg = labels[q], labels[g]
    counts = pd.Series(lg).value_counts()
    own = np.isin(q, g).astype(int)
    evaluable = np.array([counts.get(l, 0) - o > 0 for l, o in zip(lq, own)])
    hits = {}
    for k in ks:
        top = order[:, :k]
        ok = (sp_label[top] == lq[:, None]) & np.isfinite(np.take_along_axis(S_sp, top, axis=1))
        hits[k] = ok.any(axis=1)
    return hits, evaluable, len(q)


def topk_accuracy(meta: pd.DataFrame, Xs: np.ndarray, ks=(1, 3, 5, 10), query_idx=None, gallery_idx=None,
                  level: str = "species", rerank: dict | None = None, S=None) -> pd.DataFrame:
    hits, evaluable, nq = _hits(meta, Xs, ks, query_idx, gallery_idx, level, rerank, S)
    rows = []
    for k in ks:
        h = hits[k]
        rows.append({"nivel": level, "K": k,
                     "top_k_evaluables_%": h[evaluable].mean() * 100 if evaluable.any() else np.nan,
                     "top_k_todas_%": h.mean() * 100,
                     "n_evaluables": int(evaluable.sum()), "n_consultas": nq})
    return pd.DataFrame(rows)

def retrieval_metrics(meta: pd.DataFrame, Xs: np.ndarray, ks=(1, 5, 10), query_idx=None, gallery_idx=None,
                      level: str = "species") -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(meta)
    q = np.arange(n) if query_idx is None else np.asarray(query_idx)
    g = np.arange(n) if gallery_idx is None else np.asarray(gallery_idx)
    labels = meta[level].to_numpy()
    valid = pd.notna(labels)
    q, g = q[valid[q]], g[valid[g]]
    Xn = _l2(Xs)
    S = Xn[q] @ Xn[g].T
    S[q[:, None] == g[None, :]] = -np.inf                     # la propia consulta nunca se recupera
    order = np.argsort(-S, axis=1, kind="stable")
    rel = labels[g][order] == labels[q][:, None]              # (consultas, galería) relevancia ordenada
    rel &= np.isfinite(np.take_along_axis(S, order, axis=1))
    R = rel.sum(axis=1)
    ok = R > 0
    cum = np.cumsum(rel, axis=1)
    pos = np.arange(1, rel.shape[1] + 1)
    det = pd.DataFrame({"idx": q, "rel_path": meta["rel_path"].to_numpy()[q] if "rel_path" in meta else q,
                        level: labels[q], "R": R})
    rows = []
    for k in ks:
        kk = min(k, rel.shape[1])
        p_k = cum[:, kk - 1] / k
        ap = (rel[:, :kk] * (cum[:, :kk] / pos[:kk])).sum(axis=1) / np.maximum(np.minimum(R, k), 1)
        det[f"P@{k}"], det[f"AP@{k}"] = p_k, ap
        rows.append({"nivel": level, "K": k, "P@K_%": p_k[ok].mean() * 100, "mAP@K_%": ap[ok].mean() * 100,
                     "n_evaluables": int(ok.sum()), "n_consultas": len(q)})
    p_nr = np.where(ok, cum[np.arange(len(q)), np.maximum(R, 1) - 1] / np.maximum(R, 1), np.nan)
    det["P@NR"] = p_nr
    res = pd.DataFrame(rows)
    res["P@NR_%"] = np.nanmean(p_nr[ok]) * 100 if ok.any() else np.nan
    res["P@NR_macro_%"] = det[ok].groupby(level)["P@NR"].mean().mean() * 100 if ok.any() else np.nan
    return res, det[ok].reset_index(drop=True)


def cosine_summary(meta: pd.DataFrame, Xs: np.ndarray, k: int = 5, query_idx=None, gallery_idx=None) -> pd.DataFrame:
    n = len(meta)
    q = np.arange(n) if query_idx is None else np.asarray(query_idx)
    g = np.arange(n) if gallery_idx is None else np.asarray(gallery_idx)
    Xn = _l2(Xs)
    S = Xn[q] @ Xn[g].T
    S[q[:, None] == g[None, :]] = -np.inf
    codes, uniq = pd.factorize(meta["species"].to_numpy()[g])
    perm = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[perm])) + 1]
    S_sp = np.maximum.reduceat(S[:, perm], starts, axis=1)
    sp = np.asarray(uniq)[codes[perm][starts]]
    order = np.argsort(-S_sp, axis=1)[:, :k]
    cos = np.take_along_axis(S_sp, order, axis=1)
    hit1 = sp[order[:, 0]] == meta["species"].to_numpy()[q]
    rows = []
    def _row(nombre, v):
        v = v[np.isfinite(v)]
        return {"grupo": nombre, "n": len(v), "coseno_media": v.mean(), "coseno_de": v.std(ddof=1) if len(v) > 1 else np.nan,
                "coseno_min": v.min(), "coseno_max": v.max(), "similitud_pct_media": ((v + 1) / 2 * 100).mean()}
    for j in range(cos.shape[1]):
        rows.append(_row(f"posicion_{j + 1}", cos[:, j]))
    rows.append(_row("top1_acierto", cos[hit1, 0]))
    rows.append(_row("top1_fallo", cos[~hit1, 0]))
    return pd.DataFrame(rows)


def topk_hits(meta: pd.DataFrame, Xs: np.ndarray, k: int, query_idx=None, gallery_idx=None,
              level: str = "species") -> np.ndarray:
    hits, evaluable, _ = _hits(meta, Xs, (k,), query_idx, gallery_idx, level)
    return hits[k][evaluable]


def ranking_detalle(meta: pd.DataFrame, Xs: np.ndarray, query_idx=None, gallery_idx=None, n_top: int = 5) -> pd.DataFrame:
    m = meta if "genus" in meta else agregar_taxonomia(meta)
    n = len(m)
    q = np.arange(n) if query_idx is None else np.asarray(query_idx)
    g = np.arange(n) if gallery_idx is None else np.asarray(gallery_idx)
    Xn = _l2(Xs)
    S = Xn[q] @ Xn[g].T
    S[q[:, None] == g[None, :]] = -np.inf
    sp_g = m["species"].to_numpy()[g]
    codes, uniq = pd.factorize(sp_g)
    perm = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[perm])) + 1]
    S_sp = np.maximum.reduceat(S[:, perm], starts, axis=1)
    sp_lab = np.asarray(uniq)[codes[perm][starts]]
    ge_lab = np.array([genero(x) for x in sp_lab])
    order = np.argsort(-S_sp, axis=1, kind="stable")
    ok_fin = np.isfinite(np.take_along_axis(S_sp, order, axis=1))
    filas = []
    for a, qi in enumerate(q):
        o = order[a][ok_fin[a]]
        sp, ge = m.at[qi, "species"], m.at[qi, "genus"]
        pe = np.flatnonzero(sp_lab[o] == sp)
        pg = np.flatnonzero(ge_lab[o] == ge)
        f = {"rel_path": m.at[qi, "rel_path"], "especie": sp, "genero": ge,
             "pos_especie": int(pe[0] + 1) if len(pe) else None,
             "pos_genero": int(pg[0] + 1) if len(pg) else None}
        for j in range(min(n_top, len(o))):
            f[f"cand{j + 1}"] = sp_lab[o[j]]
            f[f"cand{j + 1}_coseno"] = float(S_sp[a, o[j]])
        filas.append(f)
    return pd.DataFrame(filas)


def particiones_aleatorias(meta: pd.DataFrame, Xs: np.ndarray, n_particiones: int = 10, n_galeria: int = 400,
                           ks=(1, 5, 10, 20), seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = meta if "genus" in meta else agregar_taxonomia(meta)
    rng = np.random.default_rng(seed)
    n = len(m)
    resumen, detalle = [], []
    for p in range(1, n_particiones + 1):
        perm = rng.permutation(n)
        g, q = np.sort(perm[:n_galeria]), np.sort(perm[n_galeria:])
        det = ranking_detalle(m, Xs, q, g, n_top=5)
        en_gal_sp = set(m["species"].to_numpy()[g])
        en_gal_ge = set(m["genus"].to_numpy()[g])
        det["evaluable_especie"] = det["especie"].isin(en_gal_sp)
        det["evaluable_genero"] = det["genero"].isin(en_gal_ge)
        fila = {"particion": p, "imagenes_galeria": len(g), "consultas": len(q),
                "especies_en_galeria": len(en_gal_sp),
                "evaluables_especie": int(det["evaluable_especie"].sum()),
                "evaluables_genero": int(det["evaluable_genero"].sum())}
        for nivel, col, ev_col in (("especie", "pos_especie", "evaluable_especie"), ("genero", "pos_genero", "evaluable_genero")):
            d = det[det[ev_col]]
            for k in ks:
                fila[f"{nivel}_top{k}_%"] = float((d[col] <= k).mean() * 100) if len(d) else np.nan
        resumen.append(fila)
        det.insert(0, "particion", p)
        det.insert(1, "rol", "consulta")
        gal = pd.DataFrame({"particion": p, "rol": "galeria", "rel_path": m["rel_path"].to_numpy()[g],
                            "especie": m["species"].to_numpy()[g], "genero": m["genus"].to_numpy()[g]})
        detalle += [gal, det]
    return pd.DataFrame(resumen), pd.concat(detalle, ignore_index=True)


def topk_hits_all(meta: pd.DataFrame, Xs: np.ndarray, ks, query_idx=None, gallery_idx=None, level: str = "species",
                  rerank: dict | None = None, S=None) -> dict:
    hits, evaluable, _ = _hits(meta, Xs, ks, query_idx, gallery_idx, level, rerank, S)
    return {k: hits[k][evaluable] for k in ks}


def bootstrap_ci(hits: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    h = np.asarray(hits, dtype=float)
    means = rng.choice(h, size=(n_boot, len(h)), replace=True).mean(axis=1) * 100
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(hits_a: np.ndarray, hits_b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    a, b = np.asarray(hits_a, float), np.asarray(hits_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100
    return float((a.mean() - b.mean()) * 100), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def split_ciego(meta: pd.DataFrame, frac: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    multi = [s for s, c in meta["species"].value_counts().items() if c >= 2]
    chosen = rng.choice(multi, size=max(1, int(len(multi) * frac)), replace=False)
    blind = [rng.choice(meta.index[meta["species"] == s]) for s in chosen]
    gallery = np.setdiff1d(np.arange(len(meta)), blind)
    return gallery, np.array(sorted(blind))

def novelty_threshold(meta: pd.DataFrame, Xs: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    Xn = _l2(Xs)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    top1 = S.max(axis=1)
    known = (meta["species"].map(meta["species"].value_counts()) > 1).to_numpy()
    if known.all() or (~known).all():
        return {"error": "se necesitan especies con 1 y con 2+ imágenes"}
    y = known.astype(int)
    auc = roc_auc_score(y, top1)
    fpr, tpr, thr = roc_curve(y, top1)
    best = int(np.argmax(tpr - fpr))
    t = float(thr[best])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], top1[i]))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (np.nan, np.nan)
    return {"auc": float(auc), "auc_ic95": [lo, hi], "aplicable": bool(lo > 0.5),
            "umbral_coseno": t, "umbral_pct": (t + 1) / 2 * 100,
            "tpr_conocidas": float(tpr[best]), "fpr_desconocidas": float(fpr[best]),
            "n_conocidas": int(known.sum()), "n_desconocidas": int((~known).sum())}

def hierarchical_clustering(meta: pd.DataFrame, Xs: np.ndarray, method: str = "average", n_clusters: int | None = None,
                            level: str = "species") -> dict:
    labels = meta[level].to_numpy()
    ok = pd.notna(labels)
    Z = linkage(pdist(Xs[ok], metric="cosine"), method=method)
    ncl = n_clusters or len(set(labels[ok]))
    pred = fcluster(Z, t=ncl, criterion="maxclust")
    return {"nivel": level, "metodo": method, "n_clusters": int(ncl),
            "ARI": float(adjusted_rand_score(labels[ok], pred)),
            "homogeneidad": float(homogeneity_score(labels[ok], pred)),
            "completitud": float(completeness_score(labels[ok], pred))}

def coef_variation(ranks) -> float:
    r = np.asarray([x for x in ranks if x is not None], dtype=float)
    if len(r) < 2 or r.mean() == 0:
        return float("nan")
    return float(r.std(ddof=1) / r.mean() * 100)


def completion_rate(n_ok: int, n_total: int) -> float:
    return 100.0 * n_ok / n_total if n_total else float("nan")


# Modificaciones mínimas de la MISMA imagen: rotaciones de 90°, 180° y 270°, reflejo horizontal y variaciones leves de brillo y contraste. 
# Se eligen porque la sensibilidad a rotaciones afecta la recuperación de imágenes de microscopía según la literatura.
# Solo se usan para EVALUAR la confiabilidad; NO se usan para entrenar (DINOv2 está congelado).
# Rotaciones múltiplos de 90° con np.rot90: no interpolan ni recortan, así que no introducen bordes.
# "Leve" = ±10 % (valor elegido por los autores; las referencias no fijan un porcentaje).
PERTURBACIONES = [
    ("original", {}),
    ("rot90", {"rot": 1}),
    ("rot180", {"rot": 2}),
    ("rot270", {"rot": 3}),
    ("reflejo_h", {"flip": True}),
    ("brillo-10", {"brillo": 0.9}),
    ("brillo+10", {"brillo": 1.1}),
    ("contraste-10", {"contraste": 0.9}),
    ("contraste+10", {"contraste": 1.1}),
]


def perturb(rgb: np.ndarray, rot: int = 0, flip: bool = False, brillo: float = 1.0, contraste: float = 1.0) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float32)
    if rot:
        out = np.rot90(out, k=rot, axes=(0, 1))
    if flip:
        out = out[:, ::-1]
    if brillo != 1.0:
        out = out * brillo
    if contraste != 1.0:
        m = out.mean(axis=(0, 1), keepdims=True)
        out = (out - m) * contraste + m
    return np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32)


def detector_vs_manual(rev: pd.DataFrame) -> dict:
    r = rev[rev["revision_manual"].isin(["ok", "error"])].copy()
    if r.empty:
        return {"error": "completa la columna revision_manual (ok / error) en revision_mascaras.csv"}
    real = r["revision_manual"] == "error"
    auto = r["auto_ok"].astype(str).str.lower() != "true"
    tp, fp, fn = int((real & auto).sum()), int((~real & auto).sum()), int((real & ~auto).sum())
    return {"revisadas": len(r), "errores_manuales": int(real.sum()), "detectados": tp, "falsos_positivos": fp,
            "no_detectados": fn, "recall_%": 100 * tp / max(tp + fn, 1), "precision_%": 100 * tp / max(tp + fp, 1)}