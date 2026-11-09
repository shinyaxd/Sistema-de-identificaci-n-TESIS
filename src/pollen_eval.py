"""Métricas de la tesis (Anexo 2 y sección de validación). Solo numpy/scipy/sklearn."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import (adjusted_rand_score, completeness_score, homogeneity_score, roc_auc_score,
                             roc_curve)


def _l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


# ------------------------------------------------------------ Top-K
def _hits(meta, Xs, ks, query_idx, gallery_idx, level):
    """Núcleo común: acierto por consulta para cada K, con la propia consulta excluida."""
    n = len(meta)
    q = np.arange(n) if query_idx is None else np.asarray(query_idx)
    g = np.arange(n) if gallery_idx is None else np.asarray(gallery_idx)
    labels = meta[level].to_numpy()
    valid = pd.notna(labels)
    q, g = q[valid[q]], g[valid[g]]
    Xn = _l2(Xs)
    S = Xn[q] @ Xn[g].T
    S[q[:, None] == g[None, :]] = -np.inf
    # Ranking POR ESPECIE (igual que la app): cada especie puntúa con su mejor imagen y el Top-K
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
                  level: str = "species") -> pd.DataFrame:
    """Top-K accuracy con exclusión de la propia consulta (leave-one-out).

    Ranking por especie (mejor imagen de cada una). Acierto = la especie correcta está entre las K primeras.
    'evaluables' = consultas cuya especie tiene otra imagen en la galería; solo esas pueden acertar.
    """
    hits, evaluable, nq = _hits(meta, Xs, ks, query_idx, gallery_idx, level)
    rows = []
    for k in ks:
        h = hits[k]
        rows.append({"nivel": level, "K": k,
                     "top_k_evaluables_%": h[evaluable].mean() * 100 if evaluable.any() else np.nan,
                     "top_k_todas_%": h.mean() * 100,
                     "n_evaluables": int(evaluable.sum()), "n_consultas": nq})
    return pd.DataFrame(rows)


def topk_hits(meta: pd.DataFrame, Xs: np.ndarray, k: int, query_idx=None, gallery_idx=None,
              level: str = "species") -> np.ndarray:
    """Vector booleano (acierto/fallo) de las consultas evaluables, para IC y pruebas pareadas."""
    hits, evaluable, _ = _hits(meta, Xs, (k,), query_idx, gallery_idx, level)
    return hits[k][evaluable]


def bootstrap_ci(hits: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """IC bootstrap (percentil) del porcentaje de aciertos."""
    rng = np.random.default_rng(seed)
    h = np.asarray(hits, dtype=float)
    means = rng.choice(h, size=(n_boot, len(h)), replace=True).mean(axis=1) * 100
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(hits_a: np.ndarray, hits_b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Diferencia (A - B) en puntos porcentuales con IC95 % pareado (mismas consultas)."""
    a, b = np.asarray(hits_a, float), np.asarray(hits_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100
    return float((a.mean() - b.mean()) * 100), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def split_ciego(meta: pd.DataFrame, frac: float = 0.2, seed: int = 0):
    """Conjunto de prueba ciego: 1 imagen de ~frac de las especies con >=2 fotos. Devuelve (galería, ciego)."""
    rng = np.random.default_rng(seed)
    multi = [s for s, c in meta["species"].value_counts().items() if c >= 2]
    chosen = rng.choice(multi, size=max(1, int(len(multi) * frac)), replace=False)
    blind = [rng.choice(meta.index[meta["species"] == s]) for s in chosen]
    gallery = np.setdiff1d(np.arange(len(meta)), blind)
    return gallery, np.array(sorted(blind))


# ------------------------------------------------------------ umbral de especie no registrada
def novelty_threshold(meta: pd.DataFrame, Xs: np.ndarray) -> dict:
    """Umbral sobre la similitud del Top-1 (leave-one-out).

    'conocida' = especie con >=2 imágenes (al excluir la consulta, su especie sigue en la base).
    'desconocida' = especie de 1 sola imagen (al excluirla, la especie NO está en la base).
    El umbral maximiza el índice de Youden; se devuelve en coseno y en % ((cos+1)/2*100).
    """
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
    return {"auc": float(auc), "umbral_coseno": t, "umbral_pct": (t + 1) / 2 * 100,
            "tpr_conocidas": float(tpr[best]), "fpr_desconocidas": float(fpr[best]),
            "n_conocidas": int(known.sum()), "n_desconocidas": int((~known).sum())}


# ------------------------------------------------------------ clustering jerárquico
def hierarchical_clustering(meta: pd.DataFrame, Xs: np.ndarray, method: str = "average", n_clusters: int | None = None,
                            level: str = "species") -> dict:
    """Clustering jerárquico aglomerativo con distancia coseno (tesis: 'clusterización jerárquica').

    Se compara contra las etiquetas reales con ARI, homogeneidad y completitud.
    """
    labels = meta[level].to_numpy()
    ok = pd.notna(labels)
    Z = linkage(pdist(Xs[ok], metric="cosine"), method=method)
    ncl = n_clusters or len(set(labels[ok]))
    pred = fcluster(Z, t=ncl, criterion="maxclust")
    return {"nivel": level, "metodo": method, "n_clusters": int(ncl),
            "ARI": float(adjusted_rand_score(labels[ok], pred)),
            "homogeneidad": float(homogeneity_score(labels[ok], pred)),
            "completitud": float(completeness_score(labels[ok], pred))}


# ------------------------------------------------------------ indicadores del Anexo 2
def coef_variation(ranks) -> float:
    """CV = desviación estándar de la posición / promedio de la posición x 100 (desviación muestral)."""
    r = np.asarray([x for x in ranks if x is not None], dtype=float)
    if len(r) < 2 or r.mean() == 0:
        return float("nan")
    return float(r.std(ddof=1) / r.mean() * 100)


def completion_rate(n_ok: int, n_total: int) -> float:
    return 100.0 * n_ok / n_total if n_total else float("nan")


def perturb(rgb: np.ndarray, angle: float = 0.0, brightness: float = 1.0) -> np.ndarray:
    """Modificación mínima de la misma imagen: rotación (grados) y brillo (factor)."""
    from skimage import transform
    out = rgb
    if angle:
        out = transform.rotate(out, angle, resize=False, mode="edge", preserve_range=True)
    return np.clip(out * brightness, 0, 1).astype(np.float32)


PERTURBACIONES = [(a, b) for a in (-5, 0, 5) for b in (0.9, 1.0, 1.1)] + [(0, 1.0)]


def detector_vs_manual(rev: pd.DataFrame) -> dict:
    """Compara el detector automático con tu revisión manual (revision_manual = ok/error)."""
    r = rev[rev["revision_manual"].isin(["ok", "error"])].copy()
    if r.empty:
        return {"error": "completa la columna revision_manual (ok / error) en revision_mascaras.csv"}
    real = r["revision_manual"] == "error"
    auto = r["auto_ok"].astype(str).str.lower() != "true"
    tp, fp, fn = int((real & auto).sum()), int((~real & auto).sum()), int((real & ~auto).sum())
    return {"revisadas": len(r), "errores_manuales": int(real.sum()), "detectados": tp, "falsos_positivos": fp,
            "no_detectados": fn, "recall_%": 100 * tp / max(tp + fn, 1), "precision_%": 100 * tp / max(tp + fp, 1)}