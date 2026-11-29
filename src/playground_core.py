"""Cálculos del playground (sin interfaz), para poder probarlos por separado.

Usa la misma clase ReferenceDB que la app, así que el espacio "sistema" es
EXACTAMENTE el que se usa para buscar: (x - mean) / scale  ->  L2.

Cambios al integrarlo en la app (DECISIONES.md, D19):
  * genero() usa la misma función que evaluate.py.
  * leave_one_out(): por género, el ranking cuenta ESPECIES distintas (como la app y evaluate.py),
    así las cifras coinciden con las de la tesis; y la matriz de distancias se calcula sin crear el
    arreglo de 689 x 689 x 384 (usaba ~1,4 GB de memoria).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from pollen_db import ReferenceDB
from pollen_eval import genero as _genero

ESPACIOS = {
    "sistema": "Estandarizado + L2 (el que usa el sistema)",
    "crudo_l2": "Crudo + L2 (sin StandardScaler)",
    "crudo": "Crudo, sin normalizar",
}


def _l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def genero(species: str) -> str:
    return _genero(species) if isinstance(species, str) and species.strip() else "?"


def listar_bases(outputs_dir: Path) -> dict[str, ReferenceDB]:
    """Carga todas las .db válidas de la carpeta (cada una es una variante de embedding)."""
    bases = {}
    for p in sorted(Path(outputs_dir).glob("*.db")):
        try:
            bases[p.name] = ReferenceDB.load(p)
        except Exception:
            pass                       # vacía o con otro esquema: se ignora
    return bases


def describir(db: ReferenceDB) -> dict:
    cfg = db.crop_config
    return {
        "modelo": db.config.get("dino", "?"),
        "pooling": cfg.pooling,
        "sin_fondo": cfg.apply_mask,
        "dimensiones": int(db.X_raw.shape[1]),
        "imagenes": int(len(db.meta)),
        "especies": int(db.meta["species"].nunique()),
    }


def matriz(db: ReferenceDB, espacio: str) -> np.ndarray:
    if espacio == "sistema":
        return db.Xn.astype(np.float64)
    if espacio == "crudo_l2":
        return _l2(db.X_raw.astype(np.float64))
    if espacio == "crudo":
        return db.X_raw.astype(np.float64)
    raise ValueError(espacio)


def vecinos(X: np.ndarray, i: int, k: int, species=None, por_especie=False):
    """Vecinos por distancia euclidiana en el espacio elegido (sin la propia imagen).
    Devuelve índices, distancia euclidiana y coseno.
    Con vectores L2-normalizados: ||a-b||^2 = 2 - 2 cos(a,b) -> mismo orden que el coseno."""
    d = np.linalg.norm(X - X[i], axis=1)
    d[i] = np.inf
    Xn = _l2(X)
    cos = Xn @ Xn[i]
    order = np.argsort(d, kind="stable")
    order = order[np.isfinite(d[order])]
    if por_especie and species is not None:
        seen, keep = set(), []
        for j in order:
            if species[j] not in seen:
                seen.add(species[j])
                keep.append(j)
        order = np.array(keep, dtype=int)
    order = order[:k]
    return order, d[order], cos[order]


def angulos_locales(X: np.ndarray, i: int, idx: np.ndarray) -> np.ndarray:
    """Ángulo (grados) de cada vecino alrededor de la consulta i.
    Se proyectan los vectores (vecino - consulta) sobre sus 2 direcciones principales,
    así vecinos parecidos entre sí quedan hacia el mismo lado. El RADIO se pone aparte
    con la distancia real, por lo que el orden del ranking se respeta exactamente."""
    idx = np.asarray(idx, dtype=int)
    if len(idx) < 2:
        return np.zeros(len(idx))
    V = X[idx] - X[i]
    _, _, Vt = np.linalg.svd(V, full_matrices=False)
    C = V @ Vt[:2].T
    return np.degrees(np.arctan2(C[:, 1], C[:, 0]))


def mapa_centrado(X: np.ndarray, i: int):
    """Coordenadas 2D de TODAS las imágenes con la consulta i en el origen.
    Radio = distancia euclidiana REAL a la consulta (exacta).
    Ángulo = dirección de (x - consulta) sobre sus 2 direcciones principales (aproximada).
    Devuelve x, y, d."""
    V = X - X[i]
    d = np.linalg.norm(V, axis=1)
    otros = np.arange(len(X)) != i
    _, _, Vt = np.linalg.svd(V[otros], full_matrices=False)
    C = V @ Vt[:2].T
    ang = np.arctan2(C[:, 1], C[:, 0])
    x, y = d * np.cos(ang), d * np.sin(ang)
    x[i] = y[i] = 0.0
    return x, y, d


def proyectar(X: np.ndarray, metodo: str, dim: int, seed: int = 42):
    """Devuelve coordenadas y, si es PCA, la varianza explicada total."""
    if metodo == "PCA":
        pca = PCA(n_components=dim, random_state=seed)
        P = pca.fit_transform(X)
        return P, float(pca.explained_variance_ratio_.sum())
    if metodo == "t-SNE":
        perp = max(5, min(30, (len(X) - 1) // 3))
        return TSNE(n_components=dim, metric="euclidean", init="pca", perplexity=perp,
                    random_state=seed).fit_transform(X), None
    if metodo == "UMAP":
        import umap                     # pip install umap-learn
        return umap.UMAP(n_components=dim, metric="euclidean", random_state=seed).fit_transform(X), None
    raise ValueError(metodo)


def leave_one_out(X: np.ndarray, species: np.ndarray, ks=(1, 3, 5, 10)) -> dict:
    """Top-k por especie y por género, igual que search(por_especie=True):
    se excluye la consulta y se cuenta la posición de la primera especie/género correcto
    entre candidatos únicos. Solo se evalúan consultas con >= 2 imágenes del grupo."""
    species = np.asarray(species)
    gen = np.array([genero(s) for s in species])
    sq = (X ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")
    out = {}
    for nombre, lab in (("especie", species), ("genero", gen)):
        cnt = pd.Series(lab).value_counts()
        ev = np.array([cnt[l] >= 2 for l in lab])
        ranks = []
        for i in np.where(ev)[0]:
            seen = set()                                    # especies ya vistas (un candidato por especie)
            for j in order[i, :-1]:
                if species[j] not in seen:
                    seen.add(species[j])
                    if lab[j] == lab[i]:
                        ranks.append(len(seen))
                        break
        r = np.asarray(ranks)
        out[nombre] = {"consultas": int(ev.sum()),
                       **{f"top_{k}": float((r <= k).mean()) if len(r) else float("nan") for k in ks},
                       "rango_mediano": float(np.median(r)) if len(r) else float("nan")}
    return out


def intra_inter(X: np.ndarray, species) -> tuple[np.ndarray, np.ndarray]:
    species = np.asarray(species)
    Xn = _l2(X)
    S = Xn @ Xn.T
    iu = np.triu_indices(len(species), k=1)
    same = species[iu[0]] == species[iu[1]]
    return S[iu][same], S[iu][~same]
