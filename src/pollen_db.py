"""Acceso a datos (SQLite): metadatos + embeddings + scaler + configuración.

Tablas:
    imagenes(id, species, family, file_name, rel_path, mask_area)
    embeddings(image_id, vector)          -- float32, embedding SIN normalizar
    meta(key, value)                      -- scaler (mean, scale), CropConfig, umbrales, etc.

Similitud: coseno entre vectores estandarizados (StandardScaler ajustado SOLO con la
referencia y guardado). El coseno está en [-1, 1]; para reportarlo en [0, 1] / % se usa
    similitud_pct = (coseno + 1) / 2 * 100
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from pollen_pipeline import BaseNoDisponible, CropConfig

SCHEMA = """
CREATE TABLE imagenes (
    id INTEGER PRIMARY KEY,
    species TEXT NOT NULL,
    family TEXT,
    file_name TEXT NOT NULL,
    rel_path TEXT NOT NULL UNIQUE,
    mask_area REAL
);
CREATE TABLE embeddings (
    image_id INTEGER PRIMARY KEY REFERENCES imagenes(id),
    vector BLOB NOT NULL
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value BLOB);
"""


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def create_reference_db(path, meta_df: pd.DataFrame, X: np.ndarray, mean: np.ndarray, scale: np.ndarray,
                        crop_config: CropConfig, extras: dict | None = None) -> None:
    """meta_df: columnas species, family (opcional), file_name, rel_path, mask_area. X: (n, d) crudo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for i, r in enumerate(meta_df.itertuples(index=False), start=1):
        con.execute("INSERT INTO imagenes VALUES (?,?,?,?,?,?)",
                    (i, r.species, getattr(r, "family", None) if isinstance(getattr(r, "family", None), str) else None,
                     r.file_name, r.rel_path, float(getattr(r, "mask_area", np.nan))))
        con.execute("INSERT INTO embeddings VALUES (?,?)", (i, X[i - 1].astype(np.float32).tobytes()))
    kv = {"mean": mean.astype(np.float64).tobytes(), "scale": scale.astype(np.float64).tobytes(),
          "dim": str(X.shape[1]), "crop_config": crop_config.to_json()}
    for k, v in (extras or {}).items():
        kv[k] = str(v)
    con.executemany("INSERT INTO meta VALUES (?,?)", list(kv.items()))
    con.commit()
    con.close()


def set_meta(path, key: str, value) -> None:
    con = sqlite3.connect(path)
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
    con.commit()
    con.close()


class ReferenceDB:
    def __init__(self, meta, X_raw, mean, scale, config: dict):
        self.meta = meta.reset_index(drop=True)
        self.X_raw, self.mean, self.scale, self.config = X_raw, mean, scale, config
        self.Xs = (X_raw - mean) / scale
        self.Xn = _l2(self.Xs).astype(np.float32)

    @classmethod
    def load(cls, path) -> "ReferenceDB":
        path = Path(path)
        if not path.exists():
            raise BaseNoDisponible("La base de referencia no está disponible. Contacte al administrador.")
        try:
            con = sqlite3.connect(path)
            meta = pd.read_sql("SELECT i.id, i.species, i.family, i.file_name, i.rel_path, i.mask_area "
                               "FROM imagenes i ORDER BY i.id", con)
            vec = dict(con.execute("SELECT image_id, vector FROM embeddings").fetchall())
            kv = dict(con.execute("SELECT key, value FROM meta").fetchall())
            con.close()
            if meta.empty:
                raise ValueError("vacía")
            X = np.vstack([np.frombuffer(vec[i], dtype=np.float32) for i in meta["id"]])
            mean = np.frombuffer(kv["mean"], dtype=np.float64)
            scale = np.frombuffer(kv["scale"], dtype=np.float64)
            scale = np.where(scale == 0, 1.0, scale)
            config = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in kv.items() if k not in ("mean", "scale")}
        except BaseNoDisponible:
            raise
        except Exception:
            raise BaseNoDisponible("La base de referencia está dañada o vacía. Contacte al administrador.")
        return cls(meta, X, mean, scale, config)

    # ---- configuración
    @property
    def crop_config(self) -> CropConfig:
        return CropConfig.from_json(self.config["crop_config"])

    def _opt_float(self, key):
        v = self.config.get(key)
        return None if v in (None, "", "None") else float(v)

    @property
    def blur_threshold(self):
        return self._opt_float("blur_threshold")

    @property
    def umbral_pct(self):
        """Umbral de 'especie no registrada'. None si evaluate.py no lo validó (umbral_aplicable != True)."""
        if str(self.config.get("umbral_aplicable", "False")) != "True":
            return None
        return self._opt_float("umbral_pct")

    # ---- búsqueda
    def transform(self, vec: np.ndarray) -> np.ndarray:
        return (np.asarray(vec, dtype=np.float64) - self.mean) / self.scale

    def similitudes(self, vec_raw: np.ndarray) -> np.ndarray:
        """Coseno de la consulta con CADA imagen de la base (mismo espacio que search)."""
        q = _l2(self.transform(vec_raw)[None]).astype(np.float32)[0]
        return self.Xn @ q

    def search(self, vec_raw: np.ndarray, k: int = 5, exclude_rel_path: str | None = None,
               por_especie: bool = True) -> pd.DataFrame:
        q = _l2(self.transform(vec_raw)[None]).astype(np.float32)[0]
        cos = self.Xn @ q
        if exclude_rel_path is not None:
            cos = np.where(self.meta["rel_path"].to_numpy() == exclude_rel_path, -np.inf, cos)
        order = np.argsort(-cos)
        order = order[np.isfinite(cos[order])]
        if por_especie:
            seen, keep = set(), []
            for i in order:
                sp = self.meta.at[i, "species"]
                if sp not in seen:
                    seen.add(sp)
                    keep.append(i)
            order = np.array(keep)
        order = order[:k]
        out = self.meta.iloc[order][["species", "family", "file_name", "rel_path"]].copy()
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out["coseno"] = cos[order]
        out["similitud_pct"] = (cos[order] + 1) / 2 * 100
        return out.reset_index(drop=True)

    def rank_of_species(self, vec_raw: np.ndarray, species: str, exclude_rel_path: str | None = None) -> int | None:
        """Posición (1 = primero) de la mejor imagen de `species`; None si no está en la base."""
        res = self.search(vec_raw, k=len(self.meta), exclude_rel_path=exclude_rel_path)
        hit = res.index[res["species"] == species]
        return int(hit[0] + 1) if len(hit) else None