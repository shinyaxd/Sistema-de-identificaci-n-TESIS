"""Compara modelos DINOv2 (ViT-S/14 vs ViT-B/14) y variantes de recorte usando las máscaras ya guardadas
(NO vuelve a correr SAM). Requiere haber ejecutado build_reference_db.py.

    python comparar_variantes.py                      # rápido: máscara sí/no x CLS/mean x escalado sí/no, ambos modelos
    python comparar_variantes.py --completo           # además tamaño 160/224 y Min-Max sí/no (más lento)
    python comparar_variantes.py --modelos small      # un solo modelo

Protocolo (para que la comparación no sea "mirar el examen"):
  * DESARROLLO: leave-one-out solo con la galería sin las imágenes ciegas. Aquí se ELIGE la variante.
  * CIEGO: ~20 % de las especies con 2+ fotos dejan 1 imagen fuera de la galería. Se reporta una vez.
  * IC95 % bootstrap sobre las consultas evaluables; diferencia pareada small - base con su IC.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                                                    # noqa: E402
from pollen_pipeline import CropConfig, DinoEmbedder, load_image, square_crop  # noqa: E402

MODELOS = {"small": "facebook/dinov2-small", "base": "facebook/dinov2-base"}


def run(a, embedder_cls=DinoEmbedder):
    data, out = Path(a.data), Path(a.out)
    rev = pd.read_csv(out / "revision_mascaras.csv", dtype=str).fillna("")
    rev = rev[rev["revision_manual"].str.lower() != "error"].reset_index(drop=True)
    meta = rev[["rel_path", "species", "file_name"]].copy()
    mask_paths = [out / "masks" / Path(r).with_suffix(".png") for r in meta["rel_path"]]
    gal, blind = ev.split_ciego(meta, a.frac_ciego, a.semilla)
    print(f"{len(meta)} imágenes | galería {len(gal)} | ciego {len(blind)} | modelos: {a.modelos}")

    # ---- variantes de recorte (independientes del modelo)
    if a.completo:
        crops_grid = [(m, s, st) for m in (True, False) for s in (224, 160) for st in (True, False)]
    else:
        crops_grid = [(m, 224, True) for m in (True, False)]

    embedders = {}
    for name in a.modelos:
        full = MODELOS[name]
        embedders[name] = embedder_cls(model_name=full, local_dir=Path(a.models) / full.split("/")[-1], pooling="cls_mean")

    feats, ms_img = {}, {}
    for apply_mask, size, stretch in crops_grid:
        cfg = CropConfig(out_size=size, apply_mask=apply_mask, contrast_stretch=stretch)
        print(f"recortes: máscara={apply_mask} tamaño={size} min-max={stretch} ...")
        crops = [square_crop(load_image(data / r), np.array(Image.open(mp)) > 0, cfg)
                 for r, mp in zip(meta["rel_path"], mask_paths)]          # un variante a la vez (memoria)
        for name, emb in embedders.items():
            t0 = time.perf_counter()
            X = np.vstack([emb.embed(c) for c in crops])
            ms_img[name] = 1000 * (time.perf_counter() - t0) / len(crops)
            d = X.shape[1] // 2
            feats[(name, apply_mask, size, stretch, "cls")] = X[:, :d]
            feats[(name, apply_mask, size, stretch, "mean")] = X[:, d:]
        del crops

    # ---- evaluación en desarrollo (con IC)
    rows, hit_store = [], {}
    for (name, apply_mask, size, stretch, pooling), X in feats.items():
        for use_scaler in (True, False):
            Xs = StandardScaler().fit(X[gal]).transform(X) if use_scaler else X
            h1 = ev.topk_hits(meta, Xs, 1, gal, gal)
            h5 = ev.topk_hits(meta, Xs, 5, gal, gal)
            lo1, hi1 = ev.bootstrap_ci(h1)
            lo5, hi5 = ev.bootstrap_ci(h5)
            key = (name, apply_mask, size, stretch, pooling, use_scaler)
            hit_store[key] = h5
            rows.append({"modelo": name, "dim": X.shape[1], "mascara": apply_mask, "tamano": size, "min_max": stretch,
                         "pooling": pooling, "standard_scaler": use_scaler,
                         "dev_top1_%": h1.mean() * 100, "top1_IC95": f"[{lo1:.1f}, {hi1:.1f}]",
                         "dev_top5_%": h5.mean() * 100, "top5_IC95": f"[{lo5:.1f}, {hi5:.1f}]",
                         "n_eval": len(h5), "ms_por_imagen": ms_img[name]})
    res = pd.DataFrame(rows).sort_values(["dev_top5_%", "dev_top1_%"], ascending=False).reset_index(drop=True)

    # ---- línea base HOG (opcional)
    if not a.sin_hog:
        try:
            from pollen_tools import extract_embedding
            cfg = CropConfig(apply_mask=False, contrast_stretch=False)
            H = np.vstack([extract_embedding(square_crop(load_image(data / r), np.array(Image.open(mp)) > 0, cfg))
                           for r, mp in zip(meta["rel_path"], mask_paths)])
            Hs = StandardScaler().fit(H[gal]).transform(H)
            h1, h5 = ev.topk_hits(meta, Hs, 1, gal, gal), ev.topk_hits(meta, Hs, 5, gal, gal)
            res.loc[len(res)] = ["HOG", H.shape[1], False, 224, False, "-", True, h1.mean() * 100,
                                 "[{:.1f}, {:.1f}]".format(*ev.bootstrap_ci(h1)), h5.mean() * 100,
                                 "[{:.1f}, {:.1f}]".format(*ev.bootstrap_ci(h5)), len(h5), np.nan]
        except Exception as e:
            print("HOG omitido:", e)

    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "comparacion_variantes.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== Desarrollo (leave-one-out sin imágenes ciegas), ordenado por Top-5 ==")
    print(res.head(15).round(2).to_string(index=False))

    # ---- mejor variante por modelo + prueba ciega + diferencia pareada
    best, summary = {}, []
    for name in a.modelos:
        r = res[res["modelo"] == name].iloc[0]
        key = (name, bool(r["mascara"]), int(r["tamano"]), bool(r["min_max"]), r["pooling"], bool(r["standard_scaler"]))
        best[name] = key
        X = feats[key[:5]]
        Xs = StandardScaler().fit(X[gal]).transform(X) if key[5] else X
        fin = ev.topk_accuracy(meta, Xs, ks=(1, 5), query_idx=blind, gallery_idx=gal)
        summary.append({"modelo": name, "dim": X.shape[1], "variante": f"máscara={key[1]}, {key[2]}px, min-max={key[3]}, "
                        f"{key[4]}, scaler={key[5]}", "dev_top1_%": r["dev_top1_%"], "dev_top5_%": r["dev_top5_%"],
                        "ciego_top1_%": fin.iloc[0]["top_k_evaluables_%"], "ciego_top5_%": fin.iloc[1]["top_k_evaluables_%"],
                        "n_ciego": int(fin.iloc[0]["n_evaluables"]), "ms_por_imagen": ms_img[name]})
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "resumen_modelos.csv", index=False)
    print("\n== Mejor variante de cada modelo (elegida en desarrollo; ciego reportado una vez) ==")
    print(sm.round(2).to_string(index=False))

    if len(a.modelos) == 2:
        (n1, k1), (n2, k2) = list(best.items())
        d, lo, hi = ev.paired_bootstrap_diff(hit_store[k1], hit_store[k2])
        verdict = "diferencia NO concluyente (el IC incluye 0)" if lo <= 0 <= hi else f"diferencia significativa a favor de {n1 if d > 0 else n2}"
        print(f"\nDiferencia pareada Top-5 en desarrollo, {n1} - {n2}: {d:+.2f} pp, IC95 [{lo:+.2f}, {hi:+.2f}] -> {verdict}")
        print("Si no es concluyente, elige el más liviano (ViT-S) y decláralo con este argumento (sección 2.6).")
    return res, sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/referencia")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--models", default="models", help="carpeta con modelos guardados localmente (opcional)")
    ap.add_argument("--modelos", nargs="+", default=["small", "base"], choices=list(MODELOS))
    ap.add_argument("--completo", action="store_true", help="agrega tamaño 160/224 y Min-Max sí/no")
    ap.add_argument("--sin-hog", action="store_true")
    ap.add_argument("--frac-ciego", type=float, default=0.2)
    ap.add_argument("--semilla", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()