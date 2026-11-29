"""Compara DINOv2 ViT-S/14 vs ViT-B/14 (los dos que declara el informe [41]), recorte con/sin máscara y
búsqueda menos sensible a la rotación (1, 4 u 8 orientaciones [13]), usando las máscaras ya guardadas
(NO vuelve a correr SAM). Requiere haber ejecutado build_reference_db.py.

    python comparar_variantes.py                         # ambos modelos x máscara sí/no x orientaciones 1/4/8
    python comparar_variantes.py --orientaciones 1       # sin probar rotaciones (más rápido)
    python comparar_variantes.py --modelos small         # un solo modelo
    python comparar_variantes.py --completo              # además tamaño 160/224 y Min-Max sí/no (más lento)
    python comparar_variantes.py --modelos small --mascara no --orientaciones 4 --tamanos 224 448 --rerank
                                                         # resolución 448 px (D16) y re-ranking RL-Sim (D15)

Reporta especie y género con K = 1, 5, 10 y 20 (y familia si existe data/taxonomia.csv).

Protocolo (para que la comparación no sea "mirar el examen"):
  * DESARROLLO: leave-one-out solo con la galería sin las imágenes ciegas. Aquí se ELIGE la variante
    (criterio: Top-5 por especie, el K del diseño).
  * CIEGO: ~20 % de las especies con 2+ fotos dejan 1 imagen fuera de la galería. Se reporta una vez.
  * IC95 % bootstrap y diferencias pareadas (small vs base; con vs sin rotaciones).

Tiempo aproximado en CPU: con 8 orientaciones cada imagen pasa 8 veces por DINOv2 (en un lote).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):          # consola de Windows (cp1252) -> tildes legibles
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                                                    # noqa: E402
from pollen_pipeline import CropConfig, DinoEmbedder, load_image, square_crop  # noqa: E402

MODELOS = {"small": "facebook/dinov2-small", "base": "facebook/dinov2-base"}
KS = (1, 5, 10, 20)


def run(a, embedder_cls=DinoEmbedder):
    data, out = Path(a.data), Path(a.out)
    rev = pd.read_csv(out / "revision_mascaras.csv", dtype=str, encoding="utf-8-sig").fillna("")
    rev = rev[rev["revision_manual"].str.lower() != "error"].reset_index(drop=True)
    meta = ev.agregar_taxonomia(rev[["rel_path", "species", "file_name"]].copy(), a.taxonomia)
    niveles = ["species", "genus"] + (["family"] if meta["family"].notna().any() else [])
    mask_paths = [out / "masks" / Path(r).with_suffix(".png") for r in meta["rel_path"]]
    gal, blind = ev.split_ciego(meta, a.frac_ciego, a.semilla)
    n_or = max(a.orientaciones)
    print(f"{len(meta)} imágenes | galería {len(gal)} | ciego {len(blind)} | modelos: {a.modelos} | "
          f"orientaciones: {a.orientaciones} | niveles: {niveles}")

    mascaras = {"ambas": (True, False), "si": (True,), "no": (False,)}[a.mascara]
    if a.completo:
        crops_grid = [(m, sz, st) for m in mascaras for sz in (224, 160) for st in (True, False)]
    else:
        crops_grid = [(m, sz, True) for m in mascaras for sz in a.tamanos]

    embedders = {}
    for name in a.modelos:
        full = MODELOS[name]
        embedders[name] = embedder_cls(model_name=full, local_dir=Path(a.models) / full.split("/")[-1], pooling="cls_mean")

    # Cada imagen se embebe UNA vez en sus n_or orientaciones; 1/4/8 se obtienen promediando las primeras n.
    feats, ms_img = {}, {}
    for apply_mask, size, stretch in crops_grid:
        cfg = CropConfig(out_size=size, apply_mask=apply_mask, contrast_stretch=stretch)
        print(f"recortes: máscara={apply_mask} tamaño={size} min-max={stretch} ...")
        crops = [square_crop(load_image(data / r), np.array(Image.open(mp)) > 0, cfg)
                 for r, mp in zip(meta["rel_path"], mask_paths)]
        for name, emb in embedders.items():
            emb.input_size = size if size % 14 == 0 else 224      # 448 -> DINOv2 ve 32x32 parches [cita 41]
            t0 = time.perf_counter()
            V = np.stack([emb.embed_orientaciones(c, n_or) for c in crops])          # (n, n_or, d)
            ms_img[(name, n_or, size)] = 1000 * (time.perf_counter() - t0) / len(crops)
            d = V.shape[2] // 2
            for n in a.orientaciones:
                X = V[:, :n].mean(axis=1)
                feats[(name, apply_mask, size, stretch, n, "cls")] = X[:, :d]
                feats[(name, apply_mask, size, stretch, n, "mean")] = X[:, d:]
            print(f"   {name}: {ms_img[(name, n_or, size)]:.0f} ms/imagen con {n_or} orientación(es) a {size} px")
        del crops

    def escalar(X, use):
        return StandardScaler().fit(X[gal]).transform(X) if use else X

    # ---- desarrollo
    rows, hits5 = [], {}
    for (name, apply_mask, size, stretch, n, pooling), X in feats.items():
        for use_scaler in (True, False):
            Xs = escalar(X, use_scaler)
            key = (name, apply_mask, size, stretch, n, pooling, use_scaler)
            r = {"modelo": name, "dim": X.shape[1], "mascara": apply_mask, "tamano": size, "min_max": stretch,
                 "orientaciones": n, "pooling": pooling, "standard_scaler": use_scaler}
            for nv in niveles:
                for k in KS:
                    h = ev.topk_hits(meta, Xs, k, gal, gal, level=nv)
                    r[f"dev_{nv}_top{k}_%"] = h.mean() * 100
                    if nv == "species" and k == 5:
                        hits5[key] = h
                        lo, hi = ev.bootstrap_ci(h)
                        r["species_top5_IC95"] = f"[{lo:.1f}, {hi:.1f}]"
            r["n_eval_especie"] = len(hits5[key])
            rows.append(r)
    res = pd.DataFrame(rows).sort_values(["dev_species_top5_%", "dev_species_top1_%"], ascending=False).reset_index(drop=True)

    # ---- línea base HOG (opcional, sin orientaciones)
    if not a.sin_hog:
        try:
            from pollen_tools import extract_embedding
            cfg = CropConfig(apply_mask=False, contrast_stretch=False)
            H = escalar(np.vstack([extract_embedding(square_crop(load_image(data / r), np.array(Image.open(mp)) > 0, cfg))
                                   for r, mp in zip(meta["rel_path"], mask_paths)]), True)
            r = {"modelo": "HOG", "dim": H.shape[1], "mascara": False, "tamano": 224, "min_max": False,
                 "orientaciones": 1, "pooling": "-", "standard_scaler": True}
            for nv in niveles:
                for k in KS:
                    r[f"dev_{nv}_top{k}_%"] = ev.topk_hits(meta, H, k, gal, gal, level=nv).mean() * 100
            res = pd.concat([res, pd.DataFrame([r])], ignore_index=True)
        except Exception as e:
            print("HOG omitido:", e)

    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "comparacion_variantes.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    cols = ["modelo", "mascara", "tamano", "orientaciones", "pooling", "standard_scaler"] + \
           [f"dev_{nv}_top{k}_%" for nv in ("species", "genus") for k in KS]
    print("\n== Desarrollo (leave-one-out sin imágenes ciegas), ordenado por Top-5 de especie ==")
    print(res[cols].head(15).round(2).to_string(index=False))

    # ---- mejor variante por modelo -> prueba ciega
    summary, best = [], {}
    for name in a.modelos:
        r = res[res["modelo"] == name].iloc[0]
        key = (name, bool(r["mascara"]), int(r["tamano"]), bool(r["min_max"]), int(r["orientaciones"]), r["pooling"],
               bool(r["standard_scaler"]))
        best[name] = key
        Xs = escalar(feats[key[:6]], key[6])
        fila = {"modelo": name, "dim": Xs.shape[1],
                "variante": f"máscara={key[1]}, {key[2]}px, min-max={key[3]}, orientaciones={key[4]}, {key[5]}, scaler={key[6]}",
                "ms_por_imagen_con_orientaciones": ms_img[(name, n_or, key[2])]}
        for nv in niveles:
            t = ev.topk_accuracy(meta, Xs, ks=KS, query_idx=blind, gallery_idx=gal, level=nv).set_index("K")
            for k in KS:
                fila[f"dev_{nv}_top{k}_%"] = r[f"dev_{nv}_top{k}_%"]
                fila[f"ciego_{nv}_top{k}_%"] = t.at[k, "top_k_evaluables_%"]
        fila["n_ciego"] = len(blind)
        summary.append(fila)
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "resumen_modelos.csv", index=False, encoding="utf-8-sig")
    print("\n== Mejor variante de cada modelo (elegida en desarrollo; ciego reportado una vez) ==")
    print(sm.T.to_string(header=False))

    # ---- diferencias pareadas (Top-5 especie, desarrollo)
    def comparar(k1, k2, etiqueta):
        if k1 in hits5 and k2 in hits5:
            d, lo, hi = ev.paired_bootstrap_diff(hits5[k1], hits5[k2])
            v = "NO concluyente (el IC incluye 0)" if lo <= 0 <= hi else ("a favor del primero" if d > 0 else "a favor del segundo")
            print(f"{etiqueta}: {d:+.2f} pp, IC95 [{lo:+.2f}, {hi:+.2f}] -> {v}")

    print("\n== Diferencias pareadas, Top-5 especie en desarrollo ==")
    if len(a.modelos) == 2:
        comparar(best["small"], best["base"], "ViT-S (small) - ViT-B (base)")
    for name, k in best.items():
        k1 = k[:4] + (max(a.orientaciones),) + k[5:]
        k0 = k[:4] + (1,) + k[5:]
        if k1 != k0:
            comparar(k1, k0, f"{name}: {max(a.orientaciones)} orientaciones - sin rotaciones")
        if len(a.tamanos) > 1:
            otros = [t for t in a.tamanos if t != k[2]]
            for t in otros:
                comparar(k, k[:2] + (t,) + k[3:], f"{name}: {k[2]} px - {t} px")

    if a.rerank:
        print("\n== Re-ranking RL-Sim [43] sobre la mejor variante de cada modelo (desarrollo) ==")
        for name, k in best.items():
            Xs = escalar(feats[k[:6]], k[6])
            base5 = hits5[k]
            print(f"{name} sin re-ranking: Top-5 especie {base5.mean() * 100:.2f} %")
            for kk in (2, 3, 5):
                Srr = ev.rlsim_scores(Xs, gal, gal, k=kk, lam=100)
                hh = {nv: ev.topk_hits_all(meta, Xs, KS, gal, gal, nv, S=Srr) for nv in ("species", "genus")}
                d, lo, hi = ev.paired_bootstrap_diff(hh["species"][5], base5)
                print(f"  k={kk}: especie Top-1/5/10/20 = " + "/".join(f"{hh['species'][x].mean() * 100:.1f}" for x in KS)
                      + " | género = " + "/".join(f"{hh['genus'][x].mean() * 100:.1f}" for x in KS)
                      + f" | Δ Top-5 especie {d:+.2f} pp IC95 [{lo:+.2f}, {hi:+.2f}]")
    print("Si una diferencia no es concluyente, elige la opción más liviana y decláralo en la tesis.")
    return res, sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path("data") / "referencia"))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--models", default="models", help="carpeta con modelos guardados localmente (opcional)")
    ap.add_argument("--modelos", nargs="+", default=["small", "base"], choices=list(MODELOS))
    ap.add_argument("--orientaciones", nargs="+", type=int, default=[1, 4, 8], choices=[1, 4, 8])
    ap.add_argument("--taxonomia", default=str(Path("data") / "taxonomia.csv"))
    ap.add_argument("--tamanos", nargs="+", type=int, default=[224],
                    help="resolución de entrada de DINOv2 (múltiplo de 14), p. ej. 224 448 (D16)")
    ap.add_argument("--mascara", choices=["ambas", "si", "no"], default="ambas")
    ap.add_argument("--rerank", action="store_true", help="probar re-ranking RL-Sim [43] en la mejor variante (D15)")
    ap.add_argument("--completo", action="store_true", help="agrega tamaño 160/224 y Min-Max sí/no")
    ap.add_argument("--sin-hog", action="store_true")
    ap.add_argument("--frac-ciego", type=float, default=0.2)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    a.orientaciones = sorted(set(a.orientaciones) | {1})          # siempre se incluye la referencia sin rotar
    run(a)


if __name__ == "__main__":
    main()
