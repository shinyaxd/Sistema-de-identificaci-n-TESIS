"""Validación del sistema (OE4). Guarda todo en outputs\\resultados\\  (Windows).

    python evaluate.py                     # indicadores sobre la base: Top-K, mAP@K, P@NR, coseno, umbral
    python evaluate.py --clustering        # + clustering jerárquico (análisis complementario [24])
    python evaluate.py --detector          # detector automático de máscaras vs tu revisión manual
    python evaluate.py --consultas 100     # Completion Rate + tiempo de inferencia con el pipeline completo
    python evaluate.py --consultas -1      # ... con TODAS las imágenes de la base
    python evaluate.py --cv 30             # coeficiente de variación del ranking ante modificaciones mínimas
    python evaluate.py --particiones 10 --n-galeria 400
                                           # 10 particiones aleatorias: 400 imágenes de base y el resto como consultas

Numeración de referencias = informe de tesis (Vancouver). Detalle en DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # consola de Windows (cp1252) -> tildes legibles
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                                    # noqa: E402
from pollen_db import ReferenceDB, set_meta                  # noqa: E402

KS = (1, 3, 5, 10, 20)    # K = 5 es el del diseño; si los resultados se alejan, se reportan 10 y 20 (D13)


def guardar_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def guardar_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")      # utf-8-sig: Excel en Windows lee bien las tildes


def carpeta_datos(db):
    data = Path(db.config.get("data_dir", ""))
    return data if data.is_dir() else ROOT / "data" / "referencia"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    ap.add_argument("--out", default=str(Path("outputs") / "resultados"))
    ap.add_argument("--sam", default=str(Path("src") / "sam_vit_b_01ec64.pth"))
    ap.add_argument("--models", default="models")
    ap.add_argument("--consultas", type=int, default=0, help="nº de consultas reales; -1 = todas")
    ap.add_argument("--cv", type=int, default=0, help="nº de imágenes para el coeficiente de variación")
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--clustering", action="store_true", help="análisis complementario (no es indicador)")
    ap.add_argument("--sin-respaldo", action="store_true", help="no usar la segmentación clásica de respaldo")
    ap.add_argument("--taxonomia", default=str(Path("data") / "taxonomia.csv"),
                    help="CSV opcional genus,family (o species,family) para evaluar por familia")
    ap.add_argument("--particiones", type=int, default=0, help="nº de particiones aleatorias repetidas")
    ap.add_argument("--n-galeria", type=int, default=400, help="imágenes en la base de cada partición")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    db = ReferenceDB.load(a.db)
    meta, Xs = ev.agregar_taxonomia(db.meta, a.taxonomia), db.Xs
    niveles = ["species", "genus"] + (["family"] if meta["family"].notna().any() else [])
    print(f"Galería: {len(meta)} imágenes, {meta['species'].nunique()} especies, {meta['genus'].nunique()} géneros"
          + (f", {meta['family'].nunique()} familias" if "family" in niveles else "")
          + f" | {Xs.shape[1]} dimensiones ({db.config.get('dino', '?')}, orientaciones={db.crop_config.orientaciones})")

    # ---- Exactitud Top-k por especie, género y familia: leave-one-out [12] y prueba ciega
    top = pd.concat([ev.topk_accuracy(meta, Xs, ks=KS, level=nv) for nv in niveles])
    guardar_csv(top, out / "topk_loo.csv")
    guardar_csv(ev.ranking_detalle(meta, Xs), out / "loo_por_consulta.csv")      # qué imagen se consultó y dónde quedó
    print("\n== Exactitud Top-k, leave-one-out [12, 13] ==\n", top.round(2).to_string(index=False))

    gal, blind = ev.split_ciego(meta, 0.2, a.semilla)
    ciego = pd.concat([ev.topk_accuracy(meta, Xs, ks=KS, query_idx=blind, gallery_idx=gal, level=nv) for nv in niveles])
    guardar_csv(ciego, out / "topk_ciego.csv")
    pd.DataFrame({"rel_path": meta["rel_path"].iloc[blind], "species": meta["species"].iloc[blind]}).pipe(
        guardar_csv, out / "conjunto_ciego.csv")
    print(f"\n== Prueba ciega ({len(blind)} consultas fuera de la galería) ==\n", ciego.round(2).to_string(index=False))

    # ---- Particiones aleatorias repetidas (qué imágenes entran a la base y cuáles se evalúan)
    if a.particiones:
        n_gal = min(a.n_galeria, len(meta) - 1)
        pr, pdet = ev.particiones_aleatorias(meta, Xs, a.particiones, n_gal, KS, a.semilla)
        guardar_csv(pr, out / "particiones_resumen.csv")
        guardar_csv(pdet, out / "particiones_detalle.csv")
        cols = [c for c in pr if c.endswith("_%")]
        print(f"\n== {a.particiones} particiones aleatorias: {n_gal} imágenes de base, {len(meta) - n_gal} consultas ==")
        print(pr[["particion", "evaluables_especie", "evaluables_genero"] + cols].round(1).to_string(index=False))
        print("media ± DE:", ", ".join(f"{c} {pr[c].mean():.1f} ± {pr[c].std(ddof=1):.1f}" for c in cols if "top5" in c or "top20" in c))

    # ---- Calidad del ranking: P@K, mAP@K [11] y P@NR [12] (ranking de imágenes)
    rr = [ev.retrieval_metrics(meta, Xs, ks=(1, 5, 10, 20), level=nv) for nv in niveles]
    rec = pd.concat([r[0] for r in rr])
    guardar_csv(rec, out / "recuperacion_loo.csv")
    guardar_csv(rr[0][1], out / "recuperacion_loo_por_consulta.csv")
    rec_c = pd.concat([ev.retrieval_metrics(meta, Xs, ks=(1, 5, 10, 20), query_idx=blind, gallery_idx=gal, level=nv)[0]
                       for nv in niveles])
    guardar_csv(rec_c, out / "recuperacion_ciego.csv")
    print("\n== Calidad del ranking (imagen a imagen): P@K, mAP@K [11], P@NR [12] ==")
    print("leave-one-out\n", rec.round(2).to_string(index=False))
    print("prueba ciega\n", rec_c.round(2).to_string(index=False))

    # ---- Similitud coseno de los candidatos (distribución, no valor absoluto [26])
    cs = ev.cosine_summary(meta, Xs, k=5)
    guardar_csv(cs, out / "similitud_coseno.csv")
    print("\n== Similitud coseno de los candidatos Top-5 (leave-one-out) [26] ==\n", cs.round(3).to_string(index=False))

    # ---- Umbral de especie no registrada (mundo abierto [27])
    nov = ev.novelty_threshold(meta, Xs, seed=a.semilla)
    guardar_json(nov, out / "umbral.json")
    print("\n== Umbral especie no registrada [27] ==\n", json.dumps(nov, indent=2, ensure_ascii=False))
    if "umbral_pct" in nov:
        set_meta(a.db, "umbral_pct", nov["umbral_pct"])
        set_meta(a.db, "umbral_auc", nov["auc"])
        set_meta(a.db, "umbral_aplicable", nov["aplicable"])     # la app solo avisa si es True
        if not nov["aplicable"]:
            print("   -> AUC no distinguible del azar (IC95 incluye 0,5): la app NO mostrará el aviso de especie no registrada.")

    # ---- Clustering jerárquico (complementario [24])
    if a.clustering:
        cl = pd.DataFrame([ev.hierarchical_clustering(meta, Xs, m) for m in ("average", "complete")])
        guardar_csv(cl, out / "clustering.csv")
        print("\n== Clustering jerárquico, coseno (complementario) [24] ==\n", cl.round(3).to_string(index=False))

    # ---- Detector de máscaras vs revisión manual
    if a.detector:
        rev = pd.read_csv(Path(a.db).parent / "revision_mascaras.csv", dtype=str, encoding="utf-8-sig").fillna("")
        d = ev.detector_vs_manual(rev)
        guardar_json(d, out / "detector_mascaras.json")
        print("\n== Detector de máscaras vs revisión manual ==\n", json.dumps(d, indent=2, ensure_ascii=False))

    # ---- Pipeline completo: registro de ejecución, Completion Rate, tiempo, CV
    if a.consultas or a.cv:
        from pollen_pipeline import ErrorConsulta, PollenSystem, load_image
        data = carpeta_datos(db)
        sys_ = PollenSystem(a.db, a.sam, a.models, respaldo=not a.sin_respaldo).cargar()
        sys_.consultar(data / meta.at[0, "rel_path"], k=1)           # calentamiento (no se mide)
        rng = np.random.default_rng(a.semilla)

        if a.consultas:
            n = len(meta) if a.consultas < 0 else min(a.consultas, len(meta))
            idx = np.arange(len(meta)) if n == len(meta) else rng.choice(len(meta), size=n, replace=False)
            recs = [registrar_consulta(sys_, data, meta, i, ErrorConsulta) for i in idx]
            q = pd.DataFrame(recs)
            guardar_csv(q, out / "registro_ejecucion.csv")             # instrumento (c) del informe
            t = q["tiempo_s"].dropna()
            res = {"consultas": len(q),
                   "completadas": int(q["estado"].eq("completada").sum()),
                   "completion_rate_%": ev.completion_rate(int(q["estado"].eq("completada").sum()), len(q)),
                   "tiempo_medio_s": t.mean(), "tiempo_de_s": t.std(ddof=1), "tiempo_min_s": t.min(),
                   "tiempo_max_s": t.max(), "tiempo_p95_s": t.quantile(0.95),
                   "consultas_<=5s_%": float((t <= 5).mean() * 100) if len(t) else float("nan"),
                   "tiempo_medio_por_etapa_s": q[[c for c in q if c.startswith("t_")]].mean().to_dict(),
                   "segmentacion_por_metodo": q["metodo_segmentacion"].value_counts().to_dict(),
                   "errores_por_tipo": q.loc[q["estado"] != "completada", "error"].value_counts().to_dict()}
            guardar_json(res, out / "completion_tiempo.json")
            print("\n== Completion Rate y tiempo de inferencia (ISO/IEC 25010 [44]) ==\n",
                  json.dumps(res, indent=2, ensure_ascii=False, default=float))

        if a.cv:
            elegibles = np.flatnonzero(meta["species"].map(meta["species"].value_counts()).to_numpy() >= 2)
            idx = rng.choice(elegibles, size=min(a.cv, len(elegibles)), replace=False)   # su especie sigue en la base
            recs, filas = [], []
            for i in idx:
                rp, sp = meta.at[i, "rel_path"], meta.at[i, "species"]
                rgb = load_image(data / rp)
                ranks = []
                for nombre, params in ev.PERTURBACIONES:
                    try:
                        r = sys_.consultar_array(ev.perturb(rgb, **params), k=len(meta), exclude_rel_path=rp)
                        hit = r.resultados.index[r.resultados["species"] == sp]
                        rk = int(hit[0] + 1) if len(hit) else None
                        filas.append({"rel_path": rp, "species": sp, "variante": nombre, "rango": rk,
                                      "metodo_segmentacion": r.metodo_segmentacion, "error": ""})
                    except Exception as e:
                        rk = None
                        filas.append({"rel_path": rp, "species": sp, "variante": nombre, "rango": None,
                                      "metodo_segmentacion": "",
                                      "error": getattr(e, "code", f"INESPERADO:{type(e).__name__}")})
                    ranks.append(rk)
                rec = {"rel_path": rp, "species": sp, "CV_%": ev.coef_variation(ranks),
                       "rango_original": ranks[0], "variantes_fallidas": sum(r is None for r in ranks)}
                rec.update({f"rango_{n}": r for (n, _), r in zip(ev.PERTURBACIONES, ranks)})
                recs.append(rec)
            cvdf = pd.DataFrame(recs)
            guardar_csv(cvdf, out / "cv_ranking.csv")
            guardar_csv(pd.DataFrame(filas), out / "cv_ranking_variantes.csv")
            print(f"\n== Coeficiente de variación del ranking ({len(cvdf)} imágenes x {len(ev.PERTURBACIONES)} "
                  f"variantes: {', '.join(n for n, _ in ev.PERTURBACIONES)}) [13] ==")
            print(cvdf["CV_%"].describe().round(2).to_string())


def registrar_consulta(sys_, data, meta, i, ErrorConsulta) -> dict:
    """Una fila del registro de ejecución: Ti, Tf, tiempos por etapa, Top-5 y estado (informe, instrumento c)."""
    rp, sp = meta.at[i, "rel_path"], meta.at[i, "species"]
    fila = {"rel_path": rp, "especie_esperada": sp}
    try:
        r = sys_.consultar(data / rp, k=5, exclude_rel_path=rp)
        fila.update({"estado": "completada", "error": "", "ti": r.ti, "tf": r.tf, "tiempo_s": r.tiempo_s,
                     "metodo_segmentacion": r.metodo_segmentacion})
        fila.update({f"t_{k}": v for k, v in r.tiempos.items()})
        for j, row in r.resultados.iterrows():
            fila[f"cand{j + 1}_especie"] = row["species"]
            fila[f"cand{j + 1}_coseno"] = row["coseno"]
        hit = r.resultados.index[r.resultados["species"] == sp]
        fila["posicion_correcta_top5"] = int(hit[0] + 1) if len(hit) else None
    except Exception as e:                       # cualquier fallo cuenta como consulta no completada
        fila.update({"estado": "no_completada", "error": getattr(e, "code", f"INESPERADO:{type(e).__name__}"), "tiempo_s": np.nan, "metodo_segmentacion": ""})
    return fila


if __name__ == "__main__":
    main()
