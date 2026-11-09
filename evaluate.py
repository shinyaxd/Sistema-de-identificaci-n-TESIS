"""Validación del sistema (OE4). Guarda todo en outputs/resultados/.

    python evaluate.py                    # Top-K, familia, umbral, clustering jerárquico (rápido, solo la base)
    python evaluate.py --detector         # detector automático de máscaras vs tu revisión manual
    python evaluate.py --consultas 100    # Completion Rate y tiempo de inferencia con el pipeline completo
    python evaluate.py --cv 30            # coeficiente de variación del ranking ante modificaciones mínimas
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                                    # noqa: E402
from pollen_db import ReferenceDB, set_meta                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="outputs/referencia.db")
    ap.add_argument("--out", default="outputs/resultados")
    ap.add_argument("--sam", default="src/sam_vit_b_01ec64.pth")
    ap.add_argument("--models", default="models")
    ap.add_argument("--consultas", type=int, default=0)
    ap.add_argument("--cv", type=int, default=0, help="nº de imágenes para el coeficiente de variación")
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    db = ReferenceDB.load(a.db)
    meta, Xs = db.meta, db.Xs
    print(f"Galería: {len(meta)} imágenes, {meta['species'].nunique()} especies, {Xs.shape[1]} dimensiones")

    # ---- Top-K (leave-one-out) y prueba ciega
    tab = [ev.topk_accuracy(meta, Xs, level="species")]
    if meta["family"].notna().any():
        tab.append(ev.topk_accuracy(meta, Xs, level="family"))
    top = pd.concat(tab)
    top.to_csv(out / "topk_loo.csv", index=False)
    print("\n== Top-K leave-one-out ==\n", top.round(2).to_string(index=False))

    gal, blind = ev.split_ciego(meta, 0.2, a.semilla)
    ciego = ev.topk_accuracy(meta, Xs, query_idx=blind, gallery_idx=gal)
    ciego.to_csv(out / "topk_ciego.csv", index=False)
    print(f"\n== Prueba ciega ({len(blind)} consultas fuera de la galería) ==\n", ciego.round(2).to_string(index=False))

    # ---- umbral de especie no registrada
    nov = ev.novelty_threshold(meta, Xs)
    json.dump(nov, open(out / "umbral.json", "w"), indent=2)
    print("\n== Umbral especie no registrada ==\n", json.dumps(nov, indent=2))
    if "umbral_pct" in nov:
        set_meta(a.db, "umbral_pct", nov["umbral_pct"])     # la app lo usa para avisar similitud baja

    # ---- clustering jerárquico
    cl = pd.DataFrame([ev.hierarchical_clustering(meta, Xs, m) for m in ("average", "complete")])
    cl.to_csv(out / "clustering.csv", index=False)
    print("\n== Clustering jerárquico (coseno) ==\n", cl.round(3).to_string(index=False))

    # ---- detector de máscaras vs revisión manual
    if a.detector:
        rev = pd.read_csv(Path(a.db).parent / "revision_mascaras.csv", dtype=str).fillna("")
        d = ev.detector_vs_manual(rev)
        json.dump(d, open(out / "detector_mascaras.json", "w"), indent=2)
        print("\n== Detector de máscaras vs revisión manual ==\n", json.dumps(d, indent=2))

    # ---- pipeline completo: Completion Rate, tiempo, CV
    if a.consultas or a.cv:
        from pollen_pipeline import ErrorConsulta, PollenSystem, load_image
        data = Path(db.config.get("data_dir", ""))
        if not data.is_dir():                                         # base construida en otro equipo
            data = ROOT / "data" / "referencia"
        sys_ = PollenSystem(a.db, a.sam, a.models).cargar()
        sys_.consultar(data / meta.at[0, "rel_path"], k=1)           # calentamiento (no se mide)
        rng = np.random.default_rng(a.semilla)

        if a.consultas:
            idx = rng.choice(len(meta), size=min(a.consultas, len(meta)), replace=False)
            recs = []
            for i in idx:
                rp = meta.at[i, "rel_path"]
                try:
                    r = sys_.consultar(data / rp, k=5, exclude_rel_path=rp)
                    recs.append({"rel_path": rp, "ok": True, "tiempo_s": r.tiempo_s, "error": ""})
                except ErrorConsulta as e:
                    recs.append({"rel_path": rp, "ok": False, "tiempo_s": np.nan, "error": e.code})
            q = pd.DataFrame(recs)
            q.to_csv(out / "consultas.csv", index=False)
            t = q["tiempo_s"].dropna()
            res = {"consultas": len(q), "completion_rate_%": ev.completion_rate(int(q["ok"].sum()), len(q)),
                   "tiempo_medio_s": t.mean(), "tiempo_p95_s": t.quantile(0.95), "tiempo_max_s": t.max(),
                   "errores_por_tipo": q["error"].value_counts().to_dict()}
            json.dump(res, open(out / "completion_tiempo.json", "w"), indent=2, default=float)
            print("\n== Completion Rate y tiempo de inferencia ==\n", json.dumps(res, indent=2, default=float))

        if a.cv:
            idx = rng.choice(len(meta), size=min(a.cv, len(meta)), replace=False)
            recs = []
            for i in idx:
                rp, sp = meta.at[i, "rel_path"], meta.at[i, "species"]
                if (meta["species"] == sp).sum() < 2:
                    continue                                          # su especie no estaría en la base
                rgb = load_image(data / rp)
                ranks = []
                for ang, br in ev.PERTURBACIONES:
                    try:
                        from pollen_pipeline import segmentar, square_crop, assess_mask
                        im = ev.perturb(rgb, ang, br)
                        m = segmentar(im, a.sam)
                        crop = square_crop(im, m, sys_.cfg)
                        ranks.append(db.rank_of_species(sys_.embedder.embed(crop), sp, exclude_rel_path=rp))
                    except ErrorConsulta:
                        ranks.append(None)
                recs.append({"rel_path": rp, "species": sp, "rangos": ranks, "CV_%": ev.coef_variation(ranks)})
            cvdf = pd.DataFrame(recs)
            cvdf.to_csv(out / "cv_ranking.csv", index=False)
            print(f"\n== Coeficiente de variación del ranking ({len(cvdf)} imágenes x {len(ev.PERTURBACIONES)} variaciones) ==")
            print(cvdf["CV_%"].describe().round(2).to_string())


if __name__ == "__main__":
    main()