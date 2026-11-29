"""Construye la base de referencia (SQLite) y el registro de revisión de máscaras.

Uso:
    python build_reference_db.py --data data/referencia

Flujo (se puede repetir sin volver a correr SAM: las máscaras quedan en outputs/masks):
  1. SAM genera la máscara de cada imagen -> outputs/masks/<especie>/<archivo>.png
  2. Se guarda una miniatura con el contorno para revisarla -> outputs/auditoria/
  3. Se escribe outputs/revision_mascaras.csv. Tú llenas la columna `revision_manual` (ok / error).
  4. Al volver a ejecutar, las imágenes marcadas `error` quedan FUERA de la galería (sin borrar archivos).
  5. Recorte cuadrado + DINOv2 -> embeddings -> SQLite (con el scaler guardado).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):          # consola de Windows (cp1252) -> tildes legibles
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pollen_db import create_reference_db                                   # noqa: E402
from pollen_pipeline import (_entrada, ALLOWED_EXT, CropConfig, DinoEmbedder, MaskRules, assess_mask,  # noqa: E402
                             load_image, segmentar, sharpness, square_crop)
from sklearn.preprocessing import StandardScaler                            # noqa: E402


def thumbnail_with_contour(rgb, mask, path, side=800):
    from skimage import segmentation, transform
    s = min(1.0, side / max(rgb.shape[:2]))
    small = transform.resize(rgb, (int(rgb.shape[0] * s), int(rgb.shape[1] * s)), anti_aliasing=True)
    m = transform.resize(mask.astype(np.float32), small.shape[:2], order=0) > 0.5
    edge = segmentation.find_boundaries(m, mode="thick")
    small = small.copy()
    small[edge] = (0, 1, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((small * 255).astype(np.uint8)).save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/referencia")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--db", default="outputs/referencia.db")
    ap.add_argument("--sam", default="src/sam_vit_b_01ec64.pth")
    ap.add_argument("--models", default="models", help="carpeta con dinov2-base guardado (opcional, modo offline)")
    ap.add_argument("--taxonomia", default="data/taxonomia.csv", help="CSV opcional: species,family")
    ap.add_argument("--excluir-auto", action="store_true", help="excluir también las máscaras sospechosas automáticas")
    ap.add_argument("--sin-mascara", action="store_true", help="NO quitar el fondo (para comparar)")
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--tamano", type=int, default=224, help="resolución del recorte y de DINOv2 (224 o 448; D16)")
    ap.add_argument("--orientaciones", type=int, default=1, choices=[1, 4, 8],
                    help="promediar el embedding sobre rotaciones (4) o rotaciones+reflejo (8); ver DECISIONES.md D12")
    ap.add_argument("--dino", default="facebook/dinov2-base",
                    choices=["facebook/dinov2-small", "facebook/dinov2-base"],
                    help="modelo de embeddings (decídelo con comparar_variantes.py)")
    a = ap.parse_args()

    data, out = Path(a.data).resolve(), Path(a.out)
    masks_dir, audit_dir = out / "masks", out / "auditoria"
    files = sorted(p for p in data.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXT)
    print(f"{len(files)} imágenes (JPG/PNG) en {data}")
    cfg = CropConfig(out_size=a.tamano, apply_mask=not a.sin_mascara, pooling=a.pooling, orientaciones=a.orientaciones)
    rules = MaskRules()

    rows, sharp_vals = [], []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(data).as_posix()
        mpath = masks_dir / Path(rel).with_suffix(".png")
        try:
            rgb = load_image(p)
        except Exception as e:                      # imagen ilegible o muy pequeña: se registra y se excluye
            print(f"  [EXCLUIDA] {rel}: {e}")
            rows.append({"rel_path": rel, "species": p.parent.name, "file_name": p.name, "auto_ok": False,
                         "motivo_auto": f"no se pudo cargar: {e}", "carga_error": True})
            continue
        sharp_vals.append(sharpness(rgb))
        if mpath.exists():
            mask = np.array(Image.open(mpath)) > 0
        else:
            mask = segmentar(rgb, a.sam)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((mask * 255).astype(np.uint8)).save(mpath)
            thumbnail_with_contour(rgb, mask, audit_dir / Path(rel).with_suffix(".jpg"))
        ok, motivo, mm = assess_mask(mask, rules)
        rows.append({"rel_path": rel, "species": p.parent.name, "file_name": p.name, "auto_ok": ok,
                     "motivo_auto": motivo, **mm, "nitidez": sharp_vals[-1], "carga_error": False})
        if i % 25 == 0:
            print(f"  máscaras {i}/{len(files)}")
    rev = pd.DataFrame(rows)

    rev_path = out / "revision_mascaras.csv"
    rev["revision_manual"], rev["notas"] = "", ""
    if rev_path.exists():                       # conserva lo que ya revisaste
        old = pd.read_csv(rev_path, dtype=str).fillna("").set_index("rel_path")
        for col in ("revision_manual", "notas"):
            rev[col] = rev["rel_path"].map(old[col]).fillna("")
    fallo = rev["carga_error"].fillna(False).astype(bool)      # no cargables: excluidas siempre
    rev.loc[fallo, "revision_manual"] = "error"
    rev.loc[fallo, "notas"] = "excluida automáticamente: imagen no cargable (p. ej. muy pequeña)"
    rev = rev.drop(columns="carga_error")
    rev.to_csv(rev_path, index=False, encoding="utf-8-sig")

    man_err = rev["revision_manual"].str.lower() == "error"
    excl = man_err | (~rev["auto_ok"] if a.excluir_auto else False)
    print(f"Revisión: {int(man_err.sum())} errores manuales | {int((~rev['auto_ok']).sum())} sospechosas automáticas "
          f"| revisadas {int(rev['revision_manual'].isin(['ok', 'error']).sum())}/{len(rev)}")

    emb = DinoEmbedder(model_name=a.dino, local_dir=Path(a.models) / a.dino.split("/")[-1], pooling=cfg.pooling,
                       orientaciones=cfg.orientaciones, input_size=_entrada(cfg.out_size))
    keep = rev[~excl].reset_index(drop=True)
    vecs = []
    for i, r in enumerate(keep.itertuples(index=False), 1):
        mask = np.array(Image.open(masks_dir / Path(r.rel_path).with_suffix(".png"))) > 0
        vecs.append(emb.embed(square_crop(load_image(data / r.rel_path), mask, cfg)))
        if i % 50 == 0:
            print(f"  embeddings {i}/{len(keep)}")
    X = np.vstack(vecs)

    tax = Path(a.taxonomia)
    if tax.exists():
        from pollen_eval import agregar_taxonomia
        keep = agregar_taxonomia(keep.drop(columns=["family"], errors="ignore"), tax)
    else:
        keep["family"] = None

    scaler = StandardScaler().fit(X)            # ajustado SOLO con la referencia y guardado en la base
    p5 = float(np.percentile(sharp_vals, 5))
    create_reference_db(a.db, keep.rename(columns={"mask_area": "mask_area"}), X, scaler.mean_, scaler.scale_, cfg,
                        extras={"blur_threshold": 0.5 * p5, "data_dir": str(data), "dino": a.dino,
                                "n_total_catalogo": len(rev), "n_excluidas": int(excl.sum())})
    print(f"\nBase creada: {a.db}  ({len(keep)} imágenes en galería, {int(excl.sum())} excluidas de {len(rev)})")
    print(f"Umbral de nitidez PROVISIONAL = {0.5 * p5:.2f} (la mitad del percentil 5 de la referencia). Ajústalo con tus datos.")
    if man_err.any() or rev["revision_manual"].eq("ok").any():
        rv = rev[rev["revision_manual"].isin(["ok", "error"])]
        print(f"Segmentación correcta (según tu revisión): {(rv['revision_manual'] == 'ok').mean() * 100:.1f} % de {len(rv)} revisadas")


if __name__ == "__main__":
    main()