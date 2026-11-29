"""Ficha de validación por expertos (informe: recolección, paso 6, e instrumento d).

Prueba ciega: a cada palinólogo se le muestran la imagen de consulta y sus candidatos Top-K en el orden
del ranking, SIN puntajes de similitud y SIN la especie esperada. El experto marca, por candidato, si es
taxonómicamente pertinente para la muestra.

    python ficha_expertos.py generar --n 30            # crea outputs\\validacion_expertos\\
    python ficha_expertos.py resumir --ficha outputs\\validacion_expertos\\ficha_validacion.csv

Archivos que genera:
    ficha_validacion.csv   -> para el experto (rellenar columnas pertinente_1..K con si / no)
    ficha_validacion.html  -> la misma ficha con imágenes, para verla en el navegador (abre archivos locales)
    clave_autores.csv      -> especie esperada y cosenos. NO entregar al experto.

Las imágenes NO se copian ni se publican: el HTML apunta a la carpeta local del laboratorio
(uso académico, según el acuerdo con el laboratorio).

Los candidatos se toman de la base de referencia con la consulta excluida (leave-one-out [12]), con
el mismo ranking por especie que la app. Por defecto las consultas salen del conjunto ciego de
evaluate.py (misma semilla), para no elegirlas a mano.
"""
import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev            # noqa: E402
from pollen_db import ReferenceDB   # noqa: E402


def generar(a):
    db = ReferenceDB.load(a.db)
    meta = db.meta
    data = Path(db.config.get("data_dir", ""))
    if not data.is_dir():
        data = ROOT / "data" / "referencia"
    _, blind = ev.split_ciego(meta, 0.2, a.semilla)
    rng = np.random.default_rng(a.semilla)
    pool = blind if a.fuente == "ciego" else np.arange(len(meta))
    idx = rng.choice(pool, size=min(a.n, len(pool)), replace=False)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ficha, clave, bloques = [], [], []
    for n, i in enumerate(idx, start=1):
        rp = meta.at[i, "rel_path"]
        res = db.search(db.X_raw[i], k=a.k, exclude_rel_path=rp)
        cid = f"C{n:03d}"
        f = {"id_consulta": cid, "imagen_consulta": rp}
        c = {"id_consulta": cid, "imagen_consulta": rp, "especie_esperada": meta.at[i, "species"]}
        celdas = [f'<td><img src="{(data / rp).resolve().as_uri()}"><br><b>{cid}</b></td>']
        for j, row in res.iterrows():
            f[f"candidato_{j + 1}"] = row["species"]
            f[f"pertinente_{j + 1}"] = ""                      # si / no (lo llena el experto)
            c[f"candidato_{j + 1}"] = row["species"]
            c[f"coseno_{j + 1}"] = row["coseno"]
            celdas.append(f'<td><img src="{(data / row["rel_path"]).resolve().as_uri()}"><br>{j + 1}. '
                          f'<i>{html.escape(str(row["species"]))}</i><br>pertinente: si ☐ no ☐</td>')
        f["observaciones"] = ""
        ficha.append(f)
        clave.append(c)
        bloques.append("<tr>" + "".join(celdas) + "</tr>")

    pd.DataFrame(ficha).to_csv(out / "ficha_validacion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(clave).to_csv(out / "clave_autores.csv", index=False, encoding="utf-8-sig")
    (out / "ficha_validacion.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Ficha de validación</title>"
        "<style>body{font-family:sans-serif}td{text-align:center;vertical-align:top;padding:6px;font-size:13px}"
        "img{width:160px;height:160px;object-fit:contain;border:1px solid #ccc}</style>"
        "<h2>Ficha de validación por expertos (prueba ciega)</h2>"
        "<p>Columna 1: imagen de consulta. Las demás: candidatos en el orden del ranking. Marque si cada "
        "candidato es taxonómicamente pertinente para la muestra. No se muestran puntajes ni la especie esperada.</p>"
        "<table>" + "".join(bloques) + "</table>", encoding="utf-8")
    print(f"Ficha con {len(ficha)} consultas en {out}. Entregue solo ficha_validacion.csv / .html; "
          f"guarde clave_autores.csv.")


def resumir(a):
    f = pd.read_csv(a.ficha, dtype=str, encoding="utf-8-sig").fillna("")
    cols = sorted([c for c in f if c.startswith("pertinente_")], key=lambda c: int(c.split("_")[1]))
    marc = f[cols].apply(lambda s: s.str.strip().str.lower().str.replace("í", "i"))
    llenas = marc.isin(["si", "no"]).all(axis=1)
    m = marc[llenas].eq("si")
    if m.empty:
        print("La ficha aún no tiene respuestas completas (si / no).")
        return
    res = {"consultas_calificadas": int(llenas.sum()),
           # indicador del informe: % de consultas cuyos candidatos fueron calificados como pertinentes
           "consultas_con_al_menos_1_pertinente_%": float(m.any(axis=1).mean() * 100),
           "candidatos_pertinentes_%": float(m.to_numpy().mean() * 100)}
    res.update({f"pertinente_en_posicion_{c.split('_')[1]}_%": float(m[c].mean() * 100) for c in cols})
    out = Path(a.ficha).with_name("resumen_validacion.csv")
    pd.DataFrame([res]).to_csv(out, index=False, encoding="utf-8-sig")
    for k, v in res.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generar")
    g.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    g.add_argument("--out", default=str(Path("outputs") / "validacion_expertos"))
    g.add_argument("--n", type=int, default=30)
    g.add_argument("--k", type=int, default=5)
    g.add_argument("--fuente", choices=["ciego", "todas"], default="ciego")
    g.add_argument("--semilla", type=int, default=0)
    r = sub.add_parser("resumir")
    r.add_argument("--ficha", required=True)
    a = ap.parse_args()
    generar(a) if a.cmd == "generar" else resumir(a)


if __name__ == "__main__":
    main()
