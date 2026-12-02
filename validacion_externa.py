
import argparse
import csv
import hashlib
import io
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                         # noqa: E402
from pollen_db import ReferenceDB                # noqa: E402

KS = (1, 5, 10, 15, 20)
EXT = (".jpg", ".jpeg", ".png")

def descargar(a):
    from PIL import Image
    db = ReferenceDB.load(a.db)
    generos = set(ev.agregar_taxonomia(db.meta)["genus"].dropna())
    dest = Path(a.carpeta)
    dest.mkdir(parents=True, exist_ok=True)
    lista = pd.read_csv(a.urls, dtype=str, encoding="utf-8-sig").fillna("")
    faltan = {"url", "especie"} - set(lista.columns)
    if faltan:
        raise SystemExit(f"Al CSV le faltan columnas: {faltan}")
    vistos, registro = set(), []
    for n, r in enumerate(lista.itertuples(index=False), start=1):
        fila = {"url": r.url, "especie": r.especie, "fuente": getattr(r, "fuente", ""),
                "licencia": getattr(r, "licencia", ""), "archivo": "", "estado": "", "motivo": ""}
        g = ev.genero(r.especie)
        if g not in generos:
            fila.update(estado="descartada", motivo=f"el género {g or '?'} no está en la colección")
            registro.append(fila)
            continue
        try:
            req = urllib.request.Request(r.url, headers={"User-Agent": "Mozilla/5.0 (tesis academica)"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                datos = resp.read()
            h = hashlib.md5(datos).hexdigest()
            if h in vistos:
                fila.update(estado="descartada", motivo="duplicada")
                registro.append(fila)
                continue
            im = Image.open(io.BytesIO(datos)).convert("RGB")
            if min(im.size) < 256:
                fila.update(estado="descartada", motivo=f"resolución insuficiente {im.size[0]}x{im.size[1]}")
                registro.append(fila)
                continue
            carpeta = dest / ev.nombre_limpio(r.especie)
            carpeta.mkdir(parents=True, exist_ok=True)
            archivo = carpeta / f"ext_{n:03d}.jpg"
            im.save(archivo, quality=95)
            vistos.add(h)
            fila.update(archivo=str(archivo.relative_to(dest)), estado="descargada")
        except Exception as e:
            fila.update(estado="error", motivo=type(e).__name__)
        registro.append(fila)
        time.sleep(1.0)
    pd.DataFrame(registro).to_csv(dest / "descargas.csv", index=False, encoding="utf-8-sig")
    r = pd.DataFrame(registro)["estado"].value_counts().to_dict()
    print(f"Descargas: {r}. Registro en {dest / 'descargas.csv'}")


def evaluar(a):
    from pollen_pipeline import PollenSystem
    db = ReferenceDB.load(a.db)
    meta = ev.agregar_taxonomia(db.meta, a.taxonomia if Path(a.taxonomia).exists() else None)
    fam_de = dict(zip(meta["genus"], meta["family"]))
    sp_base, gen_base = set(meta["species"].map(ev.nombre_limpio).str.lower()), set(meta["genus"].dropna())
    carpeta = Path(a.carpeta)
    imgs = sorted(p for p in carpeta.rglob("*") if p.suffix.lower() in EXT)
    if not imgs:
        raise SystemExit(f"No hay imágenes en {carpeta}. Use 'descargar' o copie imágenes en {carpeta}\\<Especie>\\.")
    fuentes = {}
    reg = carpeta / "descargas.csv"
    if reg.exists():
        d = pd.read_csv(reg, dtype=str, encoding="utf-8-sig").fillna("")
        fuentes = {Path(x).as_posix(): (f, l) for x, f, l in zip(d["archivo"], d["fuente"], d["licencia"]) if x}

    sistema = PollenSystem(a.db, a.sam, a.models).cargar()
    filas = []
    for p in imgs:
        esp = ev.nombre_limpio(p.parent.name)
        g = ev.genero(esp)
        f = {"imagen": p.relative_to(carpeta).as_posix(), "especie": esp, "genero": g, "familia": fam_de.get(g),
             "especie_en_base": esp.lower() in sp_base, "genero_en_base": g in gen_base}
        f["fuente"], f["licencia"] = fuentes.get(f["imagen"], ("", ""))
        try:
            r = sistema.consultar(p, k=20)
            cand = r.resultados["species"].tolist()
            cg = [ev.genero(s) for s in cand]
            cf = [fam_de.get(x) for x in cg]
            f.update(estado="procesada", segmentacion=r.metodo_segmentacion, tiempo_s=round(r.tiempo_s, 2),
                     similitud_top1_pct=round(float(r.resultados["similitud_pct"].iloc[0]), 1),
                     pos_especie=next((i + 1 for i, s in enumerate(cand) if ev.nombre_limpio(s).lower() == esp.lower()), None),
                     pos_genero=next((i + 1 for i, x in enumerate(cg) if x == g), None),
                     pos_familia=next((i + 1 for i, x in enumerate(cf) if x and x == f["familia"]), None),
                     top5=" | ".join(cand[:5]))
        except Exception as e:
            f.update(estado="no procesable", motivo=getattr(e, "code", type(e).__name__))
        filas.append(f)
        print(f"  {f['imagen']}: {f['estado']}" + (f" · género en posición {f.get('pos_genero')}" if f["estado"] == "procesada" else ""))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas)
    df.to_csv(out / "resultados.csv", index=False, encoding="utf-8-sig")

    ok = df[df["estado"] == "procesada"]
    resumen = []
    for nivel, col, cond in (("Género", "pos_genero", "genero_en_base"), ("Especie", "pos_especie", "especie_en_base"),
                             ("Familia", "pos_familia", "familia")):
        if col not in ok:
            continue
        evaluables = ok[ok[cond].astype(bool)] if cond != "familia" else ok[ok["familia"].notna()]
        if evaluables.empty:
            continue
        for k in KS:
            resumen.append({"nivel": nivel, "K": k, "consultas_evaluables": len(evaluables),
                            "exactitud_%": (evaluables[col] <= k).mean() * 100 if len(evaluables) else np.nan})
    rs = pd.DataFrame(resumen)
    rs.to_csv(out / "resumen_topk.csv", index=False, encoding="utf-8-sig")
    print(f"\nProcesadas {len(ok)} de {len(df)} imágenes externas.")
    print(rs.round(1).to_string(index=False))

    # comparación interna (leave-one-out de la colección) vs externa
    interna = []
    for nv, nombre in (("genus", "Género"), ("species", "Especie"), ("family", "Familia")):
        if nv == "family" and not meta["family"].notna().any():
            continue
        t = ev.topk_accuracy(meta, db.Xs, ks=KS, level=nv)
        interna += [{"nivel": nombre, "K": k, "interna_%": v} for k, v in zip(t["K"], t["top_k_evaluables_%"])]
    comp = pd.DataFrame(interna).merge(rs.rename(columns={"exactitud_%": "externa_%"}), on=["nivel", "K"], how="left")
    comp.to_csv(out / "comparacion_interna_externa.csv", index=False, encoding="utf-8-sig")
    grafico(comp, out)
    print(f"\nResultados en {out}")


def grafico(comp, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pollen_ui import PALETA
    niveles = [n for n in ("Género", "Especie", "Familia") if n in set(comp["nivel"])]
    fig, axs = plt.subplots(1, len(niveles), figsize=(4 * len(niveles), 3.6), squeeze=False, sharey=True)
    for ax, nv in zip(axs[0], niveles):
        d = comp[comp["nivel"] == nv]
        x = np.arange(len(d))
        ax.bar(x - 0.2, d["interna_%"], 0.4, color=PALETA[0], label="Interna (leave-one-out)")
        ax.bar(x + 0.2, d["externa_%"].fillna(0), 0.4, color=PALETA[1], label="Externa")
        ax.set_xticks(x, [f"Top-{k}" for k in d["K"]], fontsize=8)
        n = d["consultas_evaluables"].dropna()
        ax.set_title(f"{nv}" + (f" (externas: n = {int(n.iloc[0])})" if len(n) else ""), fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0][0].set_ylabel("% de aciertos")
    axs[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validación interna frente a externa", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "F12_validacion_interna_vs_externa.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("descargar")
    d.add_argument("--urls", required=True)
    d.add_argument("--carpeta", default="data_externa")
    d.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    e = sub.add_parser("evaluar")
    e.add_argument("--carpeta", default="data_externa")
    e.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    e.add_argument("--sam", default=str(Path("src") / "sam_vit_b_01ec64.pth"))
    e.add_argument("--models", default="models")
    e.add_argument("--taxonomia", default=str(Path("data") / "taxonomia.csv"))
    e.add_argument("--out", default=str(Path("outputs") / "validacion_externa"))
    a = ap.parse_args()
    descargar(a) if a.cmd == "descargar" else evaluar(a)


if __name__ == "__main__":
    main()
