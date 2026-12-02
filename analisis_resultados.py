
import argparse
import math
import re
import textwrap
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # consola de Windows (cp1252) -> tildes legibles
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.patches import Rectangle        # noqa: E402

import pollen_eval as ev                        # noqa: E402
from pollen_db import ReferenceDB               # noqa: E402

KS = (5, 10, 15, 20)
PALETA = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000",
          "#999999", "#8C564B", "#17BECF", "#BCBD22"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def coma(x, dec=1):
    return f"{x:.{dec}f}".replace(".", ",")


def archivo(nombre: str) -> str:
    return re.sub(r"[^\w\-]+", "_", ev.nombre_limpio(nombre)).strip("_")

class Informe:
    def __init__(self, out: Path):
        self.out, self.nt, self.nf, self.lineas = out, 0, 0, []

    def tabla(self, df: pd.DataFrame, nombre: str, titulo: str, nota: str = ""):
        self.nt += 1
        df.to_csv(self.out / f"tabla_{self.nt:02d}_{nombre}.csv", index=False, encoding="utf-8-sig")
        cols = list(df.columns)

        def celda(v, c):
            if isinstance(v, (float, np.floating)):
                return "" if np.isnan(v) else coma(v, 3 if "coseno" in str(c).lower() else 1)
            return str(v)
        md = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join(celda(v, c) for v, c in zip(r, cols)) + " |" for r in df.itertuples(index=False)]
        self.lineas += [f"### Tabla {self.nt}. {titulo}", ""] + md + [""] + ([f"*Nota.* {nota}", ""] if nota else [])
        # ---- en la terminal: la tabla completa, alineada y con coma decimal
        vista = pd.DataFrame({c: [celda(v, c) for v in df[c]] for c in cols})
        print(f"\nTabla {self.nt}. {titulo.replace('*', '')}")
        print("-" * min(110, max(len(titulo), 40)))
        print(vista.to_string(index=False))
        if nota:
            print(textwrap.fill(f"Nota. {nota.replace('*', '')}", width=110))

    def figura(self, fig, nombre: str, leyenda: str):
        self.nf += 1
        p = self.out / f"figura_{self.nf:02d}_{nombre}.png"
        fig.savefig(p)
        plt.close(fig)
        self.lineas += [f"### Figura {self.nf}", "", f"![Figura {self.nf}]({p.name})", "", f"*Figura {self.nf}.* {leyenda}", ""]
        print(f"\n[Figura {self.nf} guardada: {p.name}]")

    def texto(self, t: str):
        self.lineas += [t, ""]
        limpio = t.replace("**", "").replace("*", "").replace("`", "")
        if limpio.startswith("### "):                         # subtítulo (cada consulta)
            print(f"\n>>> {limpio[4:]}")
        elif limpio.startswith("#"):                          # título de sección
            print("\n" + "=" * 110 + "\n" + limpio.lstrip("# ").upper() + "\n" + "=" * 110)
        else:
            print("\n" + textwrap.fill(limpio, width=110))

    def guardar(self) -> Path:
        p = self.out / "informe_resultados.md"
        p.write_text("\n".join(self.lineas), encoding="utf-8")
        return p


def posiciones(meta: pd.DataFrame, Xs: np.ndarray) -> pd.DataFrame:
    n = len(meta)
    Xn = ev._l2(Xs)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)                                         # la consulta no se encuentra a sí misma
    codes, uniq = pd.factorize(meta["species"].to_numpy())
    perm = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[perm])) + 1]
    S_sp = np.maximum.reduceat(S[:, perm], starts, axis=1)               # (consultas, especies): mejor imagen
    sp_lab = np.asarray(uniq)[codes[perm][starts]]
    ge_lab = np.array([ev.genero(x) for x in sp_lab])
    order = np.argsort(-S_sp, axis=1, kind="stable")
    sp_q, ge_q = meta["species"].to_numpy(), meta["genus"].to_numpy()
    cnt_sp, cnt_ge = meta["species"].value_counts(), meta["genus"].value_counts()
    pos_sp, pos_ge = np.full(n, np.nan), np.full(n, np.nan)
    for a in range(n):
        o = order[a][np.isfinite(S_sp[a, order[a]])]
        m = np.flatnonzero(sp_lab[o] == sp_q[a])
        pos_sp[a] = m[0] + 1 if len(m) else np.nan
        m = np.flatnonzero(ge_lab[o] == ge_q[a])
        pos_ge[a] = m[0] + 1 if len(m) else np.nan
    return pd.DataFrame({
        "idx": np.arange(n), "rel_path": meta["rel_path"].to_numpy(), "especie": sp_q, "genero": ge_q,
        "evaluable_genero": [cnt_ge[g] > 1 for g in ge_q], "evaluable_especie": [cnt_sp[s] > 1 for s in sp_q],
        "pos_genero": pos_ge, "pos_especie": pos_sp,
        "primer_candidato": sp_lab[order[:, 0]], "coseno_primer_candidato": S_sp[np.arange(n), order[:, 0]]})


def azar_exacto(meta: pd.DataFrame, nivel: str, k: int) -> float:
    meta = meta[meta[nivel].notna() & (meta[nivel].astype(str) != "")]
    sp = meta.drop_duplicates("species")
    cnt_sp = meta["species"].value_counts()
    n_sp = len(sp)
    sp_por_grupo = sp[nivel].value_counts() if nivel != "species" else None
    cnt_grupo = meta[nivel].value_counts()
    ps = []
    for s_q, g_q in zip(meta["species"], meta[nivel]):
        if pd.isna(g_q) or g_q == "" or cnt_grupo[g_q] < 2:
            continue                                             # no evaluable
        sola = int(cnt_sp[s_q] == 1)
        n = n_sp - sola
        m = (1 if nivel == "species" else sp_por_grupo[g_q]) - sola
        kk = min(k, n)
        ps.append(1 - (math.comb(n - m, kk) / math.comb(n, kk) if n - m >= kk else 0.0))
    return 100 * float(np.mean(ps)) if ps else float("nan")

def azar_genero(meta: pd.DataFrame, P: pd.DataFrame, k: int) -> float:
    return azar_exacto(meta, "genus", k)

def analisis_general(rep: Informe, meta: pd.DataFrame, P: pd.DataFrame):
    rep.texto("## Análisis general: exactitud Top-K por género (leave-one-out)")
    e = P[P["evaluable_genero"]]
    n = len(e)
    filas = []
    for k in KS:
        h = (e["pos_genero"] <= k).to_numpy()
        lo, hi = ev.bootstrap_ci(h.astype(float), n_boot=2000, seed=0)
        az = azar_genero(meta, P, k)
        filas.append({"K": k, "Aciertos": f"{int(h.sum())} de {n}", "Exactitud (%)": 100 * h.mean(),
                      "IC95 inf (%)": lo, "IC95 sup (%)": hi, "Azar (%)": az,
                      "Veces sobre el azar": 100 * h.mean() / az})
    t = pd.DataFrame(filas)
    # ---- resumen simple en la terminal
    print(f"\nEXACTITUD TOP-K POR GÉNERO  ({n} consultas evaluables)")
    print("-" * 52)
    for r in filas:
        print(f"  Top-{r['K']:<2}:  {coma(r['Exactitud (%)']):>5} %    ({r['Aciertos']} aciertos)")
    print("-" * 52)
    rep.tabla(t, "topk_genero", f"Exactitud Top-K por género sobre todas las imágenes de la base (leave-one-out)",
              f"Se evaluaron las {n} de {len(P)} imágenes cuyo género tiene al menos otra imagen en la base. "
              "IC95 por bootstrap (2000 remuestreos). «Azar» = exactitud esperada si las K especies candidatas "
              "se eligieran al azar.")

    kk = np.arange(5, 21)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(kk, [100 * (e["pos_genero"] <= k).mean() for k in kk], marker="o", ms=4, color="#D55E00",
            label="Sistema")
    ax.plot(kk, [azar_genero(meta, P, k) for k in kk], ls=":", color="#555555", label="Azar")
    for _, r in t.iterrows():
        ax.annotate(f"{coma(r['Exactitud (%)'])} %", (r["K"], r["Exactitud (%)"]), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xticks(list(KS))
    ax.set_xlabel("K (candidatos mostrados)")
    ax.set_ylabel("Exactitud Top-K por género (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left")
    rep.figura(fig, "curva_topk_genero", f"Exactitud Top-K por género según el número de candidatos K "
                                         f"(leave-one-out, n = {n} consultas). La línea punteada indica la exactitud "
                                         f"esperada por azar.")

    v = {int(r["K"]): r for _, r in t.iterrows()}
    texto = (
        f"**Interpretación.** La exactitud Top-K por género indica el porcentaje de consultas en las que al menos una "
        f"de las K especies candidatas pertenece al mismo género que el grano consultado. Sobre {n} consultas, el "
        f"sistema alcanzó {coma(v[5]['Exactitud (%)'])} % con 5 candidatos, {coma(v[10]['Exactitud (%)'])} % con 10, "
        f"{coma(v[15]['Exactitud (%)'])} % con 15 y {coma(v[20]['Exactitud (%)'])} % con 20. Es decir, al mostrar 20 "
        f"candidatos, en {round(v[20]['Exactitud (%)'])} de cada 100 consultas el género correcto aparece en la lista. "
        f"La exactitud aumenta con K porque se amplía la lista que revisa el especialista. En todos los casos supera "
        f"ampliamente al azar ({coma(v[5]['Azar (%)'])} % a {coma(v[20]['Azar (%)'])} %), entre "
        f"{v[20]['Veces sobre el azar']:.0f} y {v[5]['Veces sobre el azar']:.0f} veces más, por lo que los aciertos no "
        f"son casuales. Con 20 candidatos, el especialista revisa una lista corta en lugar de los "
        f"{meta['genus'].nunique()} géneros de la base.")
    rep.texto(texto)

def recorte(data_dir: Path, masks_dir: Path, rel_path: str, lado: int = 320):
    from PIL import Image
    p = data_dir / rel_path
    if not p.exists():
        return None
    im = Image.open(p).convert("RGB")
    caja = None
    mp = masks_dir / Path(rel_path).with_suffix(".png")
    if mp.exists():
        m = np.array(Image.open(mp).convert("L").resize(im.size, Image.NEAREST)) > 0
        ys, xs = np.where(m)
        if len(xs):
            caja = (ys.min(), ys.max(), xs.min(), xs.max())
    if caja is None:                                             # respaldo por color
        from scipy import ndimage
        from skimage import color
        esc = 600 / max(im.size)
        peq = np.asarray(im.resize((int(im.width * esc), int(im.height * esc))), dtype=np.float32) / 255
        gris = peq.mean(axis=2)
        campo = ndimage.binary_erosion(gris > 0.15, iterations=10)           # campo iluminado del microscopio
        a = ndimage.gaussian_filter(color.rgb2lab(peq)[..., 1], 2)
        if campo.any():
            fondo = np.median(a[campo])
            blob = campo & (a > fondo + max(6.0, 0.4 * (a[campo].max() - fondo)))
            lab, nlab = ndimage.label(blob)
            if nlab:
                tam = ndimage.sum(blob, lab, range(1, nlab + 1))
                ys, xs = np.where(lab == int(np.argmax(tam)) + 1)
                caja = tuple(int(v / esc) for v in (ys.min(), ys.max(), xs.min(), xs.max()))
    if caja is not None:
        y0, y1, x0, x1 = caja
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        half = max(y1 - y0, x1 - x0) * 0.75 + 15
        im = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    im.thumbnail((lado, lado))
    return np.asarray(im)


def ranking(meta: pd.DataFrame, Xs: np.ndarray, qi: int) -> pd.DataFrame:
    Xn = ev._l2(Xs)
    s = Xn @ Xn[qi]
    s[qi] = -np.inf
    d = pd.DataFrame({"species": meta["species"], "genus": meta["genus"], "rel_path": meta["rel_path"], "coseno": s})
    return d[np.isfinite(d["coseno"])].sort_values("coseno", ascending=False).drop_duplicates("species") \
        .reset_index(drop=True)


def figura_consulta(meta, r, qi, k, data_dir, masks_dir):
    sp_q, ge_q = meta.at[qi, "species"], meta.at[qi, "genus"]
    top = r.head(k)
    generos = [ge_q] + [g for g in dict.fromkeys(top["genus"]) if g != ge_q]
    color = {g: PALETA[i % len(PALETA)] for i, g in enumerate(generos)}
    ncol = 5
    nfil = math.ceil(len(top) / ncol)
    fig = plt.figure(figsize=(2.1 * (ncol + 1.6), 2.5 * nfil + 0.3))
    gs = fig.add_gridspec(nfil, ncol + 2, width_ratios=[1.6, 0.1] + [1] * ncol)

    def panel(ax, img, borde):
        if img is not None:
            ax.imshow(img)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=4, ec=borde))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    axq = fig.add_subplot(gs[:, 0])
    panel(axq, recorte(data_dir, masks_dir, meta.at[qi, "rel_path"], 420), color[ge_q])
    axq.set_title(f"Consulta\n{ev.nombre_limpio(sp_q)}", fontstyle="italic", fontsize=10, color=color[ge_q],
                  fontweight="bold")
    for j, row in top.iterrows():
        ax = fig.add_subplot(gs[j // ncol, 2 + j % ncol])
        panel(ax, recorte(data_dir, masks_dir, row["rel_path"]), color[row["genus"]])
        marca = " ★" if row["species"] == sp_q else ""
        ax.set_title(f"{j + 1}. {ev.nombre_limpio(row['species'])}{marca}", fontstyle="italic", fontsize=8,
                     fontweight="bold" if marca else "normal")
        ax.set_xlabel(f"coseno {coma(row['coseno'], 3)} · {coma((row['coseno'] + 1) / 2 * 100)} %", fontsize=7.5)
    return fig


def elegir(P: pd.DataFrame, especies=None, imagenes=None):
    sel = []
    for im in imagenes or []:
        nom = Path(im.replace("\\", "/")).name.lower()
        m = P[(P["rel_path"].str.lower() == im.lower().replace("\\", "/")) | (P["rel_path"].str.lower().str.split("/").str[-1] == nom)]
        sel.append((int(m.iloc[0]["idx"]), "elegida")) if len(m) else print(f"  [aviso] imagen no encontrada: {im}")
    for e in especies or []:
        m = P[P["especie"].map(lambda s: ev.nombre_limpio(s).lower()) == ev.nombre_limpio(e).lower()]
        sel.append((int(m.iloc[0]["idx"]), "elegida")) if len(m) else print(f"  [aviso] especie no encontrada: {e}")
    if especies or imagenes:
        return sel
    ev_ = P[P["evaluable_especie"] & (P["coseno_primer_candidato"] < 0.999)]       # sin duplicados exactos
    fuera = lambda c, k: (ev_[c] > k) | ev_[c].isna()
    aciertos = ev_[(ev_["pos_especie"] <= 5) & (ev_["coseno_primer_candidato"] < 0.95)]   # sin casi-duplicados
    tipico = aciertos.iloc[(aciertos["coseno_primer_candidato"] - aciertos["coseno_primer_candidato"].median())
                           .abs().argsort()] if len(aciertos) else aciertos         # el más cercano a la mediana
    grupos = [("la especie correcta aparece entre los 5 primeros candidatos", tipico),
              ("falla la especie, pero el género aparece entre los 5 primeros candidatos",
               ev_[fuera("pos_especie", 20) & (ev_["pos_genero"] <= 5)].sort_values("pos_genero")),
              ("ni la especie ni el género aparecen entre los 20 primeros candidatos",
               ev_[fuera("pos_especie", 20) & fuera("pos_genero", 20)])]
    for nombre, d in grupos:
        if len(d):
            sel.append((int(d.iloc[0]["idx"]), nombre))
        else:
            print(f"  [aviso] no hay consultas del tipo «{nombre}»: se omite ese ejemplo")
    return sel


def analisis_ejemplos(rep: Informe, meta, Xs, P, data_dir, masks_dir, k, especies=None, imagenes=None):
    rep.texto("## Análisis de ejemplos específicos (leave-one-out)")
    hay_imagenes = data_dir.is_dir()
    if not hay_imagenes:
        rep.texto(f"*(No se encontró la carpeta de imágenes {data_dir}: se generan las tablas, no las figuras.)*")
    for qi, tipo in elegir(P, especies, imagenes):
        sp, ge = meta.at[qi, "species"], meta.at[qi, "genus"]
        nombre = ev.nombre_limpio(sp)
        r = ranking(meta, Xs, qi)
        pe = np.flatnonzero(r["species"].to_numpy() == sp)
        pg = np.flatnonzero(r["genus"].to_numpy() == ge)
        pos_e = int(pe[0] + 1) if len(pe) else None
        pos_g = int(pg[0] + 1) if len(pg) else None
        rep.texto(f"### Consulta: *{nombre}* ({tipo})")
        rep.texto(f"Imagen consultada: `{meta.at[qi, 'rel_path']}`")
        if hay_imagenes:
            txt = (f"la especie correcta aparece en la posición {pos_e}" if pos_e and pos_e <= k
                   else f"la especie correcta no aparece entre los {k} candidatos")
            txt += (f" y el primer candidato de su género, en la posición {pos_g}" if pos_g and pos_g <= k
                    else f", ni ninguna especie de su género")
            rep.figura(figura_consulta(meta, r, qi, k, data_dir, masks_dir), f"ejemplo_{archivo(sp)}",
                       f"Consulta de *{nombre}* (izquierda) y sus {k} primeros candidatos; {txt}. La imagen consultada "
                       f"se excluye de la búsqueda (leave-one-out). ★ = misma especie; el color del borde indica el "
                       f"género (mismo color = mismo género). Bajo cada candidato: similitud coseno y su valor en la "
                       f"escala de la aplicación. Aumento del microscopio: [completar].")
        top = r.head(k)
        cand = pd.DataFrame({"Posición": np.arange(1, len(top) + 1),
                             "Especie candidata": top["species"].map(ev.nombre_limpio), "Género": top["genus"],
                             "Coseno": top["coseno"], "Similitud en la app (%)": (top["coseno"] + 1) / 2 * 100,
                             "Mismo género": np.where(top["genus"] == ge, "✓", ""),
                             "Misma especie": np.where(top["species"] == sp, "✓", "")})
        aciertos = " · ".join(f"Top-{kk}: {'sí' if pos_g and pos_g <= kk else 'no'}" for kk in KS)
        nota = (f"Posición del primer candidato del mismo género: {pos_g or 'no está en la base'}; de la misma especie: "
                f"{pos_e or 'no está en la base (única imagen)'}. Acierto por género → {aciertos}.")
        rep.tabla(cand, f"candidatos_{archivo(sp)}", f"Candidatos de la consulta *{nombre}*", nota)

def main():
    ap = argparse.ArgumentParser(description="Análisis general (Top-K por género) y de ejemplos específicos")
    ap.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    ap.add_argument("--out", default=str(Path("outputs") / "resultados" / "informe"))
    ap.add_argument("--solo", choices=["general", "ejemplos"], help="ejecutar solo una parte")
    ap.add_argument("--especies", nargs="*", help="especies a analizar (por defecto, 3 ejemplos automáticos)")
    ap.add_argument("--imagenes", nargs="*", help="imágenes a analizar (nombre de archivo o ruta relativa)")
    ap.add_argument("--k", type=int, default=10, help="candidatos en los ejemplos (por defecto 10)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    db = ReferenceDB.load(a.db)
    meta = ev.agregar_taxonomia(db.meta)                         # añade el género (primera palabra del nombre)
    Xs = db.Xs
    data_dir = Path(db.config.get("data_dir", ""))
    if not data_dir.is_dir():
        data_dir = ROOT / "data" / "referencia"
    masks_dir = Path(a.db).parent / "masks"
    print(f"Base: {len(meta)} imágenes, {meta['species'].nunique()} especies, {meta['genus'].nunique()} géneros")

    P = posiciones(meta, Xs)
    # control: el Top-5 por género debe coincidir con evaluate.py (pollen_eval.topk_accuracy)
    ref = ev.topk_accuracy(meta, Xs, ks=(5,), level="genus")["top_k_evaluables_%"].iloc[0]
    mio = 100 * (P.loc[P["evaluable_genero"], "pos_genero"] <= 5).mean()
    assert abs(ref - mio) < 1e-6, f"El cálculo no coincide con pollen_eval ({mio:.2f} vs {ref:.2f})"
    P.to_csv(out / "detalle_por_consulta.csv", index=False, encoding="utf-8-sig")

    rep = Informe(out)
    rep.texto("# IV. Resultados")
    if a.solo in (None, "general"):
        analisis_general(rep, meta, P)
    if a.solo in (None, "ejemplos"):
        analisis_ejemplos(rep, meta, Xs, P, data_dir, masks_dir, a.k, a.especies, a.imagenes)
    p = rep.guardar()
    print("\n" + "=" * 110)
    print(f"Listo: {rep.nt} tablas y {rep.nf} figuras guardadas en {out.resolve()}")
    print(f"Informe con leyendas (para copiar al documento): {p.resolve()}")


if __name__ == "__main__":
    main()