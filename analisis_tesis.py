
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from PIL import Image                                 # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                              # noqa: E402
from pollen_db import ReferenceDB                     # noqa: E402
from pollen_pipeline import orientaciones_crop, square_crop, load_image  # noqa: E402
from pollen_ui import GRIS, PALETA                    # noqa: E402
import analisis_resultados as ar                      # noqa: E402  

KS = (1, 5, 10, 15, 20)
NIVEL = {"genus": "Género", "species": "Especie", "family": "Familia"}
COLOR_NIVEL = {"genus": PALETA[0], "species": PALETA[1], "family": PALETA[2]}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11})


def coma(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


class Salida:
    def __init__(self, base: Path):
        self.base = base
        self.fig, self.tab = base / "figuras", base / "tablas"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.tab.mkdir(parents=True, exist_ok=True)
        self.tablas, self.lineas = {}, []

    def figura(self, fig, nombre):
        fig.savefig(self.fig / f"{nombre}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  figura:", nombre)

    def tabla(self, df, nombre):
        df.to_csv(self.tab / f"{nombre}.csv", index=False, encoding="utf-8-sig")
        self.tablas[nombre[:31]] = df
        print("  tabla: ", nombre)

    def texto(self, s=""):
        self.lineas.append(s)

    def cerrar(self):
        with pd.ExcelWriter(self.base / "analisis_tesis.xlsx") as xw:
            for n, df in self.tablas.items():
                df.to_excel(xw, sheet_name=n, index=False)
        (self.base / "resumen.md").write_text("\n".join(self.lineas), encoding="utf-8")


def vista(nombre: str) -> str:
    n = str(nombre).lower()
    if "ecuatorial" in n:
        return "Ecuatorial"
    if "polar" in n:
        return "Polar"
    return "No indicada"


def cargar(a):
    db = ReferenceDB.load(a.db)
    tax = Path(a.taxonomia) if Path(a.taxonomia).exists() else ROOT / "data" / "taxonomia_borrador.csv"
    meta = ev.agregar_taxonomia(db.meta, tax if tax.exists() else None)
    meta["vista"] = meta["file_name"].map(vista)
    data = Path(db.config.get("data_dir", ""))
    if not data.is_dir():
        data = ROOT / "data" / "referencia"
    return db, meta, data, tax if tax.exists() else None


class Ranking:
    def __init__(self, meta, Xs):
        Xn = ev._l2(Xs)
        S = Xn @ Xn.T
        np.fill_diagonal(S, -np.inf)
        sp = meta["species"].to_numpy()
        codes, uniq = pd.factorize(sp)
        self.especies = np.asarray(uniq)
        n, m = len(sp), len(uniq)
        self.S_sp = np.full((n, m), -np.inf)
        self.mejor = np.zeros((n, m), dtype=int)
        for c in range(m):
            idx = np.flatnonzero(codes == c)
            sub = S[:, idx]
            j = sub.argmax(axis=1)
            self.mejor[:, c] = idx[j]
            self.S_sp[:, c] = sub[np.arange(n), j]
        self.orden = np.argsort(-self.S_sp, axis=1, kind="stable")
        self.meta = meta

    def candidatos(self, i, k=20):
        o = [c for c in self.orden[i] if np.isfinite(self.S_sp[i, c])][:k]
        return [(self.especies[c], int(self.mejor[i, c]), float(self.S_sp[i, c])) for c in o]


def eda(meta, data, out: Salida):
    print("\n[1] Análisis exploratorio de la colección")
    sp_cnt = meta["species"].value_counts()
    fam = meta.dropna(subset=["family"])
    t1 = pd.DataFrame([
        ("Imágenes", len(meta)), ("Especies", meta["species"].nunique()),
        ("Géneros", meta["genus"].nunique()), ("Familias", meta["family"].nunique()),
        ("Imágenes por especie (media)", round(sp_cnt.mean(), 2)), ("Imágenes por especie (máximo)", int(sp_cnt.max())),
        ("Especies con 1 imagen", int((sp_cnt == 1).sum())), ("Especies con 2 imágenes", int((sp_cnt == 2).sum())),
        ("Especies con 3 o más imágenes", int((sp_cnt >= 3).sum())),
        ("Imágenes sin género (códigos de muestra)", int(meta["genus"].isna().sum())),
        ("Imágenes vista polar", int((meta["vista"] == "Polar").sum())),
        ("Imágenes vista ecuatorial", int((meta["vista"] == "Ecuatorial").sum())),
        ("Imágenes sin vista indicada", int((meta["vista"] == "No indicada").sum()))], columns=["Medida", "Valor"])
    out.tabla(t1, "T01_coleccion")

    tf = (fam.groupby("family").agg(imagenes=("rel_path", "size"), especies=("species", "nunique"),
                                    generos=("genus", "nunique"))
          .sort_values(["imagenes", "especies"], ascending=False).reset_index())
    tf["%_imagenes"] = (tf["imagenes"] / len(meta) * 100).round(1)
    out.tabla(tf.rename(columns={"family": "familia"}), "T02_familias")
    tg = (meta.dropna(subset=["genus"]).groupby(["genus", "family"], dropna=False)
          .agg(imagenes=("rel_path", "size"), especies=("species", "nunique"))
          .sort_values("imagenes", ascending=False).reset_index())
    out.tabla(tg.rename(columns={"genus": "genero", "family": "familia"}), "T03_generos")

    # F01 familias más representadas
    top = tf.head(15).iloc[::-1]
    if top.empty:
        print("  (sin familias: se omite F01; agregue data\\taxonomia.csv)")
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.barh(top["family"], top["imagenes"], color=PALETA[0])
        for y, (im, es, ge) in enumerate(zip(top["imagenes"], top["especies"], top["generos"])):
            ax.text(im + 1, y, f"{im} img · {es} esp. · {ge} gén.", va="center", fontsize=8, color="#333")
        ax.set_xlabel("Número de imágenes")
        ax.set_title("Familias más representadas en la colección de referencia")
        ax.set_xlim(0, top["imagenes"].max() * 1.45)
        out.figura(fig, "F01_familias_mas_representadas")

    # F02 imágenes por especie + vistas
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    vc = sp_cnt.value_counts().sort_index()
    etiquetas = [str(k) for k in vc.index]
    a1.bar(etiquetas, vc.values, color=PALETA[1])
    for x, v in zip(etiquetas, vc.values):
        a1.text(x, v + 3, str(v), ha="center", fontsize=8)
    a1.set_xlabel("Imágenes por especie")
    a1.set_ylabel("Número de especies")
    a1.set_title("Imágenes disponibles por especie")
    vv = meta["vista"].value_counts().reindex(["Polar", "Ecuatorial", "No indicada"]).fillna(0)
    a2.bar(vv.index, vv.values, color=[PALETA[0], PALETA[2], GRIS])
    for x, v in zip(vv.index, vv.values):
        a2.text(x, v + 3, str(int(v)), ha="center", fontsize=8)
    a2.set_ylabel("Número de imágenes")
    a2.set_title("Vista del grano")
    fig.tight_layout()
    out.figura(fig, "F02_imagenes_por_especie_y_vista")

    # resolución de las imágenes (lee solo el encabezado)
    tam = []
    for rp in meta["rel_path"]:
        p = data / rp
        if p.exists():
            try:
                with Image.open(p) as im:
                    tam.append(im.size)
            except Exception:
                pass
    if tam:
        w, h = np.array(tam).T
        t = pd.DataFrame({"medida": ["ancho (px)", "alto (px)"], "min": [w.min(), h.min()], "mediana": [np.median(w), np.median(h)],
                          "max": [w.max(), h.max()]})
        out.tabla(t, "T04_resolucion_imagenes")
    out.texto("## Colección")
    out.texto(f"- {len(meta)} imágenes, {meta['species'].nunique()} especies, {meta['genus'].nunique()} géneros, "
              f"{meta['family'].nunique()} familias.")
    out.texto(f"- Especies con 1 imagen: {(sp_cnt == 1).sum()}; con 2: {(sp_cnt == 2).sum()}; con 3 o más: {(sp_cnt >= 3).sum()}.")
    if len(tf):
        out.texto(f"- Familias más representadas: " + ", ".join(f"{f} ({n} img)" for f, n in zip(tf['family'].head(5), tf['imagenes'].head(5))))


def azar(meta, Xs, nivel, ks):
    """Exactitud esperada por azar: probabilidad hipergeométrica exacta (analisis_resultados.azar_exacto)."""
    return np.array([ar.azar_exacto(meta, nivel, k) for k in ks])


def topk(meta, Xs, niveles, a, out: Salida):
    print("\n[2] Exactitud Top-k")
    kk = tuple(range(1, 21))
    filas, curvas = [], {}
    for nv in niveles:
        t = ev.topk_accuracy(meta, Xs, ks=kk, level=nv).set_index("K")
        az = azar(meta, Xs, nv, kk)
        H = ev.topk_hits_all(meta, Xs, KS, level=nv)
        curvas[nv] = (t["top_k_evaluables_%"].to_numpy(), az)
        for k in KS:
            filas.append({"nivel": NIVEL[nv], "K": k, "exactitud_evaluables_%": t.at[k, "top_k_evaluables_%"],
                          "IC95_inf_%": ev.bootstrap_ci(H[k], n_boot=2000)[0], "IC95_sup_%": ev.bootstrap_ci(H[k], n_boot=2000)[1],
                          "exactitud_todas_%": t.at[k, "top_k_todas_%"], "azar_%": az[k - 1],
                          "veces_sobre_azar": t.at[k, "top_k_evaluables_%"] / az[k - 1] if az[k - 1] else np.nan,
                          "consultas_evaluables": int(t.at[k, "n_evaluables"]), "consultas": int(t.at[k, "n_consultas"])})
    t5 = pd.DataFrame(filas)
    out.tabla(t5.round(2), "T05_topk_leave_one_out")

    gal, blind = ev.split_ciego(meta, 0.2, a.semilla)
    tb = pd.concat([ev.topk_accuracy(meta, Xs, ks=KS, query_idx=blind, gallery_idx=gal, level=nv) for nv in niveles])
    tb["nivel"] = tb["nivel"].map(NIVEL)
    out.tabla(tb.round(2), "T06_topk_prueba_ciega")

    pr, _ = ev.particiones_aleatorias(meta, Xs, a.particiones, min(a.n_galeria, len(meta) - 1), KS, a.semilla)
    filas = []
    for nv, col in (("Género", "genero"), ("Especie", "especie")):
        for k in KS:
            c = f"{col}_top{k}_%"
            filas.append({"nivel": nv, "K": k, "media_%": pr[c].mean(), "DE": pr[c].std(ddof=1), "min_%": pr[c].min(),
                          "max_%": pr[c].max()})
    out.tabla(pd.DataFrame(filas).round(2), f"T07_topk_particiones_{a.particiones}x{a.n_galeria}")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for nv in niveles:
        y, az = curvas[nv]
        ax.plot(kk, y, marker="o", ms=3.5, lw=2.2, color=COLOR_NIVEL[nv], label=NIVEL[nv])
        ax.plot(kk, az, ls=":", lw=1.4, color=COLOR_NIVEL[nv], label=f"{NIVEL[nv]} (azar)")
        for k in (5, 10, 15, 20):
            ax.annotate(f"{coma(y[k - 1])} %", (k, y[k - 1]), textcoords="offset points", xytext=(0, 7), ha="center",
                        fontsize=7.5, color=COLOR_NIVEL[nv])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 100)
    ax.set_xlabel("K (número de candidatos)")
    ax.set_ylabel("% de consultas con acierto en el Top-K")
    ax.set_title("Exactitud Top-k (leave-one-out) frente al azar")
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    out.figura(fig, "F03_exactitud_topk")

    out.texto("\n## Exactitud Top-k (leave-one-out, consultas evaluables)")
    for nv in niveles:
        y, az = curvas[nv]
        out.texto(f"- {NIVEL[nv]}: " + "; ".join(f"Top-{k} {coma(y[k - 1])} % (azar {coma(az[k - 1])} %)" for k in KS))


def ranking_calidad(meta, Xs, niveles, out: Salida):
    print("\n[3] Calidad del ranking (mAP@K, P@NR)")
    rr = pd.concat([ev.retrieval_metrics(meta, Xs, ks=(5, 10, 15, 20), level=nv)[0] for nv in niveles])
    rr["nivel"] = rr["nivel"].map(NIVEL)
    out.tabla(rr.round(2), "T08_calidad_ranking")


def por_grupo(meta, R: Ranking, out: Salida):
    print("\n[4] Análisis por grupo y confusiones")
    pos_g, top1_g = [], []
    gen = meta["genus"].to_numpy()
    cnt_g = meta["genus"].value_counts()
    for i in range(len(meta)):
        g = gen[i]
        cand = R.candidatos(i, 20)
        gens = [ev.genero(s) for s, _, _ in cand]
        evaluable = isinstance(g, str) and cnt_g.get(g, 0) >= 2
        p = next((j + 1 for j, x in enumerate(gens) if x == g), None) if evaluable else None
        pos_g.append(p)
        top1_g.append(gens[0] if gens else None)
    d = meta.assign(pos_genero=pos_g, genero_top1=top1_g,
                    evaluable=[isinstance(g, str) and cnt_g.get(g, 0) >= 2 for g in gen])
    d = d[d["evaluable"]]
    d["acierto_top5"] = d["pos_genero"].le(5)
    d["acierto_top20"] = d["pos_genero"].le(20)

    fam = (d.groupby("family").agg(consultas=("rel_path", "size"), top5_pct=("acierto_top5", "mean"),
                                   top20_pct=("acierto_top20", "mean")).reset_index())
    fam[["top5_pct", "top20_pct"]] *= 100
    fam = fam[fam["consultas"] >= 10].sort_values("top20_pct", ascending=False) if len(fam) else fam
    out.tabla(fam.round(1).rename(columns={"family": "familia", "top5_pct": "genero_top5_%", "top20_pct": "genero_top20_%"}),
              "T09a_genero_por_familia")
    if len(fam):
        f = fam.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(f) + 1.4))
        ax.barh(f["family"], f["top20_pct"], color=PALETA[0], label="Top-20")
        ax.barh(f["family"], f["top5_pct"], color=PALETA[5], label="Top-5")
        for y, (v, n) in enumerate(zip(f["top20_pct"], f["consultas"])):
            ax.text(v + 1, y, f"{coma(v)} % (n = {n})", va="center", fontsize=8)
        ax.set_xlim(0, 115)
        ax.set_xlabel("% de consultas con el género correcto")
        ax.set_title("Exactitud por género según la familia (familias con 10 o más consultas)")
        ax.legend(frameon=False, loc="lower right")
        out.figura(fig, "F04_exactitud_por_familia")

    vis = (d.groupby("vista").agg(consultas=("rel_path", "size"), top5=("acierto_top5", "mean"),
                                  top20=("acierto_top20", "mean")).reset_index())
    vis[["top5", "top20"]] *= 100
    d["imgs_genero"] = pd.cut(d["genus"].map(cnt_g), [1, 2, 5, 10, 1000], labels=["2", "3-5", "6-10", "más de 10"])
    ng = (d.groupby("imgs_genero", observed=True).agg(consultas=("rel_path", "size"), top5=("acierto_top5", "mean"),
                                                      top20=("acierto_top20", "mean")).reset_index())
    ng[["top5", "top20"]] *= 100
    out.tabla(vis.round(1).rename(columns={"top5": "genero_top5_%", "top20": "genero_top20_%"}), "T09b_genero_por_vista")
    out.tabla(ng.round(1).rename(columns={"imgs_genero": "imagenes_del_genero", "top5": "genero_top5_%",
                                          "top20": "genero_top20_%"}), "T09c_genero_por_tamano")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, df, col, tit in ((a1, vis, "vista", "Según la vista de la consulta"),
                             (a2, ng, "imgs_genero", "Según las imágenes del género en la colección")):
        x = np.arange(len(df))
        ax.bar(x - 0.2, df["top5"], 0.4, color=PALETA[5], label="Top-5")
        ax.bar(x + 0.2, df["top20"], 0.4, color=PALETA[0], label="Top-20")
        ax.set_xticks(x, [f"{v}\n(n = {n})" for v, n in zip(df[col], df["consultas"])], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(tit, fontsize=10)
        ax.set_ylabel("% género correcto")
    a1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.figura(fig, "F05_exactitud_por_vista_y_tamano")

    err = d[d["pos_genero"].ne(1) & d["genero_top1"].notna()]
    conf = (err.groupby(["genus", "genero_top1"]).size().reset_index(name="veces")
            .sort_values("veces", ascending=False).head(20))
    out.tabla(conf.rename(columns={"genus": "genero_real", "genero_top1": "genero_en_primer_lugar"}),
              "T10_confusiones_frecuentes")
    out.texto("\n## Por grupo")
    if len(fam):
        out.texto("- Mejor familia (Top-20 género): " + f"{fam.iloc[0]['family']} {coma(fam.iloc[0]['top20_pct'])} %; "
                  f"peor: {fam.iloc[-1]['family']} {coma(fam.iloc[-1]['top20_pct'])} %.")
    for _, r in ng.iterrows():
        out.texto(f"- Géneros con {r['imgs_genero']} imágenes: Top-20 {coma(r['top20'])} % (n = {r['consultas']}).")
    return d

def espacio(meta, Xs, out: Salida, tsne=True):
    print("\n[5] Espacio de características (euclidiano)")
    Xn = ev._l2(Xs)
    S = Xn @ Xn.T
    iu = np.triu_indices(len(meta), 1)
    sp, ge = meta["species"].to_numpy(), meta["genus"].to_numpy()
    mismo_sp = sp[iu[0]] == sp[iu[1]]
    mismo_ge = (ge[iu[0]] == ge[iu[1]]) & ~mismo_sp & pd.notna(ge[iu[0]])
    otro = ~mismo_sp & ~mismo_ge
    grupos = [("Misma especie", S[iu][mismo_sp], PALETA[1]), ("Mismo género, otra especie", S[iu][mismo_ge], PALETA[0]),
              ("Otro género", S[iu][otro], GRIS)]
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(-0.2, 1, 31)
    for nombre, v, c in grupos:
        if len(v):
            n_txt = f"{len(v):,}".replace(",", ".")
            ax.hist(v, bins=bins, density=True, alpha=0.5, color=c, histtype="stepfilled", ec=c, lw=1.2,
                    label=f"{nombre} (media {coma(v.mean(), 3)}; n = {n_txt} pares)")
    ax.set_xlabel("Similitud coseno entre pares de imágenes")
    ax.set_ylabel("Densidad")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: coma(x, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: coma(x, 1)))
    sec = ax.secondary_xaxis("top", functions=(lambda c: np.sqrt(np.clip(2 - 2 * c, 0, None)),
                                                lambda d: 1 - d ** 2 / 2))
    sec.set_xticks([1.4, 1.2, 1.0, 0.8, 0.6, 0.4])
    sec.xaxis.set_major_formatter(FuncFormatter(lambda x, _: coma(x, 1)))
    sec.set_xlabel("Distancia euclidiana equivalente (vectores de norma 1): d² = 2 − 2·cos")
    ax.set_title("Similitud entre imágenes en el espacio de características", pad=34)
    ax.legend(frameon=False, fontsize=8)
    out.figura(fig, "F06_similitud_por_relacion_taxonomica")
    out.texto("\n## Espacio euclidiano")
    for nombre, v, _ in grupos:
        if len(v):
            out.texto(f"- {nombre}: coseno medio {coma(v.mean(), 3)} (distancia euclidiana media "
                      f"{coma(np.sqrt(np.clip(2 - 2 * v, 0, None)).mean(), 3)}).")

    if tsne:
        from sklearn.manifold import TSNE
        P = TSNE(n_components=2, init="pca", perplexity=min(30, max(5, (len(meta) - 1) // 3)), random_state=42).fit_transform(Xn)
        top_f = meta["family"].value_counts().head(8).index.tolist()
        fig, ax = plt.subplots(figsize=(7.5, 6))
        resto = ~meta["family"].isin(top_f).to_numpy()
        ax.scatter(P[resto, 0], P[resto, 1], s=9, color=GRIS, alpha=0.6, label="Otras familias", lw=0)
        for i, f in enumerate(top_f):
            m = (meta["family"] == f).to_numpy()
            ax.scatter(P[m, 0], P[m, 1], s=16, color=PALETA[i], label=f, lw=0, alpha=0.9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Organización global de la colección (t-SNE; no conserva distancias)")
        ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        out.figura(fig, "F07_mapa_tsne_familias")

def ejemplos(meta, Xs, data, masks: Path, pedidos, out: Salida, k=10):
    """Consultas específicas, como en la app. Figura y selección automática del script del compañero
    (analisis_resultados.py): un acierto típico, un caso que acierta solo el género y un fallo."""
    print("\n[6] Ejemplos específicos")
    P = ar.posiciones(meta, Xs)
    elegidos = ar.elegir(P, imagenes=pedidos or None)
    filas = []
    for n, (qi, tipo) in enumerate(elegidos, start=1):
        sp_q, g_q = meta.at[qi, "species"], meta.at[qi, "genus"]
        r = ar.ranking(meta, Xs, qi)
        out.figura(ar.figura_consulta(meta, r, qi, k, data, masks), f"F08_ejemplo_{n}")
        pe = np.flatnonzero(r["species"].to_numpy() == sp_q)
        pg = np.flatnonzero(r["genus"].to_numpy() == g_q)
        for j, row in r.head(k).iterrows():
            filas.append({"ejemplo": n, "tipo": tipo, "muestra": meta.at[qi, "rel_path"],
                          "especie_muestra": ev.nombre_limpio(sp_q), "genero_muestra": g_q, "posicion": j + 1,
                          "candidato": ev.nombre_limpio(row["species"]), "genero_candidato": row["genus"],
                          "coseno": round(float(row["coseno"]), 3),
                          "similitud_%": round((row["coseno"] + 1) / 2 * 100, 1),
                          "misma_especie": row["species"] == sp_q, "mismo_genero": row["genus"] == g_q,
                          "pos_primer_mismo_genero": int(pg[0] + 1) if len(pg) else None,
                          "pos_misma_especie": int(pe[0] + 1) if len(pe) else None})
        out.texto(f"- Ejemplo {n} ({tipo}): *{ev.nombre_limpio(sp_q)}*, género en la posición "
                  f"{int(pg[0] + 1) if len(pg) else '—'}, especie en la posición {int(pe[0] + 1) if len(pe) else '—'}")
    if filas:
        out.tabla(pd.DataFrame(filas), "T11_ejemplos_top10")
    return [i for i, _ in elegidos]

def segmentacion(idx, meta, db, data, masks: Path, out: Salida):
    print("\n[7] Ejemplos de segmentación y recorte")
    cfg = db.crop_config
    filas = []
    for i in idx:
        p, m = data / meta.at[i, "rel_path"], masks / Path(meta.at[i, "rel_path"]).with_suffix(".png")
        if p.exists() and m.exists():
            filas.append((i, p, m))
    if not filas:
        print("  (sin máscaras en outputs\\masks: se omite)")
        return
    fig, axs = plt.subplots(len(filas), 4, figsize=(11, 2.9 * len(filas)), squeeze=False)
    for r, (i, p, m) in enumerate(filas):
        rgb = load_image(p)
        mask = np.array(Image.open(m)) > 0
        if mask.shape != rgb.shape[:2]:
            mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(rgb.shape[1::-1])) > 0
        crop = square_crop(rgb, mask, cfg)
        ov = rgb.copy()
        ov[mask] = ov[mask] * 0.45 + np.array([0.0, 0.45, 0.70]) * 0.55
        ors = orientaciones_crop(crop, 4)
        mosaic = np.vstack([np.hstack(ors[:2]), np.hstack(ors[2:])])
        for ax, img, t in zip(axs[r], [rgb, ov, crop, mosaic],
                              ["a) Imagen original", "b) Máscara (SAM)", f"c) Recorte {crop.shape[0]} × {crop.shape[1]} px"
                               + (" con fondo" if not cfg.apply_mask else " sin fondo"), "d) 4 orientaciones promediadas"]):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(t, fontsize=8.5)
            ax.axis("off")
        axs[r][0].set_ylabel(meta.at[i, "species"], fontsize=8, style="italic")
        axs[r][0].text(-0.05, 0.5, meta.at[i, "species"], transform=axs[r][0].transAxes, rotation=90, va="center",
                       ha="right", fontsize=8, style="italic")
    fig.suptitle("Preprocesamiento: segmentación, recorte y orientaciones", fontweight="bold", y=1.0)
    fig.tight_layout()
    out.figura(fig, "F09_segmentacion_y_recorte")

def funcionamiento(res: Path, out: Salida):
    print("\n[8] Funcionamiento (tiempo, completion rate, CV)")
    import json
    p = res / "completion_tiempo.json"
    if p.exists():
        c = json.loads(p.read_text(encoding="utf-8"))
        nombres = {"t_validacion": "Validación de la imagen", "t_segmentacion": "Segmentación (SAM)",
                   "t_embedding": "Descripción visual (DINOv2)", "t_ranking": "Búsqueda y ranking"}
        et = c["tiempo_medio_por_etapa_s"]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
        y = [nombres.get(k, k) for k in et][::-1]
        v = list(et.values())[::-1]
        a1.barh(y, v, color=PALETA[2])
        for j, x in enumerate(v):
            a1.text(x + 0.05, j, f"{coma(x, 2)} s ({coma(x / c['tiempo_medio_s'] * 100, 0)} %)", va="center", fontsize=8)
        a1.set_xlim(0, max(v) * 1.45)
        a1.set_xlabel("Segundos (media)")
        a1.set_title(f"Tiempo por etapa (total {coma(c['tiempo_medio_s'], 2)} s)")
        reg = res / "registro_ejecucion.csv"
        if reg.exists():
            t = pd.read_csv(reg, encoding="utf-8-sig")["tiempo_s"].dropna()
            a2.hist(t, bins=20, color=PALETA[0])
            a2.axvline(5, color="#B2182B", ls="--", lw=1.5)
            a2.text(5, a2.get_ylim()[1] * 0.92, " meta 5 s", color="#B2182B", fontsize=8)
            a2.set_xlabel("Tiempo por consulta (s)")
            a2.set_ylabel("Consultas")
            a2.set_title(f"Distribución ({len(t)} consultas)")
        fig.tight_layout()
        out.figura(fig, "F10_tiempo_de_inferencia")
        out.texto("\n## Funcionamiento")
        out.texto(f"- Completion rate {coma(c['completion_rate_%'], 2)} % ({c['completadas']}/{c['consultas']}); "
                  f"tiempo {coma(c['tiempo_medio_s'], 2)} ± {coma(c['tiempo_de_s'], 2)} s.")
    cv, cvv = res / "cv_ranking.csv", res / "cv_ranking_variantes.csv"
    if cv.exists():
        d = pd.read_csv(cv, encoding="utf-8-sig")
        fig, axs = plt.subplots(1, 2 if cvv.exists() else 1, figsize=(10, 3.6), squeeze=False)
        axs[0][0].hist(d["CV_%"].dropna(), bins=12, color=PALETA[3])
        axs[0][0].set_xlabel("Coeficiente de variación de la posición (%)")
        axs[0][0].set_ylabel("Imágenes")
        axs[0][0].set_title(f"CV del ranking (media {coma(d['CV_%'].mean())} %, n = {len(d)})")
        if cvv.exists():
            v = pd.read_csv(cvv, encoding="utf-8-sig").dropna(subset=["rango"])
            orden = ["original", "rot90", "rot180", "rot270", "reflejo_h", "brillo-10", "brillo+10", "contraste-10", "contraste+10"]
            g = v.groupby("variante")["rango"].median().reindex([o for o in orden if o in set(v["variante"])])
            axs[0][1].bar(g.index, g.values, color=PALETA[3])
            axs[0][1].set_ylabel("Posición mediana de la especie")
            axs[0][1].set_title("Posición según la modificación")
            axs[0][1].tick_params(axis="x", rotation=45, labelsize=8)
        fig.tight_layout()
        out.figura(fig, "F11_coeficiente_de_variacion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path("outputs") / "referencia.db"))
    ap.add_argument("--taxonomia", default=str(Path("data") / "taxonomia.csv"))
    ap.add_argument("--masks", default=str(Path("outputs") / "masks"))
    ap.add_argument("--resultados", default=str(Path("outputs") / "resultados"))
    ap.add_argument("--out", default=str(Path("outputs") / "analisis"))
    ap.add_argument("--ejemplos", nargs="*", default=[], help="imágenes a mostrar (nombre de archivo o ruta relativa); por defecto, 3 automáticas")
    ap.add_argument("--particiones", type=int, default=10)
    ap.add_argument("--n-galeria", type=int, default=400)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--sin-tsne", action="store_true")
    a = ap.parse_args()

    db, meta, data, tax = cargar(a)
    out = Salida(Path(a.out))
    niveles = ["genus", "species"] + (["family"] if meta["family"].notna().any() else [])
    print(f"Colección: {len(meta)} imágenes | familias desde: {tax if tax else '(sin tabla de familias)'}")
    out.texto(f"# Resumen del análisis ({db.config.get('dino', '?')}, orientaciones = {db.crop_config.orientaciones})")
    if tax and "borrador" in tax.name:
        out.texto("> Familias tomadas de taxonomia_borrador.csv: pendiente de validación por el especialista.")
    eda(meta, data, out)
    topk(meta, db.Xs, niveles, a, out)
    ranking_calidad(meta, db.Xs, niveles, out)
    R = Ranking(meta, db.Xs)
    d = por_grupo(meta, R, out)
    espacio(meta, db.Xs, out, tsne=not a.sin_tsne)
    out.texto("\n## Ejemplos específicos")
    idx = ejemplos(meta, db.Xs, data, Path(a.masks), a.ejemplos, out)
    segmentacion(idx, meta, db, data, Path(a.masks), out)
    funcionamiento(Path(a.resultados), out)
    out.cerrar()
    print(f"\nListo: {Path(a.out).resolve()}  (figuras, tablas, analisis_tesis.xlsx y resumen.md)")


if __name__ == "__main__":
    main()