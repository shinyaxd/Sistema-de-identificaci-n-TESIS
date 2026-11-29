"""Playground del espacio de granos de polen (versión de distancias reales), integrado en la app.

Dentro de la app es la sección «Explorar la colección»: lenguaje sencillo y opciones técnicas ocultas
tras el interruptor «Mostrar detalles técnicos». También puede abrirse solo, con todo visible:
    streamlit run playground.py --server.address 127.0.0.1

Configuración fija (diseño original del playground):
  - Espacio: el del sistema -> (x - mean) / scale  ->  L2   (igual que la búsqueda de la app)
  - Distancias: euclidianas en el espacio completo (384 dim con dinov2-small); con vectores de norma 1,
    distancia² = 2 − 2·coseno, así que ordenan igual que la similitud de la app
  - Vista local: distancia al centro = distancia REAL (el ranking se respeta exactamente)
  - Mapa centrado: todas las imágenes, radio = distancia real a la muestra
  - t-SNE 2D opcional (solo organización global; deforma distancias)

Cambios al integrarlo (DECISIONES.md, D19): mismo género = mismo color que en la app; la relación con la
muestra (misma especie / mismo género / otro género) se indica con texto y símbolo; una sola imagen por
candidato (el recorte solo en modo técnico); términos sin referencias a los modelos.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import playground_core as core                                   # noqa: E402
from pollen_pipeline import load_image, square_crop              # noqa: E402
from pollen_ui import GRIS, PALETA, colores_genero, leyenda_generos, tarjeta_html  # noqa: E402

OUTPUTS = ROOT / "outputs"
MASKS = OUTPUTS / "masks"
ESPACIO = "sistema"
METODO, DIM = "t-SNE", 2
SIMBOLO = {"especie": "star", "genero": "diamond", "otro": "circle"}
RELACION = {"especie": "✅ misma especie", "genero": "🟡 mismo género", "otro": "otro género"}


# ------------------------------------------------------------------ utilidades
def _plot(fig, **kw):
    try:
        return st.plotly_chart(fig, width="stretch", **kw)
    except TypeError:
        return st.plotly_chart(fig, use_container_width=True, **kw)


def _img(img, ancho=None, **kw):
    if ancho:
        return st.image(img, width=ancho, **kw)
    try:
        return st.image(img, width="stretch", **kw)
    except TypeError:
        return st.image(img, use_container_width=True, **kw)


def pct(cos):
    return (np.asarray(cos, dtype=float) + 1) / 2 * 100


# ------------------------------------------------------------------ carga (cacheada)
@st.cache_resource(show_spinner="Cargando la colección...")
def bases():
    return core.listar_bases(OUTPUTS)


@st.cache_data(show_spinner="Calculando el mapa global (solo la primera vez)...")
def mapa_global(nombre_db):
    P, _ = core.proyectar(core.matriz(bases()[nombre_db], ESPACIO), METODO, DIM)
    return P


@st.cache_data(show_spinner="Evaluando leave-one-out...")
def evaluacion(nombre_db):
    db = bases()[nombre_db]
    return core.leave_one_out(core.matriz(db, ESPACIO), db.meta["species"].to_numpy())


@st.cache_data(show_spinner=False)
def _abrir(ruta):
    im = Image.open(ruta).convert("RGB")
    im.thumbnail((400, 400))
    return im


# ------------------------------------------------------------------ interfaz
def explorador(embebido: bool = False):
    BASES = bases()
    if not BASES:
        st.error("No se encontró la colección de referencia." if embebido else
                 f"No encontré bases válidas en {OUTPUTS}. Ejecuta primero build_reference_db.py.")
        st.stop()

    panel = st.expander("⚙️ Opciones del explorador", expanded=False) if embebido else st.sidebar
    with panel:
        if not embebido:
            st.header("Opciones del explorador")
        tecnico = (not embebido) or st.toggle("Mostrar detalles técnicos", value=False)
        k = st.slider("Número de candidatos", 1, 20, 20)
        color_por = st.selectbox("Color del mapa", ["Géneros de los candidatos", "Todos los géneros", "Familia"])
        if tecnico:
            st.header("Embedding")
            nombres = list(BASES)
            nombre_db = st.selectbox("Base de referencia", nombres,
                                     index=nombres.index("referencia.db") if "referencia.db" in nombres else 0)
            info = core.describir(BASES[nombre_db])
            st.caption(f"{info['modelo']} · pooling {info['pooling']} · {info['dimensiones']} dim · "
                       f"{info['imagenes']} imágenes · {info['especies']} especies")
            st.caption("Espacio: el del sistema (estandarizado + L2). Distancias reales en "
                       f"{info['dimensiones']} dimensiones.")
            por_especie = st.checkbox("Un candidato por especie (como la app)", value=True)
            ver_recorte = st.checkbox("Mostrar el recorte que ve el modelo", value=False,
                                      help="Recalcula el recorte con la máscara de outputs/masks (más lento).")
        else:
            nombre_db = "referencia.db" if "referencia.db" in BASES else list(BASES)[0]
            por_especie, ver_recorte = True, False

    db = BASES[nombre_db]
    meta = db.meta.copy()
    species = meta["species"].to_numpy()
    meta["genero"] = [core.genero(s) for s in species]
    meta["familia"] = meta["family"].fillna("sin familia")
    X = core.matriz(db, ESPACIO)

    data_dir = Path(db.config.get("data_dir", ""))
    if not data_dir.is_dir():
        data_dir = ROOT / "data" / "referencia"
    if not (data_dir / meta.at[0, "rel_path"]).exists():
        st.warning(f"No encuentro las imágenes. Deben estar en: {ROOT / 'data' / 'referencia'} "
                   "(una subcarpeta por especie).")

    def imagen(rel_path):
        p = data_dir / rel_path
        return _abrir(str(p)) if p.exists() else None

    @st.cache_data(show_spinner=False)
    def imagen_recorte(rel_path, nombre, carpeta):
        p, m = Path(carpeta) / rel_path, MASKS / Path(rel_path).with_suffix(".png")
        if not (p.exists() and m.exists()):
            return None
        return square_crop(load_image(p), np.array(Image.open(m)) > 0, BASES[nombre].crop_config)

    def mostrar(rel_path, ancho=None):
        img = imagen(rel_path)
        if img is None:
            st.caption("(imagen no encontrada)")
            return
        _img(img, ancho)
        if ver_recorte:
            c = imagen_recorte(rel_path, nombre_db, str(data_dir))
            if c is not None:
                _img(c, ancho, caption="entrada del modelo")

    def relacion(j, sel):
        if species[j] == species[sel]:
            return "especie"
        if meta.at[j, "genero"] == meta.at[sel, "genero"]:
            return "genero"
        return "otro"

    # ---------------------------------------------------------------- encabezado
    if embebido:
        st.caption("Elija una imagen de la colección como muestra: el sistema la ubica en el centro y muestra qué "
                   "imágenes se le parecen más. Más cerca del centro = más parecida.")
    else:
        st.title("Playground del espacio de embeddings")

    if tecnico:
        tab_esp, tab_diag, tab_var = st.tabs(["Espacio", "Diagnóstico", "Comparar variantes"])
    else:
        tab_esp, tab_diag, tab_var = st.container(), None, None

    # ---------------------------------------------------------------- ESPACIO
    with tab_esp:
        col_fil, col_sel = st.columns(2)
        with col_fil:
            filtro = st.multiselect("Mostrar solo estos géneros en el mapa (vacío = todos)",
                                    sorted(meta["genero"].unique()), placeholder="Todos los géneros")
        visibles = meta["genero"].isin(filtro).to_numpy() if filtro else np.ones(len(meta), bool)
        with col_sel:
            opciones = list(np.where(visibles)[0])
            actual = st.session_state.get("pg_sel", opciones[0])
            if actual not in opciones:
                actual = opciones[0]
            sel = st.selectbox("Muestra", opciones, index=opciones.index(actual),
                               format_func=lambda i: f"{species[i]} · {meta.at[i, 'file_name']}")
            st.session_state["pg_sel"] = sel

        idx, dist, cos = core.vecinos(X, sel, k, species, por_especie)
        rel = [relacion(j, sel) for j in idx]
        # mismo género = mismo color (el de la muestra primero, luego los candidatos: igual que en la app)
        col_gen = colores_genero([species[sel]] + list(species[idx]))
        colores = [col_gen.get(meta.at[j, "genero"], GRIS) for j in idx]

        col_graf, col_img = st.columns([3, 2])

        # ---------- 1) Vista local con distancia REAL
        with col_graf:
            st.subheader("1. Las más parecidas a la muestra" if not tecnico else "1. Vista local · distancia real")
            if tecnico:
                st.caption(f"La consulta (Q) está en el centro. La distancia de cada vecino al centro es su "
                           f"distancia euclidiana real en {X.shape[1]} dimensiones, así que el orden del ranking "
                           "se respeta exactamente. El ángulo es solo una dirección aproximada.")
            else:
                st.caption("La muestra está en el centro. Cuanto más cerca del centro, más se parece; el orden de los "
                           "números es el orden de los candidatos. La dirección no tiene significado.")
            ang = core.angulos_locales(X, sel, idx)
            radial = go.Figure()
            for d, a in zip(dist, ang):
                radial.add_trace(go.Scatterpolar(r=[0, d], theta=[a, a], mode="lines",
                                                 line=dict(color="gray", width=1, dash="dot"),
                                                 showlegend=False, hoverinfo="skip"))
            hover = [f"{r + 1}. <i>{species[j]}</i><br>" +
                     (f"d = {d:.3f} · cos = {c:.3f}" if tecnico else f"similitud visual {pct(c):.1f} %") +
                     f"<br>{RELACION[t]}" for r, (j, d, c, t) in enumerate(zip(idx, dist, cos, rel))]
            radial.add_trace(go.Scatterpolar(
                r=dist, theta=ang, mode="markers+text", text=[str(r + 1) for r in range(len(idx))],
                textposition="top center", hovertext=hover, hoverinfo="text", showlegend=False,
                marker=dict(size=15, color=colores, symbol=[SIMBOLO[t] for t in rel], line=dict(color="black", width=1))))
            radial.add_trace(go.Scatterpolar(r=[0], theta=[0], mode="markers+text", text=["Q" if tecnico else "Muestra"],
                                             textposition="top center", marker=dict(size=16, color="black"),
                                             hovertext=[species[sel]], hoverinfo="text", showlegend=False))
            radial.update_layout(height=480, margin=dict(t=30, b=30),
                                 polar=dict(radialaxis=dict(range=[0, float(dist.max()) * 1.1] if len(dist) else [0, 2],
                                                            title=dict(text="distancia real" if tecnico else ""),
                                                            showticklabels=tecnico),
                                            angularaxis=dict(showticklabels=False)))
            _plot(radial)
            st.markdown(leyenda_generos(col_gen), unsafe_allow_html=True)
            st.caption("Forma del punto: ★ misma especie · ◆ mismo género · ● otro género.")

            tabla = pd.DataFrame({"#": np.arange(1, len(idx) + 1), "especie": species[idx],
                                  "género": [meta.at[j, "genero"] for j in idx],
                                  "similitud visual %": np.round(pct(cos), 1),
                                  "relación": [RELACION[t] for t in rel]})
            if tecnico:
                tabla.insert(3, "distancia", np.round(dist, 4))
                tabla.insert(4, "coseno", np.round(cos, 4))
            st.dataframe(tabla, hide_index=True)
            if tecnico:
                st.caption("Con vectores de norma 1: distancia² = 2 − 2·coseno. Por eso ordenar por distancia "
                           "o por coseno da el mismo ranking. La similitud % es la misma fórmula de la app.")

        # ---------- imágenes
        with col_img:
            st.subheader("Muestra")
            st.markdown(f"*{species[sel]}*" + (f"  \n`{meta.at[sel, 'rel_path']}`" if tecnico else ""))
            mostrar(meta.at[sel, "rel_path"], ancho=230)
            if int((species == species[sel]).sum()) == 1:
                st.info("Esta especie tiene una sola imagen en la colección: no puede aparecer como candidata.")
            st.subheader(f"Candidatos ({len(idx)})")
            cols = st.columns(min(len(idx), 3) or 1)
            for r, (j, d, c, t) in enumerate(zip(idx, dist, cos, rel)):
                with cols[r % len(cols)]:
                    mostrar(meta.at[j, "rel_path"])
                    st.markdown(tarjeta_html(r + 1, species[j], colores[r], pct(c), meta.at[j, "family"],
                                             RELACION[t] if t != "otro" else None), unsafe_allow_html=True)
                    if tecnico:
                        st.caption(f"d = {d:.3f} · cos = {c:.3f}")

        # ---------- 2) Mapa centrado en la muestra (todas las imágenes, distancia real)
        st.subheader("2. Toda la colección alrededor de la muestra" if not tecnico else
                     "2. Mapa centrado en la consulta · distancia real")
        st.caption("Cada punto es una imagen de la colección; su distancia al centro es su diferencia real con la "
                   "muestra, así que los candidatos siempre son los más cercanos. Los círculos marcan distancias de "
                   "referencia. Haga clic en un punto para usarlo como muestra.")
        mx, my, md = core.mapa_centrado(X, sel)
        gen = meta["genero"].to_numpy()
        fig = go.Figure()
        hover_all = [f"<i>{s}</i><br>{f}" + (f"<br>distancia {d:.3f}" if tecnico else "")
                     for s, f, d in zip(species, meta["file_name"], md)]

        def puntos(mask, nombre, color, size=7, opacity=0.8):
            ii = np.where(mask & visibles)[0]
            if len(ii):
                fig.add_trace(go.Scatter(x=mx[ii], y=my[ii], mode="markers", name=nombre, customdata=ii,
                                         text=[hover_all[i] for i in ii], hoverinfo="text",
                                         marker=dict(size=size, color=color, opacity=opacity)))

        if color_por == "Géneros de los candidatos":
            puntos(~np.isin(gen, list(col_gen)), "Otros géneros", GRIS, 6, 0.5)
            for g, c in col_gen.items():
                puntos(gen == g, g, c, 10, 0.95)
        else:
            grupos = gen if color_por == "Todos los géneros" else meta["familia"].to_numpy()
            orden = list(col_gen) + [g for g in pd.Series(grupos).value_counts().index if g not in col_gen]
            paleta = {g: (col_gen.get(g) or PALETA[i % len(PALETA)]) for i, g in enumerate(orden)}
            for g in orden:
                puntos(grupos == g, g, paleta[g], 7, 0.8)
        rmax = float(md.max()) * 1.05
        paso = 0.25 if rmax < 3 else round(rmax / 6, 1)
        for rr in np.arange(paso, rmax + paso, paso):                 # anillos de distancia
            t = np.linspace(0, 2 * np.pi, 200)
            fig.add_trace(go.Scatter(x=rr * np.cos(t), y=rr * np.sin(t), mode="lines",
                                     line=dict(color="lightgray", width=1), showlegend=False, hoverinfo="skip"))
            if tecnico:
                fig.add_annotation(x=rr, y=0, text=f"{rr:.2f}", showarrow=False, font=dict(size=9, color="gray"), yshift=8)
        for j in idx:
            fig.add_trace(go.Scatter(x=[0, mx[j]], y=[0, my[j]], mode="lines", line=dict(color="gray", width=1, dash="dot"),
                                     showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=np.r_[0, mx[idx]], y=np.r_[0, my[idx]], mode="markers+text",
                                 text=["Q" if tecnico else "Muestra"] + [str(r + 1) for r in range(len(idx))],
                                 textposition="top center", name="muestra y candidatos", hoverinfo="skip",
                                 marker=dict(size=16, symbol="circle-open", color="black", line=dict(width=2))))
        n_leyenda = len(fig.data)
        fig.update_layout(height=700, template="plotly_white", showlegend=n_leyenda <= 40,
                          legend=dict(itemsizing="constant"),
                          xaxis=dict(visible=False, range=[-rmax, rmax]),
                          yaxis=dict(visible=False, range=[-rmax, rmax], scaleanchor="x", scaleratio=1))
        try:
            ev = _plot(fig, key="pg_mapa_centrado", on_select="rerun", selection_mode="points")
        except TypeError:
            ev = None
        try:
            pts = ev.selection.points if ev and ev.selection else []
        except Exception:
            pts = []
        if pts and pts[0].get("customdata") is not None:
            cd = pts[0]["customdata"]
            nuevo = int(cd[0] if isinstance(cd, (list, tuple)) else cd)
            if nuevo != sel:
                st.session_state["pg_sel"] = nuevo
                st.rerun()

        # ---------- 3) t-SNE opcional (organización global, sin distancias)
        with st.expander("Ver organización global de la colección (no muestra distancias reales)"):
            st.caption("Este mapa agrupa imágenes parecidas, pero deforma las distancias (t-SNE). Sirve para ver si se "
                       "forman grupos (por ejemplo, por vista polar/ecuatorial), no para medir cercanía.")
            P = mapa_global(nombre_db)
            ft = go.Figure()
            otros = ~np.isin(gen, list(col_gen)) & visibles
            ft.add_trace(go.Scatter(x=P[otros, 0], y=P[otros, 1], mode="markers", name="Otros géneros",
                                    marker=dict(size=5, color=GRIS, opacity=0.5),
                                    text=[hover_all[i] for i in np.where(otros)[0]], hoverinfo="text"))
            for g, c in col_gen.items():
                ii = np.where((gen == g) & visibles)[0]
                ft.add_trace(go.Scatter(x=P[ii, 0], y=P[ii, 1], mode="markers", name=g, marker=dict(size=9, color=c),
                                        text=[hover_all[i] for i in ii], hoverinfo="text"))
            ft.add_trace(go.Scatter(x=[P[sel, 0]], y=[P[sel, 1]], mode="markers+text", text=["Muestra"],
                                    textposition="top center", showlegend=False, hoverinfo="skip",
                                    marker=dict(size=15, symbol="circle-open", color="black", line=dict(width=2))))
            ft.update_layout(height=600, template="plotly_white", xaxis=dict(visible=False), yaxis=dict(visible=False))
            _plot(ft)

    if not tecnico:
        return

    # ---------------------------------------------------------------- DIAGNÓSTICO
    with tab_diag:
        st.subheader("Top-k leave-one-out")
        st.caption("Cada imagen se usa como consulta, excluyéndola de la galería. Solo se evalúan las que tienen al "
                   "menos otra imagen de su especie (o género). Ranking con un candidato por especie, igual que la app "
                   "y evaluate.py.")
        res = evaluacion(nombre_db)
        t = pd.DataFrame(res).T
        st.dataframe(t.style.format({c: "{:.1%}" for c in t.columns if c.startswith("top_")}
                                    | {"consultas": "{:.0f}", "rango_mediano": "{:.0f}"}))
        st.subheader("Similitud coseno: misma especie vs. especies distintas")
        intra, inter = core.intra_inter(X, species)
        h = go.Figure()
        h.add_histogram(x=inter, name="especies distintas", opacity=0.6, histnorm="probability density", nbinsx=60,
                        marker_color=GRIS)
        h.add_histogram(x=intra, name="misma especie", opacity=0.6, histnorm="probability density", nbinsx=40,
                        marker_color=PALETA[2])
        h.update_layout(barmode="overlay", xaxis_title="coseno", height=380, template="plotly_white")
        _plot(h)
        st.write(f"Media misma especie: **{intra.mean():.3f}** · especies distintas: **{inter.mean():.3f}**")
        st.caption("Cuanto menos se superpongan las dos distribuciones, mejor separa especies el embedding.")

    # ---------------------------------------------------------------- VARIANTES
    with tab_var:
        st.subheader("Comparación de todas las bases de outputs/")
        filas = []
        for nombre, b in BASES.items():
            r = evaluacion(nombre)
            filas.append({"base": nombre, **core.describir(b),
                          "top1_especie": r["especie"]["top_1"], "top5_especie": r["especie"]["top_5"],
                          "top5_genero": r["genero"]["top_5"]})
        comp = pd.DataFrame(filas)
        st.dataframe(comp.style.format({c: "{:.1%}" for c in comp.columns if c.startswith("top")}))


if __name__ == "__main__":
    st.set_page_config(page_title="Playground de embeddings", layout="wide")
    explorador(embebido=False)
