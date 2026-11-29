"""Elementos de presentación compartidos por app.py y playground.py.

* Colores por género: el mismo género tiene el mismo color en las tarjetas y en el mapa.
* Tarjetas de candidatos con el nombre científico en cursiva (convención botánica).
* Gráficos de la sección «Resultados de la validación» (leen outputs/resultados).
Sin términos técnicos en lo que ve el usuario (pedido del asesor).
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pollen_eval import genero

# Paleta de alto contraste y apta para daltonismo (Okabe-Ito) + tonos adicionales.
PALETA = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7B3294", "#A6761D",
          "#1B9E77", "#E7298A", "#66A61E", "#386CB0", "#BF5B17", "#666666", "#F0027F", "#4D9221",
          "#8C510A", "#01665E", "#762A83", "#B2182B"]
GRIS = "#C8CDD2"


def colores_genero(especies) -> dict:
    """Asigna un color a cada género en el orden en que aparece (los primeros candidatos reciben
    los colores más distintos). Devuelve {género: color}."""
    out = {}
    for sp in especies:
        g = genero(sp)
        if g and g not in out:
            out[g] = PALETA[len(out) % len(PALETA)]
    return out


def cursiva(especie: str) -> str:
    return f"<i>{html.escape(str(especie))}</i>"


def tarjeta_html(posicion, especie, color, similitud=None, familia=None, marca=None) -> str:
    sim = ""
    if similitud is not None:
        ancho = max(0.0, min(100.0, float(similitud)))
        txt = f"{ancho:.1f}".replace(".", ",")
        sim = (f"<div style='margin-top:6px;font-size:0.85em;color:#444;white-space:nowrap'>Similitud: "
               f"<b>{txt} %</b></div>"
               f"<div style='background:#e9ecef;border-radius:4px;height:7px;margin-top:3px'>"
               f"<div style='width:{ancho:.0f}%;background:{color};height:7px;border-radius:4px'></div></div>")
    fam = f"<br><span style='color:#555;font-size:0.85em'>{html.escape(familia)}</span>" if isinstance(familia, str) and familia else ""
    extra = f"<div style='font-size:0.8em;color:#2b8a3e;margin-top:4px'>{html.escape(marca)}</div>" if marca else ""
    pos = f"{posicion}. " if posicion is not None else ""
    return (f"<div style='border-left:6px solid {color};background:{color}14;padding:6px 8px;border-radius:4px;"
            f"min-height:92px'><b>{pos}{cursiva(especie)}</b><br>"
            f"<span style='font-size:0.85em'>Género: <b style='color:{color}'>{html.escape(genero(especie))}</b></span>"
            f"{fam}{sim}{extra}</div>")


def leyenda_generos(colores: dict) -> str:
    chips = "".join(f"<span style='display:inline-block;margin:2px 8px 2px 0'><span style='display:inline-block;width:12px;"
                    f"height:12px;background:{c};border-radius:2px;vertical-align:middle'></span> "
                    f"<i>{html.escape(g)}</i></span>" for g, c in colores.items())
    return f"<div style='font-size:0.9em'>Mismo color = mismo género: {chips}</div>"


CSS_LIMPIO = """
<style>
/* Ocultar solo lo de desarrollador (menú, botón Deploy, pie); NO la barra superior. */
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none !important;}
.block-container {padding-top: 1.2rem; max-width: 1400px;}
/* Cargador de archivos en español */
[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] span {display: none;}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after {
    content: "Arrastre la fotografía aquí · JPG o PNG · máximo 20 MB"; font-size: 0.9rem; color: #555;}
[data-testid="stFileUploaderDropzone"] button {font-size: 0 !important;}
[data-testid="stFileUploaderDropzone"] button::after {content: "Elegir fotografía"; font-size: 0.95rem;}
[data-testid="stFileUploaderDropzone"] button svg, [data-testid="stFileUploaderDropzone"] button span {display: none;}
/* Encabezado */
.polen-header {display:flex; align-items:center; gap:14px; padding:14px 20px; border-radius:10px;
    background: linear-gradient(90deg, #0b3d5c 0%, #0072B2 100%); color:white; margin-bottom:8px;}
.polen-header h1 {color:white !important; font-size:1.6rem !important; margin:0 !important; padding:0 !important;}
.polen-header p {margin:2px 0 0 0; opacity:0.85; font-size:0.9rem;}
.polen-header .logo {font-size:2.2rem; line-height:1;}
/* Quitar el ícono de enlace junto a los títulos */
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a {display:none !important;}
</style>
"""

ENCABEZADO = """
<div class="polen-header"><div class="logo">🌼</div><div>
<h1>Identificación de granos de polen</h1>
<p>Herramienta de apoyo para el reconocimiento de especies por similitud visual</p></div></div>
"""


# ------------------------------------------------------------------ sección de resultados
def _leer(res: Path, nombre: str):
    p = res / nombre
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else pd.read_csv(p, encoding="utf-8-sig")
    except Exception:
        return None


def mostrar_resultados(st, res: Path):
    """Panel de resultados de la validación (lee lo que dejó evaluate.py)."""
    import plotly.graph_objects as go

    def plot(fig):
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)

    top, ciego = _leer(res, "topk_loo.csv"), _leer(res, "topk_ciego.csv")
    if top is None:
        st.info("Aún no hay resultados de validación. Ejecute `python evaluate.py` para generarlos.")
        return
    comp, cv, rec = _leer(res, "completion_tiempo.json"), _leer(res, "cv_ranking.csv"), _leer(res, "recuperacion_loo.csv")
    part = _leer(res, "particiones_resumen.csv")

    def v(df, nivel, k):
        d = df[(df["nivel"] == nivel) & (df["K"] == k)] if df is not None else []
        return float(d["top_k_evaluables_%"].iloc[0]) if len(d) else None

    c = st.columns(4)
    if v(top, "species", 5) is not None:
        c[0].metric("Especie correcta entre 5 candidatos", f"{v(top, 'species', 5):.1f} %")
    if v(top, "genus", 5) is not None:
        c[1].metric("Género correcto entre 5 candidatos", f"{v(top, 'genus', 5):.1f} %")
    if comp:
        c[2].metric("Consultas completadas", f"{comp['completion_rate_%']:.2f} %")
        c[3].metric("Tiempo medio por consulta", f"{comp['tiempo_medio_s']:.1f} s")

    st.subheader("¿En qué posición aparece la respuesta correcta?")
    fig = go.Figure()
    estilos = {("species", "loo"): ("Especie", PALETA[0], "solid"), ("genus", "loo"): ("Género", PALETA[1], "solid"),
               ("species", "ciego"): ("Especie, prueba ciega", PALETA[0], "dot"),
               ("genus", "ciego"): ("Género, prueba ciega", PALETA[1], "dot")}
    for (nivel, esquema), (nombre, color, dash) in estilos.items():
        df = top if esquema == "loo" else ciego
        if df is None:
            continue
        d = df[df["nivel"] == nivel].sort_values("K")
        if len(d):
            fig.add_trace(go.Scatter(x=d["K"].astype(str), y=d["top_k_evaluables_%"], mode="lines+markers+text",
                                     name=nombre, line=dict(color=color, dash=dash, width=3),
                                     text=[f"{x:.0f} %" for x in d["top_k_evaluables_%"]] if esquema == "loo" else None,
                                     textposition="top center"))
    fig.update_layout(template="plotly_white", height=420, yaxis=dict(range=[0, 100], title="% de consultas con acierto"),
                      xaxis_title="Número de candidatos mostrados (K)", legend=dict(orientation="h", y=1.12),
                      margin=dict(l=0, r=0, t=30, b=0))
    plot(fig)
    st.caption("Línea continua: cada imagen consultada contra todas las demás (leave-one-out). Punteada: imágenes "
               "reservadas que el sistema nunca vio (prueba ciega). Solo cuentan las consultas cuya especie o género "
               "tiene otra imagen en la colección.")

    a, b = st.columns(2)
    if comp:
        with a:
            st.subheader("Tiempo por etapa")
            nombres = {"t_validacion": "Validación de la imagen", "t_segmentacion": "Aislamiento del grano",
                       "t_embedding": "Descripción visual", "t_ranking": "Búsqueda y ranking"}
            et = comp["tiempo_medio_por_etapa_s"]
            f2 = go.Figure(go.Bar(y=[nombres.get(k, k) for k in et][::-1], x=list(et.values())[::-1], orientation="h",
                                  marker_color=PALETA[2], text=[f"{x:.2f} s" for x in list(et.values())[::-1]],
                                  textposition="outside"))
            f2.update_layout(template="plotly_white", height=300, xaxis_title="Segundos", margin=dict(l=0, r=30, t=10, b=0))
            plot(f2)
            st.caption(f"Total: {comp['tiempo_medio_s']:.2f} ± {comp['tiempo_de_s']:.2f} s "
                       f"(mín. {comp['tiempo_min_s']:.2f}; máx. {comp['tiempo_max_s']:.2f}).")
    if cv is not None:
        with b:
            st.subheader("Estabilidad ante giros y cambios de luz")
            f3 = go.Figure(go.Histogram(x=cv["CV_%"].dropna(), nbinsx=15, marker_color=PALETA[3]))
            f3.update_layout(template="plotly_white", height=300, xaxis_title="Coeficiente de variación de la posición (%)",
                             yaxis_title="Nº de imágenes", margin=dict(l=0, r=0, t=10, b=0))
            plot(f3)
            st.caption(f"Media {cv['CV_%'].mean():.1f} %, mediana {cv['CV_%'].median():.1f} %. Más bajo = más estable.")

    if part is not None:
        st.subheader("Particiones aleatorias repetidas")
        cols = [x for x in part.columns if x.endswith("top5_%") or x.endswith("top20_%")]
        f4 = go.Figure()
        for i, col in enumerate(cols):
            f4.add_trace(go.Box(y=part[col], name=col.replace("_%", "").replace("_", " ").replace("top", "Top-"),
                                marker_color=PALETA[i % len(PALETA)], boxpoints="all"))
        f4.update_layout(template="plotly_white", height=360, yaxis=dict(range=[0, 100], title="% de aciertos"),
                         showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
        plot(f4)
        st.caption(f"{len(part)} repeticiones, cada una con {int(part['imagenes_galeria'].iloc[0])} imágenes de referencia "
                   f"y {int(part['consultas'].iloc[0])} consultas distintas.")

    if rec is not None:
        with st.expander("Calidad del ranking (mAP@K y P@NR)"):
            st.dataframe(rec.round(2), hide_index=True)
