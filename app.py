"""Aplicación del sistema (Módulo 4 – Resultados del informe). Ejecutar en Windows:

    streamlit run app.py --server.address 127.0.0.1

Tres secciones (barra lateral):
  * Identificar una muestra: sube una foto y muestra los candidatos más parecidos de la colección.
  * Explorar la colección: mapa de la colección y vecinos de cada imagen (playground integrado).
  * Resultados de la validación: gráficos de los indicadores (lee outputs/resultados).

Criterios de presentación (pedidos del asesor): una sola imagen de consulta; mismo género = mismo color;
la similitud se presenta como parecido visual, no como probabilidad; sin términos técnicos de los modelos.
Seguridad (RNF-07/08): solo localhost; la imagen se procesa en memoria y no se guarda.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pollen_eval import genero                                                       # noqa: E402
from pollen_pipeline import ErrorConsulta, PollenSystem                              # noqa: E402
from pollen_ui import (CSS_LIMPIO, ENCABEZADO, GRIS, colores_genero,              # noqa: E402
                       leyenda_generos, mostrar_resultados, tarjeta_html)

DB_PATH = ROOT / "outputs" / "referencia.db"
SAM_PATH = ROOT / "src" / "sam_vit_b_01ec64.pth"
MODELS = ROOT / "models"
RESULTADOS = ROOT / "outputs" / "resultados"

st.set_page_config(page_title="Identificación de granos de polen", page_icon="🌼", layout="wide",
                   initial_sidebar_state="collapsed",
                   menu_items={"Get help": None, "Report a bug": None, "About": None})
st.markdown(CSS_LIMPIO, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparando el sistema (solo la primera vez)...")
def sistema():
    return PollenSystem(DB_PATH, SAM_PATH, MODELS).cargar()


def faltantes():
    """Comprueba los archivos necesarios antes de cargar nada (mensaje claro en vez de un error)."""
    f = []
    if not DB_PATH.exists():
        f.append("la colección de referencia (outputs\\referencia.db)")
    if not SAM_PATH.exists():
        f.append("el componente de aislamiento del grano (src\\sam_vit_b_01ec64.pth)")
    return f


def carpeta_imagenes(sis):
    d = Path(sis.db.config.get("data_dir", ""))
    return d if d.is_dir() else ROOT / "data" / "referencia"


def mostrar_imagen(ruta: Path):
    if ruta.exists():
        try:
            st.image(str(ruta), width="stretch")
        except TypeError:
            st.image(str(ruta), use_container_width=True)
    else:
        st.caption("(imagen de referencia no disponible en este equipo)")


# ------------------------------------------------------------------ sección 1
def identificar():
    st.caption("Suba la fotografía de un grano y el sistema le mostrará las especies de la colección de referencia "
               "que más se le parecen. La identificación final la confirma el especialista.")

    falta = faltantes()
    if falta:
        st.error("No se puede iniciar porque falta " + " y ".join(falta) + ". Contacte al administrador.")
        st.stop()
    try:
        sis = sistema()
    except ErrorConsulta as e:
        st.error(e.mensaje)
        st.stop()
    except Exception:
        st.error("No se pudo iniciar el sistema. Verifique la instalación o contacte al administrador.")
        st.stop()

    c_up, c_op = st.columns([3, 1])
    with c_up:
        archivo = st.file_uploader("Fotografía del grano", type=["jpg", "jpeg", "png"])
    with c_op:
        k = st.slider("Número de candidatos", 3, 20, 20)
        agrupar = st.toggle("Una tarjeta por especie", value=True,
                            help="Activado: cada especie aparece una vez, con su imagen más parecida. "
                                 "Desactivado: se listan las imágenes una por una (una especie puede repetirse, "
                                 "por ejemplo con su vista polar y ecuatorial).")
    if archivo is None:
        st.info("Consejo: use una foto con un solo grano, centrado y bien enfocado.")
        return
    try:
        with st.spinner("Analizando la imagen..."):
            r = sis.consultar(archivo.getvalue(), name=archivo.name, k=k, por_especie=agrupar)
    except ErrorConsulta as e:
        st.error(e.mensaje)
        return
    except Exception:
        st.error("Ocurrió un problema al analizar esta imagen. Intente con otra fotografía.")
        return

    for w in r.advertencias:
        st.warning(w)
    if r.resultados.empty:
        st.warning("No se encontraron candidatos en la colección.")
        return

    res = r.resultados
    colores = colores_genero(res["species"])
    data_dir = carpeta_imagenes(sis)
    meta = sis.db.meta
    cos_todas = sis.db.similitudes(r.vector)                    # para mostrar las otras imágenes de cada especie
    if float(res["coseno"].iloc[0]) > 0.999:
        st.info(f"Esta fotografía ya forma parte de la colección de referencia (es la imagen de *{res['species'].iloc[0]}* "
                "con 100 % de similitud). Para probar el sistema como en la práctica, use una foto que no esté en la colección.")

    izq, der = st.columns([1, 3])
    with izq:
        st.markdown("**Muestra**")
        try:
            st.image(archivo.getvalue(), width="stretch")
        except TypeError:
            st.image(archivo.getvalue(), use_container_width=True)
        st.caption(f"Tiempo de análisis: {r.tiempo_s:.1f} s")
    with der:
        st.markdown(f"**Especies más parecidas ({len(res)})**" if agrupar else f"**Imágenes más parecidas ({len(res)})**")
        por_fila = 5
        for ini in range(0, len(res), por_fila):
            cols = st.columns(por_fila)
            for col, (_, row) in zip(cols, res.iloc[ini:ini + por_fila].iterrows()):
                with col:
                    mostrar_imagen(data_dir / row["rel_path"])
                    st.markdown(tarjeta_html(row["rank"], row["species"], colores.get(genero(row["species"]), GRIS),
                                             row["similitud_pct"], row["family"]), unsafe_allow_html=True)
                    otras = meta.index[(meta["species"] == row["species"]) & (meta["rel_path"] != row["rel_path"])]
                    if agrupar and len(otras):
                        with st.expander(f"Más imágenes ({len(otras)})"):
                            for j in sorted(otras, key=lambda j: -cos_todas[j]):
                                mostrar_imagen(data_dir / meta.at[j, "rel_path"])
                                sim = f"{(cos_todas[j] + 1) / 2 * 100:.1f}".replace(".", ",")
                                st.caption(f"{meta.at[j, 'file_name']} · similitud {sim} %")
        st.markdown(leyenda_generos(colores), unsafe_allow_html=True)

    with st.expander("¿Cómo leer estos resultados?"):
        st.markdown(
            "- Las especies están **ordenadas de la más a la menos parecida** a la muestra. La foto de cada tarjeta es la "
            "imagen de la colección que más se le parece; las demás imágenes de esa especie (por ejemplo, la otra vista, "
            "polar o ecuatorial) están en «Más imágenes», bajo cada tarjeta. Para listarlas por separado, desactive "
            "«Una tarjeta por especie» en la barra lateral.\n"
            "- La **similitud visual** indica cuánto se parece la muestra a esa imagen de referencia. **No es la probabilidad** "
            "de que la especie sea la correcta: dos especies distintas pueden verse muy parecidas.\n"
            "- **Mismo color = mismo género.** Si varios candidatos comparten color, es probable que la muestra pertenezca a ese género.\n"
            "- Si la especie no está en la colección, el sistema igual mostrará las más parecidas. Confirme siempre con el especialista.")

    tabla = res[["rank", "species", "family", "similitud_pct"]].copy()
    tabla.insert(2, "genero", tabla["species"].map(genero))
    tabla.columns = ["Posición", "Especie", "Género", "Familia", "Similitud visual (%)"]
    st.download_button("Descargar candidatos (CSV)", tabla.round(1).to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"candidatos_{Path(archivo.name).stem}.csv", mime="text/csv")


# ------------------------------------------------------------------ sección 2
def explorar():
    if not DB_PATH.exists():
        st.error("No se encontró la colección de referencia. Contacte al administrador.")
        return
    from playground import explorador                       # se importa solo al usarlo
    explorador(embebido=True)


# ------------------------------------------------------------------ sección 3
def resultados():
    st.caption("Indicadores obtenidos al evaluar el sistema con la colección de referencia.")
    mostrar_resultados(st, RESULTADOS)


SECCIONES = {"🔍 Identificar una muestra": identificar, "🗺️ Explorar la colección": explorar,
             "📊 Resultados de la validación": resultados}
st.markdown(ENCABEZADO, unsafe_allow_html=True)
if hasattr(st, "segmented_control"):
    seccion = st.segmented_control("Sección", list(SECCIONES), default=list(SECCIONES)[0],
                                   label_visibility="collapsed", key="seccion")
else:                                                    # Streamlit antiguo
    seccion = st.radio("Sección", list(SECCIONES), horizontal=True, label_visibility="collapsed", key="seccion")
seccion = seccion or list(SECCIONES)[0]                  # si se deselecciona, vuelve a la primera
st.divider()

try:
    SECCIONES[seccion]()
except Exception:                       # ninguna excepción debe mostrar código al usuario
    st.error("Ocurrió un problema inesperado en esta sección. Recargue la página; si persiste, contacte al administrador.")
