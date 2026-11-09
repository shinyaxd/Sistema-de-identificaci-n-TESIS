"""Interfaz Streamlit (sin login). Ejecutar:  streamlit run app.py

Seguridad (RNF-07/08): la app se sirve solo en localhost; la imagen de consulta se procesa en memoria y NO se guarda.
    streamlit run app.py --server.address 127.0.0.1
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pollen_pipeline import ErrorConsulta, PollenSystem          # noqa: E402

DB_PATH = ROOT / "outputs" / "referencia.db"
SAM_PATH = ROOT / "src" / "sam_vit_b_01ec64.pth"
MODELS = ROOT / "models"

st.set_page_config(page_title="Identificación de granos de polen", layout="wide")


@st.cache_resource(show_spinner="Cargando modelos (solo la primera vez)...")
def sistema():
    return PollenSystem(DB_PATH, SAM_PATH, MODELS).cargar()


st.title("Identificación de granos de polen por similitud visual")
st.caption("Herramienta de apoyo: devuelve candidatos Top-K. La identificación taxonómica debe ser validada por un experto.")

with st.sidebar:
    k = st.slider("Candidatos (Top-K)", 1, 10, 5)

try:
    sis = sistema()                                              # error de base -> mensaje claro
except ErrorConsulta as e:
    st.error(e.mensaje)
    st.stop()

archivo = st.file_uploader("Suba la imagen del grano de polen (JPG o PNG)", type=["jpg", "jpeg", "png"])
if archivo is None:
    st.stop()

try:
    with st.spinner("Procesando..."):
        r = sis.consultar(archivo.getvalue(), name=archivo.name, k=k)
except ErrorConsulta as e:                                       # flujo de error del diagrama (RNF-06 / RNF-11)
    st.error(e.mensaje)
    st.stop()
except Exception:
    st.error("Ocurrió un error inesperado al procesar la imagen. Intente con otra o contacte al administrador.")
    st.stop()

for w in r.advertencias:
    st.warning(w)

c1, c2 = st.columns(2)
c1.image(archivo.getvalue(), caption="Imagen de consulta", use_container_width=True)
c2.image(r.crop, caption="Grano aislado (entrada del modelo)", use_container_width=True)
st.caption(f"Tiempo total de inferencia: {r.tiempo_s:.2f} s")

st.subheader(f"Top-{len(r.resultados)} candidatos")
data_dir = Path(sis.db.config.get("data_dir", ""))
if not data_dir.is_dir():                       # la base se construyó en otro equipo: usar la carpeta local
    data_dir = ROOT / "data" / "referencia"
cols = st.columns(min(5, len(r.resultados)))
for i, row in r.resultados.iterrows():
    with cols[i % len(cols)]:
        p = data_dir / row["rel_path"]
        if p.exists():
            st.image(str(p), use_container_width=True)
        st.markdown(f"**{i + 1}. {row['species']}**")
        st.progress(min(max(row["similitud_pct"] / 100, 0.0), 1.0))
        st.caption(f"Similitud: {row['similitud_pct']:.1f} %" + (f" · {row['family']}" if isinstance(row["family"], str) else ""))