# Sistema de identificación de granos de polen — código alineado con el informe de tesis (Windows)

Todo se ejecuta en **Windows 10/11**, en local, sin GPU (CPU). Los comandos son para **PowerShell**
o **Símbolo del sistema**, abiertos en la carpeta del proyecto.
Cada cambio respecto a la versión anterior está explicado y citado en `DECISIONES.md`.

## Dónde poner los archivos
Copia esta carpeta **encima de tu proyecto** (la que ya tiene `data\`, `outputs\` y `src\pollen_tools.py`).
No se modifica `pollen_tools.py`: solo se reutilizan `sam_segmentation` e `init_sam`.

```
src\pollen_pipeline.py   validar, segmentar (SAM + respaldo clásico), recortar, DINOv2, consulta completa
src\pollen_db.py         SQLite: embeddings + scaler + configuración
src\pollen_eval.py       Top-k, P@K, mAP@K, P@NR, coseno, umbral, CV, completion rate, clustering
build_reference_db.py    máscaras + revisión manual + base SQLite
evaluate.py              indicadores de la tesis + registro de ejecución
ficha_expertos.py        ficha de validación por expertos (prueba ciega) y su resumen
comparar_variantes.py    comparación de variantes con prueba ciega
exportar_excel.py        reúne los resultados en outputs\resultados_tesis.xlsx con gráficos
analisis_tesis.py        análisis completo para el documento: EDA, Top-k, ejemplos, figuras y tablas
validacion_externa.py    validación con imágenes de otras fuentes (descarga con filtros + evaluación)
data\taxonomia_borrador.csv  familia de cada género (borrador para que lo valide el especialista)
app.py                   aplicación: identificar, explorar la colección y ver resultados
playground.py            playground de distancias reales (integrado en la app; solo, muestra la vista técnica)
src\playground_core.py   cálculos del playground (vecinos, mapa centrado, t-SNE, leave-one-out)
src\pollen_ui.py         colores por género, tarjetas y gráficos de la app
.streamlit\config.toml   apariencia de la app (sin menús de desarrollador, solo este equipo)
tests\test_metricas.py   pruebas de las métricas con casos calculados a mano
```

## Instalación (una sola vez)
Usa **Python 3.12** (https://www.python.org/downloads/windows/, instalador de 64 bits, marcar
"Add python.exe to PATH" y "py launcher"). Con versiones muy nuevas (p. ej. 3.15) pip no encuentra
paquetes precompilados de scikit-image o PyTorch e intenta compilarlos, y falla en Windows.
Comprueba las versiones instaladas con `py -0`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python --version          # debe decir 3.12.x
python -m pip install --upgrade pip
# PyTorch solo CPU (más liviano; el equipo no tiene GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Si PowerShell bloquea `activate`, ejecuta una vez:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
Coloca el checkpoint de SAM ViT-B en `src\sam_vit_b_01ec64.pth`.

## Orden de ejecución
1. Renombra `data\val` a `data\referencia`. El **género** se toma solo del nombre de cada carpeta.
   Opcional, para evaluar por **familia**: `data\taxonomia.csv` con columnas `genus,family`
   (p. ej. `Abutilon,Malvaceae`), revisado por el palinólogo.
2. `python build_reference_db.py --dino facebook/dinov2-small` → máscaras, miniaturas en `outputs\auditoria\`
   y `outputs\revision_mascaras.csv` (elige el modelo según el paso 8; ver DECISIONES.md, D9).
3. Revisa las miniaturas y escribe `ok` o `error` en la columna `revision_manual` del CSV.
4. Vuelve a ejecutar el mismo comando (no repite SAM) → los `error` quedan fuera de la galería, sin borrar archivos.
5. `python tests\test_metricas.py` → comprueba que las métricas calculan bien.
6. `python evaluate.py` → Top-k, P@K, mAP@K, P@NR, coseno, prueba ciega y umbral.
7. `python evaluate.py --detector --consultas -1 --cv 30` → detector de máscaras, registro de ejecución con
   todas las imágenes (completion rate y tiempo) y coeficiente de variación con las 9 variantes.
   Opcional: `--clustering` (análisis complementario).
8. `python comparar_variantes.py` → compara DINOv2 ViT-S/14 y ViT-B/14, con y sin máscara, y con 1, 4 u 8
   orientaciones (búsqueda menos sensible a la rotación). Reporta especie y género con K = 1, 5, 10 y 20.
   No vuelve a correr SAM, pero en CPU puede tardar alrededor de una hora; para algo rápido:
   `python comparar_variantes.py --modelos small --orientaciones 1 4`.
   Con la mejor variante, reconstruye la base, por ejemplo:
   `python build_reference_db.py --dino facebook/dinov2-base --sin-mascara --orientaciones 8`
   y vuelve a correr los pasos 6 y 7.
   Pruebas adicionales sobre la variante elegida (resolución 448 px y re-ranking RL-Sim):
   `python comparar_variantes.py --modelos small --mascara no --orientaciones 4 --tamanos 224 448 --rerank`
9. `python ficha_expertos.py generar --n 30` → entrega `ficha_validacion.html` / `.csv` al palinólogo
   (sin puntajes ni especie esperada). Cuando la devuelva:
   `python ficha_expertos.py resumir --ficha outputs\validacion_expertos\ficha_validacion.csv`
10. Opcional, particiones aleatorias repetidas (qué imágenes entran a la base y cuáles se evalúan):
    `python evaluate.py --particiones 10 --n-galeria 400`
11. **Análisis para el documento** (minutos; no usa SAM ni DINOv2):
    copie `data\taxonomia_borrador.csv` como `data\taxonomia.csv` cuando el especialista lo valide, y ejecute
    `python analisis_tesis.py` → `outputs\analisis\` con las figuras F01–F11 (PNG 300 dpi), las tablas
    T01–T11 (CSV y `analisis_tesis.xlsx`) y `resumen.md`. Para elegir los ejemplos específicos:
    `python analisis_tesis.py --ejemplos "Especie/archivo1.JPG" "Especie/archivo2.JPG"`
    **Validación externa:** `python validacion_externa.py descargar --urls fuentes_externas.csv` (opcional) y
    `python validacion_externa.py evaluar` → `outputs\validacion_externa\`.
12. `python exportar_excel.py` → `outputs\resultados_tesis.xlsx`, con una hoja y un gráfico por indicador.
13. `streamlit run app.py` → la aplicación, con tres secciones en la barra lateral:
    **Identificar una muestra**, **Explorar la colección** (el playground integrado) y
    **Resultados de la validación** (gráficos de los indicadores).
    La vista técnica completa del explorador: `streamlit run playground.py`, o el interruptor
    «Mostrar detalles técnicos» dentro de la app.

Los CSV se guardan en UTF-8 con BOM, así que Excel muestra bien las tildes.

## Modo sin internet (RNF-08)
Una vez, con internet (cambia `small` por `base` si eliges ese modelo):
```powershell
python -c "import sys; sys.path.insert(0,'src'); from pollen_pipeline import guardar_modelo_local; guardar_modelo_local('models/dinov2-small', 'facebook/dinov2-small')"
```

## Qué produce `evaluate.py` (carpeta `outputs\resultados\`)
| Archivo | Indicador del informe |
|---|---|
| `topk_loo.csv`, `topk_ciego.csv` | Exactitud Top-k (K = 1, 3, 5, 10, 20) por especie, género y familia |
| `recuperacion_loo.csv`, `recuperacion_ciego.csv` | Calidad del ranking: P@K, mAP@K, P@NR |
| `similitud_coseno.csv` | Similitud coseno de los candidatos (media, DE, mín., máx.) |
| `registro_ejecucion.csv` | Registro de ejecución: Ti, Tf, tiempos por etapa, Top-5, estado |
| `completion_tiempo.json` | Completion rate y tiempo de inferencia (media, DE, mín., máx., % ≤ 5 s) |
| `cv_ranking.csv`, `cv_ranking_variantes.csv` | Coeficiente de variación del ranking |
| `umbral.json` | Umbral de especie no registrada y si es aplicable |
| `clustering.csv` (con `--clustering`) | Complementario, no es indicador |
| `loo_por_consulta.csv` | Por cada imagen consultada: posición de su especie y género, y Top-5 |
| `particiones_resumen.csv`, `particiones_detalle.csv` (con `--particiones`) | Exactitud por partición; rol de cada imagen (galería o consulta) en cada una |

## Uso de las imágenes
Las imágenes del laboratorio son solo para uso académico: no subas `data\`, `outputs\auditoria\`
ni `outputs\validacion_expertos\` a repositorios públicos.
