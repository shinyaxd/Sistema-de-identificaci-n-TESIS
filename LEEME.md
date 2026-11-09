# Sistema de identificación de granos de polen — código alineado con la tesis

## Dónde poner los archivos
Copia esta carpeta **encima de tu proyecto** (la que ya tiene `data/`, `outputs/` y `src/pollen_tools.py`).
No se modifica `pollen_tools.py`: solo se reutilizan `sam_segmentation` y `init_sam`.

```
src/pollen_pipeline.py   validar, segmentar, recortar, DINOv2, consulta completa
src/pollen_db.py         SQLite: embeddings + scaler + configuración
src/pollen_eval.py       Top-K, umbral, clustering jerárquico, CR, CV
build_reference_db.py    máscaras + revisión + base SQLite
evaluate.py              métricas de la tesis
comparar_variantes.py    comparación de variantes (+ HOG) con prueba ciega
app.py                   interfaz Streamlit
```

## Orden de ejecución
1. `pip install streamlit scipy transformers torch segment-anything` (los que falten)
2. Renombra `data/val` a `data/referencia` (opcional: `data/taxonomia.csv` con columnas `species,family`)
3. `python build_reference_db.py` → genera máscaras, miniaturas en `outputs/auditoria/` y `outputs/revision_mascaras.csv`
4. Revisa las miniaturas y escribe `ok` o `error` en la columna `revision_manual` del CSV
5. `python build_reference_db.py` otra vez (no repite SAM) → los `error` quedan fuera de la galería, sin borrar archivos
6. `python evaluate.py` → Top-K, familia, prueba ciega, umbral, clustering
7. `python evaluate.py --detector --consultas 100 --cv 30` → detector de máscaras, Completion Rate, tiempo, CV
8. `python comparar_variantes.py` → qué recorte/pooling/escalado conviene (elige con desarrollo, reporta en ciego)
9. `streamlit run app.py --server.address 127.0.0.1`

## Modo sin internet (RNF-08)
Una vez, con internet: `python -c "import sys; sys.path.insert(0,'src'); from pollen_pipeline import guardar_modelo_local; guardar_modelo_local('models/dinov2-base')"`

## Decisiones que debes declarar en la tesis
- Similitud: coseno entre vectores estandarizados; se reporta como `(coseno + 1) / 2 × 100 %`.
- StandardScaler ajustado solo con la referencia y guardado en la base.
- Umbrales de máscara y de nitidez son **provisionales** (`MaskRules`, `blur_threshold`): calíbralos con tu revisión manual.
- El umbral de "especie no registrada" sale de `evaluate.py` y se guarda en la base.
- Los parámetros de `sam_segmentation` se calibraron mirando estas mismas imágenes.
