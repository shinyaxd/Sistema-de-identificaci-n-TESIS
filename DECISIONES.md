# Decisiones del código y su sustento bibliográfico

## Configuración final del sistema
**DINOv2 ViT-S/14 [41], recorte de 224 px centrado con la máscara de SAM ViT-B [37] pero sin quitar el
fondo, promedio de 4 orientaciones (0°, 90°, 180°, 270°) [13], token CLS y StandardScaler.**
Comando: `python build_reference_db.py --dino facebook/dinov2-small --sin-mascara --orientaciones 4`.
Criterio de elección, fijado antes de ver la prueba ciega: la variante con mejor Top-5 por especie en
desarrollo; si la diferencia con una opción más liviana no es concluyente (IC95 % pareado incluye 0), se
elige la más liviana. Resultados en `RESULTADOS.md`.

Los números entre corchetes son los del **informe de tesis** (Vancouver, orden de primera cita).
Cuando una decisión es de los autores y no sale de una referencia, se dice así.

## Cambios para alinear el código con el informe

### D1. Calidad del ranking: P@K, mAP@K y P@NR a nivel de imagen
*Archivo:* `src/pollen_eval.py` → `retrieval_metrics`; salida `recuperacion_*.csv`.
*Antes:* no existía; el informe define una "Precisión@K" que, aplicada al ranking por especie de la
app (cada especie aparece una sola vez), queda limitada a 1/K y no mide nada útil.
*Ahora:* se calculan sobre el ranking de **imágenes**, con la consulta excluida:
- **mAP@K**, la métrica de recuperación imagen a imagen que reporta Pollen AI Atlas (P@1, P@20, mAP@20) [11].
- **P@NR**, con NR = n_c − 1 (imágenes de la especie que quedan al excluir la consulta), como en
  Martinsen et al., que además pesan igual a cada clase por el desbalance [12] (`P@NR_macro_%`).
- **P@K**, solo como referencia.
Comprobado con casos calculados a mano (`tests/test_metricas.py`).

### D2. Modificaciones mínimas para el coeficiente de variación
*Archivo:* `src/pollen_eval.py` → `PERTURBACIONES`, `perturb`.
*Antes:* rotaciones de ±5° y brillo ×0,9/1,1, con la imagen original repetida dos veces (sesgaba el CV).
*Ahora:* lo que dice el informe (recolección de datos, paso 4): original (una vez), rotaciones de 90°,
180° y 270°, reflejo horizontal, brillo ±10 % y contraste ±10 %. Se justifica porque la sensibilidad
a rotaciones afecta la recuperación de imágenes de microscopía [13]. Las rotaciones de 90° se hacen
con `np.rot90`, que no interpola ni deja bordes. El ±10 % es **decisión de los autores**.
Las variantes solo se usan para evaluar; DINOv2 no se entrena [41].

### D3. El CV usa el mismo flujo que la app
*Archivo:* `src/pollen_pipeline.py` → `PollenSystem.consultar_array`; `evaluate.py --cv`.
*Antes:* el CV llamaba a `segmentar` y `square_crop` por su cuenta, sin revisar la máscara.
*Ahora:* cada variante pasa por la segmentación, la revisión de la máscara, el recorte, el embedding
y el ranking, igual que una consulta real. Así el CV mide la confiabilidad del **sistema** (fórmula
CV = σ/μ × 100 del informe). Las variantes que fallan se cuentan aparte y no entran en el cálculo.

### D4. Segmentación clásica de respaldo
*Archivo:* `src/pollen_pipeline.py` → `segmentar_respaldo`.
*Antes:* si la máscara de SAM no pasaba la revisión automática, la consulta fallaba.
*Ahora:* como indica el informe (3.6.4), se prueba un respaldo clásico: umbral de Otsu sobre la
luminancia [35, 36], componente más central y relleno de huecos. Se justifica porque la efectividad
de SAM puede bajar en imágenes científicas distintas a las de su entrenamiento [31]. SAM ViT-B
sigue siendo el método principal [37]. Cada consulta registra qué método se usó
(`metodo_segmentacion`). Se puede apagar con `evaluate.py --sin-respaldo` para comparar.
La exclusión de imágenes de la **base de referencia** por revisión manual no cambia: eso es la
curaduría de la galería, no la consulta.

### D5. Registro de ejecución (instrumento c del informe)
*Archivo:* `evaluate.py` → `registro_ejecucion.csv`, `completion_tiempo.json`.
*Antes:* `consultas.csv` solo guardaba ruta, ok, tiempo y error.
*Ahora:* por consulta: Ti y Tf (fecha y hora), tiempo total Tf − Ti, tiempo por etapa (validación,
segmentación, embedding, ranking), Top-5 con su coseno, posición de la especie correcta, estado y tipo
de error. El completion rate corresponde a la completitud funcional y el tiempo al comportamiento
temporal de ISO/IEC 25010 [44]. Se reportan media, DE, mínimo y máximo (análisis estadístico del
informe) y el % de consultas en ≤ 5 s (meta del OE4). `--consultas -1` usa todas las imágenes.
Cualquier excepción, prevista o no, cuenta como consulta no completada.

### D6. Umbral de especie no registrada
*Archivos:* `src/pollen_eval.py` → `novelty_threshold`; `src/pollen_db.py` → `umbral_pct`.
*Antes:* el umbral se guardaba siempre y la app avisaba aunque el AUC fuera 0,511 (igual que el azar).
*Ahora:* el umbral se obtiene de la distribución de puntajes (índice de Youden), como dice el
informe para el escenario de mundo abierto [27], y además se calcula el IC95 % bootstrap del AUC.
La app solo muestra el aviso si el límite inferior del IC supera 0,5. Este criterio es **decisión de
los autores**. Una base antigua sin esta validación no muestra el aviso hasta correr `evaluate.py`.

### D7. Similitud coseno reportada como distribución
*Archivo:* `src/pollen_eval.py` → `cosine_summary`; salida `similitud_coseno.csv`.
Se resume el coseno por posición del Top-5 y separando aciertos y fallos del Top-1, en lugar de
interpretarlo como un "porcentaje de parecido" absoluto, porque su significado depende de cómo se
aprendieron y normalizaron los embeddings [26]. El % de la app, (cos + 1)/2 × 100, se mantiene
solo como presentación.

### D8. Clustering jerárquico como análisis complementario
*Archivo:* `evaluate.py --clustering`.
No es un indicador de la operacionalización, así que ya no corre por defecto. Se mantiene como
exploración, con distancia coseno y enlace promedio como en Rebiai et al. [24].

### D9. Modelo DINOv2 y máscara (decidido: ViT-S/14, sin máscara)
*Resultado:* ViT-S − ViT-B (mejor variante de cada uno) = −2,37 pp en Top-5 por especie, IC95
[−5,76; +0,68], no concluyente → se elige ViT-S por ser más liviano. Sin máscara fue mejor que con
máscara en todas las combinaciones. Texto original de esta decisión:
El informe admite ViT-S/14 (384 dimensiones) o ViT-B/14 (768) [41]. La base actual usa
`dinov2-small` con máscara; `comparar_variantes.py` dio en desarrollo un Top-5 algo mayor para
`dinov2-base` sin máscara, pero en la prueba ciega ambos empataron (Top-5 = 25,71 %). **No se cambió
ningún valor por defecto.** Recomendación: si la diferencia pareada no es concluyente, quedarse con
ViT-S por ser más liviano en un equipo sin GPU, y declararlo en la tesis.

### D10. Windows
- Todas las rutas usan `pathlib`, que funciona igual en Windows.
- La consola de Windows usa cp1252 y mostraba las tildes mal (`evaluacion.txt`). Ahora los scripts
  escriben en UTF-8 (`sys.stdout.reconfigure`), los JSON se guardan en UTF-8 y los CSV en UTF-8 con BOM
  para que Excel los abra bien.
- `LEEME.md` usa comandos de PowerShell y PyTorch solo CPU. Se quitaron las referencias a Ubuntu.

### D11. Ficha de validación por expertos
*Archivo:* `ficha_expertos.py`.
Genera la ficha del instrumento (d) del informe: imagen de consulta y candidatos Top-5 en el orden
del ranking, **sin puntajes ni especie esperada** (prueba ciega). La clave queda en un archivo aparte
para los autores. Por defecto, las consultas salen del conjunto ciego de `evaluate.py`. `resumir`
calcula el indicador del informe: % de consultas con candidatos calificados como pertinentes.
Las imágenes no se copian: el HTML apunta a la carpeta local (uso académico).

### D12. Búsqueda menos sensible a la rotación (opcional: `--orientaciones 4` u `8`)
*Archivos:* `src/pollen_pipeline.py` → `orientaciones_crop`, `DinoEmbedder.embed_orientaciones`;
`build_reference_db.py --orientaciones`; `comparar_variantes.py --orientaciones 1 4 8`.
El recorte del grano se gira 0°, 90°, 180° y 270° (4) y, opcionalmente, se refleja (8). Se calcula el
embedding de cada orientación en un solo lote y se promedian. El vector promedio no cambia si el grano
se gira múltiplos de 90° o se refleja (comprobado en `tests/test_metricas.py`), así que una consulta y
su referencia coinciden aunque estén fotografiadas en otra orientación. Motivo: Breznik et al.
concluyen que es crucial usar extractores invariantes a la rotación [13]. Promediar sobre las
orientaciones es **decisión de los autores**. SAM corre una sola vez (se gira el recorte, no la foto).
Costo: DINOv2 procesa 4 u 8 imágenes por consulta, lo que aumenta el tiempo de inferencia; hay que
medirlo con `evaluate.py --consultas`. La opción se guarda en la base, así que la app usa la misma
que la referencia. Por defecto sigue en 1 (sin cambios) hasta que `comparar_variantes.py` muestre si mejora.
Las variantes del CV (D2) se mantienen: el CV mide la estabilidad; D12 intenta mejorarla.
*Resultado:* con CLS a 224 px, 4 orientaciones subieron el Top-5 por especie en desarrollo de 22,37 % a
23,05 % (+0,7 pp) y el Top-5 por género de 36,7 % a 38,1 %; el aumento significativo (+2,7 pp, IC95
[+0,7; +5,1]) se observó con pooling *mean*, no con CLS. Se mantienen las 4 orientaciones por la
invariancia exacta a giros de 90° y su bajo costo (0,36 s por consulta), no por un aumento de exactitud.

### D13. K = 20 como valor principal (K = 1, 5, 10 y 15 complementarios)
K = 20 es el valor principal del sistema y de la evaluación, como en Pollen AI Atlas, que evalúa la
recuperación de polen con P@20 y mAP@20 [11]; la app muestra 20 candidatos por defecto (el usuario puede
reducirlos). El diseño inicial usaba K = 5; el cambio se hizo tras ver los resultados y debe declararse así
en la tesis. Ambos tienen antecedente: Breznik et al. reportan Top-10 [13] y
Pollen AI Atlas reporta P@20 y mAP@20 [11]. La app permite mostrar hasta 20 candidatos.

### D14. Evaluación por especie, género y familia
*Archivo:* `src/pollen_eval.py` → `genero`, `agregar_taxonomia`.
El laboratorio pide identificar por especie y, si no se logra, al nivel superior. En el nombre binomial
(p. ej. *Abutilon mollissimum*) la primera palabra es el **género** (*Abutilon*); la **familia** es un
nivel más arriba (*Malvaceae*) y no se puede deducir del nombre. Por eso:
- El género se obtiene automáticamente del nombre de la carpeta (normalizando espacios especiales).
- La familia se toma de `data/taxonomia.csv` (columnas `genus,family`), que debe revisar el palinólogo.
El ranking sigue mostrando especies (igual que la app); un acierto por género significa que entre los
K candidatos hay una especie del mismo género. Pollen AI Atlas trabaja a nivel de género [11].
Ventaja adicional: una especie con **una sola imagen** sí puede evaluarse por género si su género tiene
otras especies en la base (en la base actual: 540 consultas evaluables por género frente a 364 por especie).

### D15. Re-ranking RL-Sim (probado; opcional en `comparar_variantes.py --rerank`)
*Archivo:* `src/pollen_eval.py` → `rlsim_scores`.
Implementa el RL-Sim de Pedronette y Torres con la medida de intersección ψ (ecuaciones 10 y 11, y
Algoritmo 1 de [43]): para cada consulta se reordenan sus λ = 100 primeros candidatos según cuánto se
parece la lista de vecinos de la consulta a la de cada candidato. Breznik et al. también reportan que
reordenar los mejores candidatos mejoró la recuperación en microscopía [13].
Adaptaciones (**decisión de los autores**): una sola iteración (T = 1), porque en la app la galería es fija
y la consulta es nueva; la lista de cada candidato incluye a la consulta según su similitud; los empates
se resuelven con el coseno original.
*Resultado con la base anterior (ViT-S, máscara, sin rotaciones), desarrollo:* el re-ranking **no mejoró**
y empeoró al subir k (Top-5 especie 20,0 % → 19,3 % con k = 2 y 17,3 % con k = 5; con k = 5 la
diferencia fue significativa). En datos sintéticos con 20 imágenes por clase, como la base MPEG-7 usada
en [43], el mismo código sí subió el Top-1 (76,2 % → 80,1 %), y con 2 por clase no cambió nada. Conclusión:
RL-Sim necesita que las imágenes de una misma especie compartan vecinos, y con 1-2 fotos por especie no
los hay. No se incluye en el sistema; se reporta como resultado negativo.
Confirmado con la variante final: k = 2 → +0,00 pp; k = 3 → −1,36 pp; k = 5 → −3,39 pp, IC95 [−5,76; −1,36].

### D16. Resolución de entrada de DINOv2 (prueba: `--tamanos 224 448`)
DINOv2 divide la imagen en parches de 14 px [41]. A 224 px el grano se ve en 16 × 16 parches; a 448 px,
en 32 × 32, lo que podría conservar detalles finos de la ornamentación de la exina. Costo: unas 4 veces
más tiempo de embedding (0,36 s por consulta → ~1,4 s), sobre un tiempo total que ya supera la meta de 5 s.
Se adopta solo si `comparar_variantes.py` muestra una mejora concluyente.
*Resultado:* 448 px − 224 px = +1,02 pp en Top-5 por especie, IC95 [−1,69; +3,73], no concluyente; con
CLS, 448 px fue peor (21,36 % frente a 23,05 %) y el embedding tardó 810 frente a 139 ms por imagen.
**Se mantiene 224 px.**

### D17. Presentación de la aplicación (observaciones del asesor)
*Archivos:* `app.py`, `playground.py`, `src/pollen_ui.py`, `.streamlit/config.toml`.
- **Una sola imagen de consulta.** Antes se mostraba además el «grano aislado»; con la configuración final
  (sin quitar el fondo) era casi idéntico a la foto original, así que se retiró.
- **Mismo género = mismo color** en las tarjetas, en el gráfico de barras y en el mapa del explorador. Paleta
  Okabe-Ito, legible para personas con daltonismo. Nombres científicos en cursiva.
- **La similitud se presenta como parecido visual**, con una explicación explícita de que no es la probabilidad
  de acierto, coherente con [26].
- **Sin términos técnicos para el usuario:** no se nombran los modelos; las etapas se llaman «aislamiento del
  grano», «descripción visual» y «búsqueda y ranking». Los detalles técnicos siguen disponibles en el explorador
  (interruptor) y en el código.
- **Robustez:** se comprueban los archivos necesarios antes de cargar; ningún error muestra código al usuario
  (`showErrorDetails = false`, `except` general por sección); límite de 20 MB por imagen; solo localhost.
- **Otras vistas de cada especie:** la app muestra una tarjeta por especie (con su imagen más parecida); las demás
  imágenes de esa especie, como la otra vista polar o ecuatorial, se ven en «Más imágenes», con su similitud.
  El interruptor «Una tarjeta por especie» permite listar las imágenes una por una. Si la foto subida ya está en
  la colección (similitud de 100 %), la app lo avisa.
- **Navegación superior** (pestañas bajo un encabezado) en lugar de la barra lateral, que podía ocultarse y
  dejar la app sin menú; las opciones de cada sección están junto a su contenido. Cargador de archivos en español.
- **Playground integrado** como sección «Explorar la colección» (ver D19), y nueva sección «Resultados de la validación».

### D18. Particiones aleatorias repetidas
*Archivo:* `src/pollen_eval.py` → `particiones_aleatorias`; `evaluate.py --particiones N --n-galeria 400`.
A pedido del asesor, se repite N veces: 400 imágenes al azar forman la base y las demás son consultas nuevas;
en cada repetición cambia qué imágenes entran. Se reporta media y DE, y `particiones_detalle.csv` registra el
rol de cada imagen en cada partición. Complementa al leave-one-out [12], que sigue siendo el principal porque
usa todas las imágenes. Con 400 imágenes de base, muchas consultas quedan sin otra imagen de su especie (no
evaluables); por eso se reportan los evaluables en cada partición.

### D19. Playground de distancias reales (versión del compañero) integrado en la app
*Archivos:* `playground.py`, `src/playground_core.py`.
Se integró la versión del playground que se presentó al asesor: vista local con la distancia **real** al
centro (el orden del ranking se respeta exactamente, a diferencia de una proyección PCA, donde el punto 3
podía verse más cerca que el 2), mapa de toda la colección centrado en la muestra, t-SNE opcional,
diagnóstico leave-one-out y comparación de bases. Con vectores de norma 1, distancia² = 2 − 2·coseno, así que
la distancia ordena igual que la similitud de la app (verificado).
Cambios al integrarlo:
- Por género, el leave-one-out del playground contaba géneros distintos (Top-5 = 38,2 %); ahora cuenta especies
  distintas, como la app y `evaluate.py` (37,0 %), para que la app y la tesis reporten la misma cifra. Por
  especie ya coincidía (18,68 %).
- La matriz de distancias se calcula sin el arreglo de 689 × 689 × 384 (~1,4 GB de memoria).
- Mismo género = mismo color que en la app; la relación con la muestra se indica con la forma del punto
  (★ misma especie, ◆ mismo género, ● otro) y con texto.
- Sin el recorte «entrada del modelo» ni términos técnicos, salvo con «Mostrar detalles técnicos».

### D20. Análisis interno para el documento (observaciones del asesor)
*Archivo:* `analisis_tesis.py`. Reúne por código todo el análisis interno: EDA de la colección (familias, géneros,
imágenes por especie, vistas y resolución); exactitud Top-k con K = 1, 5, 10, 15 y 20 por género (nivel principal),
especie y familia, **comparada con el azar** (ranking aleatorio, 10 repeticiones), porque a nivel de familia el azar ya
acierta mucho (las familias grandes como Asteraceae dominan); prueba ciega y particiones aleatorias; calidad del
ranking; exactitud por familia, por vista y según el número de imágenes del género; confusiones más frecuentes;
distribución de similitudes en el espacio euclidiano (‖a − b‖² = 2 − 2·cos para vectores de norma 1); ejemplos
específicos como en la app y figuras de segmentación. Usa los vectores y máscaras guardados.

### D21. Validación externa
*Archivo:* `validacion_externa.py`. Evalúa el sistema con imágenes de otras fuentes (otros microscopios y
protocolos). La descarga solo usa una lista de URLs armada por los autores (no recorre sitios), con filtros de
formato, resolución mínima (256 px), duplicados y género presente en la colección; al evaluar se excluyen las
imágenes que no se pueden segmentar. Se registra la fuente y la licencia de cada imagen para citarlas.
Las imágenes externas no se suben al repositorio (`data_externa/` en `.gitignore`).

### D22. Códigos de muestra y tabla de familias
Las carpetas «CRMP 026», «CRMP 037» y «CRMP 043» son códigos de muestras sin nombre científico. Por decisión de los
autores se agrupan como el género «CRMP» (sin familia asignada). Los nombres que llevan código al final
(«Enydra sessilifolia - CRMP 025») conservan su género científico.
`data/taxonomia_borrador.csv` asigna familia (APG IV) a los 323 géneros con nombre científico y anota nombres dudosos
o reclasificados; debe validarlo el especialista antes de copiarlo como `data/taxonomia.csv`.

## Decisiones que se mantienen
- Segmentación: heurística Multi-Otsu en el canal *a* de LAB [35, 36] que guía a SAM ViT-B [37].
- Embedding: DINOv2 congelado, token CLS [41].
- StandardScaler ajustado solo con la referencia y guardado en la base (decisión de los autores).
- Exactitud Top-k con leave-one-out [12] y ranking por especie, más una prueba ciega del 20 % de las
  especies con ≥ 2 imágenes.

## Referencias citadas en el código
11. Biricz A, Gedda B, Magyar D, Spanu A, Fillinger J, Pollner P, et al. Million-scale multimodal pollen microscopy with expert-guided foundation models [Internet]. arXiv; 2026 [citado 2026 Nov 24]. Disponible en: https://arxiv.org/abs/2606.17809
12. Martinsen I, Ricaud B, Wade D, Kolbjørnsen O, Godtliebsen F. The Fossil Frontier: An answer to the 3-billion fossil question. Artif Intell Geosci. 2026;7:100184. doi:10.1016/j.aiig.2025.100184.
13. Breznik E, Wetzer E, Lindblad J, Sladoje N. Cross-modality sub-image retrieval using contrastive multimodal image representations. Sci Rep. 2024;14:18798. doi:10.1038/s41598-024-68800-1.
24. Rebiai A, Ben Seghir B, Hemmami H, Zeghoud S, Siham T, Kouadri I, et al. Clustering and discernment of Algerian bee pollen using an image analysis system. Algerian Journal of Chemical Engineering. 2021;1(2):41-48.
26. Steck H, Ekanadham C, Kallus N. Is cosine-similarity of embeddings really about similarity? [Internet]. arXiv; 2024 [citado 2026 Nov 24]. Disponible en: https://arxiv.org/abs/2403.05440
27. Feng JT, Puthanveetil Satheesan S, Kong S, Donders TH, Punyasena SW. Addressing the "open world": detecting and segmenting pollen on palynological slides with deep learning. Paleobiology. 2025;51(3):394-407. doi:10.1017/pab.2025.10059.
31. Shen Y, Wei Z, Liu C, Wei S, Zhao Q, Zeng K, et al. Adaptive prompt learning with SAM for few-shot scanning probe microscope image segmentation [Internet]. arXiv; 2024 [citado 2026 Nov 25]. Disponible en: https://arxiv.org/abs/2410.12562
35. Sucar LE, Gómez G. Visión computacional [Internet]. Puebla: Instituto Nacional de Astrofísica, Óptica y Electrónica; [citado 2026 Jun 26]. Disponible en: https://ccc.inaoep.mx/~esucar/Libros/vision-sucar-gomez.pdf
36. Otsu N. A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern. 1979;9(1):62-6. doi:10.1109/TSMC.1979.4310076.
37. Kirillov A, Mintun E, Ravi N, Mao H, Rolland C, Gustafson L, et al. Segment anything. En: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV); 2023. p. 4015-26. doi:10.1109/ICCV51070.2023.00371.
41. Oquab M, Darcet T, Moutakanni T, Vo H, Szafraniec M, Khalidov V, et al. DINOv2: Learning robust visual features without supervision. Trans Mach Learn Res. 2024. Disponible en: https://arxiv.org/abs/2304.07193
43. Pedronette DCG, Torres R da S. Image re-ranking and rank aggregation based on similarity of ranked lists. Pattern Recognit. 2013;46(8):2350-2360. doi:10.1016/j.patcog.2013.01.004.
44. International Organization for Standardization, International Electrotechnical Commission. ISO/IEC 25010:2023. Systems and software engineering — Systems and software Quality Requirements and Evaluation (SQuaRE) — Product quality model. 2nd ed. Ginebra: ISO; 2023.

> Si cambia el orden de las citas en el informe, actualiza estos números (también en los comentarios del código).
