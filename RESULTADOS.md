# Resultados de la validación (configuración final)

Base: 689 imágenes de referencia, 503 especies, 324 géneros. Configuración en `DECISIONES.md`.
Las cifras vienen de `outputs\resultados\` (ejecución del 26/11/2026).

## Por qué hay que leer "evaluables" y "todas"
| Imágenes por especie | Especies |
|---|---|
| 1 | 325 |
| 2 | 176 |
| 3 o más | 2 |

En leave-one-out [12] una consulta solo puede acertar si en la base queda otra imagen de su especie:
364 de 689 por especie y 540 de 689 por género. "Evaluables" mide la capacidad del sistema;
"todas" cuenta como fallo cada especie con una sola imagen.

## Exactitud Top-k
| Nivel | Esquema | K = 1 | K = 5 | K = 10 | K = 20 | n |
|---|---|---|---|---|---|---|
| Especie | leave-one-out (evaluables) | 12,6 % | **22,8 %** | 27,2 % | 34,1 % | 364 |
| Especie | leave-one-out (todas) | 6,7 % | 12,1 % | 14,4 % | 18,0 % | 689 |
| Especie | prueba ciega | 11,4 % | 28,6 % | 37,1 % | 40,0 % | 35 |
| Género | leave-one-out (evaluables) | 20,7 % | **37,4 %** | 46,3 % | 57,6 % | 540 |
| Género | prueba ciega | 20,0 % | 40,0 % | 48,6 % | 60,0 % | 35 |

Azar como referencia (Top-K elegido al azar): especie 1,0 % (K = 5) y 4,0 % (K = 20).

## Calidad del ranking (leave-one-out, especie)
mAP@5 = 16,0 % [11]; P@NR = 12,1 % (macro 10,9 %) [12]. Precisión@5 = 6,1 %, acotada a 20 % cuando
solo existe 1 imagen relevante: por eso no se usa como indicador principal.

## Similitud coseno (Top-1, leave-one-out) [26]
Aciertos: 0,761 ± 0,150. Fallos: 0,652 ± 0,110 (máximo 0,914). Los rangos se superponen: un coseno
alto no garantiza la especie correcta. Hay al menos un par de imágenes con coseno 1,000 (revisar duplicados).

## Especie no registrada [27]
AUC = 0,53 (IC95 0,49-0,58): no distingue especies registradas de no registradas. El aviso de la app
queda desactivado.

## Funcionamiento (689 consultas con el sistema completo) [44]
- Completion rate: **99,85 %** (688/689); 1 fallo de segmentación; el respaldo Otsu rescató 4 consultas.
- Tiempo de inferencia: **7,04 ± 1,07 s** (mín. 5,41; máx. 11,47; p95 8,02); 0 % de consultas ≤ 5 s.
  Por etapa: segmentación SAM 5,95 s (85 %), validación 0,71 s, embedding 0,36 s, ranking 0,02 s.

## Coeficiente de variación del ranking (30 imágenes x 9 variantes) [13]
Media 10,1 % (DE 9,9), mediana 8,2 %, rango 0-43,2 %; 25 % de las imágenes con CV ≤ 3 %.

## Detector automático de máscaras frente a revisión manual
24 máscaras erróneas según la revisión manual; el detector halló 8 (recall 33,3 %, precisión 61,5 %).

## Alternativas probadas y descartadas
| Alternativa | Resultado (Top-5 especie, desarrollo) | Decisión |
|---|---|---|
| ViT-B/14 en vez de ViT-S/14 | +2,4 pp, IC95 [−0,7; +5,8], no concluyente; ~3,7 veces más lento | ViT-S |
| Con máscara (sin fondo) | peor en todas las combinaciones | sin máscara |
| 448 px en vez de 224 px | +1,0 pp, IC95 [−1,7; +3,7], no concluyente; ~6 veces más lento | 224 px |
| Re-ranking RL-Sim [43] | k = 2: 0,0 pp; k = 5: −3,4 pp (significativo) | no se usa |
| Base anterior (ViT-S, máscara, sin rotaciones) | 18,7 % (leave-one-out) → 22,8 % con la final | final |
