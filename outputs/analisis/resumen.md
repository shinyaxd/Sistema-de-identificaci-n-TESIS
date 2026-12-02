# Resumen del análisis (facebook/dinov2-small, orientaciones = 4)
> Familias tomadas de taxonomia_borrador.csv: pendiente de validación por el especialista.
## Colección
- 689 imágenes, 503 especies, 324 géneros, 95 familias.
- Especies con 1 imagen: 325; con 2: 176; con 3 o más: 2.
- Familias más representadas: Asteraceae (128 img), Solanaceae (55 img), Poaceae (47 img), Malvaceae (33 img), Boraginaceae (23 img)

## Exactitud Top-k (leave-one-out, consultas evaluables)
- Género: Top-1 20,7 % (azar 0,5 %); Top-5 37,4 % (azar 2,6 %); Top-10 46,3 % (azar 5,1 %); Top-15 52,2 % (azar 7,4 %); Top-20 57,6 % (azar 9,8 %)
- Especie: Top-1 12,6 % (azar 0,2 %); Top-5 22,8 % (azar 1,0 %); Top-10 27,2 % (azar 2,0 %); Top-15 31,9 % (azar 3,0 %); Top-20 34,1 % (azar 4,0 %)
- Familia: Top-1 44,9 % (azar 5,5 %); Top-5 63,4 % (azar 21,5 %); Top-10 69,9 % (azar 33,8 %); Top-15 74,7 % (azar 41,7 %); Top-20 78,6 % (azar 47,4 %)

## Por grupo
- Mejor familia (Top-20 género): Cactaceae 100,0 %; peor: Loasaceae 25,0 %.
- Géneros con 2 imágenes: Top-20 40,0 % (n = 210).
- Géneros con 3-5 imágenes: Top-20 55,7 % (n = 192).
- Géneros con 6-10 imágenes: Top-20 85,3 % (n = 95).
- Géneros con más de 10 imágenes: Top-20 90,7 % (n = 43).

## Espacio euclidiano
- Misma especie: coseno medio 0,400 (distancia euclidiana media 1,055).
- Mismo género, otra especie: coseno medio 0,251 (distancia euclidiana media 1,204).
- Otro género: coseno medio 0,001 (distancia euclidiana media 1,405).

## Ejemplos específicos
- Ejemplo 1 (la especie correcta aparece entre los 5 primeros candidatos): *Bunchosia armeniaca*, género en la posición 1, especie en la posición 1
- Ejemplo 2 (falla la especie, pero el género aparece entre los 5 primeros candidatos): *Bidens exigua*, género en la posición 1, especie en la posición 30
- Ejemplo 3 (ni la especie ni el género aparecen entre los 20 primeros candidatos): *Acalypha macrostachya*, género en la posición 101, especie en la posición 101

## Funcionamiento
- Completion rate 99,85 % (688/689); tiempo 7,04 ± 1,07 s.