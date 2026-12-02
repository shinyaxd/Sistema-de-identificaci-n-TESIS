# IV. Resultados

## Análisis general: exactitud Top-K por género (leave-one-out)

### Tabla 1. Exactitud Top-K por género sobre todas las imágenes de la base (leave-one-out)

| K | Aciertos | Exactitud (%) | IC95 inf (%) | IC95 sup (%) | Azar (%) | Veces sobre el azar |
|---|---|---|---|---|---|---|
| 5 | 202 de 540 | 37,4 | 33,3 | 41,9 | 2,6 | 14,6 |
| 10 | 250 de 540 | 46,3 | 42,2 | 50,6 | 5,1 | 9,2 |
| 15 | 282 de 540 | 52,2 | 48,1 | 56,5 | 7,4 | 7,0 |
| 20 | 311 de 540 | 57,6 | 53,3 | 61,7 | 9,8 | 5,9 |

*Nota.* Se evaluaron las 540 de 689 imágenes cuyo género tiene al menos otra imagen en la base. IC95 por bootstrap (2000 remuestreos). «Azar» = exactitud esperada si las K especies candidatas se eligieran al azar.

### Figura 1

![Figura 1](figura_01_curva_topk_genero.png)

*Figura 1.* Exactitud Top-K por género según el número de candidatos K (leave-one-out, n = 540 consultas). La línea punteada indica la exactitud esperada por azar.

**Interpretación.** La exactitud Top-K por género indica el porcentaje de consultas en las que al menos una de las K especies candidatas pertenece al mismo género que el grano consultado. Sobre 540 consultas, el sistema alcanzó 37,4 % con 5 candidatos, 46,3 % con 10, 52,2 % con 15 y 57,6 % con 20. Es decir, al mostrar 20 candidatos, en 58 de cada 100 consultas el género correcto aparece en la lista. La exactitud aumenta con K porque se amplía la lista que revisa el especialista. En todos los casos supera ampliamente al azar (2,6 % a 9,8 %), entre 6 y 15 veces más, por lo que los aciertos no son casuales. Con 20 candidatos, el especialista revisa una lista corta en lugar de los 324 géneros de la base.

## Análisis de ejemplos específicos (leave-one-out)

### Consulta: *Bunchosia armeniaca* (la especie correcta aparece entre los 5 primeros candidatos)

Imagen consultada: `Bunchosia armeniaca/Bunchosia armeniaca_vista ecuatorial.JPG`

### Figura 2

![Figura 2](figura_02_ejemplo_Bunchosia_armeniaca.png)

*Figura 2.* Consulta de *Bunchosia armeniaca* (izquierda) y sus 10 primeros candidatos; la especie correcta aparece en la posición 1 y el primer candidato de su género, en la posición 1. La imagen consultada se excluye de la búsqueda (leave-one-out). ★ = misma especie; el color del borde indica el género (mismo color = mismo género). Bajo cada candidato: similitud coseno y su valor en la escala de la aplicación. Aumento del microscopio: [completar].

### Tabla 2. Candidatos de la consulta *Bunchosia armeniaca*

| Posición | Especie candidata | Género | Coseno | Similitud en la app (%) | Mismo género | Misma especie |
|---|---|---|---|---|---|---|
| 1 | Bunchosia armeniaca | Bunchosia | 0,648 | 82,4 | ✓ | ✓ |
| 2 | Erodium malacoides | Erodium | 0,529 | 76,4 |  |  |
| 3 | Erodium cicutarium | Erodium | 0,476 | 73,8 |  |  |
| 4 | Euphorbia viridis | Euphorbia | 0,397 | 69,9 |  |  |
| 5 | Citrus limon | Citrus | 0,395 | 69,8 |  |  |
| 6 | Pectocarya anomala | Pectocarya | 0,386 | 69,3 |  |  |
| 7 | Allionia incarnata | Allionia | 0,371 | 68,6 |  |  |
| 8 | Passiflora tripartita | Passiflora | 0,367 | 68,3 |  |  |
| 9 | Dictyophragmus englerianus | Dictyophragmus | 0,362 | 68,1 |  |  |
| 10 | Olea europaea | Olea | 0,345 | 67,2 |  |  |

*Nota.* Posición del primer candidato del mismo género: 1; de la misma especie: 1. Acierto por género → Top-5: sí · Top-10: sí · Top-15: sí · Top-20: sí.

### Consulta: *Bidens exigua* (falla la especie, pero el género aparece entre los 5 primeros candidatos)

Imagen consultada: `Bidens exigua/Bidens exigua_VISTA POLAR.JPG`

### Figura 3

![Figura 3](figura_03_ejemplo_Bidens_exigua.png)

*Figura 3.* Consulta de *Bidens exigua* (izquierda) y sus 10 primeros candidatos; la especie correcta no aparece entre los 10 candidatos y el primer candidato de su género, en la posición 1. La imagen consultada se excluye de la búsqueda (leave-one-out). ★ = misma especie; el color del borde indica el género (mismo color = mismo género). Bajo cada candidato: similitud coseno y su valor en la escala de la aplicación. Aumento del microscopio: [completar].

### Tabla 3. Candidatos de la consulta *Bidens exigua*

| Posición | Especie candidata | Género | Coseno | Similitud en la app (%) | Mismo género | Misma especie |
|---|---|---|---|---|---|---|
| 1 | Bidens pilosa | Bidens | 0,903 | 95,2 | ✓ |  |
| 2 | Galinsoga caligensis | Galinsoga | 0,897 | 94,9 |  |  |
| 3 | Jaegeria hirta | Jaegeria | 0,883 | 94,1 |  |  |
| 4 | Diplostephium meyenii | Diplostephium | 0,812 | 90,6 |  |  |
| 5 | Enydra sessilifolia - CRMP 025 | Enydra | 0,812 | 90,6 |  |  |
| 6 | Viguiera weberbaueri | Viguiera | 0,811 | 90,6 |  |  |
| 7 | Wedelia latifolia | Wedelia | 0,789 | 89,4 |  |  |
| 8 | Coreopsis fasciculata | Coreopsis | 0,771 | 88,6 |  |  |
| 9 | Viguiera pazensis | Viguiera | 0,765 | 88,2 |  |  |
| 10 | Verbesina saubinetioides | Verbesina | 0,740 | 87,0 |  |  |

*Nota.* Posición del primer candidato del mismo género: 1; de la misma especie: 30. Acierto por género → Top-5: sí · Top-10: sí · Top-15: sí · Top-20: sí.

### Consulta: *Acalypha macrostachya* (ni la especie ni el género aparecen entre los 20 primeros candidatos)

Imagen consultada: `Acalypha macrostachya/Acalypha macrostachya_vista ecuatorial.JPG`

### Figura 4

![Figura 4](figura_04_ejemplo_Acalypha_macrostachya.png)

*Figura 4.* Consulta de *Acalypha macrostachya* (izquierda) y sus 10 primeros candidatos; la especie correcta no aparece entre los 10 candidatos, ni ninguna especie de su género. La imagen consultada se excluye de la búsqueda (leave-one-out). ★ = misma especie; el color del borde indica el género (mismo color = mismo género). Bajo cada candidato: similitud coseno y su valor en la escala de la aplicación. Aumento del microscopio: [completar].

### Tabla 4. Candidatos de la consulta *Acalypha macrostachya*

| Posición | Especie candidata | Género | Coseno | Similitud en la app (%) | Mismo género | Misma especie |
|---|---|---|---|---|---|---|
| 1 | Sporobolus virginicus | Sporobolus | 0,675 | 83,8 |  |  |
| 2 | Celtis dichotoma | Celtis | 0,626 | 81,3 |  |  |
| 3 | Pennisetum purpureum | Pennisetum | 0,597 | 79,8 |  |  |
| 4 | Imperata minutiflora | Imperata | 0,577 | 78,8 |  |  |
| 5 | Cynodon dactylon | Cynodon | 0,536 | 76,8 |  |  |
| 6 | Stipa ichu | Stipa | 0,527 | 76,3 |  |  |
| 7 | Paspalidium geminatum | Paspalidium | 0,506 | 75,3 |  |  |
| 8 | Paspalum polyphyllum | Paspalum | 0,505 | 75,2 |  |  |
| 9 | Saccharum officinarum | Saccharum | 0,495 | 74,7 |  |  |
| 10 | Paspalum vaginatum | Paspalum | 0,487 | 74,3 |  |  |

*Nota.* Posición del primer candidato del mismo género: 101; de la misma especie: 101. Acierto por género → Top-5: no · Top-10: no · Top-15: no · Top-20: no.
