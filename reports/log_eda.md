# Evidencia de analisis exploratorio (EDA)

## 0. Dataset usado

Se usan los 113 registros con salario publicado (de 177 totales), salida de `limpieza_dataset.py` (Scrums 14-19).

## Scrum 25 (tablero) - Analizar la distribucion salarial

- Media: $191,694 MXN/anio.
- Mediana: $156,000 MXN/anio.
- Minimo: $24,000, Maximo: $582,400.
- La media esta por encima de la mediana -> distribucion sesgada a la derecha (hay vacantes con salarios muy altos que jalan el promedio hacia arriba). Esto confirma que usar `log_salario` (Scrum 23) es una buena idea para el modelado.
- Grafica: `figures/01_distribucion_salarial.png`.

## Scrum 27 (tablero) - Analizar salarios por ubicacion

- Acapulco: 78 vacantes, media $186,196, mediana $149,400
- Chilpancingo: 35 vacantes, media $203,946, mediana $168,000

Grafica: `figures/02_salario_por_ciudad.png`. Con tan pocas vacantes de Chilpancingo (comparado con Acapulco), esta comparacion es preliminar: no alcanza todavia para afirmar con seguridad que una ciudad paga mejor que otra.

## Scrum 29 (tablero) - Generar visualizaciones exploratorias

Dos graficas adicionales:
- `figures/03_salario_por_industria.png`: salario mediano por industria (top 8 industrias con mas vacantes).
- `figures/04_salario_por_tipo_empleo.png`: salario por tipo de empleo (tiempo completo / medio tiempo / no especificado).

## Pendientes bloqueados (no se inventa informacion)

- **Scrum 26 - Analizar salarios por experiencia**: NO se puede hacer. Adzuna no entrega `experiencia_requerida_anios` en ningun registro (0% de cobertura, confirmado en Scrum 20). Se necesita otra fuente que si traiga este dato, o extraerlo del texto del titulo/descripcion con NLP en un sprint futuro.
- **Scrum 28 - Analizar habilidades requeridas**: NO se puede hacer. Adzuna no expone un campo de habilidades/requisitos estructurado; la descripcion completa del puesto se descarto desde `campos_requeridos.md` (Scrum 10) por requerir NLP fuera del alcance actual.
