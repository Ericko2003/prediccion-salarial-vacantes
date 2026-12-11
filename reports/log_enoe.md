# Fuente complementaria: ENOE (INEGI), 2026 segundo trimestre

## Fuente y universo
- Archivo: datos abiertos ENOE 2026-2T, tabla SDEM (417,128 registros). URL: https://www.inegi.org.mx/contenidos/programas/enoe/15ymas/datosabiertos/2026/conjunto_de_datos_enoe_2026_2t_csv.zip
- Periodo: abril-junio 2026, que coincide con el periodo de publicacion de las vacantes (marzo-septiembre 2026).
- Universo: poblacion de 15+ anios residente con entrevista completa, ocupada, **subordinada y remunerada**,
  con ingreso reportado y **tiempo completo (35+ horas)**. Se usa el factor de expansion `fac_tri`.
- Tamanos de muestra: Guerrero 1,445, Acapulco 857,
  Chilpancingo 85 (Chilpancingo no es ciudad autorrepresentada en la
  ENOE; su cifra es solo indicativa).
- Limitacion de la ENOE: 31% de los asalariados no reporta ingreso; se excluyen.
- La ENOE y Adzuna **no se mezclan**: la ENOE mide lo que ganan los trabajadores; Adzuna, lo que ofrecen las vacantes.

## 1. Las vacantes frente al ingreso real (validacion externa)
| Vacantes | n | Mediana vacantes | Referencia ENOE | n ENOE | Mediana ENOE | Razon |
|---|---|---|---|---|---|---|
| Todas las vacantes (nacional) | 1926 | $152,400 | Nacional | 69883 | $129,000 | 1.18 |
| Vacantes de Guerrero | 289 | $147,600 | Guerrero | 1445 | $108,000 | 1.37 |
| Vacantes de Acapulco | 120 | $148,800 | Acapulco | 857 | $114,000 | 1.31 |
| Vacantes de Chilpancingo | 78 | $168,000 | Chilpancingo (municipio) | 85 | $108,360 | 1.55 |
| Vacantes de Guerrero sin SuperProf | 271 | $144,000 | Guerrero | 1445 | $108,000 | 1.33 |

- Salario minimo general 2026 (columna `salario` de la ENOE): $9,582 mensuales = $114,984 anuales.
- En Guerrero, 17% de las vacantes ofrece menos del salario minimo anual y 24% esta a +/-5% de el.
- Lectura: las vacantes ofrecen salarios mayores que el ingreso tipico de los asalariados. Esto es esperable (las
  vacantes en linea se concentran en empleo formal y urbano, y la ENOE incluye informalidad), pero tambien indica
  que el dataset **no representa a todo el mercado laboral**, sino al segmento que publica en linea. Asalariados
  formales vs. informales en Guerrero:
- Informal: mediana $103,200/anio (n=888)
- Formal: mediana $120,000/anio (n=557)
- Grafica: `figures/15_vacantes_vs_enoe.png` (Guerrero).

## 1b. Validacion externa por estado
Si las vacantes reflejan el mercado laboral, los estados donde la ENOE registra mayores ingresos tambien deberian
tener vacantes mejor pagadas. Correlacion de Spearman entre la mediana de las vacantes y la mediana ENOE de los
32 estados: **rho = 0.66 (p = 0.000)**. Hay una relacion positiva significativa: las vacantes si reflejan las diferencias salariales entre estados.
Razon vacantes/ENOE: mediana 1.24 (de 0.92 en Ciudad de México a 1.52 en Campeche); Guerrero: 1.37.
Grafica: `figures/25_vacantes_vs_enoe_por_estado.png`. Tabla por estado: `data/processed/enoe_total_estado.csv`.

## 2. Comparacion por grupo de ocupacion (Guerrero)
Cada vacante se asigno a uno de los grupos de ocupacion de la ENOE (`c_ocu11c`) a partir de su nivel
jerarquico y area funcional (ver `variables_derivadas.py`). La referencia es la mediana del grupo **en el estado de
la vacante**; si la muestra estatal del grupo es menor a 30, se usa la mediana nacional
(87% de las combinaciones estado-grupo tienen muestra estatal suficiente). Tabla completa:
`data/processed/enoe_ocupacion_estado.csv`.

| Grupo de ocupacion | Vacantes | Mediana vacantes | Mediana ENOE | Razon | Referencia |
|---|---|---|---|---|---|
| Comerciantes | 146 | $128,400 | $103,200 | 1.24 | Guerrero |
| Funcionarios y directivos | 36 | $163,200 | $240,000 | 0.68 | Nacional (muestra estatal < 30) |
| Profesionales y tecnicos | 27 | $168,000 | $180,000 | 0.93 | Guerrero |
| Operadores de transporte | 24 | $141,000 | $120,000 | 1.18 | Guerrero |
| Trabajadores de la educacion | 20 | $332,800 | $168,000 | 1.98 | Nacional (muestra estatal < 30) |
| Trabajadores en servicios personales | 17 | $120,000 | $96,000 | 1.25 | Guerrero |
| Trabajadores industriales, artesanos y ayudantes | 11 | $139,104 | $108,360 | 1.28 | Guerrero |
| Oficinistas | 6 | $162,000 | $120,000 | 1.35 | Guerrero |
| Trabajadores en proteccion y vigilancia | 2 | $123,000 | $168,000 | 0.73 | Nacional (muestra estatal < 30) |

Grafica: `figures/16_vacantes_vs_enoe_ocupacion.png`. Esta mediana de la ENOE se agrega al modelo como la
variable `ingreso_ref_enoe` (fuente externa, no usa el salario de la vacante, por lo que no hay fuga de informacion).

## 3. SuperProf frente a la ENOE
- Las 18 vacantes de SuperProf tienen una mediana anual de $332,800. Divididas entre 2,080 horas
  (40 h x 52 semanas) equivalen a **$160 por hora**, una tarifa tipica de clase particular.
- Los trabajadores de la educacion asalariados de tiempo completo en Guerrero ganan una mediana de
  $144,000/anio ($70 por hora; n=21, muestra chica). A nivel
  nacional la mediana del grupo es $168,000/anio.
- Conclusion: el salario anual de SuperProf es aproximadamente 2.3 veces el de la ENOE para
  educacion; lo mas probable es que Adzuna haya anualizado una tarifa por hora como si fuera tiempo completo.
  Se considera un sesgo de la fuente y se analiza su efecto en el analisis de sensibilidad.

## 4. Contexto para la experiencia (Scrums 27 y 46)
Adzuna no entrega experiencia. En la ENOE, el ingreso de los asalariados de Guerrero cambia asi con la edad
(aproximacion de la experiencia) y la escolaridad:

Por edad:
- 15 a 24: mediana $96,000/anio (n=271)
- 25 a 44: mediana $108,360/anio (n=719)
- 45 a 64: mediana $108,360/anio (n=407)
- 65 y mas: mediana $96,000/anio (n=47)

Por escolaridad:
- Hasta primaria (0-6): mediana $103,200/anio (n=274)
- Secundaria (7-9): mediana $103,200/anio (n=359)
- Media superior (10-12): mediana $103,200/anio (n=488)
- Superior (13+): mediana $120,000/anio (n=321)

Grafica: `figures/17_enoe_edad_escolaridad.png`.
Lectura: entre los asalariados de tiempo completo de Guerrero, el ingreso mediano cambia poco con la edad
(de $96,000 a $108,360) y la educacion superior se asocia con un ingreso
+16% mayor que hasta primaria. Es decir, en el mercado de Guerrero la
experiencia (aproximada por la edad) pesa poco en el ingreso mediano, y lo que mas lo distingue es el tipo de
ocupacion (seccion 2), lo cual es consistente con que el modelo se apoye mas en el nivel y el area del puesto.
