# Evidencia de analisis exploratorio (Scrums 26-31)

## 0. Dataset usado

Se usan los 1926 registros con salario publicado (de 2025 totales), salida de `limpieza_dataset.py` (Scrums 14-19), con las variables derivadas de `variables_derivadas.py` (Scrum 20).

## Scrum 26 - Analizar la distribucion salarial

- Media: $184,172 MXN/anio.
- Mediana: $152,400 MXN/anio.
- Rango intercuartil: $120,000 - $204,000 (la mitad central de las vacantes).
- Minimo: $60,000, Maximo: $1,440,000.
- La media esta por encima de la mediana -> distribucion sesgada a la derecha (hay vacantes con salarios muy altos que jalan el promedio hacia arriba). Esto justifica crear `log_salario` (Scrum 23).
- Grafica: `figures/01_distribucion_salarial.png`.

## Scrum 27 - Analizar salarios por experiencia (parcial)

Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura, Scrum 16-17), asi que no se puede analizar por anios de experiencia. Se usan dos aproximaciones derivadas del titulo del puesto (Scrum 20):

**Nivel jerarquico del puesto** (aproxima la experiencia/seniority que exige el puesto):
- Base: 1314 vacantes, media $155,015, mediana $138,003
- Tecnico: 98 vacantes, media $176,454, mediana $168,000
- Supervision: 98 vacantes, media $219,592, mediana $198,000
- Gerencial: 220 vacantes, media $237,853, mediana $186,000
- Profesional: 196 vacantes, media $305,536, mediana $309,366

Prueba: Kruskal-Wallis H = 440.7, p = < 0.001, epsilon^2 = 0.23 (efecto moderado) -> diferencias significativas (grupos con 5+ vacantes).

**Mencion explicita de experiencia en el titulo:**
- No menciona experiencia: 1834 vacantes, media $184,254, mediana $152,400
- Pide experiencia: 92 vacantes, media $182,539, mediana $156,000

Lectura: el nivel con mayor salario mediano es Profesional ($309,366) y el de menor, Base ($138,003). 92 vacantes con salario piden experiencia en el titulo. El analisis de la experiencia mencionada en la descripcion del puesto esta en el Scrum 30.
Grafica: `figures/09_salario_por_experiencia.png`.

## Scrum 28 - Analizar salarios por ubicacion

**Por estado** (32 estados, de menor a mayor mediana):
- Chiapas: 49 vacantes, media $190,702, mediana $132,000
- Estado de México: 47 vacantes, media $161,186, mediana $132,000
- Tabasco: 48 vacantes, media $176,320, mediana $132,000
- Ciudad de México: 48 vacantes, media $160,514, mediana $132,720
- Morelos: 87 vacantes, media $161,633, mediana $138,006
- Puebla: 49 vacantes, media $170,115, mediana $140,712
- Hidalgo: 140 vacantes, media $158,742, mediana $142,200
- Aguascalientes: 48 vacantes, media $173,705, mediana $144,000
- San Luis Potosí: 44 vacantes, media $179,523, mediana $144,000
- Michoacán: 48 vacantes, media $189,762, mediana $144,000
- Oaxaca: 48 vacantes, media $175,590, mediana $144,000
- Tlaxcala: 44 vacantes, media $158,382, mediana $144,000
- Sonora: 47 vacantes, media $181,447, mediana $145,272
- Guerrero: 289 vacantes, media $173,748, mediana $147,600
- Querétaro: 49 vacantes, media $211,886, mediana $150,000
- Veracruz: 49 vacantes, media $161,737, mediana $150,000
- Guanajuato: 48 vacantes, media $190,598, mediana $154,500
- Sinaloa: 93 vacantes, media $203,407, mediana $156,000
- Durango: 45 vacantes, media $193,536, mediana $159,000
- Quintana Roo: 46 vacantes, media $182,835, mediana $159,906
- Zacatecas: 45 vacantes, media $191,470, mediana $162,000
- Yucatán: 49 vacantes, media $193,695, mediana $164,448
- Nuevo León: 49 vacantes, media $190,063, mediana $165,000
- Colima: 49 vacantes, media $195,322, mediana $167,976
- Tamaulipas: 48 vacantes, media $245,411, mediana $168,000
- Jalisco: 46 vacantes, media $183,908, mediana $168,480
- Chihuahua: 46 vacantes, media $176,523, mediana $171,000
- Coahuila: 43 vacantes, media $204,612, mediana $174,000
- Baja California Sur: 47 vacantes, media $206,686, mediana $181,800
- Nayarit: 49 vacantes, media $212,413, mediana $182,400
- Campeche: 42 vacantes, media $231,007, mediana $182,700
- Baja California: 47 vacantes, media $213,955, mediana $187,716

- Prueba de Kruskal-Wallis entre estados: p = 0.0000 -> las diferencias salariales entre estados son estadisticamente significativas.
- **Guerrero** ocupa el lugar 14 de 32 (de menor a mayor mediana), con una mediana de $147,600 frente a $152,400 nacional.

**Ciudades de Guerrero** (5+ vacantes):
- Acapulco: 120 vacantes, media $177,680, mediana $148,800
- Chilpancingo: 78 vacantes, media $189,243, mediana $168,000
- Zihuatanejo de Azueta: 46 vacantes, media $163,450, mediana $147,684
- Iguala de la Independencia: 45 vacantes, media $146,931, mediana $122,256

- Kruskal-Wallis entre ciudades de Guerrero: p = 0.0672.
Grafica: `figures/02_salario_por_ciudad.png`. La comparacion entre estados con la ENOE esta en `log_enoe.md`.

## Scrum 29 - Analizar salarios por industria

- No especificado: 1060 vacantes, media $176,237, mediana $148,260
- Empleos en ventas: 393 vacantes, media $162,374, mediana $144,000
- Empleos en contabilidad y finanzas: 158 vacantes, media $176,372, mediana $168,000
- Empleos en educación: 100 vacantes, media $365,218, mediana $374,400
- Otros empleos: 63 vacantes, media $159,914, mediana $132,000
- Empleos en sanidad y salud: 55 vacantes, media $207,762, mediana $180,000
- Empleos en fabricación y manufactura: 33 vacantes, media $189,781, mediana $159,600
- Empleos en recursos humanos: 21 vacantes, media $173,692, mediana $168,000
- Empleos en atención al cliente: 14 vacantes, media $135,045, mediana $135,720
- Empleos en informática: 8 vacantes, media $377,999, mediana $326,997
- Empleos en hosteleria y restauración: 7 vacantes, media $158,059, mediana $150,000
- Empleos en marketing, publicidad y relaciones públicas: 6 vacantes, media $155,387, mediana $148,080
- Empleos en logística y almacén: 4 vacantes, media $195,000, mediana $186,000 (muestra muy chica)
- Empleos en tiendas: 3 vacantes, media $153,712, mediana $156,000 (muestra muy chica)
- Empleos en energía, petroleo y gas: 1 vacantes, media $96,000, mediana $96,000 (muestra muy chica)

Prueba: Kruskal-Wallis H = 214.3, p = < 0.001, epsilon^2 = 0.11 (efecto moderado) -> diferencias significativas (grupos con 5+ vacantes).

Grafica: `figures/03_salario_por_industria.png`. Industria con mayor mediana (5+ vacantes): Empleos en educación ($374,400). 'No especificado' es la categoria que Adzuna deja sin clasificar (1060 vacantes). Las vacantes de educacion de SuperProf (Guerrero) tienen salarios atipicamente altos (ver Scrum 45 y `log_enoe.md`).

## Scrum 30 - Analizar habilidades requeridas

Adzuna no entrega un campo estructurado de habilidades. La extraccion nacional si incluye un fragmento de la descripcion del puesto (~500 caracteres), por lo que se buscaron requisitos y habilidades con palabras clave en el **titulo y la descripcion** de las 1821 vacantes con salario que la tienen. La prueba de Mann-Whitney compara el salario de las vacantes que piden cada requisito con las que no (* = p < 0.05).

| Requisito | Vacantes | % | Mediana si se pide | Mediana si no | p (Mann-Whitney) |
|---|---|---|---|---|---|
| Ventas / trato con clientes | 1240 | 68% | $147,744 | $159,600 | 0.002 * |
| Experiencia previa | 1044 | 57% | $150,000 | $156,000 | 0.016 * |
| Disponibilidad (viajar/turnos) | 274 | 15% | $138,000 | $156,000 | < 0.001 * |
| Licenciatura / carrera profesional | 273 | 15% | $187,116 | $145,236 | < 0.001 * |
| Computacion / paqueteria office | 272 | 15% | $147,000 | $152,436 | 0.478 |
| Bachillerato / preparatoria | 227 | 12% | $138,000 | $156,000 | < 0.001 * |
| Licencia de manejo | 221 | 12% | $168,600 | $150,000 | < 0.001 * |
| Especialidad tecnica | 142 | 8% | $168,000 | $150,000 | 0.001 * |
| Idioma ingles | 102 | 6% | $356,800 | $147,600 | < 0.001 * |

Lectura: se asocian con salarios **mayores**: Idioma ingles, Especialidad tecnica, Licencia de manejo, Licenciatura / carrera profesional; con salarios **menores**: Bachillerato / preparatoria, Disponibilidad (viajar/turnos), Experiencia previa, Ventas / trato con clientes. Limitaciones: la descripcion esta truncada, por lo que un requisito no mencionado puede existir en el anuncio completo; la deteccion por palabras clave no distingue requisitos obligatorios de deseables. Un analisis mas fino requiere la descripcion completa y tecnicas de NLP (trabajo futuro).
Tabla: `reports/requisitos_salario.csv`. Grafica: `figures/11_requisitos_titulo.png`.

## Scrum 31 - Generar visualizaciones exploratorias

Graficas generadas en `reports/figures/`:
- `01_distribucion_salarial.png`: histograma del salario (Scrum 26).
- `02_salario_por_ciudad.png`: salario por ciudad (Scrum 28).
- `03_salario_por_industria.png`: salario mediano por industria (Scrum 29).
- `04_salario_por_tipo_empleo.png`: salario por tipo de empleo.
- `09_salario_por_experiencia.png`: salario por nivel jerarquico y mencion de experiencia (Scrum 27).
- `10_salario_por_area.png`: salario mediano por area funcional.
- `11_requisitos_titulo.png`: requisitos mencionados en el titulo y su salario (Scrum 30).

**Salario por tipo de empleo:**
- Medio tiempo: 23 vacantes, media $148,171, mediana $115,200
- No especificado: 900 vacantes, media $203,127, mediana $164,361
- Tiempo completo: 1003 vacantes, media $167,990, mediana $144,000

Prueba (tipo de empleo): Kruskal-Wallis H = 48.3, p = < 0.001, epsilon^2 = 0.03 (efecto pequeno) -> diferencias significativas (grupos con 5+ vacantes).

**Salario por area funcional:**
- Ventas y credito: 809 vacantes, media $169,031, mediana $144,000
- Logistica y transporte: 224 vacantes, media $156,336, mediana $144,000
- Otra area: 195 vacantes, media $176,578, mediana $144,000
- Tienda y atencion al cliente: 169 vacantes, media $158,214, mediana $138,000
- Administracion y profesional: 131 vacantes, media $211,623, mediana $180,000
- Mantenimiento y oficios: 106 vacantes, media $183,661, mediana $168,000
- Educacion: 94 vacantes, media $381,095, mediana $374,400
- Salud: 71 vacantes, media $214,484, mediana $180,000
- Alimentos y hospitalidad: 54 vacantes, media $177,253, mediana $148,800
- Produccion y manufactura: 33 vacantes, media $159,203, mediana $144,000
- Seguridad: 24 vacantes, media $156,773, mediana $144,000
- Tecnologia: 16 vacantes, media $309,358, mediana $246,000

Prueba (area funcional): Kruskal-Wallis H = 287.7, p = < 0.001, epsilon^2 = 0.15 (efecto moderado) -> diferencias significativas (grupos con 5+ vacantes).
