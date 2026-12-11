# Evidencia de preparacion de datos para modelado (Scrums 20-25)

## 0. Carga del dataset limpio

Se cargaron 2025 registros desde `dataset_limpio_adzuna.csv` (salida de Scrums 14-19, limpieza_dataset.py).

## Scrum 20 (ampliacion) - Variables derivadas

Para ampliar el modelo mas alla de 3 variables se agregaron 10 variables nuevas:

- 9 derivadas de los datos de Adzuna con reglas deterministas (palabras clave del titulo, conteo por empresa y diferencia de fechas). No se inventan datos: si el titulo no menciona algo, la variable queda en su categoria por defecto o en 0.
- 1 de una fuente externa, la ENOE 2026-2T del INEGI: el ingreso mediano del grupo de ocupacion al que corresponde el puesto (ver `log_enoe.md`).

- `nivel_jerarquico`: Nivel del puesto segun palabras clave del titulo (Gerencial, Supervision, Profesional, Tecnico, Base).
  Distribucion: Base (1388), Gerencial (229), Profesional (201), Supervision (107), Tecnico (100)
- `area_funcional`: Area de trabajo segun palabras clave del titulo (ventas/credito, educacion, salud, logistica, etc.).
  Distribucion: Ventas y credito (836), Logistica y transporte (232), Otra area (228), Tienda y atencion al cliente (183), Administracion y profesional (131), Mantenimiento y oficios (108), Educacion (94), Salud (79), Alimentos y hospitalidad (58), Produccion y manufactura (34), Seguridad (24), Tecnologia (18)
- `menciona_experiencia`: 1 si el titulo pide experiencia explicitamente.
  Distribucion: 95 de 2025 vacantes con valor 1
- `es_temporal`: 1 si el titulo indica empleo temporal / por tiempo definido.
  Distribucion: 18 de 2025 vacantes con valor 1
- `menciona_comisiones`: 1 si el titulo menciona comisiones, bonos o sueldo base + comisiones.
  Distribucion: 62 de 2025 vacantes con valor 1
- `requiere_titulo_profesional`: 1 si el puesto implica carrera profesional (ingeniero, abogado, medico, contador, etc.).
  Distribucion: 80 de 2025 vacantes con valor 1
- `n_vacantes_empresa`: Numero de vacantes publicadas por la misma empresa en el dataset (indicador de tamano/volumen de contratacion).
  Distribucion: min 1, mediana 6, max 95
- `dias_publicada`: Dias entre la fecha de publicacion y la fecha de extraccion (antiguedad del anuncio).
  Distribucion: min 0, mediana 24, max 360
- `palabras_titulo`: Numero de palabras del titulo del puesto (nivel de detalle del anuncio).
  Distribucion: min 1, mediana 5, max 21
- `ingreso_ref_enoe`: Ingreso anual mediano (ENOE 2026-2T) del grupo de ocupacion del puesto en su estado (nacional si la muestra estatal es menor a 30). Fuente externa.
  Distribucion: min 77400.0, mediana 120000, max 361200.0

Total de variables predictoras: 13 (5 categoricas: industria, ubicacion_estado, tipo_empleo, nivel_jerarquico, area_funcional; 8 numericas/binarias: menciona_experiencia, es_temporal, menciona_comisiones, requiere_titulo_profesional, n_vacantes_empresa, dias_publicada, palabras_titulo, ingreso_ref_enoe).

## Scrum 20 - Seleccionar variables relevantes

Se evaluo la cobertura REAL de cada variable predictora definida en `campos_requeridos.md`, no solo si estaba en el diseno teorico.

**Variables que SI se usan como features:**
- `industria`: 44% de cobertura real, 15 valor(es) distinto(s) -> SE USA
- `ubicacion_estado`: 100% de cobertura real, 32 valor(es) distinto(s) -> SE USA
- `tipo_empleo`: 52% de cobertura real, 3 valor(es) distinto(s) -> SE USA

**Variables que se DESCARTAN** (sin informacion real en los datos recolectados de Adzuna, aunque esten en el diseno original):
- `modalidad`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `nivel_puesto`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `nivel_educativo_requerido`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `experiencia_requerida_anios`: 0% de cobertura real, 0 valor(es) distinto(s) -> SE DESCARTA
- `ubicacion_ciudad`: 100% de cobertura real, 197 valor(es) distinto(s) -> SE DESCARTA

Motivo: Adzuna no expone `modalidad`, `nivel_puesto`, `nivel_educativo_requerido` ni `experiencia_requerida_anios` en su API publica; quedaron en 'No especificado' o vacias al 100% desde la etapa de limpieza (Scrum 16-17). Usar una columna constante como feature no aporta nada al modelo y se descarta explicitamente en vez de dejarla por inercia. Esto es una limitacion de la fuente de datos; se compensa en parte con variables derivadas del titulo y con la ENOE/INEGI (ver ampliacion abajo).

`ubicacion_ciudad` si tiene informacion, pero con 197 ciudades distintas (la mayoria con muy pocas vacantes) se descarta para el modelo: la ubicacion entra como `ubicacion_estado` (32 estados).

## Scrum 23 - Procesar la informacion salarial

- Registros con salario publicado (usables para entrenar): 1926 de 2025 (95%).
- Los 99 registros sin salario se excluyen del modelo (ya se usaron solo para el analisis de cobertura del Scrum 19).
- Se crea tambien `log_salario` (logaritmo de `salario_promedio` + 1): los salarios tienen distribucion sesgada a la derecha (unos pocos valores muy altos), y transformarlos a escala logaritmica suele ayudar a que Random Forest / XGBoost entrenen mejor. Se deja como columna adicional, no se descarta la original, para poder comparar ambas versiones del modelo en el sprint de modelado.
- Rango de `salario_promedio` en estos 1926 registros: $60,000 - $1,440,000 MXN (promedio $184,172).

## Scrum 21 - Estandarizar las variables

Variables numericas seleccionadas para escalar: ['menciona_experiencia', 'es_temporal', 'menciona_comisiones', 'requiere_titulo_profesional', 'n_vacantes_empresa', 'dias_publicada', 'palabras_titulo', 'ingreso_ref_enoe'].
Se usa `StandardScaler` (resta la media, divide entre la desviacion estandar), que es el metodo estandar antes de entrenar modelos que combinan variables numericas y categoricas. Las variables numericas provienen de la ingenieria de caracteristicas (Scrum 20, ampliacion); las binarias (0/1) tambien se escalan para mantener un solo tratamiento numerico. El preprocesador ajustado se guarda en `models/preprocesador.joblib` para transformar vacantes nuevas al predecir.

## Scrum 22 - Transformar variables categoricas

Variables categoricas codificadas con `OneHotEncoder`: ['industria', 'ubicacion_estado', 'tipo_empleo', 'nivel_jerarquico', 'area_funcional'].
Se eligio one-hot (una columna binaria por categoria) en vez de codificacion ordinal porque estas variables no tienen un orden natural (ej. 'industria' no es mayor o menor que otra). `handle_unknown='ignore'` evita que el pipeline truene si en el futuro aparece una categoria nueva que no estaba en el entrenamiento.

## Scrum 24 - Preparar las caracteristicas del dataset

- Matriz de entrada (`X`) antes de transformar: 1926 filas x 13 columnas (menciona_experiencia, es_temporal, menciona_comisiones, requiere_titulo_profesional, n_vacantes_empresa, dias_publicada, palabras_titulo, ingreso_ref_enoe, industria, ubicacion_estado, tipo_empleo, nivel_jerarquico, area_funcional).
- Matriz final (`X_transformado`), despues de escalar + one-hot: 1926 filas x 75 columnas.
- Variable objetivo (`y`): `salario_promedio` (y su version `y_log` en escala logaritmica).
- Columnas finales generadas: ['menciona_experiencia', 'es_temporal', 'menciona_comisiones', 'requiere_titulo_profesional', 'n_vacantes_empresa', 'dias_publicada', 'palabras_titulo', 'ingreso_ref_enoe', 'industria_Empleos en atención al cliente', 'industria_Empleos en contabilidad y finanzas', 'industria_Empleos en educación', 'industria_Empleos en energía, petroleo y gas', 'industria_Empleos en fabricación y manufactura', 'industria_Empleos en hosteleria y restauración', 'industria_Empleos en informática', 'industria_Empleos en logística y almacén', 'industria_Empleos en marketing, publicidad y relaciones públicas', 'industria_Empleos en recursos humanos', 'industria_Empleos en sanidad y salud', 'industria_Empleos en tiendas', 'industria_Empleos en ventas', 'industria_No especificado', 'industria_Otros empleos', 'ubicacion_estado_Aguascalientes', 'ubicacion_estado_Baja California', 'ubicacion_estado_Baja California Sur', 'ubicacion_estado_Campeche', 'ubicacion_estado_Chiapas', 'ubicacion_estado_Chihuahua', 'ubicacion_estado_Ciudad de México', 'ubicacion_estado_Coahuila', 'ubicacion_estado_Colima', 'ubicacion_estado_Durango', 'ubicacion_estado_Estado de México', 'ubicacion_estado_Guanajuato', 'ubicacion_estado_Guerrero', 'ubicacion_estado_Hidalgo', 'ubicacion_estado_Jalisco', 'ubicacion_estado_Michoacán', 'ubicacion_estado_Morelos', 'ubicacion_estado_Nayarit', 'ubicacion_estado_Nuevo León', 'ubicacion_estado_Oaxaca', 'ubicacion_estado_Puebla', 'ubicacion_estado_Querétaro', 'ubicacion_estado_Quintana Roo', 'ubicacion_estado_San Luis Potosí', 'ubicacion_estado_Sinaloa', 'ubicacion_estado_Sonora', 'ubicacion_estado_Tabasco', 'ubicacion_estado_Tamaulipas', 'ubicacion_estado_Tlaxcala', 'ubicacion_estado_Veracruz', 'ubicacion_estado_Yucatán', 'ubicacion_estado_Zacatecas', 'tipo_empleo_Medio tiempo', 'tipo_empleo_No especificado', 'tipo_empleo_Tiempo completo', 'nivel_jerarquico_Base', 'nivel_jerarquico_Gerencial', 'nivel_jerarquico_Profesional', 'nivel_jerarquico_Supervision', 'nivel_jerarquico_Tecnico', 'area_funcional_Administracion y profesional', 'area_funcional_Alimentos y hospitalidad', 'area_funcional_Educacion', 'area_funcional_Logistica y transporte', 'area_funcional_Mantenimiento y oficios', 'area_funcional_Otra area', 'area_funcional_Produccion y manufactura', 'area_funcional_Salud', 'area_funcional_Seguridad', 'area_funcional_Tecnologia', 'area_funcional_Tienda y atencion al cliente', 'area_funcional_Ventas y credito']

## Scrum 25 - Dividir los datos para entrenamiento

- Division 80/20 con `random_state=42` (reproducible), estratificada para que Guerrero (estado foco) tenga la misma proporcion en entrenamiento y prueba.
- Entrenamiento: 1540 registros.
- Prueba: 386 registros (57 aprox. de Guerrero).
- Ademas del conjunto de prueba, los resultados se confirman con validacion cruzada repetida (`validacion_investigacion.py`), que usa todos los registros y da intervalos de confianza.
