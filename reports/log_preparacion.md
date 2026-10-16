# Evidencia de preparacion de datos para modelado (Scrums 20-25)

## 0. Carga del dataset limpio

Se cargaron 177 registros desde `dataset_limpio_adzuna.csv` (salida de Scrums 14-19, limpieza_dataset.py).

## Scrum 20 - Seleccionar variables relevantes

Se evaluo la cobertura REAL de cada variable predictora definida en `campos_requeridos.md`, no solo si estaba en el diseno teorico.

**Variables que SI se usan como features:**
- `industria`: 55% de cobertura real, 9 valor(es) distinto(s) -> SE USA
- `ubicacion_ciudad`: 100% de cobertura real, 2 valor(es) distinto(s) -> SE USA
- `tipo_empleo`: 70% de cobertura real, 3 valor(es) distinto(s) -> SE USA

**Variables que se DESCARTAN** (sin informacion real en los datos recolectados de Adzuna, aunque esten en el diseno original):
- `ubicacion_estado`: 100% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `modalidad`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `nivel_puesto`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `nivel_educativo_requerido`: 0% de cobertura real, 1 valor(es) distinto(s) -> SE DESCARTA
- `experiencia_requerida_anios`: 0% de cobertura real, 0 valor(es) distinto(s) -> SE DESCARTA

Motivo: Adzuna no expone `modalidad`, `nivel_puesto`, `nivel_educativo_requerido` ni `experiencia_requerida_anios` en su API publica; quedaron en 'No especificado' o vacias al 100% desde la etapa de limpieza (Scrum 16-17). Usar una columna constante como feature no aporta nada al modelo y se descarta explicitamente en vez de dejarla por inercia. Esto es una limitacion de la fuente de datos, documentada tambien en `analisis_fuentes_datos.md`, y queda pendiente resolverse complementando con otra fuente (ENOE/INEGI) en un sprint futuro.

## Scrum 23 - Procesar la informacion salarial

- Registros con salario publicado (usables para entrenar): 113 de 177 (64%).
- Los 64 registros sin salario se excluyen del modelo (ya se usaron solo para el analisis de cobertura del Scrum 19).
- Se crea tambien `log_salario` (logaritmo de `salario_promedio` + 1): los salarios tienen distribucion sesgada a la derecha (unos pocos valores muy altos), y transformarlos a escala logaritmica suele ayudar a que Random Forest / XGBoost entrenen mejor. Se deja como columna adicional, no se descarta la original, para poder comparar ambas versiones del modelo en el sprint de modelado.
- Rango de `salario_promedio` en estos 113 registros: $24,000 - $582,400 MXN (promedio $191,694).

## Scrum 21 - Estandarizar las variables

Variables numericas seleccionadas para escalar: (ninguna, ver Scrum 20).
Se usa `StandardScaler` (resta la media, divide entre la desviacion estandar), que es el metodo estandar antes de entrenar modelos que combinan variables numericas y categoricas. El pipeline queda armado y lista para usarse en cuanto haya una variable numerica real (por ejemplo, si se complementa con experiencia desde ENOE/INEGI).

## Scrum 22 - Transformar variables categoricas

Variables categoricas codificadas con `OneHotEncoder`: ['industria', 'ubicacion_ciudad', 'tipo_empleo'].
Se eligio one-hot (una columna binaria por categoria) en vez de codificacion ordinal porque estas variables no tienen un orden natural (ej. 'industria' no es mayor o menor que otra). `handle_unknown='ignore'` evita que el pipeline truene si en el futuro aparece una categoria nueva que no estaba en el entrenamiento.

## Scrum 24 - Preparar las caracteristicas del dataset

- Matriz de entrada (`X`) antes de transformar: 113 filas x 3 columnas (industria, ubicacion_ciudad, tipo_empleo).
- Matriz final (`X_transformado`), despues de escalar + one-hot: 113 filas x 13 columnas.
- Variable objetivo (`y`): `salario_promedio` (y su version `y_log` en escala logaritmica).
- Columnas finales generadas: ['industria_Empleos en contabilidad y finanzas', 'industria_Empleos en educación', 'industria_Empleos en fabricación y manufactura', 'industria_Empleos en recursos humanos', 'industria_Empleos en sanidad y salud', 'industria_Empleos en ventas', 'industria_No especificado', 'industria_Otros empleos', 'ubicacion_ciudad_Acapulco', 'ubicacion_ciudad_Chilpancingo', 'tipo_empleo_Medio tiempo', 'tipo_empleo_No especificado', 'tipo_empleo_Tiempo completo']

## Scrum 25 - Dividir los datos para entrenamiento

- Division 80/20 con `random_state=42` (reproducible).
- Entrenamiento: 90 registros.
- Prueba: 23 registros.
- Con solo 113 registros utilizables, el set de prueba queda chico (23 filas): es una limitacion real a reportar, no se puede evaluar el modelo con mucha confianza hasta tener mas datos (mas paginas/ciudades de Adzuna, o complementar con otra fuente). Se documenta aqui para que no se presente como si fuera un dataset grande.
