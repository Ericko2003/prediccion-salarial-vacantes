# Evidencia de recoleccion de vacantes (Scrums 11-13)

Fecha de extraccion: 2026-12-08. Fuente: API publica de Adzuna (Mexico), consulta por estado.
Criterio: solo vacantes con salario (parametro salary_min=1);
hasta 1 paginas de 50 vacantes por estado; 41 peticiones realizadas.

## Scrum 11-12 - Recolectar y consolidar
- Registros descargados: 1950; despues de quitar ids repetidos: 1950.
- Descartadas por no pertenecer al estado consultado (municipios homonimos, p. ej. Guerrero, Chihuahua): 0.
- Guerrero, Hidalgo, Morelos y Sinaloa se consultaron por sus ciudades principales: Guerrero: Acapulco,Chilpancingo,Iguala,Zihuatanejo; Hidalgo: Pachuca,Tulancingo,Tula de Allende; Morelos: Cuernavaca,Cuautla,Jiutepec; Sinaloa: Culiacán,Mazatlán,Los Mochis.
- Archivo: `data/raw/adzuna/vacantes_mexico_adzuna_2026-12-08.csv` (mismas 20 columnas del dataset de Guerrero + salario_es_estimado,
  estado_consulta, descripcion, tipo_contrato, url).

## Scrum 13 - Revisar la cantidad de registros
- Vacantes con salario: 1950 (100%).
- De ellas, con salario **estimado por Adzuna**: 0%; publicado por el empleador: 100%.

| Estado consultado | Vacantes descargadas | Disponibles en Adzuna |
|---|---|---|
| Aguascalientes | 50 | 836 |
| Baja California | 50 | 1796 |
| Baja California Sur | 50 | 714 |
| Campeche | 50 | 192 |
| Chiapas | 50 | 1262 |
| Chihuahua | 50 | 962 |
| Ciudad de México | 50 | 29157 |
| Coahuila | 50 | 1870 |
| Colima | 50 | 287 |
| Durango | 50 | 204 |
| Estado de México | 50 | 19482 |
| Guanajuato | 50 | 103 |
| Guerrero | 200 | 769 |
| Hidalgo | 150 | 712 |
| Jalisco | 50 | 11829 |
| Michoacán | 50 | 1644 |
| Morelos | 100 | 674 |
| Nayarit | 50 | 419 |
| Nuevo León | 50 | 7179 |
| Oaxaca | 50 | 1694 |
| Puebla | 50 | 2230 |
| Querétaro | 50 | 3290 |
| Quintana Roo | 50 | 2014 |
| San Luis Potosí | 50 | 1106 |
| Sinaloa | 100 | 874 |
| Sonora | 50 | 1543 |
| Tabasco | 50 | 588 |
| Tamaulipas | 50 | 1125 |
| Tlaxcala | 50 | 91 |
| Veracruz | 50 | 748 |
| Yucatán | 50 | 2300 |
| Zacatecas | 50 | 146 |
