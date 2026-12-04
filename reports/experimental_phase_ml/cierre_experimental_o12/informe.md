# Cierre experimental O12

## Resumen ejecutivo

No se alcanzó el objetivo 1X2 de 60%. Las temporadas 2021–2023 ya se consultaron en varias etapas; estos resultados son evidencia exploratoria, no una prueba independiente intacta. No se utilizó 2025.

O12: 9 candidatos, 1140 predicciones únicas por candidato y 100% de cobertura. 16/16 archivos operativos idénticos antes, después y ahora. Sin advertencias de convergencia registradas.

## Auditoría O12

| Candidato | Accuracy | F1 macro global | Recall empate | Balanced accuracy | Log loss | Brier multiclase |
|---|---:|---:|---:|---:|---:|---:|
| over_under_o12_position_full | 52.63% | 51.89% | — | 51.91% | 0.699 | 0.506 |
| btts_o12_position_full | 50.61% | 49.39% | — | 49.63% | 0.702 | 0.508 |
| 1x2_o9_players_full | 50.26% | 47.54% | 33.46% | 47.52% | 1.002 | 0.597 |
| 1x2_o12_position_full | 49.12% | 46.09% | 29.96% | 45.93% | 1.004 | 0.599 |
| 1x2_o12_position_decay730 | 49.04% | 45.97% | 29.57% | 45.83% | 1.006 | 0.601 |
| 1x2_o12_position_decay365 | 48.42% | 45.71% | 31.13% | 45.64% | 1.012 | 0.605 |
| 1x2_o12_position_decay180 | 47.19% | 44.91% | 31.52% | 45.07% | 1.032 | 0.618 |
| 1x2_o12_position_recent730 | 46.75% | 45.08% | 33.85% | 45.46% | 1.037 | 0.619 |
| 1x2_o12_position_recent365 | 42.19% | 41.33% | 36.58% | 41.80% | 1.087 | 0.654 |

F1 macro global se recalculó con las 1140 predicciones; el F1 del archivo original puede ser la media de tres F1 por corte. Las matrices y métricas por clase están en `auditoria_o12.json`.

### Double Chance O12

| Procedimiento 1X2 de origen | Aciertos | Cobertura |
|---|---:|---:|
| 1x2_o9_players_full | 894/1140 | 78.42% |
| 1x2_o12_position_full | 881/1140 | 77.28% |
| 1x2_o12_position_recent365 | 845/1140 | 74.12% |
| 1x2_o12_position_recent730 | 861/1140 | 75.53% |
| 1x2_o12_position_decay180 | 873/1140 | 76.58% |
| 1x2_o12_position_decay365 | 875/1140 | 76.75% |
| 1x2_o12_position_decay730 | 880/1140 | 77.19% |

El baseline constante 12 cubre 883/1140 (77.46%). Es una tarea distinta de 1X2 y no prueba rentabilidad.

## Evolución histórica

El archivo `historial_experimentos.csv` conserva los registros reportados de E0, primera fase, segunda fase, P1, O4-D, O5-FAST y O6–O12, incluyendo resultados negativos y la partición de cada etapa. La primera referencia reportada fue E0 51.84%. E4 alcanzó 53.16% en la validación 2024, una partición distinta de las tablas O4–O12. P1 disciplina obtuvo 54.74% como hallazgo exploratorio, no candidato seleccionado. O4-D incluyó D1 LR 53.07%, D2 LightGBM 50.53%, D3 LightGBM 52.19%, D4 LightGBM 51.40% y D5 RF 54.91%. O5-FAST/O6 exploraron además GaussianNB, árbol, KNN y LR. RF/LightGBM y otros clasificadores quedaron fuera de la restricción final del profesor. La LR estándar F0 obtuvo 53.07%, pero no era balanceada. La LR balanceada F0 obtuvo 47.28%.

O7 introdujo grupos causales y logró 51.49% 1X2. O8 ensayó eficiencia/equilibrio; su Over compacto llegó a 55.26% y BTTS completo a 52.89%. O9 añadió agregados históricos de jugadores, con 47.52% F1 macro en 1X2. O10 probó reglas de decisión y temperatura usando predicciones internas fuera de muestra, sin mejora 1X2. O11 mantuvo 51.49% y produjo la mejor Double Chance dinámica, 900/1140 (78.95%). O12 probó posición y ponderación temporal, sin superar O11; la menor ventana reciente redujo la accuracy.

No se implementó ni debe atribuirse a resultados: selección L1 secuencial de O12, calibración sigmoidal, Dixon-Coles optimizado, inferencia prepartido verificada de alineaciones del propio partido o un modelo operativo nuevo.

## Selección congelada

La elección principal 1X2 es O11 jugadores: 587/1140 (51.49%), F1 macro global 47.49%, recall de empates 26.46%, desviación temporal 1.43 puntos porcentuales y convergencia documentada. O7 tuvo igual accuracy con F1 global 46.71%; O9 jugadores obtuvo la mejor F1 global (47.60%) y mayor recall de empates (28.02%) pero 585/1140 (51.32%) accuracy. Las diferencias son pequeñas; O11 queda como candidato provisional por accuracy y mejor log loss/Brier, no como mejora concluyente. Double Chance adopta las probabilidades de O11 jugadores, 900/1140, frente a 883/1140 de siempre 12. Over/Under adopta O8 compacto y BTTS adopta O8 completo; ambos no superan la clase mayoritaria de entrenamiento.

Los procedimientos, variables, reglas, hashes y política futura figuran en `finalistas_congelados.json`. En los cuatro finalistas, la misma configuración ganó los tres cortes; se congela ese conjunto exacto de hiperparámetros, sin repetir la búsqueda para 2025.

## Evaluación independiente pendiente

Se requiere autorización explícita antes de abrir 2025. Protocolo fijado: comprobar integridad de 380 partidos y del snapshot causal 2019–2024; ajustar el modelo con parámetros congelados y temporadas 2019–2024; usar historiales anteriores a 2025 congelados para todos los partidos de 2025; generar una sola vez predicciones completas. No ajustar umbrales, variables ni parámetros con etiquetas de 2025. Comparar accuracy, F1 macro, precision/recall por clase, matriz, log loss, Brier, cobertura y baselines entrenados hasta 2024. Si faltan variables en 2025, detener antes de consultar resultados. La construcción y validación del snapshot 2024/2025 sigue pendiente y no se ejecutó aquí.

## Integridad, adquisición y límites

Se conservaron todos los resultados anteriores y los 16 modelos operativos coinciden con los inventarios antes/después de O12. Esta comparación no demuestra la integridad histórica anterior a O5 de los diez archivos sin referencia antigua suficiente. El manifiesto O12 describe 1900 partidos de 2019–2023; las características de posición proceden de 39 757 registros de jugadores vinculados a alineaciones históricas. La cobertura de defensas por tackles/despejes fue nula; xG individual insuficiente. BALLDONTLIE aportó 5376 estadísticas de equipo, 105716 estadísticas de jugadores, 105715 alineaciones y 37483 eventos entre todas las temporadas descargadas. Para 2019 la cobertura por partido fue 288/380 (75.79%); en 2020–2023 fue 380/380 por endpoint, con los vacíos de campo documentados aparte. El CSV `adquisicion_cobertura.csv` desglosa las temporadas autorizadas. Las características del partido objetivo no entran en sus propios historiales. La capacidad de inferencia futura depende de la misma canalización causal y de cobertura confirmada.

El archivo `ejemplos_reales.csv` contiene identificador, fecha, marcador, probabilidades, predicción y acierto; el nombre del encuentro se añade sólo cuando existe en el JSON original local. Accuracy = número de aciertos / número total de partidos, sin excluir empates.

## Evidencias

`auditoria_o12.json`, `historial_experimentos.csv`, `finalistas_congelados.json`, `finalistas_verificados.json`, `integridad_operativa.json`, `fuentes_sha256.json`, `artefactos_sha256.json`, `adquisicion_cobertura.csv`, `diccionario_variables.csv`, `curvas_temporales.csv`, `procedimiento_evaluacion_independiente.md` y `ejemplos_reales.csv` son los artefactos de este cierre. `scripts/close_o12_experiment.py` reproduce la auditoría desde las exportaciones individuales sin reentrenar.

## Comparación con referencias simples

La clase mayoritaria de 1X2, fijada con el entrenamiento de cada corte, acertó 522/1140 (45.79%). Para Over/Under acertó 651/1140 (57.11%) y para BTTS 620/1140 (54.39%). Los finalistas binarios O8 quedaron por debajo de esas referencias; se congelan como procedimientos experimentales, no como mejora demostrada.

O11 jugadores acertó 587/1140 (51.49%) en 1X2, +5.70 puntos porcentuales sobre la clase mayoritaria y +4.21 puntos sobre la LR balanceada F0 (47.28%) en cortes 2021–2023. La referencia E4 53.16% corresponde a otra partición y no se resta de estas cifras.

El F1 macro global de O11 jugadores, recalculado de sus 1140 predicciones, es 47.49%; el valor histórico 47.36% es promedio de los tres F1 por corte. Para O9 jugadores, el valor histórico 47.52% es promedio de cortes y no prueba independiente nueva.
