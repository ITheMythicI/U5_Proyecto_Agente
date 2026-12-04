# Auditoría de predicción 1X2 — rama `rick`

## Resultado honesto

La evaluación final cronológica (entrenamiento 2022–2023, prueba intacta 2024; 380 partidos) no justifica afirmar una precisión de 80–90 %. El modelo seleccionado **antes** de consultar 2024 fue regresión logística, porque obtuvo la mayor accuracy en la validación 2022 → 2023.

| Medida | Antes | Después |
| --- | ---: | ---: |
| Modelo | Regresión logística con forma/acumulados | Regresión logística con historial de sede, H2H y Elo |
| Accuracy 2024 | 51.05 % | 51.84 % |
| Macro-F1 2024 | 37.81 % | 41.89 % |
| Log-loss 2024 | 1.0236 | 1.0234 |
| Baseline (clase mayoritaria) | 40.79 % | 40.79 % |

La ganancia de accuracy es **0.79 puntos porcentuales** (3 partidos adicionales correctos de 380). Es pequeña y no debe presentarse como garantía de rendimiento futuro. El informe ejecutable completo está en `reports/temporal_evaluation.json`.

## Diseño y prevención de fuga

- La partición es cronológica: 2022 para entrenar y 2023 para seleccionar el modelo; 2024 queda como prueba final.
- Las nuevas variables se calculan justo antes de cada partido y se actualizan solo después de conocer su resultado: Elo, forma local/visitante de los cinco encuentros previos y H2H de los cinco enfrentamientos previos.
- Se excluyeron del modelo eventos, alineaciones confirmadas, estadísticas de partido, tiros, momentum, ratings y estadísticas individuales del mismo encuentro, porque se conocen durante o después del partido.
- El lakehouse nuevo se auditó: `silver_team_match_stats` cubre 4 partidos, `silver_player_match_stats` 4 y `silver_match_pregame_forms` 1. Esa cobertura no permite usarlos responsablemente en los 1,140 partidos.

## Datos, API y límite operativo

Los partidos completos locales cubren 2022, 2023 y 2024 (380 por temporada). La base remota incorporada añade muestras de 2025, no una temporada completa aprovechable para entrenamiento. Agregar temporadas anteriores requiere descargar `/matches`, que el cliente del proyecto protege como endpoint de pago y bloquea cuando `ALLOW_PAID_ENDPOINTS=False`.

El límite local predeterminado es 5 solicitudes por minuto (`RATE_LIMIT_RPM=5`; configurable por entorno). No se realizaron solicitudes nuevas ni se consumió cuota durante esta mejora. Antes de una ingesta adicional se debe confirmar plan, cuota y coste en la cuenta de BALLDONTLIE; el código no debe habilitar endpoints de pago automáticamente.
