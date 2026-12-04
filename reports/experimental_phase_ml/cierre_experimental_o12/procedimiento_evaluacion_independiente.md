# Protocolo congelado para evaluación independiente futura

Estado: preparado; **no ejecutado**. Requiere autorización explícita para abrir 2025.

1. Comprobar de nuevo los 16 hashes operativos y los hashes de código, snapshots y manifiestos congelados. Si difieren, detener.
2. Construir y auditar un snapshot causal con partidos 2019–2024, sin usar 2024 para elegir variables, modelos ni hiperparámetros. Verificar 380 partidos por temporada, identificadores únicos, cobertura y ausencia de información del partido objetivo en sus características.
3. Construir los 380 registros de inferencia 2025 con historiales congelados al cierre de 2024. No actualizar esos historiales con goles, eventos, alineaciones o estadísticas de 2025. Verificar que todas las variables de los cuatro procedimientos están disponibles o imputables conforme al entrenamiento.
4. Ajustar cada LogisticRegression(class_weight="balanced") con temporadas 2019–2024 y los hiperparámetros exactos de `finalistas_congelados.json`. Ajustar imputación y escalamiento únicamente con el entrenamiento. No repetir una búsqueda usando 2024/2025.
5. Tras autorización, producir una sola vez 380 predicciones 2025 por modalidad. Double Chance deriva de las probabilidades 1X2 del mismo modelo; aplicar la regla fija documentada. Conservar todas las predicciones, incluidos empates y partidos difíciles.
6. Abrir las etiquetas de 2025 únicamente después de persistir predicciones, hashes, versiones de Docker y configuración. Calcular accuracy, F1 macro, balanced accuracy, precisión y recall por clase, matriz de confusión, log loss, Brier, cobertura y métricas por temporada; comparar con baselines fijados del entrenamiento 2019–2024.
7. No modificar configuración ni volver a evaluar la misma temporada como si siguiera intacta. Si falla la integridad, cobertura o causalidad, informar el bloqueo sin consultar etiquetas.

Criterios descriptivos fijados: 1X2 >=60% accuracy deseada, F1 macro >=50%, recall de cada clase >=20%, cobertura 100% y desviación entre cortes <=6 puntos porcentuales. Son objetivos, no umbrales para excluir partidos ni justificar ajustes posteriores. Double Chance, Over/Under y BTTS se reportan por separado; los dos últimos no superaron su baseline de mayoría en desarrollo.

Política de selección: un procedimiento congelado por modalidad. O11 jugadores para 1X2 y su Double Chance; O8 compacto para Over/Under; O8 completo para BTTS. No hay promoción automática de modelos operativos.
