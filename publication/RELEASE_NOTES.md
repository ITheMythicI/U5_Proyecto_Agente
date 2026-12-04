# Estado completo del proyecto — 4 de diciembre de 2026

Este Release contiene el snapshot de datos y modelos usado por la rama `rick-full-dataset`. Instale el código de esa rama y restaure el ZIP con `scripts/restore-release.ps1`. El script verifica el SHA-256 del ZIP y de cada archivo. No incluye credenciales, entornos virtuales ni bloqueos de ejecución.

Contenido: datos originales BALLDONTLIE EPL v2 de 2019 a 2026; estadísticas de equipos y jugadores; alineaciones; eventos; Parquet procesados y experimentales; DuckDB; 10 checkpoints JSON de endpoints y el checkpoint histórico; 22 archivos de modelos y métricas. Predicciones, reportes y cierre O12 están en Git.

El candidato provisional O11 1X2 no tiene modelo final serializado. Los cortes 2021–2023 ya se consultaron y la evaluación independiente 2025 sigue pendiente. Lea `reports/experimental_phase_ml/cierre_experimental_o12/informe.md` antes de comparar resultados. No se generaron nuevos entrenamientos ni descargas para este Release.

BALLDONTLIE permite distribuir datos obtenidos lícitamente bajo sus condiciones: https://www.balldontlie.io/terms.html . Cada colaborador debe usar sus propias credenciales para consultas futuras; ninguna clave se entrega aquí.

SHA-256 del ZIP: `46344fd5ad302eefb1c57ca4100b29bc76e193cc941f77883e3747eab29994da`.
