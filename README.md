# Analista deportivo de la Premier League

Proyecto de Machine Learning, lakehouse DuckDB, API FastAPI, dashboard y experimentos cronológicos. Esta rama conserva el estado de trabajo del 4 de diciembre de 2026 en un historial independiente. Los datos y modelos se distribuyen como un paquete de GitHub Releases para mantener ligero el repositorio Git.

## Instalación desde cero (Windows / PowerShell)

```powershell
git clone --branch rick-full-dataset --single-branch https://github.com/ITheMythicI/U5_Proyecto_Agente.git
cd U5_Proyecto_Agente
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\scripts\restore-release.ps1 -Tag full-dataset-2026-12-04
```

El script descarga el ZIP y su archivo SHA-256, verifica cada archivo, comprueba las rutas y restaura `data/` y `models/`. Si alguna ruta ya existe, termina sin sobrescribirla; `-Force` permite la sustitución explícita. También acepta `-ArchivePath` y `-ChecksumPath` para restaurar una copia local sin red. El paquete se vinculará desde el [Release full-dataset-2026-12-04](https://github.com/ITheMythicI/U5_Proyecto_Agente/releases/tag/full-dataset-2026-12-04) cuando se publique. El ZIP preparado se llama `u5-datos-modelos-2026-12-04.zip`.

Para verificar los datos posteriormente sin restaurar:

```powershell
.\scripts\restore-release.ps1 -Tag full-dataset-2026-12-04 -VerifyOnly
```

La restauración conserva las rutas originales. El manifiesto interno `snapshot-manifest.json` registra tamaño y SHA-256 de cada archivo. `publication/release-archive.sha256` registra el hash del ZIP que debe coincidir con el archivo adjunto `.sha256`.

## Trabajar sin credenciales

Los datos, Parquet, DuckDB, modelos serializados, predicciones y reportes locales se pueden consultar sin `BALLDONTLIE_API_KEY` ni `GEMINI_API_KEY`. No cree un `.env` si sólo va a estudiar datos o modelos. Las descargas nuevas necesitan una clave BALLDONTLIE propia; el chat con Gemini necesita una clave Gemini propia. Nunca publique `.env` ni comparta claves.

Para iniciar la API y el dashboard con los datos restaurados:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Abra `http://127.0.0.1:8000/` y `http://127.0.0.1:8000/docs`. Las rutas de análisis y predicción local usan los artefactos restaurados. Las funciones externas del chat requieren sus respectivas credenciales.

Para inspección sin arrancar la API:

```powershell
python -c "import duckdb; c=duckdb.connect('data/lakehouse/epl.duckdb', read_only=True); print(c.execute('SHOW TABLES').fetchall()); c.close()"
python -c "import joblib; print(type(joblib.load('models/logistic_regression_balanced.joblib')).__name__)"
```

Cargue archivos `joblib` sólo de esta publicación verificada; son objetos Python serializados. La compatibilidad depende de las versiones de las bibliotecas usadas para entrenar.

## Qué contiene el paquete

- `data/raw/matches_2019.json` a `matches_2026.json` y páginas originales de la API BALLDONTLIE EPL v2.
- `data/raw/extended/`: estadísticas de equipos y jugadores, alineaciones, eventos y otros endpoints disponibles. Los checkpoints JSON y el estado de progreso permiten continuar sin repetir tareas marcadas completas.
- `data/processed/`: Parquet de las capas silver y gold y características.
- `data/experimental/`: snapshots de fases 1–3 y O5–O12, con manifiestos.
- `data/lakehouse/epl.duckdb`: base analítica existente.
- `data/knowledge/`: diccionarios y documentación usada por el agente.
- `models/`: modelos operativos serializados y modelos experimentales de fase ML.

El paquete no contiene `.env`, claves, entornos virtuales, cachés, archivos `.lock` ni archivos temporales. Los reportes y el código están en Git para poder revisarlos mediante diffs.

## Experimentos y límites de reproducción

Los resultados y predicciones están en `reports/experimental_phase1/`, `experimental_phase2/`, `experimental_phase3/` y `experimental_phase_ml/`. El cierre O12, con métricas, finalistas, hiperparámetros, variables, divisiones temporales y hashes, está en `reports/experimental_phase_ml/cierre_experimental_o12/`. Lea primero su `informe.md` y `finalistas_congelados.json`.

O11 jugadores es el candidato experimental provisional para 1X2, pero **no hay un modelo O11 final serializado**. Sus predicciones y parámetros sí están conservados. La evaluación independiente de 2025 **sigue pendiente**; no se debe atribuir a los resultados existentes. Los cortes externos 2021–2023 ya fueron consultados, por lo que su evidencia es exploratoria. El modelo operativo `models/logistic_regression_balanced.joblib` es distinto del finalista O11.

Para revisar o ejecutar pruebas sin acceso externo:

```powershell
python -m pytest tests/test_close_o12_experiment.py tests/test_o11_runner.py tests/test_o12_runner.py -q
```

Evite `tests/test_live_gemini.py` si no desea llamar a Gemini. Para crear nuevos modelos en el futuro, revise `src/models/train_supervised.py`, `src/models/experimental/` y los runners en `docker/deterministic/`. Ejecutar esos módulos puede entrenar y escribir resultados; use una copia de trabajo y documente nuevas divisiones cronológicas. Ningún entrenamiento nuevo formó parte de la preparación de esta publicación.

## Continuar descargas con una clave propia

Copie `.env.example` a `.env`, reemplace los marcadores de posición con sus credenciales personales y revise el plan y las cuotas de BALLDONTLIE. Los checkpoints restaurados se encuentran en `data/raw/extended/checkpoints/`; `reports/goat_bulk_ingest_progress.json` documenta los lotes ya ejecutados. Antes de lanzar un comando, compruebe endpoint, temporadas y permisos de su cuenta:

```powershell
Copy-Item .env.example .env
python -m src.run_goat_bulk_ingest --help
```

El proyecto incluye `src/run_goat_historical.py`, `src/run_goat_bulk_ingest.py` y `src/run_goat_post_player_supervisor.py`. Esos comandos consumen solicitudes y no se ejecutan durante la instalación. Los datos existentes provienen de BALLDONTLIE; sus [condiciones](https://www.balldontlie.io/terms.html) permiten distribuir datos obtenidos lícitamente, pero prohíben compartir claves y ofrecer un feed sustituto de su API.

## Docker y documentación

Los Dockerfile y runners deterministas están en `docker/deterministic/`. Las dependencias principales están en `requirements.txt`; las del entorno determinista, en `docker/deterministic/requirements.txt`. Consulte también `GUIA_EXPLICACION_NOTEBOOK.md`, `reports/model_audit.md` y los manifiestos dentro de `data/experimental/`.
