# Guía para explicar cada celda de código

Esta guía sigue las **17 celdas de código** de [`U5_Proyecto_Agente.ipynb`](./U5_Proyecto_Agente.ipynb). Para cada una incluye qué hace y una explicación breve de los prefijos o símbolos que aparecen en ella. Se enfoca en los elementos importantes para poder explicarla, no en cada instrucción de Python.

## Celda 1 — Preparar el entorno

**Qué hace:** importa las bibliotecas, encuentra la carpeta del proyecto, carga variables de `.env` y configura las herramientas de análisis.

**Cómo explicar su código:**
- `import pandas as pd`: `import` carga una biblioteca; `as pd` le da un alias corto. Por eso después se escribe `pd.DataFrame`.
- `warnings.filterwarnings("ignore", ...)`: `ignore` pide ocultar advertencias de la categoría indicada; no corrige su causa ni oculta errores que detienen el programa.
- `Path(".")`: `"."` representa la carpeta actual. Con `Path`, el operador `/` une carpetas, como `PROJECT_ROOT / "data"`.
- `f"matches_{season}.json"`: la `f` permite insertar el valor de `season` dentro del texto entre llaves.
- `open(env_file, "r")`: `"r"` es el modo de lectura del archivo; aquí **no** es el prefijo `r"..."` de cadenas raw.
- `k, v = line.split("=", 1)`: `k` y `v` son nombres de variables (clave y valor), no palabras especiales. `1` limita la separación al primer `=`.
- `sys.path.insert(0, ...)`: ese `0` significa insertar al principio de la lista de rutas donde Python busca módulos.

## Celda 2 — Revisar los datos JSON originales

**Qué hace:** abre los archivos descargados de BALLDONTLIE para las temporadas 2022, 2023 y 2024, y comprueba su contenido.

**Cómo explicar su código:**
- `for season in SEASONS`: repite el bloque una vez por cada temporada.
- `f"matches_{season}.json"`: `f` inserta el año en el nombre del archivo.
- `assert raw_file.exists()`: comprueba que el archivo exista; si no, detiene la celda con el mensaje indicado.
- `json.load(f)`: lee el JSON del archivo y lo convierte a estructuras de Python.
- `.get("data", [])`: obtiene la clave `"data"`; si no existe, usa `[]` (lista vacía).
- `raw_datasets[2024][0]`: `[2024]` busca la temporada en el diccionario y `[0]` toma su primer partido. Python empieza a contar índices desde cero.

## Celda 3 — Validar registros con Pydantic

**Qué hace:** comprueba que los partidos tengan los campos y tipos esperados y demuestra que se rechazan datos inválidos.

**Cómo explicar su código:**
- `SoccerMatch.model_validate(item)`: valida el registro `item` según el esquema `SoccerMatch`.
- `try` / `except ValidationError`: intenta validar; si hay un error de validación, lo captura y lo guarda para reportarlo sin detener la revisión completa.
- `partidos_validados = []`: `[]` crea una lista vacía donde se guardan los registros correctos.
- `home_score=-2`: asigna un marcador negativo intencionalmente para mostrar que el esquema lo rechaza.
- `assert len(partidos_validados) == 1140`: verifica que se hayan validado los 1,140 registros esperados.

## Celda 4 — Transformar datos con PySpark

**Qué hace:** combina los tres archivos de partidos, convierte campos y calcula goles totales y el resultado local/empate/visita.

**Cómo explicar su código:**
- `from pyspark.sql import functions as F`: importa funciones de Spark y las llama con el alias `F`.
- `.master("local[*]")`: configura Spark para correr localmente usando los núcleos disponibles; `*` significa “todos”, no un servidor remoto.
- `StructField("name", StringType(), True)`: el último valor indica si el campo puede ser nulo (`True`) o es obligatorio (`False`).
- `unionByName(...)`: une tablas haciendo coincidir sus columnas por nombre.
- `F.when(condición, valor).otherwise(otro_valor)`: equivale a “si se cumple la condición, usa este valor; si no, usa el otro”.
- **Importante:** en esta celda Spark muestra el resultado procesado; no lo escribe a Parquet.

## Celda 5 — Resumir temporadas con Polars

**Qué hace:** lee archivos Parquet existentes, selecciona partidos finalizados y calcula estadísticas por temporada.

**Cómo explicar su código:**
- `import polars as pl`: `pl` es el alias con el que se usa Polars.
- `"**/*.parquet"`: `*.parquet` busca archivos Parquet; `**` permite encontrarlos también dentro de subcarpetas.
- `pl.col("status")`: selecciona una columna por nombre.
- `.filter(...).group_by(...).agg(...)`: las operaciones encadenadas filtran filas, las agrupan por temporada y calculan agregados.
- `.sum()`, `.mean()` y `.alias("...")`: suman, calculan promedio y asignan un nombre al resultado.
- `pl.len()`: cuenta las filas del grupo.

## Celda 6 — Consultar DuckDB

**Qué hace:** abre la base analítica, muestra sus tablas y ejecuta consultas SQL de resumen.

**Cómo explicar su código:**
- `duckdb.connect(..., read_only=True)`: abre la base en solo lectura para evitar modificarla desde esta consulta.
- `con.execute("SHOW TABLES")`: envía una instrucción SQL a DuckDB.
- `.fetchall()` / `.fetchone()`: recuperan todas las filas o una sola fila del resultado.
- `.fetchone()[0]`: luego de obtener una fila, `[0]` toma su primer valor.
- `COUNT(*)`: en SQL, cuenta filas; `*` aquí representa todos los registros.
- `f"SELECT ... {t[0]}"`: la `f` inserta el nombre de la tabla en el texto SQL.

## Celda 7 — Análisis exploratorio y gráficos

**Qué hace:** consulta partidos finalizados y usa estadísticas y gráficas para observar tendencias y diferencias entre local y visitante.

**Cómo explicar su código:**
- `import numpy as np`, `matplotlib.pyplot as plt`, `seaborn as sns`: `np`, `plt` y `sns` son alias convencionales de esas bibliotecas.
- `con.execute(''' ... ''')`: las tres comillas permiten escribir la consulta SQL en varias líneas.
- `.fetchdf()`: trae el resultado SQL como un DataFrame de Pandas.
- `WHERE` en SQL filtra los registros; `AS total_goles` le da nombre a una columna calculada.

## Celda 8 — Revisar variables predictivas

**Qué hace:** carga la tabla `matches_features`, revisa las variables de entrada y separa filas de entrenamiento y prueba por fecha/conjunto.

**Cómo explicar su código:**
- `FEATURE_COLS = [...]`: lista de características que se usarán como entradas del modelo.
- `TARGET_COL = "resultado_1x2"`: indica el resultado que se quiere predecir.
- `df_features["split_set"]`: selecciona una columna del DataFrame.
- `== "train"`: `==` compara valores y crea una máscara de verdadero/falso; `=` en cambio asigna un valor.
- La separación temporal busca evitar que el modelo use información futura al evaluarse.

## Celda 9 — Evaluar modelos supervisados

**Qué hace:** carga modelos guardados y compara sus predicciones usando partidos de prueba de 2024–25.

**Cómo explicar su código:**
- `import joblib`: importa la herramienta usada para cargar modelos serializados.
- `model_files = {...}`: `{}` crea un diccionario que asocia el nombre descriptivo con el archivo del modelo.
- `.joblib`: extensión de los archivos donde están guardados los modelos.
- `from sklearn.metrics import ...`: importa métricas para comparar predicciones, por ejemplo accuracy, F1 y log loss.
- Esta celda evalúa modelos ya entrenados; no los entrena desde cero.

## Celda 10 — Visualizar PCA y K-Means

**Qué hace:** carga las etiquetas de clúster, modelos ya ajustados y métricas para mostrar cómo se agrupan los equipos.

**Cómo explicar su código:**
- `joblib.load(...)`: recupera del disco cada modelo serializado (PCA, K-Means y escalador).
- `with open(..., "r") as f`: abre el archivo en modo lectura; `with` se encarga de cerrarlo al terminar el bloque, y `f` es solo el nombre de la variable archivo.
- `json.load(f)`: convierte las métricas guardadas en JSON a un diccionario Python.
- `{valor:.2f}` en una f-string muestra el valor con dos decimales; `* 100` lo convierte de proporción a porcentaje.

## Celda 11 — Probar búsqueda RAG

**Qué hace:** busca en documentos del proyecto los fragmentos más relacionados con una pregunta sobre competiciones europeas.

**Cómo explicar su código:**
- `rag.initialize(forced_mode="local_lsa")`: inicializa la búsqueda y fuerza el modo local LSA para esta prueba.
- `top_k=2`: solicita los dos resultados más relevantes; `k` es el nombre del parámetro, no un prefijo especial.
- `enumerate(lsa_results, 1)`: recorre resultados y empieza la numeración mostrada en `1`.
- `r["similarity_score"]`: accede a ese campo del diccionario del resultado.
- `{...:.4f}` muestra el puntaje de similitud con cuatro decimales.

## Celda 12 — Consultar al agente Gemini

**Qué hace:** crea el agente, muestra las herramientas disponibles y envía preguntas de ejemplo.

**Cómo explicar su código:**
- `SportsAnalystAgent()`: crea una instancia del agente.
- `agent.ask(pregunta_1)`: envía una consulta al agente.
- `time.perf_counter()`: obtiene marcas de tiempo para medir cuánto tarda la respuesta.
- `try` / `except Exception as e`: captura un error de la solicitud y guarda su texto en `e`.
- `time.sleep(2)`: espera dos segundos antes de enviar la siguiente pregunta.
- `resp_1.get("status")`: obtiene `"status"` del diccionario; `.get` evita un error si la clave no aparece.

## Celda 13 — Validar código usando AST

**Qué hace:** demuestra cómo inspeccionar código y detectar instrucciones prohibidas antes de ejecutarlo.

**Cómo explicar su código:**
- `''' ... '''`: delimitan un texto de varias líneas; aquí el código malicioso es texto de muestra para analizar.
- `ast.parse(codigo_malicioso)`: transforma ese texto en una estructura AST, pero no ejecuta el código.
- `validator.visit(tree_malicioso)`: recorre esa estructura para buscar infracciones.
- `for err in validator.errors`: repite la impresión por cada problema encontrado.
- `executor.execute_python(...)`: intenta usar el ejecutor controlado, que puede responder `disabled` porque ejecutar código está deshabilitado por defecto.

## Celda 14 — Crear una gráfica comparativa

**Qué hace:** consulta el Top 6 fijo de la temporada 2024, dibuja dos gráficas y presenta una interpretación escrita en la función.

**Cómo explicar su código:**
- `def dashboard_desde_lenguaje_natural(solicitud: str):`: `def` define una función; `: str` indica que se espera texto en `solicitud`.
- `f"...{solicitud}..."`: imprime el valor recibido dentro del texto; no lo interpreta.
- `query = ''' ... '''`: contiene SQL de varias líneas; la consulta es fija y no depende de la solicitud.
- `plt.subplots(1, 2)`: crea una fila con dos gráficas.
- `np.arange(len(df_top))`: crea posiciones numeradas para las barras.
- **Importante:** pese al nombre de la función, esta celda no usa Gemini para entender la petición.

## Celda 15 — Mostrar memoria conversacional

**Qué hace:** agrega mensajes de ejemplo a una memoria y comprueba que las memorias de dos sesiones no se mezclen.

**Cómo explicar su código:**
- `AgentMemory(max_turns=5)`: crea memoria con un límite de cinco turnos; `max_turns` es un argumento con nombre.
- `.add_user_message(...)` / `.add_model_message(...)`: agregan mensajes a la memoria.
- `sorted(list(...))`: convierte los equipos detectados a una lista ordenada para mostrarlos.
- `assert "Chelsea" in ...`: verifica una condición; si fuera falsa, la celda se detendría indicando que falló el aislamiento.
- Las preguntas y respuestas se agregan manualmente en esta demostración; no se envían al agente.

## Celda 16 — Preparar storytelling con estadísticas

**Qué hace:** consulta DuckDB para resumir partidos y goles por temporada, y usa esas cifras como base de una explicación narrativa.

**Cómo explicar su código:**
- `COUNT(*)`, `SUM(...)` y `AVG(...)`: funciones SQL para contar filas, sumar valores y calcular promedios.
- `GROUP BY season`: agrupa los partidos por temporada para obtener un resumen independiente para cada una.
- `.fetchdf()`: convierte el resultado de la consulta en un DataFrame de Pandas.
- Una f-string permite insertar las estadísticas en el texto que se envía al agente.
- Las cifras provienen de DuckDB; Gemini redacta la explicación cuando está disponible.

## Celda 17 — Probar la API

**Qué hace:** envía solicitudes de prueba a la API y comprueba que los endpoints respondan correctamente.

**Cómo explicar su código:**
- `TestClient(app)`: crea un cliente de pruebas para la aplicación FastAPI; no hace falta iniciar Uvicorn para esta prueba.
- `client.get("/health")`: simula una solicitud HTTP GET a la ruta `/health`.
- `.status_code`: consulta el código HTTP; `200` indica que la solicitud fue exitosa.
- `.json()`: convierte la respuesta JSON a un diccionario de Python.
- `assert res_health.status_code == 200`: verifica que el endpoint devolvió el código esperado.

## De dónde vienen los recursos

- **Datos originales:** JSON en [`data/raw/`](./data/raw/), descargados previamente de BALLDONTLIE.
- **Datos columnarizados:** archivos Parquet en [`data/processed/`](./data/processed/).
- **Tablas analíticas:** DuckDB en [`data/lakehouse/epl.duckdb`](./data/lakehouse/epl.duckdb).
- **Modelos y métricas:** archivos en [`models/`](./models/), generados por el entrenamiento del proyecto.
- **Documentos de búsqueda RAG:** archivos en [`data/knowledge/`](./data/knowledge/).
- **Código de la aplicación:** módulos bajo [`src/`](./src/), incluido [`src/api/main.py`](./src/api/main.py).

> **Idea para exponerlo:** cuenta el recorrido de los datos: se revisan, validan, transforman, almacenan y analizan; después se usan para modelos, el agente y la API.
