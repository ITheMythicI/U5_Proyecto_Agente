"""
Módulo de Ingesta RAW Incremental para Jugadores y Estadísticas EPL.
BALLDONTLIE EPL API V2.

Diseñado bajo arquitectura Lakehouse desacoplada:
- Descarga paginada basada en cursor (meta.next_cursor).
- Persistencia atómica página por página (evita corrupción por escrituras parciales).
- Checkpoints persistentes, auditables y reanudables con bloqueo contra concurrencia.
- Recuperación resiliente ante archivos faltantes o JSON corruptos.
- Identidad estricta y normalización de parámetros para prevenir colisiones o reutilización errónea.
- Política segura ante páginas vacías con cursor no nulo.
- Preservación íntegra de momentum y distinción de claves primarias reales vs compuestas.
- Rate-limiting integrado utilizando BALLDONTLIEClient.
"""

import os
import json
import hashlib
import logging
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, Set

try:  # POSIX
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

from src.config import (
    ROOT_DIR,
    RAW_DATA_DIR,
    ALLOW_PAID_ENDPOINTS
)
from src.data.balldontlie_client import (
    BALLDONTLIEClient,
    BallDontLieAPIError,
    PaidEndpointRestrictedError
)

logger = logging.getLogger("PlayerRawIngest")

EXTENDED_RAW_DIR = RAW_DATA_DIR / "extended"
DEFAULT_CHECKPOINT_DIR = EXTENDED_RAW_DIR / "checkpoints"
MAX_CONSECUTIVE_EMPTY_PAGES = 2
MAX_ATOMIC_REPLACE_ATTEMPTS = 5


class ConcurrentExecutionError(Exception):
    """Excepción cuando otra instancia intenta actualizar el mismo checkpoint simultáneamente."""
    pass


@contextmanager
def checkpoint_lock(lock_path: Path):
    """
    Context manager de bloqueo no bloqueante compatible con POSIX y Windows.
    Impide que dos procesos modifiquen simultáneamente el mismo archivo de checkpoint.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            lock_file.seek(0)
            if lock_file.read(1) == "":
                lock_file.write("0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    except (BlockingIOError, OSError) as exc:
        lock_file.close()
        raise ConcurrentExecutionError(
            f"Bloqueo activo: otra instancia está actualizando el checkpoint en {lock_path}."
        ) from exc

    try:
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            else:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        lock_file.close()


def normalize_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normaliza de manera determinista los parámetros de consulta:
    - Convierte listas en tuplas ordenadas si son hashables o listas ordenadas.
    - Elimina espacios en blanco de cadenas.
    - Ordena las claves alfabéticamente.
    """
    if not params:
        return {}

    normalized = {}
    for k in sorted(params.keys()):
        v = params[k]
        if isinstance(v, list):
            # Normalizar listas como match_ids[] ordenadas
            normalized[k] = sorted(v) if all(isinstance(x, (int, str)) for x in v) else v
        elif isinstance(v, str):
            normalized[k] = v.strip()
        else:
            normalized[k] = v
    return normalized


def compute_params_signature(normalized_params: Dict[str, Any]) -> str:
    """Calcula un hash corto determinista de los parámetros para garantizar identidad única."""
    canonical = json.dumps(normalized_params, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def save_atomic_json(filepath: Union[str, Path], payload: Any) -> Path:
    """
    Escribe un archivo JSON de manera atómica utilizando un archivo temporal intermedio.
    Garantiza que ningún archivo quede corrupto o a medio escribir ante fallos o interrupciones.
    """
    path = Path(filepath).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Un nombre temporal breve evita rebasar MAX_PATH en Windows cuando la
    # ruta incluye directorios de pruebas o tareas descriptivas largas.  El
    # archivo se crea en el mismo directorio para conservar os.replace atómico.
    fd, temp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())

        # En Windows un antivirus/indexador puede mantener brevemente abierto
        # el destino. El temporal ya está cerrado antes de llegar aquí; se
        # reintenta solo el reemplazo atómico para WinError 5/32, sin volver a
        # serializar ni exponer un checkpoint parcialmente escrito.
        for attempt in range(MAX_ATOMIC_REPLACE_ATTEMPTS):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError as exc:
                winerror = getattr(exc, "winerror", None)
                if winerror not in (5, 32) or attempt == MAX_ATOMIC_REPLACE_ATTEMPTS - 1:
                    raise
                wait_seconds = 0.1 * (2 ** attempt)
                logger.warning(
                    "Reemplazo atómico temporalmente bloqueado en %s (WinError %s); reintento %s/%s en %.1fs.",
                    path, winerror, attempt + 1, MAX_ATOMIC_REPLACE_ATTEMPTS, wait_seconds,
                )
                time.sleep(wait_seconds)
        return path
    except Exception as exc:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise exc


def load_json(filepath: Union[str, Path]) -> Optional[Any]:
    """Carga de forma segura un archivo JSON. Retorna None si el archivo no existe o está corrupto."""
    path = Path(filepath).resolve()
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as e:
        logger.warning("Fallo al leer JSON en %s: %s", path, e)
        return None


def verify_page_files_integrity(file_paths: List[Union[str, Path]]) -> Tuple[bool, List[Path]]:
    """
    Verifica que todos los archivos registrados existan físicamente y sean JSON válidos.
    Retorna (es_valido, lista_archivos_validos).
    """
    valid_paths = []
    for fp in file_paths:
        p = Path(fp).resolve()
        if not p.is_file():
            return False, []
        # Comprobar que sea JSON válido
        content = load_json(p)
        if content is None or not isinstance(content, dict):
            return False, []
        valid_paths.append(p)
    return True, valid_paths


def load_checkpoint(checkpoint_path: Path) -> dict:
    """Carga el estado del checkpoint desde disco o inicializa uno vacío."""
    data = load_json(checkpoint_path)
    if isinstance(data, dict):
        data.setdefault("tasks", {})
        return data
    return {
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "tasks": {}
    }


def save_checkpoint(checkpoint_path: Path, state: dict) -> None:
    """Persiste atómicamente el archivo de checkpoint."""
    state["updated_at"] = datetime.now().isoformat()
    save_atomic_json(checkpoint_path, state)


def extract_records_from_page(page_payload: Any) -> List[dict]:
    """Extrae la lista de registros de la llave 'data' de una respuesta de API."""
    if not isinstance(page_payload, dict):
        return []
    records = page_payload.get("data", [])
    return records if isinstance(records, list) else []


def consolidate_pages(
    pages_or_dir: Union[Path, List[Path]],
    dedup_key: Optional[Union[str, Tuple[str, ...]]] = None,
    endpoint: Optional[str] = None
) -> List[dict]:
    """
    Consolida los registros crudos de múltiples páginas persistidas.
    
    POLÍTICA DE DEDUPLICACIÓN AUDITADA:
    - match_momentum: CONSERVA ÍNTEGRAMENTE TODAS LAS OBSERVACIONES RAW.
      No descarta registros por claves candidatas no verificadas, debido a la ausencia
      de un identificador único de fila en BALLDONTLIE EPL V2 y la presencia de mediciones
      múltiples en tiempos añadidos o lecturas de alta frecuencia.
    - Entidades con PK real de API: Deduplica por 'id' nativo (ej. players, match_events, match_shots).
    - Entidades con clave compuesta del proyecto: Aplica deduplicación según la clave suministrada.
    """
    if isinstance(pages_or_dir, Path):
        if pages_or_dir.is_dir():
            page_files = sorted(pages_or_dir.glob("*.json"))
        else:
            page_files = [pages_or_dir]
    else:
        page_files = sorted(pages_or_dir)

    all_records: List[dict] = []
    for p in page_files:
        payload = load_json(p)
        if payload is not None:
            all_records.extend(extract_records_from_page(payload))

    # Regla auditada de momentum: preservación íntegra absoluta
    if endpoint == "match_momentum" or (all_records and "minute" in all_records[0] and "value" in all_records[0] and "id" not in all_records[0]):
        return all_records

    if not dedup_key:
        if all_records and all(isinstance(r, dict) and "id" in r for r in all_records):
            dedup_key = "id"
        else:
            return all_records

    seen: Set[Any] = set()
    deduped_records: List[dict] = []

    for item in all_records:
        if not isinstance(item, dict):
            deduped_records.append(item)
            continue

        if isinstance(dedup_key, tuple):
            item_key = tuple(item.get(k) for k in dedup_key)
        else:
            item_key = item.get(dedup_key)

        if item_key is not None and item_key in seen:
            continue

        if item_key is not None:
            seen.add(item_key)
        deduped_records.append(item)

    return deduped_records


class RawIngestManager:
    """
    Gestor de ingesta cruda incremental para los 10 endpoints de BALLDONTLIE EPL V2.
    Garantiza aislamiento, persistencia atómica por página, reanudación exacta y protección
    contra colisiones o concurrencia.
    """

    SUPPORTED_ENDPOINTS = {
        "players",
        "rosters",
        "player_match_stats",
        "team_match_stats",
        "match_lineups",
        "match_events",
        "match_shots",
        "match_momentum",
        "match_best_players",
        "match_pregame_forms",
    }

    def __init__(
        self,
        client: Optional[BALLDONTLIEClient] = None,
        base_dir: Optional[Path] = None,
        checkpoint_dir: Optional[Path] = None
    ):
        self.client = client or BALLDONTLIEClient(allow_paid_endpoints=ALLOW_PAID_ENDPOINTS)
        self.base_dir = (base_dir or EXTENDED_RAW_DIR).resolve()
        self.checkpoint_dir = (checkpoint_dir or DEFAULT_CHECKPOINT_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _get_checkpoint_path(self, endpoint: str) -> Path:
        """Devuelve la ruta al archivo de checkpoint para un endpoint determinado."""
        clean_name = endpoint.strip("/").replace("/", "_")
        return self.checkpoint_dir / f"checkpoint_{clean_name}.json"

    def _get_lock_path(self, endpoint: str) -> Path:
        """Devuelve la ruta al archivo de bloqueo para un endpoint determinado."""
        clean_name = endpoint.strip("/").replace("/", "_")
        return self.checkpoint_dir / f"checkpoint_{clean_name}.lock"

    def ingest_paginated_endpoint(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None,
        task_id: Optional[str] = None,
        checkpoint_path: Optional[Path] = None,
        max_pages: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Descarga incremental y paginada de un endpoint con persistencia atómica por página.
        Incorpora bloqueo de concurrencia, validación de integridad física de archivos,
        y normalización de parámetros para prevenir reutilización errónea de progreso.
        """
        clean_endpoint = endpoint.strip("/")
        base_params = normalize_params(params or {})
        per_page = int(base_params.get("per_page", 100))
        base_params["per_page"] = per_page

        param_sig = compute_params_signature(base_params)

        if task_id is None:
            param_repr = "_".join(f"{k}-{v}" for k, v in sorted(base_params.items()) if k != "cursor")
            task_id = f"{clean_endpoint}_{param_repr}_{param_sig}" if param_repr else f"{clean_endpoint}_{param_sig}"

        if output_dir is None:
            output_dir = self.base_dir / clean_endpoint
        # Los métodos de conveniencia proporcionan carpetas por temporada; deben
        # crearse igual que la carpeta por defecto antes de la escritura atómica.
        output_dir.mkdir(parents=True, exist_ok=True)

        chk_path = checkpoint_path or self._get_checkpoint_path(clean_endpoint)
        lock_path = self._get_lock_path(clean_endpoint)

        # Protección mediante bloqueo contra ejecuciones concurrentes
        with checkpoint_lock(lock_path):
            checkpoint = load_checkpoint(chk_path)
            task_state = checkpoint["tasks"].get(task_id)

            # Validar si los parámetros de la consulta cambiaron respecto al checkpoint
            if task_state is not None:
                stored_params = task_state.get("params", {})
                if stored_params != base_params:
                    logger.warning(
                        "Parámetros modificados para tarea %s. Reiniciando progreso anterior.", task_id
                    )
                    # Reiniciar estado ante divergencia de parámetros
                    task_state = None

            if task_state is None:
                task_state = {
                    "task_id": task_id,
                    "endpoint": clean_endpoint,
                    "params": base_params,
                    "params_signature": param_sig,
                    "status": "pending",
                    "next_cursor": None,
                    "pages_downloaded": 0,
                    "total_records": 0,
                    "page_files": [],
                    "created_at": datetime.now().isoformat(),
                    "updated_at": datetime.now().isoformat(),
                    "error_message": None
                }
                checkpoint["tasks"][task_id] = task_state
                save_checkpoint(chk_path, checkpoint)

            # 1. Recuperación y verificación de integridad física de archivos registrados
            if task_state.get("pages_downloaded", 0) > 0:
                is_valid, valid_files = verify_page_files_integrity(task_state.get("page_files", []))
                if is_valid and valid_files:
                    if task_state.get("status") == "completed":
                        logger.info("Tarea %s verificada completa e íntegra en disco.", task_id)
                        return {
                            "task_id": task_id,
                            "status": "completed",
                            "resumed": False,
                            "already_completed": True,
                            "pages_downloaded": task_state["pages_downloaded"],
                            "total_records": task_state["total_records"],
                            "page_files": [str(f) for f in valid_files]
                        }
                    # Si el estado es 'incomplete', 'error' o 'in_progress', se procede a la reanudación con archivos intactos
                else:
                    logger.warning(
                        "Tarea %s tiene páginas previas faltantes o corruptas. Reiniciando de forma coherente desde página 1.",
                        task_id
                    )
                    # Reiniciar estado de forma coherente desde la página 1
                    task_state.update({
                        "status": "in_progress",
                        "next_cursor": None,
                        "pages_downloaded": 0,
                        "total_records": 0,
                        "page_files": [],
                        "updated_at": datetime.now().isoformat()
                    })
                    save_checkpoint(chk_path, checkpoint)

            cursor = task_state.get("next_cursor")
            page_num = task_state.get("pages_downloaded", 0) + 1
            page_files: List[Path] = [Path(p) for p in task_state.get("page_files", [])]
            total_records = task_state.get("total_records", 0)
            pages_in_this_run = 0
            consecutive_empty_pages = 0

            logger.info("Iniciando/Reanudando ingesta de %s (página %s, cursor %s)", task_id, page_num, cursor)
            task_state["status"] = "in_progress"
            save_checkpoint(chk_path, checkpoint)

            try:
                while True:
                    if max_pages is not None and pages_in_this_run >= max_pages:
                        logger.info("Límite de páginas alcanzado para esta ejecución (%s páginas).", max_pages)
                        break

                    req_params = dict(base_params)
                    if cursor is not None:
                        req_params["cursor"] = cursor

                    logger.info("GET /%s | Tarea %s | Página %s | cursor=%s", clean_endpoint, task_id, page_num, cursor)
                    response = self.client._request(f"/{clean_endpoint}", params=req_params)
                    if not isinstance(response, dict):
                        raise BallDontLieAPIError(f"Respuesta inesperada (no dict) en /{clean_endpoint}")

                    # Persistencia atómica de la página individual
                    page_filename = f"{task_id}_page_{page_num}.json"
                    # Conserva nombres legibles en condiciones normales, pero
                    # evita rutas > MAX_PATH en Windows (por ejemplo, dentro de
                    # directorios temporales de pytest). La identidad completa
                    # permanece en el checkpoint, no en el nombre del archivo.
                    if len(str(output_dir / page_filename)) > 240:
                        task_hash = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:12]
                        page_filename = f"page_{task_hash}_{page_num}.json"
                    page_path = output_dir / page_filename
                    save_atomic_json(page_path, response)
                    if page_path not in page_files:
                        page_files.append(page_path)

                    page_data = extract_records_from_page(response)
                    records_in_page = len(page_data)
                    total_records += records_in_page

                    meta = response.get("meta") or {}
                    next_cursor = meta.get("next_cursor")

                    # Actualizar estado inmediatamente después de persistir la página
                    task_state.update({
                        "pages_downloaded": page_num,
                        "total_records": total_records,
                        "next_cursor": next_cursor,
                        "page_files": [str(p) for p in page_files],
                        "updated_at": datetime.now().isoformat()
                    })
                    save_checkpoint(chk_path, checkpoint)

                    pages_in_this_run += 1

                    # Política de fin de paginación y manejo de páginas vacías
                    if not next_cursor:
                        task_state["status"] = "completed"
                        task_state["next_cursor"] = None
                        save_checkpoint(chk_path, checkpoint)
                        logger.info("Finalizada paginación de %s (cursor nulo). Total registros: %s, páginas: %s",
                                    task_id, total_records, page_num)
                        break

                    if records_in_page == 0:
                        consecutive_empty_pages += 1
                        logger.warning(
                            "Anomalía en %s: página %s vacía (data=[]) pero next_cursor=%s activo (consecutiva %s/%s).",
                            task_id, page_num, next_cursor, consecutive_empty_pages, MAX_CONSECUTIVE_EMPTY_PAGES
                        )
                        if consecutive_empty_pages >= MAX_CONSECUTIVE_EMPTY_PAGES:
                            err_msg = (
                                f"Detenido por anomalía: {consecutive_empty_pages} páginas vacías consecutivas "
                                f"recibidas con next_cursor activo ({next_cursor})."
                            )
                            logger.error(
                                "Límite de páginas vacías consecutivas alcanzado (%s) en %s con cursor activo. "
                                "Estado marcado como incomplete (nunca completed).",
                                MAX_CONSECUTIVE_EMPTY_PAGES, task_id
                            )
                            task_state["status"] = "incomplete"
                            task_state["error_message"] = err_msg
                            # Preservar el cursor activo y archivos para permitir recuperación
                            task_state["next_cursor"] = next_cursor
                            save_checkpoint(chk_path, checkpoint)
                            break
                    else:
                        consecutive_empty_pages = 0

                    cursor = next_cursor
                    page_num += 1

            except Exception as exc:
                task_state["status"] = "error"
                task_state["error_message"] = str(exc)
                save_checkpoint(chk_path, checkpoint)
                logger.error("Error durante ingesta de %s en página %s: %s", task_id, page_num, exc)
                raise

            return {
                "task_id": task_id,
                "status": task_state["status"],
                "resumed": pages_in_this_run > 0 and page_num > pages_in_this_run,
                "pages_downloaded": task_state["pages_downloaded"],
                "total_records": task_state["total_records"],
                "next_cursor": task_state.get("next_cursor"),
                "page_files": [str(p) for p in page_files]
            }

    # Métodos de conveniencia por tipo de endpoint

    def ingest_players_catalog(self, per_page: int = 100, max_pages: Optional[int] = None) -> Dict[str, Any]:
        """Descarga paginada del catálogo completo de jugadores (/players)."""
        output_dir = self.base_dir / "players"
        return self.ingest_paginated_endpoint(
            endpoint="players",
            params={"per_page": per_page},
            output_dir=output_dir,
            task_id="players_catalog",
            max_pages=max_pages
        )

    def ingest_roster(
        self,
        team_id: int,
        season: int,
        per_page: int = 100,
        max_pages: Optional[int] = None
    ) -> Dict[str, Any]:
        """Descarga paginada de la plantilla de un equipo en una temporada (/rosters)."""
        output_dir = self.base_dir / "rosters" / f"season_{season}"
        task_id = f"roster_s{season}_t{team_id}"
        return self.ingest_paginated_endpoint(
            endpoint="rosters",
            params={"team_id": team_id, "season": season, "per_page": per_page},
            output_dir=output_dir,
            task_id=task_id,
            max_pages=max_pages
        )

    def ingest_match_endpoint(
        self,
        endpoint: str,
        match_id: int,
        season: Optional[int] = None,
        per_page: int = 100,
        max_pages: Optional[int] = None
    ) -> Dict[str, Any]:
        """Descarga paginada de estadísticas y eventos a nivel de partido."""
        clean_endpoint = endpoint.strip("/")
        if clean_endpoint not in self.SUPPORTED_ENDPOINTS:
            raise ValueError(f"Endpoint '{clean_endpoint}' no está soportado. Opciones: {self.SUPPORTED_ENDPOINTS}")

        season_part = f"season_{season}" if season is not None else "all_seasons"
        output_dir = self.base_dir / clean_endpoint / season_part
        task_id = f"{clean_endpoint}_s{season or 'x'}_m{match_id}"
        params = {"match_ids[]": match_id, "per_page": per_page}

        return self.ingest_paginated_endpoint(
            endpoint=clean_endpoint,
            params=params,
            output_dir=output_dir,
            task_id=task_id,
            max_pages=max_pages
        )
