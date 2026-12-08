"""Configuración fija de la PC3. Los límites se fijan antes de ejecutar los experimentos.

La PC3 reutiliza el código del examen parcial (carpeta ../parcial/src): corpus,
recuperador C, herramienta de plazos y configuración del generador. Este módulo
agrega esa carpeta al path para importarlos sin copiarlos.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARCIAL_SRC = Path(os.getenv("CC0F4_PARCIAL_SRC", ROOT.parent / "parcial" / "src"))
if str(PARCIAL_SRC) not in sys.path:
    sys.path.insert(0, str(PARCIAL_SRC))

import config as parcial_config  # noqa: E402  (configuración del examen parcial)

DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"

# Generador: por defecto el mismo modelo y decoding del examen parcial. CC0F4_PC3_MODEL
# permite la corrida de sensibilidad declarada con Qwen/Qwen2.5-1.5B-Instruct.
GENERATOR_MODEL_ID = os.getenv("CC0F4_PC3_MODEL", parcial_config.GENERATOR_MODEL_ID)

# Versión del protocolo. v1 = primera corrida (sin reparación de formato, prompts *_v1.txt).
# v2 = corrida declarada con las correcciones de formato descritas en el README.
PROTOCOL = os.getenv("CC0F4_PC3_PROTOCOL", "v2")
if PROTOCOL not in ("v1", "v2"):
    raise ValueError("CC0F4_PC3_PROTOCOL debe ser v1 o v2")
FORMAT_REPAIR = PROTOCOL == "v2"
PROMPT_SUFFIX = "_v1" if PROTOCOL == "v1" else ""
RUN_TAG = f"{PROTOCOL}_{GENERATOR_MODEL_ID.split('/')[-1].lower().replace('-instruct', '')}"
RESULTS_DIR = ROOT / "results" / RUN_TAG
EXP1_DIR = RESULTS_DIR / "exp1"
EXP2_DIR = RESULTS_DIR / "exp2"
TRACES_DIR = RESULTS_DIR / "traces"
for _d in (EXP1_DIR, EXP2_DIR, TRACES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TASKS_PATH = DATA_DIR / "tasks.jsonl"
EXPECTED_PATH = DATA_DIR / "expected_results.jsonl"
MEMORY_SCENARIOS_PATH = DATA_DIR / "memory_scenarios.jsonl"
VERSIONS_PATH = DATA_DIR / "versiones_corpus.json"

MAX_OUTPUT_TOKENS = parcial_config.MAX_NEW_TOKENS  # 220, greedy
RAG_CONDITION = parcial_config.RAG_CONDITION        # "C": denso + BM25 + RRF + Cross-Encoder

# Modos. Con 0 se valida el software sin descargar modelos: esos números no se reportan.
RUN_REAL_LLM = os.getenv("CC0F4_RUN_REAL_LLM", "1") == "1"
RUN_REAL_RETRIEVAL = parcial_config.RUN_REAL_RETRIEVAL
RUN_REAL_RERANKER = parcial_config.RUN_REAL_RERANKER


@dataclass(frozen=True)
class Limits:
    """Presupuestos del controlador, iguales para el workflow y el agente."""
    max_steps: int = 6                 # iteraciones del controlador (acciones + respuestas)
    max_tool_calls: int = 4            # llamadas reales a herramientas
    max_invalid_outputs: int = 2       # decisiones o respuestas rechazadas por el validador
    max_tool_errors: int = 2           # errores de herramienta observados
    no_progress_limit: int = 2         # llamadas seguidas sin información nueva
    total_deadline_s: float = 300.0    # tiempo total por tarea (CPU)
    max_input_tokens: int = 2200       # presupuesto de contexto por llamada al LLM
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    max_total_tokens: int = 16000      # entrada + salida acumuladas por tarea
    max_observation_chars: int = 1400  # texto de un artículo que entra al contexto
    memory_token_budget: int = 350     # parte del contexto reservada a memoria (exp. 2)


LIMITS = Limits()

# Tiempo máximo por herramienta. La de plazos aplica además su propia política
# del parcial (3 intentos, 0.2 s por intento, 0.8 s en total).
TOOL_TIMEOUT_S = {
    "buscar_articulos": 20.0,
    "leer_articulo": 2.0,
    "computar_vencimiento": 2.0,
}

STOP_REASONS = {
    "SUCCESS": "Respuesta final aceptada por el validador (citas observadas, fecha solo si la herramienta la produjo).",
    "ABSTAIN": "El sistema se abstuvo con una respuesta válida.",
    "MAX_STEPS": "Se alcanzó max_steps o max_tool_calls sin respuesta final.",
    "TIMEOUT": "Se superó total_deadline_s (comprobado entre pasos).",
    "TOOL_ERROR": "Errores de herramienta no recuperables: el workflow no puede seguir su plan o el agente acumuló max_tool_errors.",
    "INVALID_OUTPUT": "El modelo produjo max_invalid_outputs salidas rechazadas (JSON, acción fuera de la allowlist, argumentos fuera de contrato, citas no observadas o respuesta sin fecha verificada).",
    "NO_PROGRESS": "no_progress_limit llamadas seguidas sin artículos ni resultados nuevos.",
    "REPEATED_ACTION": "Se propuso una acción con la misma herramienta y los mismos argumentos que una anterior.",
    "TOKEN_BUDGET": "Se superó max_total_tokens de entrada más salida.",
}

# Memoria (experimento 2)
MEMORY_TOP_K = 2
# Coseno mínimo entre la pregunta y el recuerdo (E5 da cosenos altos incluso entre textos poco
# relacionados; el umbral se fija antes del experimento y no se ajusta con los resultados).
MEMORY_MIN_RELEVANCE = 0.75 if RUN_REAL_RETRIEVAL else 0.0
MEMORY_WEIGHTS = {"relevancia": 0.7, "recencia": 0.2, "importancia": 0.1}
