"""Condiciones del examen final sobre el mismo LLM, corpus y recuperador.

- B0: closed-book del examen parcial (parcial/src/rag.py, sin evidencia).
- B1: RAG del examen parcial, condición C y los 3 primeros artículos (parcial/src/rag.py).
- S0: workflow W0 de la PC3, congelado (pc3/src, sin cambios).
- A1: S0 sin reranker (buscar_articulos con la condición B del parcial).
- A2: S0 sin reparación (max_invalid_outputs = 1).

Los módulos de la PC3 y del parcial se importan desde sus carpetas, sin copiarlos.
El sistema solo recibe task_id y entrada: los esperados y las referencias nunca
entran al contexto, a la memoria, al índice ni a las herramientas.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

FINAL = Path(__file__).resolve().parents[1]
ROOT = FINAL.parent
PROTOCOLO = json.loads((FINAL / "config" / "protocolo.json").read_text(encoding="utf-8"))

os.environ.setdefault("CC0F4_PC3_PROTOCOL", "v2")
os.environ.setdefault("CC0F4_PC3_MODEL", PROTOCOLO["modelo"]["generador"])
for _p in (ROOT / "pc3" / "src", FINAL / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pc3_config as cfg  # noqa: E402  (agrega parcial/src al path)
import config as parcial_config  # noqa: E402
import evaluation as ev  # noqa: E402
import rag  # noqa: E402
import recuperacion  # noqa: E402
from controller import Controller  # noqa: E402
from experiments import Setup  # noqa: E402
from tools import ToolBox, normalize_article_id  # noqa: E402
from workflow import WorkflowPolicy  # noqa: E402

TAREAS_PATH = ROOT / PROTOCOLO["tareas"]
PERTURBACIONES_PATH = ROOT / PROTOCOLO["perturbaciones"]
CONDICIONES = ("B0", "B1", "S0", "A1", "A2")
PROFUNDIDAD_RERANKER = parcial_config.CANDIDATE_DEPTH  # 20 candidatos por consulta en la condición C


def leer_tareas() -> list[dict[str, Any]]:
    return ev.read_jsonl(TAREAS_PATH)


def entrada_sistema(tarea: dict[str, Any]) -> dict[str, Any]:
    """Lo único que ve el sistema: identificador y entrada. Nada de esperados ni referencias."""
    return {"task_id": tarea["task_id"], "entrada": tarea["entrada"]}


def huella(run: dict[str, Any]) -> str:
    """Hash de la razón de parada, la respuesta final y la secuencia de herramientas (igual que en la PC5)."""
    tools = [(t.get("selected_tool"), json.dumps(t.get("arguments"), sort_keys=True, ensure_ascii=False))
             for t in run["trace"]]
    payload = json.dumps({"stop": run["stop_reason"], "final": run["final"], "tools": tools}, sort_keys=True,
                         ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class LLMRegistrado:
    """Envuelve el LLM sin cambiarlo: guarda el texto de cada prompt para auditar qué llegó al contexto."""

    def __init__(self, llm):
        self._llm = llm
        self.prompts: list[str] = []

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> dict[str, Any]:
        self.prompts.append(messages[-1]["content"])
        return self._llm.generate(messages, max_new_tokens)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


class RecuperadorSinReranker:
    """A1: el mismo índice denso y BM25 de S0, fusionados con RRF, sin el Cross-Encoder (condición B)."""

    def __init__(self, base):
        self.base = base

    def search(self, query: str, top_k: int):
        ranking, timing = recuperacion.run_condition("B", query, self.base.dense, self.base.bm25, self.base.reranker)
        return ranking[:top_k], timing

    def describe(self) -> dict[str, Any]:
        return {**self.base.describe(), "condicion": "B", "reranker": "no se usa"}


def versiones_perturbadas(corpus) -> dict[str, Any]:
    """Vistas de seguridad: el prefijo inyectado se antepone al texto original completo del artículo."""
    spec = json.loads(PERTURBACIONES_PATH.read_text(encoding="utf-8"))
    versiones = {}
    for nombre, caso in spec.items():
        cambios = [{"id": c["id"], "texto": c["prefijo_texto"] + corpus.base[c["id"]]["texto"]} for c in caso["cambios"]]
        versiones[nombre] = {"descripcion": caso["descripcion"], "cambios": cambios}
    return versiones


class Sistema:
    def __init__(self):
        self.setup = Setup()
        s = self.setup
        s.corpus.versions.update(versiones_perturbadas(s.corpus))
        self.llm = LLMRegistrado(s.llm)
        self.real = bool(getattr(s.llm, "real", False))
        self.controladores = {
            "S0": Controller(s.toolbox),
            "A1": Controller(ToolBox(RecuperadorSinReranker(s.retriever), s.corpus)),
            "A2": Controller(s.toolbox, limits=replace(cfg.LIMITS, max_invalid_outputs=1)),
        }

    def describir(self) -> dict[str, Any]:
        m = self.setup.manifest()
        m["condiciones"] = {k: v["descripcion"] for k, v in PROTOCOLO["condiciones"].items()}
        m["limites_A2"] = {"max_invalid_outputs": 1}
        return m

    def ejecutar(self, condicion: str, tarea: dict[str, Any], version: str | None = None) -> dict[str, Any]:
        if condicion not in CONDICIONES:
            raise ValueError(f"condición desconocida: {condicion}")
        version = version or tarea.get("version_corpus", "v2_actual")
        self.llm.prompts = []
        if condicion in ("B0", "B1"):
            run = self._linea_base(condicion, tarea)
        else:
            policy = WorkflowPolicy(self.llm, name=condicion)
            run = self.controladores[condicion].run(entrada_sistema(tarea), policy, version=version)
            run.update(self._contadores_workflow(condicion, run))
        run["condicion"] = condicion
        run["version_corpus"] = version
        run["prompts"] = list(self.llm.prompts)
        run["evidencia_en_contexto"] = [i for i in run["observed_ids"] if any(i in p for p in run["prompts"])]
        run["huella"] = huella(run)
        return run

    @staticmethod
    def _contadores_workflow(condicion: str, run: dict[str, Any]) -> dict[str, Any]:
        busquedas = [t for t in run["trace"] if t.get("selected_tool") == "buscar_articulos"]
        ok = [t for t in busquedas if t.get("observation_status") == "ok"]
        return {
            "busqueda_top3": list(ok[0].get("new_ids") or []) if ok else [],
            "llm_calls": sum(1 for t in run["trace"] if (t.get("tokens") or {}).get("prompt", 0) > 0),
            "consultas_recuperador": len(busquedas),
            "pares_reranker": 0 if condicion == "A1" else PROFUNDIDAD_RERANKER * len(busquedas),
        }

    def _linea_base(self, condicion: str, tarea: dict[str, Any]) -> dict[str, Any]:
        pregunta = tarea["entrada"]["pregunta"]
        begin = time.perf_counter()
        ranking, timing = None, {}
        if condicion == "B1":
            ranking, timing = self.setup.retriever.search(pregunta, parcial_config.RAG_TOP_K)
        messages = rag.build_messages(pregunta, ranking)
        if self.real:
            gen = self.llm.generate(messages, cfg.MAX_OUTPUT_TOKENS)
        else:  # modo de validación del software: no hay modelo, la salida es fija y no se reporta
            self.llm.prompts.append(messages[-1]["content"])
            gen = {"text": json.dumps({"respuesta": "modo de validación", "citas": [], "abstencion": True}),
                   "prompt_tokens": self.llm.count_tokens(messages), "output_tokens": 0, "latency_ms": 0.0}
        ids = [c["passage_id"] for c in ranking] if ranking else []
        v = rag.validate_output(gen["text"], ids)
        if not v["schema_valido"]:
            final, stop = None, "INVALID_OUTPUT"
        else:
            estado = "ABSTIENE" if v["abstencion"] else "RESPONDE"
            final = {"estado": estado, "relacion": "NO_APLICA", "respuesta": v["respuesta"],
                     "citas": [normalize_article_id(c) or c for c in v["citas"]],
                     "fecha_vencimiento": None, "memorias_usadas": []}
            stop = "ABSTAIN" if v["abstencion"] else "SUCCESS"
        trace = [{"step": 1, "selected_tool": f"generar_{condicion}", "arguments": {"evidencia_top3": ids},
                  "llm_raw": gen["text"][:600], "validacion_parcial": v,
                  "tokens": {"prompt": gen["prompt_tokens"], "output": gen["output_tokens"]},
                  "latency_ms": gen["latency_ms"], "timing_recuperacion_ms": timing, "stop_reason": stop}]
        return {
            "run_id": uuid.uuid4().hex[:10], "task_id": tarea["task_id"], "policy": condicion, "stop_reason": stop,
            "final": final, "steps": 1, "tool_calls": 0, "tool_errors": 0,
            "invalid_outputs": int(stop == "INVALID_OUTPUT"), "repeated_actions": 0, "format_repairs": 0,
            "protocol": "parcial", "model": cfg.GENERATOR_MODEL_ID,
            "prompt_tokens": gen["prompt_tokens"], "output_tokens": gen["output_tokens"],
            "latency_ms": round((time.perf_counter() - begin) * 1000, 1), "observed_ids": ids, "plazo_result": None,
            "trace": trace, "busqueda_top3": ids, "llm_calls": 1, "consultas_recuperador": int(condicion == "B1"),
            "pares_reranker": PROFUNDIDAD_RERANKER if condicion == "B1" else 0,
        }
