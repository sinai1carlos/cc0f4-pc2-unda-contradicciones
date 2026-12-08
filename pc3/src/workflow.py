"""Política W0: workflow determinista con plan fijo.

Plan (prompt chaining con una rama por datos de la entrada y un evaluador):
1. buscar_articulos(pregunta, top_k=3)
2. leer_articulo para cada artículo indicado en la entrada
3. computar_vencimiento si la entrada trae un plazo; naturaleza = "caducidad" si la
   pregunta contiene la palabra "caducidad" (regla fija), si no "general"
4. el LLM redacta la respuesta final con las observaciones (una sola llamada)
5. el controlador la valida; si la rechaza, una reparación con el motivo del rechazo

Si una herramienta del plan devuelve error, el workflow no improvisa: termina con
TOOL_ERROR. El workflow nunca sigue remisiones ni reformula búsquedas.
"""

from __future__ import annotations

from typing import Any

import pc3_config as cfg
from agent import describe_plazo, fit_observations
from controller import RunState
from llm import extract_json_object

SYSTEM_PROMPT = (cfg.PROMPTS_DIR / f"workflow_sistema{cfg.PROMPT_SUFFIX}.txt").read_text(encoding="utf-8").strip()
ANSWER_TEMPLATE = (cfg.PROMPTS_DIR / f"workflow_respuesta{cfg.PROMPT_SUFFIX}.txt").read_text(encoding="utf-8")


def fixed_plan(entrada: dict[str, Any]) -> list[dict[str, Any]]:
    plan = [{"accion": "buscar_articulos", "argumentos": {"consulta": entrada["pregunta"], "top_k": 3},
             "motivo": "plan fijo: paso 1"}]
    for art in entrada.get("articulos") or []:
        plan.append({"accion": "leer_articulo", "argumentos": {"articulo": art},
                     "motivo": "plan fijo: artículo indicado en la entrada"})
    if entrada.get("plazo"):
        naturaleza = "caducidad" if "caducidad" in entrada["pregunta"].lower() else "general"
        plan.append({"accion": "computar_vencimiento", "argumentos": {"naturaleza": naturaleza},
                     "motivo": f"plan fijo: regla de palabra clave -> {naturaleza}"})
    return plan


class WorkflowPolicy:
    def __init__(self, llm, limits: cfg.Limits = cfg.LIMITS, name: str = "W0_workflow"):
        self.llm = llm
        self.limits = limits
        self.name = name
        self.plan: list[dict[str, Any]] | None = None
        self.cursor = 0

    def decide(self, state: RunState) -> dict[str, Any]:
        if self.plan is None or state.step == 1:
            self.plan, self.cursor = fixed_plan(state.entrada), 0
        if state.observations and state.observations[-1]["status"] != "ok" and self.cursor <= len(self.plan):
            err = state.observations[-1]["error"] or {}
            return {"decision": {"accion": "__halt__", "razon": "TOOL_ERROR",
                                 "motivo": f"plan fijo interrumpido: {err.get('kind')} {err.get('code')}"},
                    "raw": "", "usage": {}, "error": None}
        if self.cursor < len(self.plan):
            decision = self.plan[self.cursor]
            self.cursor += 1
            return {"decision": decision, "raw": "", "usage": {}, "error": None}
        self.cursor = len(self.plan) + 1
        return self._answer(state)

    def _answer(self, state: RunState) -> dict[str, Any]:
        def build(obs_text: str) -> list[dict[str, str]]:
            user = ANSWER_TEMPLATE.format(
                pregunta=state.entrada["pregunta"],
                articulos=", ".join(state.entrada.get("articulos") or []) or "ninguno",
                plazo=describe_plazo(state.entrada.get("plazo")),
                observaciones=obs_text,
                rechazo=(f"RECHAZO DEL VALIDADOR: {state.last_rejection}. Corrige la respuesta.\n"
                         if state.last_rejection else ""),
            )
            return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

        messages, tokens, dropped = fit_observations(self.llm, build, state.observations, self.limits.max_input_tokens)
        if tokens > self.limits.max_input_tokens:
            return {"decision": None, "raw": "", "usage": {}, "error": "el contexto mínimo supera max_input_tokens"}
        gen = self.llm.generate(messages, self.limits.max_output_tokens)
        usage = {k: gen[k] for k in ("prompt_tokens", "output_tokens", "latency_ms")}
        usage["observations_dropped"] = dropped
        try:
            answer = extract_json_object(gen["text"])
        except ValueError as exc:
            return {"decision": None, "raw": gen["text"], "usage": usage, "error": str(exc)}
        return {"decision": {"accion": "responder", "argumentos": answer, "motivo": "plan fijo: respuesta final"},
                "raw": gen["text"], "usage": usage, "error": None}
