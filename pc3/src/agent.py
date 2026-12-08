"""Política W1: el LLM elige la siguiente acción y decide cuándo terminar.

El modelo solo propone. El controlador valida la propuesta, ejecuta la herramienta y
decide la parada. Lo que decide el LLM: qué herramienta usar, con qué argumentos
(consulta, artículo, naturaleza del plazo), cuándo responder o abstenerse y el
contenido de la respuesta. Lo que decide el controlador: si la acción está permitida,
si los argumentos cumplen el contrato, los límites, la repetición, el progreso y si
la respuesta final es verificable.
"""

from __future__ import annotations

import json
from typing import Any

import pc3_config as cfg
from controller import RunState
from llm import extract_json_object
from tools import observation_for_context

SYSTEM_PROMPT = (cfg.PROMPTS_DIR / f"agente_sistema{cfg.PROMPT_SUFFIX}.txt").read_text(encoding="utf-8").strip()
USER_TEMPLATE = (cfg.PROMPTS_DIR / f"agente_usuario{cfg.PROMPT_SUFFIX}.txt").read_text(encoding="utf-8")


def describe_plazo(plazo: dict[str, Any] | None) -> str:
    if not plazo:
        return "no"
    return (f"sí ({plazo['cantidad']} {plazo['unidad']}, cómputo {plazo['computo_dias']}, "
            f"desde {plazo['fecha_inicio']})")


def fit_observations(llm, build, observations: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, str]], int, int]:
    """Incluye las observaciones más recientes que quepan en el presupuesto de contexto.

    `build(lines)` arma los mensajes. Devuelve (mensajes, tokens, observaciones omitidas).
    """
    lines = [observation_for_context(o) for o in observations]
    for dropped in range(len(lines) + 1):
        kept = lines[dropped:]
        shown = (["(contexto: %d observaciones antiguas omitidas por presupuesto)" % dropped] if dropped else []) + kept
        messages = build("\n".join(shown) if shown else "ninguna")
        tokens = llm.count_tokens(messages)
        if tokens <= budget:
            return messages, tokens, dropped
    return messages, tokens, len(lines)


class AgentPolicy:
    def __init__(self, llm, limits: cfg.Limits = cfg.LIMITS, memory_block: str = "", name: str = "W1_agente"):
        self.llm = llm
        self.limits = limits
        self.memory_block = memory_block
        self.name = name

    def _build(self, state: RunState):
        lim = self.limits

        def build(obs_text: str) -> list[dict[str, str]]:
            user = USER_TEMPLATE.format(
                pregunta=state.entrada["pregunta"],
                articulos=", ".join(state.entrada.get("articulos") or []) or "ninguno",
                plazo=describe_plazo(state.entrada.get("plazo")),
                memoria=self.memory_block,
                paso=state.step, max_pasos=lim.max_steps,
                llamadas_restantes=max(lim.max_tool_calls - state.tool_calls, 0),
                observados=", ".join(state.observed_ids) or "ninguno",
                observaciones=obs_text,
                rechazo=(f"RECHAZO DEL CONTROLADOR EN EL PASO ANTERIOR: {state.last_rejection}\n"
                         if state.last_rejection else ""),
            )
            return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        return build

    def decide(self, state: RunState) -> dict[str, Any]:
        messages, tokens, dropped = fit_observations(self.llm, self._build(state), state.observations,
                                                     self.limits.max_input_tokens)
        if tokens > self.limits.max_input_tokens:
            return {"decision": None, "raw": "", "usage": {}, "error": "el contexto mínimo supera max_input_tokens"}
        gen = self.llm.generate(messages, self.limits.max_output_tokens)
        usage = {k: gen[k] for k in ("prompt_tokens", "output_tokens", "latency_ms")}
        usage["observations_dropped"] = dropped
        try:
            decision = extract_json_object(gen["text"])
        except ValueError as exc:
            return {"decision": None, "raw": gen["text"], "usage": usage, "error": str(exc)}
        return {"decision": decision, "raw": gen["text"], "usage": usage, "error": None}


class ScriptedPolicy:
    """Secuencia fija de decisiones para pruebas controladas del controlador. NO es un LLM."""

    def __init__(self, decisions: list[Any], name: str = "guion"):
        self.decisions = list(decisions)
        self.name = name
        self.cursor = 0

    def decide(self, state: RunState) -> dict[str, Any]:
        if self.cursor >= len(self.decisions):
            decision = {"accion": "abstenerse", "argumentos": {"motivo": "fin del guion"}}
        else:
            decision = self.decisions[self.cursor]
            self.cursor += 1
        if isinstance(decision, str):  # salida cruda no JSON
            try:
                return {"decision": extract_json_object(decision), "raw": decision, "usage": {}, "error": None}
            except ValueError as exc:
                return {"decision": None, "raw": decision, "usage": {}, "error": str(exc)}
        return {"decision": decision, "raw": json.dumps(decision, ensure_ascii=False), "usage": {}, "error": None}
