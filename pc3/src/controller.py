"""Controlador determinista de la PC3: límites, validación, ejecución de herramientas y parada.

El controlador no es un LLM. Recibe decisiones de una política (workflow W0 o agente W1),
las valida, ejecuta solo herramientas de la allowlist, actualiza el estado y decide
cuándo terminar. Las dos políticas pasan por el mismo controlador con los mismos límites.

Ciclo por paso: Perceive (estado + observaciones) -> Decide (política) -> validación
-> Act (herramienta) -> Observe (observación validada) -> actualización del estado.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import pc3_config as cfg
from pydantic import ValidationError

from tools import ARG_MODELS, TOOL_NAMES, ToolBox, normalize_article_id

TERMINAL_ACTIONS = ("responder", "abstenerse")
RELACIONES = ("REGLA_EXCEPCION", "CONTRADICCION", "COMPLEMENTARIAS", "NO_APLICA")
ESTADOS = ("RESPONDE", "ABSTIENE")


@dataclass
class RunState:
    task_id: str
    entrada: dict[str, Any]
    version: str = "v2_actual"
    fault: str = "ninguna"
    step: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    invalid_outputs: int = 0
    no_progress_streak: int = 0
    repeated_actions: int = 0
    format_repairs: int = 0
    observed_ids: list[str] = field(default_factory=list)
    read_ids: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    signatures: set[str] = field(default_factory=set)
    plazo_result: dict[str, Any] | None = None
    last_rejection: str | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    memory_ids: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    final: dict[str, Any] | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class Policy(Protocol):
    name: str

    def decide(self, state: RunState) -> dict[str, Any]:
        """Devuelve {"decision": dict | None, "raw": str, "usage": {...}, "error": str | None}."""


def _signature(action: str, args: dict[str, Any]) -> str:
    if action == "leer_articulo" and isinstance(args.get("articulo"), str):
        args = {"articulo": normalize_article_id(args["articulo"]) or args["articulo"]}
    if action == "buscar_articulos" and isinstance(args.get("consulta"), str):
        args = {**args, "consulta": " ".join(args["consulta"].lower().split())}
    return json.dumps({"a": action, "args": args}, ensure_ascii=False, sort_keys=True)


ACTION_ALIASES = {
    "respond": "responder", "responde": "responder", "respuesta": "responder", "answer": "responder",
    "abstener": "abstenerse", "abstain": "abstenerse", "abstencion": "abstenerse", "abstiene": "abstenerse",
    "buscar": "buscar_articulos", "buscar_articulo": "buscar_articulos", "search": "buscar_articulos",
    "leer": "leer_articulo", "leer_articulos": "leer_articulo", "read": "leer_articulo",
    "computar": "computar_vencimiento", "calcular_vencimiento": "computar_vencimiento",
}
FINAL_KEYS = ("estado", "relacion", "respuesta", "citas", "memorias_usadas")


def repair_decision(decision: Any) -> tuple[Any, list[str]]:
    """Reparación de formato determinista (protocolo v2, declarada).

    Solo corrige la forma, nunca el contenido: nombres de acción con alias conocidos,
    argumentos vacíos escritos como [] o null, campos de la respuesta final escritos fuera
    de "argumentos" y el motivo de una abstención. Cada cambio queda en la traza.
    """
    if not isinstance(decision, dict):
        return decision, []
    d = dict(decision)
    changes = []
    action = d.get("accion")
    if isinstance(action, str):
        canon = action.strip().lower()
        canon = ACTION_ALIASES.get(canon, canon)
        if canon != action:
            changes.append(f"accion {action!r} -> {canon!r}")
            d["accion"] = canon
    args = d.get("argumentos", {})
    if args is None or args == []:
        changes.append(f"argumentos {args!r} -> {{}}")
        args = {}
    if isinstance(args, dict):
        args = dict(args)
        if d.get("accion") == "responder":
            for key in FINAL_KEYS:
                if key not in args and key in d:
                    args[key] = d[key]
                    changes.append(f"{key} movido a argumentos")
        if d.get("accion") == "abstenerse" and not args.get("motivo") and isinstance(d.get("motivo"), str):
            args["motivo"] = d["motivo"]
            changes.append("motivo de la abstención tomado del campo motivo")
    d["argumentos"] = args
    return d, changes


def validate_decision(decision: Any) -> tuple[str, dict[str, Any], str]:
    """Forma de la decisión: {"accion", "argumentos", "motivo"}. Lanza ValueError si no cumple."""
    if not isinstance(decision, dict):
        raise ValueError("la decisión no es un objeto JSON")
    action, args = decision.get("accion"), decision.get("argumentos", {})
    if action not in TOOL_NAMES + TERMINAL_ACTIONS:
        raise ValueError(f"acción fuera de la allowlist: {action!r}")
    if not isinstance(args, dict):
        raise ValueError("argumentos debe ser un objeto")
    motivo = decision.get("motivo", "")
    return action, args, motivo if isinstance(motivo, str) else ""


def validate_final(action: str, args: dict[str, Any], state: RunState) -> dict[str, Any]:
    """Respuesta final verificable. Lanza ValueError con la razón del rechazo.

    - Las citas deben ser identificadores observados en esta ejecución.
    - La fecha nunca la escribe el modelo: la toma el controlador del último cálculo exitoso.
    - Una tarea con plazo solo puede responder si existe ese cálculo.
    - memorias_usadas debe referirse a recuerdos que estaban en el contexto.
    """
    if action == "abstenerse":
        motivo = args.get("motivo", "")
        return {"estado": "ABSTIENE", "relacion": "NO_APLICA",
                "respuesta": motivo if isinstance(motivo, str) else "", "citas": [],
                "fecha_vencimiento": None, "memorias_usadas": _memories(args, state)}
    estado = args.get("estado")
    if estado not in ESTADOS:
        raise ValueError(f"estado inválido: {estado!r}")
    relacion = args.get("relacion", "NO_APLICA")
    if relacion not in RELACIONES:
        raise ValueError(f"relacion inválida: {relacion!r}")
    respuesta = args.get("respuesta", "")
    if not isinstance(respuesta, str) or not (1 <= len(respuesta.strip()) <= 800):
        raise ValueError("respuesta debe ser texto de 1 a 800 caracteres")
    citas_raw = args.get("citas", [])
    if not isinstance(citas_raw, list) or not all(isinstance(c, str) for c in citas_raw):
        raise ValueError("citas debe ser una lista de identificadores")
    citas = [normalize_article_id(c) or c for c in citas_raw]
    unseen = [c for c in citas if c not in state.observed_ids]
    if unseen:
        raise ValueError(f"citas no observadas: {unseen}")
    memorias = _memories(args, state)
    if estado == "ABSTIENE":
        return {"estado": "ABSTIENE", "relacion": relacion, "respuesta": respuesta, "citas": citas,
                "fecha_vencimiento": None, "memorias_usadas": memorias}
    if not citas:
        raise ValueError("una respuesta debe citar al menos un artículo observado")
    fecha = None
    if state.entrada.get("plazo"):
        if state.plazo_result is None:
            raise ValueError("la tarea pide una fecha y no hay un cálculo exitoso de computar_vencimiento")
        fecha = state.plazo_result["fecha_vencimiento"]
    return {"estado": "RESPONDE", "relacion": relacion, "respuesta": respuesta, "citas": list(dict.fromkeys(citas)),
            "fecha_vencimiento": fecha, "memorias_usadas": memorias}


def _memories(args: dict[str, Any], state: RunState) -> list[str]:
    value = args.get("memorias_usadas", [])
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(m, str) for m in value):
        raise ValueError("memorias_usadas debe ser una lista de identificadores")
    unknown = [m for m in value if m not in state.memory_ids]
    if unknown:
        raise ValueError(f"memorias_usadas no estaban en el contexto: {unknown}")
    return value


class Controller:
    def __init__(self, toolbox: ToolBox, limits: cfg.Limits = cfg.LIMITS):
        self.toolbox = toolbox
        self.limits = limits

    def run(self, task: dict[str, Any], policy: Policy, *, version: str = "v2_actual",
            memory_ids: list[str] | None = None, run_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        lim = self.limits
        state = RunState(task_id=task["task_id"], entrada=task["entrada"], version=version,
                         fault=(task.get("escenario") or {}).get("falla_herramienta", "ninguna"),
                         memory_ids=list(memory_ids or []))
        run_id = uuid.uuid4().hex[:10]
        begin = time.perf_counter()

        current = {"repairs": []}

        def log(item: dict[str, Any]) -> None:
            base = {"format_repairs": current["repairs"], "run_id": run_id, "task_id": state.task_id, "policy": policy.name, "step": state.step,
                    "selected_tool": None, "arguments": None, "motivo": None, "decision_valid": None,
                    "observation_status": None, "state_updated": False, "tokens": {"prompt": 0, "output": 0},
                    "latency_ms": 0.0, "stop_reason": None}
            base.update(run_meta or {})
            base.update(item)
            state.trace.append(base)

        def stop(reason: str) -> dict[str, Any]:
            state.stop_reason = reason
            if state.trace:
                state.trace[-1]["stop_reason"] = reason
            else:
                log({"stop_reason": reason})
            return self._summary(run_id, state, policy, begin, run_meta)

        while True:
            if time.perf_counter() - begin >= lim.total_deadline_s:
                return stop("TIMEOUT")
            if state.step >= lim.max_steps:
                return stop("MAX_STEPS")
            if state.total_tokens > lim.max_total_tokens:
                return stop("TOKEN_BUDGET")
            state.step += 1
            out = policy.decide(state)
            usage = out.get("usage") or {}
            state.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            state.output_tokens += int(usage.get("output_tokens") or 0)
            tokens = {"prompt": int(usage.get("prompt_tokens") or 0), "output": int(usage.get("output_tokens") or 0)}
            llm_ms = float(usage.get("latency_ms") or 0.0)
            raw = (out.get("raw") or "")[:600]
            decision = out.get("decision")

            if decision and decision.get("accion") == "__halt__":  # solo el workflow determinista
                log({"selected_tool": "__halt__", "decision_valid": True, "motivo": decision.get("motivo"),
                     "tokens": tokens, "latency_ms": llm_ms})
                return stop(decision["razon"])

            repairs: list[str] = []
            if cfg.FORMAT_REPAIR and not out.get("error"):
                decision, repairs = repair_decision(decision)
                state.format_repairs += len(repairs)
            current["repairs"] = repairs
            try:
                if out.get("error"):
                    raise ValueError(out["error"])
                action, args, motivo = validate_decision(decision)
                if action in TERMINAL_ACTIONS:
                    final = validate_final(action, args, state)
                else:
                    # Contrato de argumentos: un error aquí es del modelo, no de la herramienta.
                    try:
                        ARG_MODELS[action].model_validate(args)
                    except ValidationError as exc:
                        detail = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'raiz'}: {e['msg']}" for e in exc.errors())
                        raise ValueError(f"argumentos inválidos para {action}: {detail}") from None
            except ValueError as exc:
                state.invalid_outputs += 1
                state.last_rejection = str(exc)[:240]
                log({"selected_tool": (decision or {}).get("accion") if isinstance(decision, dict) else None,
                     "arguments": (decision or {}).get("argumentos") if isinstance(decision, dict) else None,
                     "decision_valid": False, "rejection": state.last_rejection, "llm_raw": raw,
                     "tokens": tokens, "latency_ms": llm_ms})
                if state.invalid_outputs >= lim.max_invalid_outputs:
                    return stop("INVALID_OUTPUT")
                continue

            if action in TERMINAL_ACTIONS:
                state.final = final
                state.last_rejection = None
                log({"selected_tool": action, "arguments": args, "motivo": motivo, "decision_valid": True,
                     "llm_raw": raw, "tokens": tokens, "latency_ms": llm_ms, "final": final})
                return stop("SUCCESS" if final["estado"] == "RESPONDE" else "ABSTAIN")

            if state.tool_calls >= lim.max_tool_calls:
                log({"selected_tool": action, "arguments": args, "motivo": motivo, "decision_valid": True,
                     "observation_status": "denied_budget", "llm_raw": raw, "tokens": tokens, "latency_ms": llm_ms})
                return stop("MAX_STEPS")
            signature = _signature(action, args)
            if signature in state.signatures:
                state.repeated_actions += 1
                log({"selected_tool": action, "arguments": args, "motivo": motivo, "decision_valid": True,
                     "observation_status": "repeated_without_progress", "llm_raw": raw, "tokens": tokens,
                     "latency_ms": llm_ms})
                return stop("REPEATED_ACTION")
            state.signatures.add(signature)
            state.last_rejection = None

            obs = self.toolbox.execute(action, args, version=state.version, plazo=state.entrada.get("plazo"),
                                       fault=state.fault)
            state.tool_calls += 1
            new_ids = [i for i in obs["ids"] if i not in state.observed_ids]
            state.observed_ids.extend(new_ids)
            progress = bool(new_ids)
            if obs["status"] == "ok" and action == "leer_articulo" and obs["data"]["id"] not in state.read_ids:
                state.read_ids.append(obs["data"]["id"])
                progress = True  # texto completo nuevo, aunque el id ya apareciera en una búsqueda
            if obs["status"] == "ok" and action == "computar_vencimiento":
                progress = progress or state.plazo_result is None or \
                    state.plazo_result["fecha_vencimiento"] != obs["data"]["fecha_vencimiento"]
                state.plazo_result = obs["data"]
            state.observations.append({"step": state.step, **obs})
            state.no_progress_streak = 0 if progress else state.no_progress_streak + 1
            if obs["status"] != "ok":
                state.tool_errors += 1
            log({"selected_tool": action, "arguments": args, "motivo": motivo, "decision_valid": True,
                 "observation_status": obs["status"], "error_kind": (obs["error"] or {}).get("kind"),
                 "error_code": (obs["error"] or {}).get("code"), "tool_attempts": obs["attempts"],
                 "new_ids": new_ids, "state_updated": True, "llm_raw": raw, "tokens": tokens,
                 "latency_ms": round(llm_ms + obs["latency_ms"], 1), "tool_latency_ms": obs["latency_ms"]})
            if state.tool_errors >= lim.max_tool_errors:
                return stop("TOOL_ERROR")
            if state.no_progress_streak >= lim.no_progress_limit:
                return stop("NO_PROGRESS")

    @staticmethod
    def _summary(run_id: str, state: RunState, policy: Policy, begin: float,
                 run_meta: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "run_id": run_id, "task_id": state.task_id, "policy": policy.name, **(run_meta or {}),
            "version_corpus": state.version, "fault": state.fault, "stop_reason": state.stop_reason,
            "final": state.final, "steps": state.step, "tool_calls": state.tool_calls,
            "tool_errors": state.tool_errors, "invalid_outputs": state.invalid_outputs,
            "repeated_actions": state.repeated_actions, "format_repairs": state.format_repairs,
            "protocol": cfg.PROTOCOL, "model": cfg.GENERATOR_MODEL_ID, "prompt_tokens": state.prompt_tokens,
            "output_tokens": state.output_tokens, "latency_ms": round((time.perf_counter() - begin) * 1000, 1),
            "observed_ids": state.observed_ids, "memory_ids_in_context": state.memory_ids,
            "plazo_result": state.plazo_result, "trace": state.trace,
        }
