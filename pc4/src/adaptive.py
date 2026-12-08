"""Configuración B de la PC4: W0 + contexto adaptativo.

B ejecuta el mismo plan fijo de W0 (PC3) y cambia solo qué entra al contexto de la
respuesta final, según dos señales observables y deterministas:

1. Ampliar: si un artículo leído en el plan remite a otro que existe en el corpus y que
   aún no se leyó, se agrega leer_articulo de ese artículo (profundidad 1, solo
   remisiones de los artículos indicados en la entrada). Se respeta el presupuesto de
   herramientas y se reservan dos pasos para la respuesta y su reparación.
2. Compactar (opcional, se decide en dev): en la observación de buscar_articulos, los
   resultados cuyo texto completo ya está en el contexto por leer_articulo se muestran
   solo con su id, sin el extracto duplicado.

Si no hay remisiones pendientes y no hay duplicados, B hace exactamente lo mismo que A.
Modelo, prompts, límites, herramientas y validador no cambian.
"""

from __future__ import annotations

import copy
from typing import Any

import pc3_config as cfg
from controller import RunState
from tools import CorpusVersions
from workflow import WorkflowPolicy

COMPACT_MARK = "[texto completo en leer_articulo]"


def pending_remissions(state: RunState, corpus: CorpusVersions, already: list[str]) -> list[tuple[str, str]]:
    """(origen, destino) de las remisiones que se pueden leer, en el orden en que aparecen."""
    view = corpus.view(state.version)
    plan_ids = set()
    for obs in state.observations:
        if obs["tool"] == "leer_articulo" and obs["status"] == "ok":
            plan_ids.add(obs["data"]["id"])
    out = []
    for obs in state.observations:
        if obs["tool"] != "leer_articulo" or obs["status"] != "ok":
            continue
        origin = obs["data"]["id"]
        if origin in already:  # profundidad 1: no se siguen remisiones de una remisión
            continue
        for target in obs["data"]["remisiones"]:
            if target in state.read_ids or target in already or target in plan_ids:
                continue
            if view.get(target) is None:  # remisión a un artículo que no está en el corpus
                continue
            if (origin, target) not in out and all(t != target for _, t in out):
                out.append((origin, target))
    return out


def compact_observations(observations: list[dict[str, Any]], read_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for obs in observations:
        if obs["tool"] == "buscar_articulos" and obs["status"] == "ok" and read_ids:
            obs = copy.deepcopy(obs)
            for r in obs["data"]["resultados"]:
                if r["id"] in read_ids:
                    r["extracto"] = COMPACT_MARK
        out.append(obs)
    return out


class AdaptivePolicy(WorkflowPolicy):
    def __init__(self, llm, corpus: CorpusVersions, limits: cfg.Limits = cfg.LIMITS,
                 compactar: bool = False, name: str = "B_adaptativo"):
        super().__init__(llm, limits, name=name)
        self.corpus = corpus
        self.compactar = compactar
        self.followed: list[str] = []
        self.signals: list[dict[str, Any]] = []

    def decide(self, state: RunState) -> dict[str, Any]:
        if state.step == 1:
            self.followed, self.signals = [], []
        plan_done = self.plan is not None and state.step > 1 and self.cursor == len(self.plan)
        last_ok = not state.observations or state.observations[-1]["status"] == "ok"
        if plan_done and last_ok:
            pending = pending_remissions(state, self.corpus, self.followed)
            tools_left = state.tool_calls < self.limits.max_tool_calls
            steps_left = state.step + 2 <= self.limits.max_steps
            if pending:
                self.signals.append({"step": state.step, "pendientes": [t for _, t in pending],
                                     "presupuesto": bool(tools_left and steps_left)})
            if pending and tools_left and steps_left:
                origin, target = pending[0]
                self.followed.append(target)
                return {"decision": {"accion": "leer_articulo", "argumentos": {"articulo": target},
                                     "motivo": f"contexto adaptativo: {origin} remite a {target}"},
                        "raw": "", "usage": {}, "error": None}
        return super().decide(state)

    def _answer(self, state: RunState) -> dict[str, Any]:
        if not self.compactar:
            return super()._answer(state)
        original = state.observations
        state.observations = compact_observations(original, state.read_ids)
        try:
            return super()._answer(state)
        finally:
            state.observations = original
