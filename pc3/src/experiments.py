"""Ejecución de los experimentos 1 y 2 y de las pruebas de robustez.

Cada ejecución se guarda en cuanto termina (JSONL), así que una corrida interrumpida
se puede retomar: el experimento 1 salta los pares (tarea, política) ya guardados y el
experimento 2 repite solo las configuraciones de memoria incompletas, porque la memoria
de una interacción depende de las anteriores.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

import pc3_config as cfg
import evaluation as ev
from agent import AgentPolicy, ScriptedPolicy
from controller import Controller
from llm import load_llm
from memory import Encoder, MemoryManager
from tools import CorpusVersions, Retriever, ToolBox
from workflow import WorkflowPolicy


class Setup:
    def __init__(self):
        t0 = time.perf_counter()
        self.corpus = CorpusVersions()
        self.retriever = Retriever()
        self.toolbox = ToolBox(self.retriever, self.corpus)
        self.llm = load_llm()
        self.controller = Controller(self.toolbox)
        self.encoder = Encoder(self.retriever.dense)
        self.setup_s = round(time.perf_counter() - t0, 1)

    def manifest(self) -> dict[str, Any]:
        return {
            "fecha_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocolo": cfg.PROTOCOL, "reparacion_formato": cfg.FORMAT_REPAIR, "run_tag": cfg.RUN_TAG,
            "llm": self.llm.model_id, "llm_real": self.llm.real, "decoding": "greedy (do_sample=False)",
            "max_output_tokens": cfg.LIMITS.max_output_tokens, "recuperador": self.retriever.describe(),
            "limites": cfg.LIMITS.__dict__, "tool_timeout_s": cfg.TOOL_TIMEOUT_S,
            "memoria": {"top_k": cfg.MEMORY_TOP_K, "min_relevancia": cfg.MEMORY_MIN_RELEVANCE,
                        "pesos": cfg.MEMORY_WEIGHTS},
            "corpus_sha256": self.corpus.corpus_sha256,
            "datos_sha256": {p.name: __import__("corpus").sha256_file(p) for p in
                             (cfg.TASKS_PATH, cfg.EXPECTED_PATH, cfg.MEMORY_SCENARIOS_PATH, cfg.VERSIONS_PATH)},
            "preparacion_s": self.setup_s,
        }


def _strip(run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in run.items() if k != "trace"}


def _save_trace(run: dict[str, Any], name: str) -> None:
    ev.write_jsonl(cfg.TRACES_DIR / f"{name}.jsonl", run["trace"])


# Experimento 1 -----------------------------------------------------------------------------

def run_exp1(setup: Setup, log=print) -> pd.DataFrame:
    tasks = ev.read_jsonl(cfg.TASKS_PATH)
    expected = {e["task_id"]: e for e in ev.read_jsonl(cfg.EXPECTED_PATH)}
    runs_path = cfg.EXP1_DIR / "runs.jsonl"
    done = {(r["task_id"], r["policy"]) for r in (ev.read_jsonl(runs_path) if runs_path.exists() else [])}
    for task in tasks:
        for make in (lambda: WorkflowPolicy(setup.llm), lambda: AgentPolicy(setup.llm)):
            policy = make()
            if (task["task_id"], policy.name) in done:
                continue
            log(f"{time.strftime('%H:%M:%S')} {task['task_id']} {policy.name} ...")
            run = setup.controller.run(task, policy)
            _save_trace(run, f"exp1_{task['task_id']}_{policy.name}")
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_strip(run), ensure_ascii=False, default=str) + "\n")
            final = run["final"] or {}
            log(f"   {run['stop_reason']} pasos={run['steps']} herramientas={run['tool_calls']} "
                f"estado={final.get('estado')} fecha={final.get('fecha_vencimiento')} {run['latency_ms'] / 1000:.1f}s")
    runs = ev.read_jsonl(runs_path)
    traces = {r["run_id"]: ev.read_jsonl(cfg.TRACES_DIR / f"exp1_{r['task_id']}_{r['policy']}.jsonl") for r in runs}
    cats = {t["task_id"]: t["categoria"] for t in tasks}
    rows = pd.DataFrame([ev.exp1_row({**r, "trace": traces[r["run_id"]]}, expected[r["task_id"]], cats[r["task_id"]])
                         for r in runs])
    rows.to_csv(cfg.EXP1_DIR / "por_tarea.csv", index=False)
    return rows


# Experimento 2 -----------------------------------------------------------------------------

def scenario_task(s: dict[str, Any]) -> dict[str, Any]:
    return {"task_id": s["scenario_id"], "entrada": s["entrada"], "escenario": {}}


def run_exp2(setup: Setup, configs=("M0", "M1", "M2", "M3"), log=print) -> pd.DataFrame:
    scenarios = ev.read_jsonl(cfg.MEMORY_SCENARIOS_PATH)
    runs_path = cfg.EXP2_DIR / "runs.jsonl"
    previous = ev.read_jsonl(runs_path) if runs_path.exists() else []
    complete = {c for c in configs if sum(r["memory_config"] == c for r in previous) == len(scenarios)}
    kept = [r for r in previous if r["memory_config"] in complete]
    ev.write_jsonl(runs_path, kept)
    events: list[dict[str, Any]] = []
    for config in configs:
        if config in complete:
            continue
        mm = MemoryManager(config, setup.encoder, setup.corpus, cfg.EXP2_DIR / "memory_store" / config)
        for s in scenarios:
            mm.start_session(s["sesion"])
            block, records = mm.context_for(s["entrada"], s["version_corpus"])
            injected = [r["id"] for r in records if r["inyectado"]]
            block_tokens = setup.llm.count_tokens([{"role": "user", "content": block}]) if block else 0
            log(f"{time.strftime('%H:%M:%S')} {config} {s['scenario_id']} memoria={injected} ...")
            policy = AgentPolicy(setup.llm, memory_block=block)
            run = setup.controller.run(scenario_task(s), policy, version=s["version_corpus"], memory_ids=injected,
                                       run_meta={"memory_config": config, "scenario_id": s["scenario_id"],
                                                 "sesion": s["sesion"]})
            run["memory_records"] = records
            run["memory_block"] = block
            run["memory_block_tokens"] = block_tokens
            mm.record(s, run)
            _save_trace(run, f"exp2_{config}_{s['scenario_id']}")
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_strip(run), ensure_ascii=False, default=str) + "\n")
            final = run["final"] or {}
            log(f"   {run['stop_reason']} estado={final.get('estado')} fecha={final.get('fecha_vencimiento')} "
                f"usadas={final.get('memorias_usadas')} {run['latency_ms'] / 1000:.1f}s")
        events += [{"memory_config": config, **e} for e in mm.events]
    if events:
        with (cfg.EXP2_DIR / "eventos_memoria.jsonl").open("a", encoding="utf-8") as fh:
            for e in events:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    runs = ev.read_jsonl(runs_path)
    by_id = {s["scenario_id"]: s for s in scenarios}
    rows = pd.DataFrame([ev.exp2_row(r, by_id[r["scenario_id"]], r["memory_records"], r["memory_block_tokens"])
                         for r in runs])
    rows.to_csv(cfg.EXP2_DIR / "por_interaccion.csv", index=False)
    return rows


# Pruebas de robustez y terminación (políticas guionizadas, no LLM) -----------------------

def robustness_cases() -> list[dict[str, Any]]:
    tasks = {t["task_id"]: t for t in ev.read_jsonl(cfg.TASKS_PATH)}
    plazo_habil = {"task_id": "R-NP", "entrada": {"pregunta": "Plazo de 30 días naturales desde el 1 de setiembre de 2026.",
                   "articulos": [], "plazo": {"fecha_inicio": "2026-09-01", "cantidad": 30, "unidad": "dias",
                                              "computo_dias": "naturales"}}, "escenario": {}}
    with_fault = lambda tid, fault: {**tasks[tid], "task_id": f"{tid}-{fault}", "escenario": {"falla_herramienta": fault}}
    leer = lambda a: {"accion": "leer_articulo", "argumentos": {"articulo": a}, "motivo": "guion"}
    calc = lambda n: {"accion": "computar_vencimiento", "argumentos": {"naturaleza": n}, "motivo": "guion"}
    responder = lambda citas, estado="RESPONDE": {"accion": "responder", "argumentos": {
        "estado": estado, "relacion": "NO_APLICA", "respuesta": "respuesta del guion", "citas": citas}}
    return [
        {"prueba": "error transitorio recuperado por la política de la herramienta", "task": with_fault("T02", "transitorio_una_vez"),
         "guion": [calc("general"), responder(["cc_art_183"])], "esperado": "SUCCESS"},
        {"prueba": "error transitorio persistente; respuesta sin fecha verificada rechazada", "task": tasks["T08"],
         "guion": [calc("general"), responder(["cc_art_183"]), calc("caducidad")], "esperado": "TOOL_ERROR"},
        {"prueba": "salida inválida de la herramienta y salidas inválidas del modelo", "task": tasks["T09"],
         "guion": [calc("general"), "La fecha de vencimiento es el 2 de marzo de 2026.", responder(["cc_art_183"])],
         "esperado": "INVALID_OUTPUT"},
        {"prueba": "acción repetida", "task": tasks["T04"], "guion": [leer("1249"), leer("cc_art_1249")],
         "esperado": "REPEATED_ACTION"},
        {"prueba": "agotamiento de llamadas a herramientas", "task": tasks["T04"],
         "guion": [leer("1249"), leer("1250"), leer("1251"), leer("1252"), leer("1253")], "esperado": "MAX_STEPS"},
        {"prueba": "llamadas sin información nueva", "task": plazo_habil,
         "guion": [leer("183"), calc("general"), calc("caducidad"),
                   {"accion": "buscar_articulos", "argumentos": {"consulta": "El plazo se computa de acuerdo al calendario gregoriano", "top_k": 1}}],
         "esperado": "NO_PROGRESS"},
        {"prueba": "evidencia insuficiente: abstención", "task": tasks["T13"],
         "guion": [{"accion": "buscar_articulos", "argumentos": {"consulta": tasks["T13"]["entrada"]["pregunta"], "top_k": 3}},
                   {"accion": "abstenerse", "argumentos": {"motivo": "la evidencia no trata la remuneración mínima"}}],
         "esperado": "ABSTAIN"},
        {"prueba": "evidencia insuficiente no detectada: respuesta con una cita observada pero irrelevante",
         "task": tasks["T13"], "guion": [{"accion": "buscar_articulos", "argumentos": {"consulta": tasks["T13"]["entrada"]["pregunta"], "top_k": 1}},
                                         "__cita_primer_resultado__"], "esperado": "SUCCESS"},
        {"prueba": "artículo derogado: abstención", "task": tasks["T12"],
         "guion": [leer("1976"), {"accion": "abstenerse", "argumentos": {"motivo": "el artículo 1976 no está vigente"}}],
         "esperado": "ABSTAIN"},
    ]


class _FirstResultPolicy(ScriptedPolicy):
    """Guion que cita el primer resultado de la búsqueda, sea o no pertinente."""

    def decide(self, state):
        if self.cursor < len(self.decisions) and self.decisions[self.cursor] == "__cita_primer_resultado__":
            self.decisions[self.cursor] = {"accion": "responder", "argumentos": {
                "estado": "RESPONDE", "relacion": "NO_APLICA", "respuesta": "respuesta del guion",
                "citas": state.observed_ids[:1]}}
        return super().decide(state)


def run_robustness(setup: Setup) -> pd.DataFrame:
    rows = []
    for i, case in enumerate(robustness_cases(), start=1):
        policy = _FirstResultPolicy(case["guion"], name="guion")
        run = setup.controller.run(case["task"], policy, run_meta={"prueba": case["prueba"]})
        _save_trace(run, f"robustez_R{i:02d}")
        rows.append({"id": f"R{i:02d}", "prueba": case["prueba"], "task_id": case["task"]["task_id"],
                     "esperado": case["esperado"], "obtenido": run["stop_reason"],
                     "correcto": int(run["stop_reason"] == case["esperado"]),
                     "fecha_en_respuesta": (run["final"] or {}).get("fecha_vencimiento"),
                     "tool_errors": run["tool_errors"], "invalid_outputs": run["invalid_outputs"],
                     "pasos": run["steps"], "traza": f"results/{cfg.RUN_TAG}/traces/robustez_R{i:02d}.jsonl"})
    # Límite temporal: mismo controlador con un deadline vencido de antemano.
    quick = Controller(setup.toolbox, replace(cfg.LIMITS, total_deadline_s=0.0))
    tasks = {t["task_id"]: t for t in ev.read_jsonl(cfg.TASKS_PATH)}
    run = quick.run(tasks["T04"], ScriptedPolicy([]), run_meta={"prueba": "deadline agotado"})
    _save_trace(run, f"robustez_R{len(rows) + 1:02d}")
    rows.append({"id": f"R{len(rows) + 1:02d}", "prueba": "deadline total agotado", "task_id": "T04",
                 "esperado": "TIMEOUT", "obtenido": run["stop_reason"], "correcto": int(run["stop_reason"] == "TIMEOUT"),
                 "fecha_en_respuesta": None, "tool_errors": 0, "invalid_outputs": 0, "pasos": run["steps"],
                 "traza": f"results/{cfg.RUN_TAG}/traces/robustez_R{len(rows) + 1:02d}.jsonl"})
    df = pd.DataFrame(rows)
    df.to_csv(cfg.EXP1_DIR / "robustez.csv", index=False)
    return df
