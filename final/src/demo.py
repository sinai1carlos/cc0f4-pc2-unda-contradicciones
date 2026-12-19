"""Demostración en vivo: ejecuta una tarea con una condición y muestra cada paso.

Uso (desde final/):
    python src/demo.py F03                       # S0 sobre F03
    python src/demo.py F04 --cond A1             # sin reranker
    python src/demo.py F01 --top-k 5             # modificación: top-k de la búsqueda
    python src/demo.py F03 --version final_iny_1135
    python src/demo.py F02 --max-tokens 120 --max-invalid 1
    python src/demo.py --interactivo             # carga el sistema una vez y pide órdenes (para la defensa)

En modo interactivo cada línea es una orden con los mismos argumentos (por ejemplo "F05 --max-invalid 1");
"salir" termina. Las modificaciones de una orden se deshacen antes de la siguiente.

Las modificaciones (--top-k, --max-tokens, --max-invalid) solo existen en esta ejecución: no cambian
config/protocolo.json, el código evaluado ni results/. Nada se guarda.
"""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import replace

import sistema as sis
import workflow
from controller import Controller
from workflow import WorkflowPolicy


def mostrar_prompt(prompt: str) -> None:
    corte = prompt.find("OBSERVACIONES")
    texto = prompt[corte:] if corte >= 0 else prompt
    print("  " + texto[:1800].replace("\n", "\n  "))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("task_id", nargs="?")
    p.add_argument("--cond", default="S0", choices=sis.CONDICIONES)
    p.add_argument("--version", default=None, help="versión del corpus (por ejemplo final_iny_1135)")
    p.add_argument("--top-k", type=int, default=None, help="top_k de buscar_articulos (S0, A1, A2; 1 a 5)")
    p.add_argument("--max-tokens", type=int, default=None, help="tokens máximos de salida del LLM")
    p.add_argument("--max-invalid", type=int, default=None, help="salidas rechazadas antes de INVALID_OUTPUT")
    p.add_argument("--interactivo", action="store_true", help="cargar el sistema una vez y leer órdenes")
    return p


def correr(s, tareas, a) -> None:
    tarea = tareas[a.task_id]
    plan_original, politica_original = workflow.fixed_plan, sis.WorkflowPolicy
    controlador_original = s.controladores.get(a.cond)
    cambios = []
    try:
        if a.top_k is not None:
            def plan_modificado(entrada):
                plan = plan_original(entrada)
                plan[0]["argumentos"]["top_k"] = a.top_k
                return plan
            workflow.fixed_plan = plan_modificado
            cambios.append(f"top_k = {a.top_k} (S0 usa 3)")
        if a.cond in ("S0", "A1", "A2") and (a.max_tokens or a.max_invalid):
            lim = controlador_original.limits
            if a.max_tokens:
                lim = replace(lim, max_output_tokens=a.max_tokens)
                cambios.append(f"max_output_tokens = {a.max_tokens} (S0 usa 220)")
            if a.max_invalid:
                lim = replace(lim, max_invalid_outputs=a.max_invalid)
                cambios.append(f"max_invalid_outputs = {a.max_invalid} (S0 usa 2)")
            s.controladores[a.cond] = Controller(controlador_original.toolbox, limits=lim)
            if a.max_tokens:
                class PoliticaDemo(politica_original):
                    def __init__(self, llm, name="S0"):
                        super().__init__(llm, limits=lim, name=name)
                sis.WorkflowPolicy = PoliticaDemo

        print("\n== Configuración")
        print(f"  condición: {a.cond}: {sis.PROTOCOLO['condiciones'][a.cond]['descripcion']}")
        print(f"  modelo: {s.setup.llm.model_id} | real: {s.real} | corpus: {a.version or tarea['version_corpus']}")
        print(f"  modificaciones en vivo: {', '.join(cambios) or 'ninguna'}")
        print("\n== Entrada (lo único que ve el sistema)")
        print("  " + json.dumps(sis.entrada_sistema(tarea), ensure_ascii=False))

        run = s.ejecutar(a.cond, tarea, a.version)
    finally:
        workflow.fixed_plan, sis.WorkflowPolicy = plan_original, politica_original
        if controlador_original is not None:
            s.controladores[a.cond] = controlador_original

    print("\n== Acciones")
    for t in run["trace"]:
        args = json.dumps(t.get("arguments"), ensure_ascii=False)[:110]
        extra = f" -> {t['error_code']}" if t.get("error_code") else ""
        rech = f"  RECHAZADA: {t['rejection']}" if t.get("rejection") else ""
        print(f"  paso {t.get('step')}: {t.get('selected_tool')} {args}{extra}{rech}")
    print(f"\n  búsqueda top-3: {run.get('busqueda_top3')}")
    print(f"  evidencia que llegó al prompt: {run['evidencia_en_contexto']}")
    if run["prompts"]:
        print("\n== Evidencia en el último prompt")
        mostrar_prompt(run["prompts"][-1])
    print("\n== Respuesta")
    print("  " + json.dumps(run["final"], ensure_ascii=False))
    print(f"  parada: {run['stop_reason']} | tokens: {run['prompt_tokens'] + run['output_tokens']} | "
          f"llamadas al LLM: {run['llm_calls']} | latencia: {run['latency_ms'] / 1000:.1f} s")
    ok, motivo = sis.ev.evaluate(run["final"], run["stop_reason"], tarea["esperado"])
    print(f"\n== Evaluación (fuera del sistema): {'ÉXITO' if ok else 'FALLA'} {motivo}")


def main() -> None:
    p = parser()
    a = p.parse_args()
    if not a.interactivo and not a.task_id:
        p.error("indica una tarea o --interactivo")
    tareas = {t["task_id"]: t for t in sis.leer_tareas()}
    print("preparando el sistema (índice y modelos) ...", flush=True)
    s = sis.Sistema()
    if not a.interactivo:
        correr(s, tareas, a)
        return
    print("sistema listo. Escribe una orden (por ejemplo: F05 --max-invalid 1) o 'salir'.", flush=True)
    while True:
        try:
            linea = input("\ndemo> ").strip()
        except EOFError:
            break
        if linea in ("salir", "exit", "quit"):
            break
        if not linea:
            continue
        try:
            orden = p.parse_args(shlex.split(linea))
            if orden.task_id not in tareas:
                print(f"tarea desconocida: {orden.task_id}")
                continue
            correr(s, tareas, orden)
        except SystemExit:
            continue


if __name__ == "__main__":
    main()
