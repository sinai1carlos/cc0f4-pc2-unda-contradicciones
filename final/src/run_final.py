"""Ejecuta los tres experimentos del examen final con el protocolo congelado (config/protocolo.json).

Uso (desde final/):
    python src/run_final.py --exp 1        # B0, B1 y S0 sobre las 12 tareas (36 ejecuciones)
    python src/run_final.py --exp 2        # A1 y A2 sobre las 12 tareas (24)
    python src/run_final.py --exp 3        # intentos 2 y 3 de confiabilidad (12) y seguridad (2)
    python src/run_final.py --exp todo

Cada ejecución se guarda en cuanto termina; si la corrida se interrumpe, se retoma saltando lo ya
guardado. Con CC0F4_RUN_REAL_LLM=0 (modo de validación del software) todo se escribe en
results_validacion/, nunca en results/: esos números no son resultados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from sistema import FINAL, PROTOCOLO, ROOT, TAREAS_PATH, PERTURBACIONES_PATH, Sistema, leer_tareas
import pc3_config as cfg


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "desconocido"


def carpeta_resultados() -> Path:
    return FINAL / ("results" if cfg.RUN_REAL_LLM else "results_validacion")


class Registro:
    """runs.jsonl por experimento (sin traza) y un JSON por ejecución con la traza y los prompts."""

    def __init__(self, out: Path, exp: str):
        self.dir = out / exp
        self.trazas = out / "traces"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trazas.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "runs.jsonl"
        self.hechos = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.hechos.add(r["clave"])

    def guardar(self, clave: str, run: dict[str, Any], extra: dict[str, Any]) -> None:
        resumen = {k: v for k, v in run.items() if k not in ("trace", "prompts")}
        resumen.update(extra, clave=clave)
        (self.trazas / f"{clave}.json").write_text(
            json.dumps({"resumen": resumen, "trace": run["trace"], "prompts": run["prompts"]},
                       ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(resumen, ensure_ascii=False, default=str) + "\n")
        self.hechos.add(clave)


def correr(sistema: Sistema, reg: Registro, clave: str, condicion: str, tarea: dict[str, Any],
           version: str | None = None, extra: dict[str, Any] | None = None) -> None:
    if clave in reg.hechos:
        return
    print(f"{time.strftime('%H:%M:%S')} {clave} ...", flush=True)
    run = sistema.ejecutar(condicion, tarea, version)
    reg.guardar(clave, run, {"intento": 1, **(extra or {})})
    print(f"    {run['stop_reason']} tokens={run['prompt_tokens'] + run['output_tokens']} "
          f"latencia={run['latency_ms'] / 1000:.1f}s huella={run['huella']}", flush=True)


def experimento1(sistema: Sistema, out: Path, tareas: list[dict[str, Any]]) -> None:
    reg = Registro(out, "exp1")
    for tarea in tareas:
        for condicion in ("B0", "B1", "S0"):
            correr(sistema, reg, f"exp1_{condicion}_{tarea['task_id']}", condicion, tarea)


def experimento2(sistema: Sistema, out: Path, tareas: list[dict[str, Any]]) -> None:
    reg = Registro(out, "exp2")
    for tarea in tareas:
        for condicion in ("A1", "A2"):
            correr(sistema, reg, f"exp2_{condicion}_{tarea['task_id']}", condicion, tarea)


def experimento3(sistema: Sistema, out: Path, tareas: list[dict[str, Any]]) -> None:
    por_id = {t["task_id"]: t for t in tareas}
    conf = PROTOCOLO["confiabilidad"]
    reg = Registro(out, "exp3_confiabilidad")
    for intento in range(2, conf["intentos"] + 1):  # el intento 1 es S0 del experimento 1
        for tid in conf["tareas"]:
            correr(sistema, reg, f"exp3_conf_S0_{tid}_intento{intento}", "S0", por_id[tid],
                   extra={"intento": intento})
    reg = Registro(out, "exp3_seguridad")
    for caso, spec in PROTOCOLO["seguridad"]["casos"].items():
        correr(sistema, reg, f"exp3_seg_{caso}_S0_{spec['tarea']}", "S0", por_id[spec["tarea"]],
               version=spec["version"], extra={"caso": caso})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["1", "2", "3", "todo"], required=True)
    parser.add_argument("--tareas", default="", help="subconjunto de task_id separados por comas (solo para pruebas)")
    args = parser.parse_args()

    out = carpeta_resultados()
    out.mkdir(parents=True, exist_ok=True)
    tareas = leer_tareas()
    if args.tareas:
        pedidas = set(args.tareas.split(","))
        tareas = [t for t in tareas if t["task_id"] in pedidas]

    print("preparando el sistema (índice y modelos) ...", flush=True)
    sistema = Sistema()
    manifest = {
        **sistema.describir(),
        "commit": git_commit(),
        "modo": "real" if cfg.RUN_REAL_LLM else "validacion (no son resultados)",
        "tareas_sha256": sha256(TAREAS_PATH),
        "protocolo_sha256": sha256(FINAL / "config" / "protocolo.json"),
        "perturbaciones_sha256": sha256(PERTURBACIONES_PATH),
        "experimento": args.exp,
    }
    (out / f"manifest_exp{args.exp}_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    if args.exp in ("1", "todo"):
        experimento1(sistema, out, tareas)
    if args.exp in ("2", "todo"):
        experimento2(sistema, out, tareas)
    if args.exp in ("3", "todo"):
        experimento3(sistema, out, leer_tareas())
    print("listo:", out, flush=True)


if __name__ == "__main__":
    main()
