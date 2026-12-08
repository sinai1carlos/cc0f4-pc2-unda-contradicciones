"""Corridas de la PC4: A (W0 de la PC3) frente a B (W0 + contexto adaptativo).

Uso (desde pc4/):
    python src/run_pc4.py --split dev  --configs A,B_rem,B_rem_comp
    python src/run_pc4.py --split test --configs A,B

En test, "B" se resuelve con la variante elegida en dev (config.json, intervencion.seleccionada).
Cada ejecución se guarda en cuanto termina, así que una corrida interrumpida se retoma
saltando los pares (tarea, configuración) ya guardados.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PC4 = Path(__file__).resolve().parents[1]
ROOT = PC4.parent
CONFIG = json.loads((PC4 / "config.json").read_text(encoding="utf-8"))

# A se identifica por la etiqueta pc3: mismo protocolo y modelo que la corrida v2 de la PC3.
os.environ.setdefault("CC0F4_PC3_PROTOCOL", CONFIG["baseline_A"]["protocolo"])
os.environ.setdefault("CC0F4_PC3_MODEL", CONFIG["modelo"]["id"])
sys.path.insert(0, str(ROOT / "pc3" / "src"))
sys.path.insert(0, str(PC4 / "src"))

import pandas as pd  # noqa: E402

import evaluation as ev  # noqa: E402
from adaptive import AdaptivePolicy  # noqa: E402
from experiments import Setup  # noqa: E402
from workflow import WorkflowPolicy  # noqa: E402

VARIANTS = {
    "B_rem": {"compactar": False},
    "B_rem_comp": {"compactar": True},
}


def make_policy(name: str, setup: Setup):
    if name == "A":
        return WorkflowPolicy(setup.llm, name="A")
    if name == "B":
        name = CONFIG["intervencion"]["seleccionada"]
        if not name:
            raise SystemExit("config.json no tiene variante seleccionada: corre dev primero")
    return AdaptivePolicy(setup.llm, setup.corpus, name=name, **VARIANTS[name])


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "desconocido"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--configs", default="A,B")
    ap.add_argument("--tasks", default="", help="ids separados por coma (opcional)")
    args = ap.parse_args()

    out = PC4 / "results" / args.split
    traces = out / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    tasks = ev.read_jsonl(PC4 / "data" / f"tasks_{args.split}.jsonl")
    expected = {e["task_id"]: e for e in ev.read_jsonl(PC4 / "data" / f"expected_{args.split}.jsonl")}
    if args.tasks:
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["task_id"] in keep]

    setup = Setup()
    manifest = {**setup.manifest(), "split": args.split, "commit_repo": git_commit(),
                "baseline_A": CONFIG["baseline_A"], "intervencion": CONFIG["intervencion"]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    runs_path = out / "runs.jsonl"
    done = {(r["task_id"], r["config"]) for r in (ev.read_jsonl(runs_path) if runs_path.exists() else [])}
    for task in tasks:
        for name in args.configs.split(","):
            policy = make_policy(name, setup)
            if (task["task_id"], policy.name) in done:
                continue
            print(f"{time.strftime('%H:%M:%S')} {task['task_id']} {policy.name} ...", flush=True)
            run = setup.controller.run(task, policy, run_meta={"config": policy.name, "split": args.split})
            run["senales_adaptativas"] = getattr(policy, "signals", [])
            run["remisiones_seguidas"] = getattr(policy, "followed", [])
            ev.write_jsonl(traces / f"{task['task_id']}_{policy.name}.jsonl", run["trace"])
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({k: v for k, v in run.items() if k != "trace"}, ensure_ascii=False, default=str) + "\n")
            print(f"    {run['stop_reason']} tokens={run['prompt_tokens'] + run['output_tokens']} "
                  f"{run['latency_ms'] / 1000:.0f}s", flush=True)

    write_table(out, tasks, expected)


def write_table(out: Path, tasks: list[dict], expected: dict) -> pd.DataFrame:
    meta = {t["task_id"]: t for t in tasks}
    rows = []
    for run in ev.read_jsonl(out / "runs.jsonl"):
        if run["task_id"] not in meta:
            continue
        trace = ev.read_jsonl(out / "traces" / f"{run['task_id']}_{run['config']}.jsonl")
        row = ev.exp1_row({**run, "trace": trace}, expected[run["task_id"]], meta[run["task_id"]]["categoria"])
        row["config"] = run["config"]
        row["dificil"] = int(bool(meta[run["task_id"]].get("dificil")))
        row["total_tokens"] = run["prompt_tokens"] + run["output_tokens"]
        row["remisiones_seguidas"] = ",".join(run.get("remisiones_seguidas") or [])
        rows.append(row)
    df = pd.DataFrame(rows).drop(columns=["policy"]).sort_values(["task_id", "config"])
    cols = ["task_id", "config", "categoria", "dificil"] + [c for c in df.columns if c not in
                                                            ("task_id", "config", "categoria", "dificil")]
    df = df[cols]
    df.to_csv(out / "por_tarea.csv", index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    main()
