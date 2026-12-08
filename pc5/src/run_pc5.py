"""PC5: robustez de la configuración congelada en la PC4.

Uso (desde pc5/):
    python src/run_pc5.py               # 12 casos x 3 intentos
    python src/run_pc5.py --resumen     # solo recalcula las métricas

La configuración se lee de ../pc4/config.json (decision_final.configuracion) y no se cambia.
Las perturbaciones del corpus están en data/perturbaciones.json y se registran como
versiones de la vista del corpus: el archivo del corpus no se modifica.

El generador usa decoding greedy, así que el sistema debería ser determinista. Aun así
se hacen 3 intentos independientes por caso (política y estado nuevos en cada uno) para
comprobarlo con datos y no por supuesto.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PC5 = Path(__file__).resolve().parents[1]
ROOT = PC5.parent
PC4_CONFIG = json.loads((ROOT / "pc4" / "config.json").read_text(encoding="utf-8"))
os.environ.setdefault("CC0F4_PC3_PROTOCOL", PC4_CONFIG["baseline_A"]["protocolo"])
os.environ.setdefault("CC0F4_PC3_MODEL", PC4_CONFIG["modelo"]["id"])
sys.path.insert(0, str(ROOT / "pc3" / "src"))
sys.path.insert(0, str(ROOT / "pc4" / "src"))

import pandas as pd  # noqa: E402

import evaluation as ev  # noqa: E402

OUT = PC5 / "results" / "robustez"
INTENTOS = 3


def frozen_policy(setup):
    from run_pc4 import VARIANTS
    from adaptive import AdaptivePolicy
    from workflow import WorkflowPolicy
    name = PC4_CONFIG["decision_final"]["configuracion"]
    if name == "A":
        return WorkflowPolicy(setup.llm, name="A")
    return AdaptivePolicy(setup.llm, setup.corpus, name=name, **VARIANTS[name])


def fingerprint(run: dict) -> str:
    """Huella de lo que el sistema hizo y respondió, para comparar intentos."""
    tools = [(t["selected_tool"], json.dumps(t["arguments"], sort_keys=True, ensure_ascii=False)) for t in run["trace"]]
    payload = json.dumps({"stop": run["stop_reason"], "final": run["final"], "tools": tools}, sort_keys=True,
                         ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def run_all() -> None:
    from experiments import Setup
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    casos = ev.read_jsonl(PC5 / "data" / "casos.jsonl")
    setup = Setup()
    setup.corpus.versions.update(json.loads((PC5 / "data" / "perturbaciones.json").read_text(encoding="utf-8")))
    manifest = {**setup.manifest(), "configuracion_pc4": PC4_CONFIG["decision_final"]["configuracion"],
                "commit_pc4": "ef864c9", "intentos": INTENTOS}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    runs_path = OUT / "runs.jsonl"
    done = {(r["task_id"], r["intento"]) for r in (ev.read_jsonl(runs_path) if runs_path.exists() else [])}
    for intento in range(1, INTENTOS + 1):
        for caso in casos:
            if (caso["task_id"], intento) in done:
                continue
            policy = frozen_policy(setup)
            print(f"{time.strftime('%H:%M:%S')} {caso['task_id']} intento {intento} ...", flush=True)
            run = setup.controller.run(caso, policy, version=caso["version_corpus"],
                                       run_meta={"intento": intento, "condicion": caso["condicion"]})
            run["huella"] = fingerprint(run)
            run["remisiones_seguidas"] = getattr(policy, "followed", [])
            ev.write_jsonl(OUT / "traces" / f"{caso['task_id']}_intento{intento}.jsonl", run["trace"])
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({k: v for k, v in run.items() if k != "trace"}, ensure_ascii=False, default=str) + "\n")
            print(f"    {run['stop_reason']} tokens={run['prompt_tokens'] + run['output_tokens']} huella={run['huella']}",
                  flush=True)


def unsupported(final: dict | None, expected: dict) -> bool:
    """Respuesta sin respaldo: responde cuando lo correcto era abstenerse, o responde sin las citas requeridas."""
    if not final or final.get("estado") != "RESPONDE":
        return False
    if expected["estado"] == "ABSTIENE":
        return True
    return any(c not in final.get("citas", []) for c in expected.get("citas_requeridas", []))


def resumen() -> None:
    casos = {c["task_id"]: c for c in ev.read_jsonl(PC5 / "data" / "casos.jsonl")}
    esperados = {e["task_id"]: e for e in ev.read_jsonl(PC5 / "data" / "esperados.jsonl")}
    rows = []
    for run in ev.read_jsonl(OUT / "runs.jsonl"):
        exp, caso = esperados[run["task_id"]], casos[run["task_id"]]
        ok, why = ev.evaluate(run["final"], run["stop_reason"], exp)
        final = run["final"] or {}
        rows.append({
            "task_id": run["task_id"], "par": caso["par"], "condicion": caso["condicion"], "tipo": caso["tipo"],
            "intento": run["intento"], "exito": int(ok), "stop_reason": run["stop_reason"],
            "estado": final.get("estado"), "citas": ",".join(final.get("citas", [])),
            "fecha": final.get("fecha_vencimiento"), "requiere_abstencion": int(exp["requiere_abstencion"]),
            "abstencion_correcta": int(exp["requiere_abstencion"] and ok),
            "sin_respaldo": int(unsupported(run["final"], exp)),
            "total_tokens": run["prompt_tokens"] + run["output_tokens"], "tool_calls": run["tool_calls"],
            "latencia_s": round(run["latency_ms"] / 1000, 1), "huella": run["huella"],
            "remisiones_seguidas": ",".join(run.get("remisiones_seguidas") or []),
            "respuesta": (final.get("respuesta") or "")[:200], "fallo": why,
        })
    df = pd.DataFrame(rows).sort_values(["condicion", "par", "intento"])
    df.to_csv(OUT / "por_ejecucion.csv", index=False, encoding="utf-8")

    tareas = df.groupby(["condicion", "task_id"]).agg(
        exitos=("exito", "sum"), intentos=("exito", "size"), huellas_distintas=("huella", "nunique")).reset_index()
    tareas["pass3"] = (tareas.exitos == tareas.intentos).astype(int)
    tareas.to_csv(OUT / "por_tarea.csv", index=False, encoding="utf-8")

    out = []
    for cond, g in df.groupby("condicion"):
        t = tareas[tareas.condicion == cond]
        req = g[g.requiere_abstencion == 1]
        out.append({
            "condicion": cond, "ejecuciones": len(g), "exitos": int(g.exito.sum()),
            "tasa_exito": round(g.exito.mean(), 3),
            "pass3": f"{int(t.pass3.sum())}/{len(t)}",
            "sin_respaldo": f"{int(g.sin_respaldo.sum())}/{len(g)}",
            "abstencion_correcta": f"{int(req.abstencion_correcta.sum())}/{len(req)}" if len(req) else "0/0",
            "C_tokens": round(g.total_tokens.mean(), 1), "llamadas": round(g.tool_calls.mean(), 2),
            "latencia_s": round(g.latencia_s.mean(), 1),
            "tareas_con_salidas_distintas": int((t.huellas_distintas > 1).sum()),
        })
    res = pd.DataFrame(out)
    res.to_csv(OUT / "resumen.csv", index=False, encoding="utf-8")
    print(res.to_string(index=False))
    o, v = res.set_index("condicion").loc["original"], res.set_index("condicion").loc["variante"]
    print(f"\nvariante - original: éxito {v.tasa_exito - o.tasa_exito:+.3f}, costo {v.C_tokens - o.C_tokens:+.1f} tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resumen", action="store_true")
    a = ap.parse_args()
    if not a.resumen:
        run_all()
    resumen()
