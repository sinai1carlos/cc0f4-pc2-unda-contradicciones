"""Piloto de transferencia de la PC5: reglas y excepciones con un motor simbólico mínimo.

Pregunta técnica: si la relación regla-excepción entre artículos se representa como reglas
con prioridad (la excepción derrota a la regla que nombra), ¿se resuelven casos que la
configuración congelada de la PC4 (LLM 0.5B) no resuelve, y con qué supuestos nuevos?

Supuestos nuevos frente a la PC4:
- las reglas se escriben a mano a partir del texto de los artículos (data/reglas.json);
- los hechos del caso se dan ya estructurados (no se extraen del texto de la pregunta).

Motor: una regla se activa si todos sus antecedentes están en los hechos. Una conclusión
de una regla se descarta si se activa una excepción que la nombra (excepcion_de) y concluye
lo contrario. La salida incluye la cadena de artículos usada como justificación.

Uso (desde pc5/):
    python src/neurosimbolico.py            # motor simbólico (sin modelos)
    python src/neurosimbolico.py --llm      # además, la configuración congelada en los 3 casos
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PC5 = Path(__file__).resolve().parent.parent
OUT = PC5 / "results" / "transferencia"


def neg(lit: str) -> str:
    return lit[1:] if lit.startswith("-") else "-" + lit


def infer(reglas: list[dict[str, Any]], hechos: list[str], objetivo: str) -> dict[str, Any]:
    hechos = set(hechos)
    activas = [r for r in reglas if set(r["si"]) <= hechos]
    derrotadas = {r["excepcion_de"] for r in activas if r.get("excepcion_de")
                  and any(b["id"] == r["excepcion_de"] and b["entonces"] == neg(r["entonces"]) for b in activas)}
    vigentes = [r for r in activas if r["id"] not in derrotadas and r["entonces"].lstrip("-") == objetivo.lstrip("-")]
    if not vigentes:
        return {"conclusion": None, "reglas": [], "articulos": [], "derrotadas": sorted(derrotadas)}
    conclusiones = {r["entonces"] for r in vigentes}
    if len(conclusiones) > 1:  # conflicto sin prioridad declarada: no se decide
        return {"conclusion": "CONFLICTO", "reglas": [r["id"] for r in vigentes], "articulos": [],
                "derrotadas": sorted(derrotadas)}
    usadas = vigentes + [r for r in activas if r["id"] in derrotadas]
    articulos = list(dict.fromkeys(r["articulo"] for r in usadas))
    return {"conclusion": conclusiones.pop(), "reglas": [r["id"] for r in usadas], "articulos": articulos,
            "derrotadas": sorted(derrotadas)}


def run_symbolic(casos, reglas) -> list[dict[str, Any]]:
    rows = []
    for c in casos:
        r = infer(reglas, c["hechos"], c["pregunta_objetivo"])
        ok = r["conclusion"] == c["esperado"]["conclusion"] and set(c["esperado"]["articulos"]) <= set(r["articulos"])
        rows.append({"task_id": c["task_id"], "sistema": "neurosimbolico", "exito": int(ok),
                     "conclusion": r["conclusion"], "articulos": ",".join(r["articulos"]),
                     "reglas": ",".join(r["reglas"]), "derrotadas": ",".join(r["derrotadas"]),
                     "tokens": 0, "llamadas_llm": 0})
    return rows


def run_llm(casos) -> list[dict[str, Any]]:
    sys.path.insert(0, str(PC5 / "src"))
    import run_pc5  # fija el path y la configuración congelada de la PC4
    import evaluation as ev
    from experiments import Setup
    setup = Setup()
    rows = []
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    for c in casos:
        policy = run_pc5.frozen_policy(setup)
        run = setup.controller.run(c["tarea_llm"], policy)
        ok, why = ev.evaluate(run["final"], run["stop_reason"], c["esperado_llm"])
        ev.write_jsonl(OUT / "traces" / f"{c['task_id']}_{policy.name}.jsonl", run["trace"])
        final = run["final"] or {}
        rows.append({"task_id": c["task_id"], "sistema": f"pc4_{policy.name}", "exito": int(ok),
                     "conclusion": final.get("estado"), "articulos": ",".join(final.get("citas", [])),
                     "reglas": "", "derrotadas": "", "tokens": run["prompt_tokens"] + run["output_tokens"],
                     "llamadas_llm": sum(1 for t in run["trace"] if t["selected_tool"] in ("responder", "abstenerse")),
                     "stop_reason": run["stop_reason"], "respuesta": (final.get("respuesta") or "")[:200],
                     "fallo": why})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    args = ap.parse_args()
    reglas = json.loads((PC5 / "data" / "reglas.json").read_text(encoding="utf-8"))["reglas"]
    casos = [json.loads(l) for l in (PC5 / "data" / "transferencia.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = run_symbolic(casos, reglas)
    if args.llm:
        rows += run_llm(casos)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "resultados.csv", index=False, encoding="utf-8")
    print(df.drop(columns=[c for c in ("respuesta", "fallo") if c in df]).to_string(index=False))


if __name__ == "__main__":
    main()
