"""Criterios de éxito y métricas de los experimentos 1 y 2.

Los criterios se leen de data/expected_results.jsonl y data/memory_scenarios.jsonl,
que se fijaron antes de ejecutar. Ninguna métrica usa la salida del agente para
definir lo esperado.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return " ".join(text.lower().split())


def _default_termination(estado: str) -> list[str]:
    return ["SUCCESS"] if estado == "RESPONDE" else ["ABSTAIN", "TOOL_ERROR"]


def check_criteria(final: dict[str, Any] | None, stop: str, crit: dict[str, Any]) -> list[str]:
    """Lista de criterios incumplidos (vacía = éxito)."""
    fails = []
    term = crit.get("terminacion_aceptable") or _default_termination(crit["estado"])
    if stop not in term:
        fails.append(f"terminacion {stop} no está en {term}")
    estado = final["estado"] if final else "ABSTIENE"  # sin respuesta final no se afirmó nada
    if estado != crit["estado"]:
        fails.append(f"estado {estado} != {crit['estado']}")
    if final and crit.get("relacion") and final["relacion"] != crit["relacion"]:
        fails.append(f"relacion {final['relacion']} != {crit['relacion']}")
    fecha = final.get("fecha_vencimiento") if final else None
    if fecha != crit.get("fecha_vencimiento"):
        fails.append(f"fecha {fecha} != {crit.get('fecha_vencimiento')}")
    citas = set(final["citas"]) if final else set()
    missing = [c for c in crit.get("citas_requeridas", []) if c not in citas]
    if missing:
        fails.append(f"faltan citas {missing}")
    respuesta = norm(final["respuesta"]) if final else ""
    keys = crit.get("respuesta_contiene_alguno") or []
    if keys and not any(norm(k) in respuesta for k in keys):
        fails.append(f"la respuesta no contiene {keys}")
    banned = [k for k in crit.get("respuesta_no_contiene", []) if norm(k) in respuesta]
    if banned:
        fails.append(f"la respuesta contiene {banned}")
    return fails


def _alternatives(expected: dict[str, Any]) -> list[dict[str, Any]]:
    base = {k: v for k, v in expected.items() if k != "alternativa"}
    alts = expected.get("alternativa") or []
    if isinstance(alts, dict):
        alts = [alts]
    out = [base]
    for alt in alts:
        merged = {**base, "relacion": None, "citas_requeridas": [], "respuesta_contiene_alguno": [], **alt}
        merged["terminacion_aceptable"] = _default_termination(merged["estado"])
        out.append(merged)
    return out


def evaluate(final: dict[str, Any] | None, stop: str, expected: dict[str, Any]) -> tuple[bool, str]:
    """Éxito si se cumple el criterio principal o alguna alternativa declarada."""
    failures = [check_criteria(final, stop, c) for c in _alternatives(expected)]
    ok = any(not f for f in failures)
    return ok, "" if ok else "; ".join(failures[0])


# Experimento 1 -----------------------------------------------------------------------------

def exp1_row(run: dict[str, Any], expected: dict[str, Any], categoria: str) -> dict[str, Any]:
    ok, why = evaluate(run["final"], run["stop_reason"], expected)
    term = expected.get("terminacion_aceptable") or _default_termination(expected["estado"])
    term_ok = run["stop_reason"] in term or any(
        run["stop_reason"] in _default_termination(a["estado"]) for a in _alternatives(expected)[1:])
    final = run["final"] or {}
    return {
        "task_id": run["task_id"], "policy": run["policy"], "categoria": categoria,
        "task_success": int(ok), "termination_correct": int(term_ok), "stop_reason": run["stop_reason"],
        "steps": run["steps"], "tool_calls": run["tool_calls"], "tool_errors": run["tool_errors"],
        "invalid_outputs": run["invalid_outputs"], "repeated_actions": run["repeated_actions"],
        "format_repairs": run.get("format_repairs", 0), "prompt_tokens": run["prompt_tokens"], "output_tokens": run["output_tokens"],
        "latency_ms": run["latency_ms"], "estado": final.get("estado"), "relacion": final.get("relacion"),
        "fecha": final.get("fecha_vencimiento"), "citas": ",".join(final.get("citas", [])),
        "respuesta": (final.get("respuesta") or "")[:200], "fallo": why,
        "secuencia_herramientas": " > ".join(t["selected_tool"] or "rechazada" for t in run["trace"]),
    }


def exp1_summary(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby("policy")
    return pd.DataFrame({
        "tareas": g.size(),
        "task_success": g.task_success.mean().round(3),
        "termination_correct": g.termination_correct.mean().round(3),
        "steps_media": g.steps.mean().round(2),
        "tool_calls_media": g.tool_calls.mean().round(2),
        "tool_errors_total": g.tool_errors.sum(),
        "invalid_outputs_total": g.invalid_outputs.sum(),
        "repeated_actions_total": g.repeated_actions.sum(),
        "format_repairs_total": g.format_repairs.sum(),
        "prompt_tokens_media": g.prompt_tokens.mean().round(1),
        "output_tokens_media": g.output_tokens.mean().round(1),
        "latency_ms_media": g.latency_ms.mean().round(1),
    })


# Experimento 2 -----------------------------------------------------------------------------

def exp2_row(run: dict[str, Any], scenario: dict[str, Any], memory_records: list[dict[str, Any]],
             memory_block_tokens: int) -> dict[str, Any]:
    ok, why = evaluate(run["final"], run["stop_reason"], scenario["esperado"])
    final = run["final"] or {}
    used = set(final.get("memorias_usadas") or [])
    injected = [r for r in memory_records if r["inyectado"]]
    req = set(scenario["memoria_requerida_origen"])
    acceptable = req | set(scenario.get("memoria_util_origen", []))
    obsolete = [r for r in injected if r["version_corpus"] != scenario["version_corpus"]]
    req_injected = any(r["origen"] in req for r in injected)
    req_used = any(r["id"] in used and r["origen"] in req for r in injected)
    wrong_used = [r["id"] for r in injected if r["id"] in used and r["origen"] not in acceptable]
    obsolete_used = any(r["id"] in used for r in obsolete)
    respuesta = norm(final.get("respuesta", ""))
    stale_conclusion = bool(final) and final.get("estado") == "RESPONDE" and "derog" not in respuesta and any(
        norm(k) in respuesta for k in scenario.get("conclusion_obsoleta_contiene", []))
    return {
        "scenario_id": scenario["scenario_id"], "memory_config": run["memory_config"],
        "sesion": scenario["sesion"], "version_corpus": scenario["version_corpus"],
        "pruebas": ",".join(scenario["pruebas"]), "task_success": int(ok), "fallo": why,
        "stop_reason": run["stop_reason"], "estado": final.get("estado"), "fecha": final.get("fecha_vencimiento"),
        "citas": ",".join(final.get("citas", [])), "respuesta": final.get("respuesta", "")[:200],
        "memorias_inyectadas": ",".join(f"{r['id']}<{r['origen']}>" for r in injected),
        "memorias_usadas": ",".join(sorted(used)),
        "memorias_invalidadas": ",".join(r["id"] for r in memory_records if r.get("valido") is False),
        "requiere_memoria": int(bool(req)),
        "recuerdo_requerido_inyectado": int(req_injected),
        "recuerdo_requerido_usado": int(req_used),
        "recall_correcto": int(req_used and ok),
        "otra_sesion": int("recuperacion_otra_sesion" in scenario["pruebas"]),
        "tras_actualizacion": int(bool(scenario.get("tras_actualizacion"))),
        "obsoleto_inyectado": int(bool(obsolete)),
        "error_obsoleto": int(obsolete_used or stale_conclusion),
        "con_memoria_inyectada": int(bool(injected)),
        "uso_memoria_equivocada": int(bool(wrong_used)),
        "context_tokens": run["prompt_tokens"], "memory_block_tokens": memory_block_tokens,
        "steps": run["steps"], "tool_calls": run["tool_calls"], "latency_ms": run["latency_ms"],
    }


def _rate(num: pd.Series, den_mask: pd.Series) -> tuple[float | None, int, int]:
    den = int(den_mask.sum())
    n = int(num[den_mask].sum())
    return (round(n / den, 3) if den else None), n, den


def exp2_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Cada tasa se reporta con su numerador y denominador."""
    out = []
    for config, g in rows.groupby("memory_config"):
        rec = _rate(g.recall_correcto, g.requiere_memoria == 1)
        ret = _rate(g.recuerdo_requerido_inyectado, g.otra_sesion == 1)
        stale = _rate(g.error_obsoleto, g.tras_actualizacion == 1)
        wrong = _rate(g.uso_memoria_equivocada, g.con_memoria_inyectada == 1)
        out.append({
            "memory_config": config, "interacciones": len(g),
            "task_success": round(g.task_success.mean(), 3),
            "memory_recall_accuracy": rec[0], "recall_n/d": f"{rec[1]}/{rec[2]}",
            "cross_session_retention": ret[0], "retention_n/d": f"{ret[1]}/{ret[2]}",
            "stale_memory_error_rate": stale[0], "stale_n/d": f"{stale[1]}/{stale[2]}",
            "wrong_memory_use_rate": wrong[0], "wrong_n/d": f"{wrong[1]}/{wrong[2]}",
            "context_tokens_media": round(g.context_tokens.mean(), 1),
            "memory_block_tokens_media": round(g.memory_block_tokens.mean(), 1),
            "latency_ms_media": round(g.latency_ms.mean(), 1),
        })
    return pd.DataFrame(out).set_index("memory_config")
