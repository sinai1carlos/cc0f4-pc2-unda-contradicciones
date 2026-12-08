"""Resumen de la PC4 a partir de results/<split>/por_tarea.csv.

Uso (desde pc4/): python src/analisis.py --split test [--a A --b B_rem]
Escribe results/<split>/resumen.csv y results/<split>/pareado.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PC4 = Path(__file__).resolve().parents[1]
COSTO = json.loads((PC4 / "config.json").read_text(encoding="utf-8"))["costo"]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("config")
    res = pd.DataFrame({
        "tareas": g.size(),
        "S": g.task_success.mean(),
        "S_dificiles": df[df.dificil == 1].groupby("config").task_success.mean() if "dificil" in df else None,
        "C_tokens": g.total_tokens.mean(),
        "llamadas_herramienta": g.tool_calls.mean(),
        "latencia_s": g.latency_ms.mean() / 1000,
        "fallos": g.task_success.apply(lambda s: int((s == 0).sum())),
        "salidas_invalidas": g.invalid_outputs.sum(),
    })
    for lam in COSTO["lambdas_reportados"]:
        res[f"U_lambda_{lam}"] = res.S - lam * res.C_tokens / COSTO["C_ref"]
    return res.round(3)


def paired(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    cols = ["task_success", "total_tokens", "tool_calls", "latency_ms", "stop_reason", "estado", "citas"]
    p = df[df.config == a].set_index("task_id")[["categoria", "dificil"] + cols].join(
        df[df.config == b].set_index("task_id")[cols], lsuffix="_A", rsuffix="_B")
    p["dS"] = p.task_success_B - p.task_success_A
    p["dC"] = p.total_tokens_B - p.total_tokens_A
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--a", default="A")
    ap.add_argument("--b", default=None)
    args = ap.parse_args()
    out = PC4 / "results" / args.split
    df = pd.read_csv(out / "por_tarea.csv")
    res = summary(df)
    res.to_csv(out / "resumen.csv", encoding="utf-8")
    print(res.to_string())
    for b in ([args.b] if args.b else [c for c in res.index if c != args.a]):
        p = paired(df, args.a, b)
        p.to_csv(out / f"pareado_{args.a}_vs_{b}.csv", encoding="utf-8")
        d = res.loc[b] - res.loc[args.a]
        print(f"\n{b} - {args.a}: dS={d.S:+.3f} dC={d.C_tokens:+.1f} tokens "
              + " ".join(f"dU({lam})={d[f'U_lambda_{lam}']:+.3f}" for lam in COSTO["lambdas_reportados"]))
        print(f"  B gana en {int((p.dS > 0).sum())} tareas, pierde en {int((p.dS < 0).sum())}, "
              f"empata en {int((p.dS == 0).sum())}")


if __name__ == "__main__":
    main()
