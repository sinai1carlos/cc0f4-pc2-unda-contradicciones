"""Genera slides/PC4_CC0F4.pdf (4 diapositivas) a partir de los resultados de test.

Uso (desde pc4/): python slides/hacer_slides.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

PC4 = Path(__file__).resolve().parents[1]
RES = PC4 / "results" / "test"
CFG = json.loads((PC4 / "config.json").read_text(encoding="utf-8"))
INK, MUTED, A_COL, B_COL = "#1f2328", "#57606a", "#4c72b0", "#dd8452"


def page(pdf, title, bullets=None, draw=None, foot="CC0F4 · PC4 · Carlos Sinai Unda Miguel"):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.05, 0.9, title, fontsize=26, weight="bold", color=INK)
    if bullets:
        y = 0.78
        for b in bullets:
            sub = b.startswith("  ")
            fig.text(0.08 if sub else 0.06, y, ("– " if sub else "• ") + b.strip(), fontsize=14 if sub else 16,
                     color=MUTED if sub else INK, wrap=True)
            y -= 0.065 if not sub else 0.055
    if draw:
        draw(fig)
    fig.text(0.05, 0.03, foot, fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    res = pd.read_csv(RES / "resumen.csv", index_col=0)
    par = pd.read_csv(RES / "pareado_A_vs_B_rem_comp.csv", index_col=0)
    a, b = res.loc["A"], res.loc["B_rem_comp"]
    lam, cref = CFG["costo"]["lambda"], CFG["costo"]["C_ref"]
    out = PC4 / "slides" / "PC4_CC0F4.pdf"
    with PdfPages(out) as pdf:
        page(pdf, "1. Problema e intervención", [
            "Baseline A: workflow W0 de la PC3 (etiqueta pc3, commit 92efaaf); falló todas las tareas ordinarias",
            "Fallo observado: W0 nunca sigue remisiones (349 → 333, 2005 → 1994 inc. 8)",
            "B = A + contexto adaptativo, una sola variable:",
            "  si un artículo leído remite a otro no leído → leer_articulo del remitido (profundidad 1, dentro del presupuesto)",
            "  extractos de la búsqueda ya leídos completos → se compactan (elegido en dev)",
            "Constantes: Qwen2.5-0.5B greedy, prompts, herramientas, validador, límites, corpus v2_actual",
            "Hipótesis refutable: S(B) > S(A) con menos de una llamada extra al LLM por tarea",
        ])
        page(pdf, "2. Diseño experimental", [
            "dev: 6 tareas de la PC3 (T02, T04, T06, T07, T08, T11) → solo para elegir la variante de B",
            "test: 10 tareas nuevas del corpus real, 3 difíciles (P02 1369→1366, P05 1429→1428 + plazo, P06 746→333)",
            "  incluye remisiones inútiles (P03, P04), abstención (P07), falla de herramienta (P08) y 2 controles",
            "Éxito: evaluador de la PC3 (terminación, estado, fecha de la herramienta, citas, frase clave)",
            f"Costo C = tokens LLM por tarea; C_ref = {cref} (media de W0 en la PC3); λ = {lam}; fijados antes",
            "U = S − λ·C/C_ref; regla de selección en dev: mayor U(0.1)",
            "Esperados y fechas escritos y verificados antes de ejecutar (commit d1716d0)",
        ])

        def chart(fig):
            ax1 = fig.add_axes([0.07, 0.2, 0.38, 0.52])
            ax1.bar(["A", "B"], [a.S, b.S], color=[A_COL, B_COL])
            ax1.set_ylim(0, 1)
            ax1.set_title("Éxito S en test (n = 10)", fontsize=14)
            for i, v in enumerate([a.S, b.S]):
                ax1.text(i, v + 0.03, f"{v:.1f}  ({int(round(v * 10))}/10)", ha="center", fontsize=13)
            ax2 = fig.add_axes([0.55, 0.2, 0.38, 0.52])
            ax2.bar(["A", "B"], [a.C_tokens, b.C_tokens], color=[A_COL, B_COL])
            ax2.set_title("Costo C (tokens por tarea)", fontsize=14)
            for i, v in enumerate([a.C_tokens, b.C_tokens]):
                ax2.text(i, v + 20, f"{v:.0f}", ha="center", fontsize=13)
            for ax in (ax1, ax2):
                ax.spines[["top", "right"]].set_visible(False)
            fig.text(0.07, 0.82, f"B − A: ΔS = {b.S - a.S:+.2f} · ΔC = {b.C_tokens - a.C_tokens:+.0f} tokens (+35 %) · "
                     f"ΔU(0) = {b['U_lambda_0.0'] - a['U_lambda_0.0']:+.3f} · ΔU({lam}) = "
                     f"{b[f'U_lambda_{lam}'] - a[f'U_lambda_{lam}']:+.3f} · latencia {a.latencia_s:.0f} → {b.latencia_s:.0f} s",
                     fontsize=14, color=INK)
            fig.text(0.07, 0.065, f"{int((par.dS == 0).sum())} empates de 10; éxitos de ambos: P07 (abstención) y P08 "
                     "(TOOL_ERROR sin fecha).\nLas 8 tareas que pedían responder terminan en ABSTAIN con A y con B.",
                     fontsize=12, color=MUTED)
        page(pdf, "3. Resultados en test", draw=chart)

        page(pdf, "4. Análisis y decisión", [
            "Favorable a B: ninguna en éxito. En P02, B reproduce la excepción correcta (1369) pero marca ABSTIENE",
            "Desfavorable: P06. B lee el 333 (prompt 659 → 1055), 1.ª respuesta \"estado\": \"NO_APLICA\",",
            "  reparación: abstención. 2220 vs 705 tokens, 68 vs 25 s, mismo fallo",
            "Costo de B = prompts más largos (744 → 885 por llamada) + 2 reparaciones extra (13 → 15 llamadas)",
            "El cuello de botella no es el contexto, es el paso final del generador 0.5B",
            "Decisión: conservo A (mismo S, menor costo; U(B) < U(A) para todo λ > 0)",
            "Siguiente hipótesis: verificación adaptativa del campo estado, o A vs B con Qwen2.5-1.5B",
            "Fuente: Jeong et al. (2024), Adaptive-RAG, NAACL. Semanas 11 (multi-salto) y 12 (U con λ)",
        ])
    print(out)


if __name__ == "__main__":
    main()
