"""Genera slides/PC5_CC0F4.pdf (4 diapositivas) a partir de los resultados.

Uso (desde pc5/): python slides/hacer_slides.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

PC5 = Path(__file__).resolve().parents[1]
ROB = PC5 / "results" / "robustez"
TRA = PC5 / "results" / "transferencia"
INK, MUTED, OK, BAD = "#1f2328", "#57606a", "#4c72b0", "#c44e52"


def page(pdf, title, bullets=None, draw=None, foot="CC0F4 · PC5 · Carlos Sinai Unda Miguel"):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.05, 0.9, title, fontsize=26, weight="bold", color=INK)
    if bullets:
        y = 0.78
        for b in bullets:
            sub = b.startswith("  ")
            fig.text(0.08 if sub else 0.06, y, ("– " if sub else "• ") + b.strip(), fontsize=14 if sub else 16,
                     color=MUTED if sub else INK)
            y -= 0.065 if not sub else 0.055
    if draw:
        draw(fig)
    fig.text(0.05, 0.03, foot, fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    res = pd.read_csv(ROB / "resumen.csv").set_index("condicion")
    tareas = pd.read_csv(ROB / "por_tarea.csv")
    tra = pd.read_csv(TRA / "resultados.csv")
    o, v = res.loc["original"], res.loc["variante"]
    out = PC5 / "slides" / "PC5_CC0F4.pdf"
    with PdfPages(out) as pdf:
        page(pdf, "1. Configuración congelada y casos", [
            "Configuración: A de la PC4 (= W0 de la PC3, commit 92efaaf), elegida en PC4 (commit ef864c9), sin cambios",
            "6 casos nuevos del Código Civil + 6 variantes controladas, esperados declarados antes (commit 37d3c19)",
            "  incompleta: V1 sin art. 220, V2 sin art. 56 (al que remite el 52) → lo correcto pasa a ser abstenerse",
            "  desactualizada / distractor: V3 art. 1373 marcado no vigente; V4 afirmación falsa de un tercero",
            "  formato / herramienta: V5 paráfrasis coloquial sin artículo; V6 calendario falla una vez",
            "Perturbaciones como versiones de la vista del corpus (data/perturbaciones.json); el corpus no se toca",
            "Greedy → determinista; aun así 3 intentos por caso (36 ejecuciones) para comprobarlo",
        ])

        def chart(fig):
            ax = fig.add_axes([0.07, 0.2, 0.4, 0.52])
            ax.bar(["originales", "variantes"], [o.tasa_exito, v.tasa_exito], color=[OK, BAD])
            ax.set_ylim(0, 1)
            ax.set_title("Tasa de éxito (18 ejecuciones por condición)", fontsize=13)
            for i, (rate, n) in enumerate([(o.tasa_exito, o.exitos), (v.tasa_exito, v.exitos)]):
                ax.text(i, rate + 0.03, f"{rate:.2f} ({n}/18)", ha="center", fontsize=13)
            ax.spines[["top", "right"]].set_visible(False)
            rows = [["", "originales", "variantes"],
                    ["pass³ empírico", o.pass3, v.pass3],
                    ["sin respaldo", o.sin_respaldo, v.sin_respaldo],
                    ["abstención correcta", o.abstencion_correcta, v.abstencion_correcta],
                    ["C (tokens)", f"{o.C_tokens:.0f}", f"{v.C_tokens:.0f}"],
                    ["casos con intentos distintos", str(o.tareas_con_salidas_distintas), str(v.tareas_con_salidas_distintas)]]
            t = fig.add_axes([0.55, 0.25, 0.4, 0.45])
            t.axis("off")
            tab = t.table(cellText=rows, loc="center", cellLoc="center", colWidths=[0.5, 0.25, 0.25])
            tab.auto_set_font_size(False)
            tab.set_fontsize(13)
            tab.scale(1, 2.0)
            fig.text(0.07, 0.075, "Los 6 éxitos son las abstenciones de V1 y V2 (3 intentos c/u). En los casos que exigen responder: "
                     "0/27.\nV3 aporta las 3 respuestas sin respaldo. Mismas huellas en los 3 intentos de los 12 casos → pass³ = éxito por tarea.",
                     fontsize=12, color=MUTED)
        page(pdf, "2. Robustez: resultados", draw=chart)

        page(pdf, "3. Dos errores explicados con trazas", [
            "V3 (art. 1373 no vigente): 1.ª respuesta rechazada por no citar; la reparación RESPONDE citando cc_art_1373",
            "  el validador comprueba que la cita se observó, no que esté vigente → SUCCESS del controlador, sin respaldo",
            "  el modelo incluso escribe que el estado es 'No Válido' y responde igual",
            "O3 (art. 1373 vigente): respuesta correcta en el texto, pero \"citas\": [] y luego \"citas\": [\"abstencion\"]",
            "  2 rechazos → INVALID_OUTPUT: el conocimiento está, falla el contrato de salida",
            "Lectura: el mismo caso falla cuando debía responder y 'responde' cuando debía abstenerse",
            "Determinismo: 3 intentos con la misma huella en los 12 casos → pass³ = tasa de éxito por tarea",
        ])

        sym = tra[tra.sistema == "neurosimbolico"]
        llm = tra[tra.sistema != "neurosimbolico"]
        page(pdf, "4. Transferencia: reglas y excepciones (neuro-simbólico)", [
            "Pregunta: ¿representar regla → excepción con prioridad resuelve casos que el LLM 0.5B no resuelve?",
            "Motor mínimo: la excepción derrota a la regla que nombra; salida = conclusión + cadena de artículos",
            "3 casos: 2005 / 1994 inc. 8 (suspensión), 1366 inc. 6 / 1369 (excepción que no aplica), 183 inc. 5 / 2007",
            f"Métrica (éxito): motor {int(sym.exito.sum())}/3 · configuración congelada {int(llm.exito.sum())}/3 en los mismos casos",
            "Supuestos nuevos: reglas a mano y hechos estructurados → el 3/3 mide la representación, no la extracción",
            "Fallo / límite: sin el hecho exacto ('dación en pago') la excepción no se activa; no hay extracción desde el texto",
            "Próxima hipótesis: el LLM solo extrae hechos y reglas en JSON; el motor decide y el validador verifica",
            "Fuente: Yao et al. (2024) τ-bench (passᵏ); Garcez y Lamb (2023) neurosymbolic AI",
        ])
    print(out)


if __name__ == "__main__":
    main()
