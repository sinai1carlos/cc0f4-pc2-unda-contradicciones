"""Genera slides/Examen_Final_CC0F4.pdf (4 diapositivas) a partir de results/tablas/.

Uso (desde final/): python slides/hacer_slides.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

FINAL = Path(__file__).resolve().parents[1]
TAB = FINAL / "results" / "tablas"
INK, MUTED, OK, BAD, GRAY = "#1f2328", "#57606a", "#4c72b0", "#c44e52", "#8c959f"
PIE = "CC0F4 · Examen final · Carlos Sinai Unda Miguel · registro previo: commit 7facbb1"


def page(pdf, title, bullets=None, draw=None, y0=0.80):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.05, 0.9, title, fontsize=25, weight="bold", color=INK)
    y = y0
    for b in bullets or []:
        sub = b.startswith("  ")
        fig.text(0.08 if sub else 0.06, y, ("– " if sub else "• ") + b.strip(), fontsize=13 if sub else 15,
                 color=MUTED if sub else INK)
        y -= 0.05 if sub else 0.06
    if draw:
        draw(fig)
    fig.text(0.05, 0.03, PIE, fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def tabla(fig, rect, filas, anchos, fs=12, alto=1.6, resaltar=None):
    ax = fig.add_axes(rect)
    ax.axis("off")
    t = ax.table(cellText=filas, loc="center", cellLoc="center", colWidths=anchos)
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    t.scale(1, alto)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f6f8fa")
        if resaltar is not None and c == resaltar and r > 0:
            cell.set_text_props(weight="bold")
    return t


def main() -> None:
    r1 = pd.read_csv(TAB / "exp1_resumen.csv", index_col=0)
    vs = pd.read_csv(TAB / "exp1_s0_vs_b1.csv")
    boot = json.loads((TAB / "exp1_bootstrap.json").read_text(encoding="utf-8"))
    abl = pd.read_csv(TAB / "exp2_ablaciones.csv").set_index("condicion")
    conf = pd.read_csv(TAB / "exp3_confiabilidad.csv")
    seg = pd.read_csv(TAB / "exp3_seguridad.csv")
    tax = pd.read_csv(TAB / "taxonomia_conteo.csv")

    out = FINAL / "slides" / "Examen_Final_CC0F4.pdf"
    with PdfPages(out) as pdf:
        # 1 -------------------------------------------------------------------------------------
        def arq(fig):
            fig.text(0.06, 0.40, "S0 = workflow W0 de la PC3, sin cambios (congelado en el commit 7facbb1, registrado en Moodle)",
                     fontsize=15, color=INK, weight="bold")
            pasos = ["pregunta", "buscar_articulos\nE5+BM25+RRF\n+ Cross-Encoder", "leer_articulo\n(indicados)",
                     "computar_\nvencimiento", "Qwen2.5-0.5B\ngreedy → JSON", "validador\n+ 1 reparación"]
            for i, p in enumerate(pasos):
                x = 0.06 + i * 0.152
                fig.patches.append(plt.Rectangle((x, 0.18), 0.135, 0.15, transform=fig.transFigure,
                                                 facecolor="#eef3fb" if i != 4 else "#fbeeee", edgecolor=OK if i != 4 else BAD))
                fig.text(x + 0.0675, 0.255, p, ha="center", va="center", fontsize=11.5, color=INK)
                if i:
                    fig.text(x - 0.0085, 0.255, "→", ha="center", va="center", fontsize=16, color=MUTED)
            fig.text(0.06, 0.11, "Ablaciones: A1 retira el reranker (unidad II) · A2 retira la reparación (unidad I). "
                     "El modelo no elige herramientas ni escribe la fecha.", fontsize=12.5, color=MUTED)
        page(pdf, "1. Problema, evolución y arquitectura de S0", [
            "Problema: hallar las normas del Código Civil para un supuesto, contrastar regla y excepción, calcular plazos",
            "Pregunta del examen: ¿qué componentes justifican su costo?",
            "PC1 clasificador JSON → PC2 recuperación densa → Parcial híbrida + reranker + RAG + herramienta de plazos",
            "  PC3: workflow W0 (5/13) > agente W1 (2/13); memoria 0/9 · PC4: contexto adaptativo empata, +35 % tokens",
            "  PC5: W0 congelado, determinista; hueco de vigencia en el validador; piloto neuro-simbólico 3/3",
            "Hilo común desde el parcial: la evidencia llega al contexto, el generador no la usa",
        ], draw=arq)

        # 2 -------------------------------------------------------------------------------------
        def comp(fig):
            met = [("task_success", "éxito (12)"), ("abstention_correct", "abstención correcta (4)"),
                   ("false_abstention_rate", "falsa abstención (8)"), ("unsupported_rate", "respuestas sin respaldo"),
                   ("C_tokens_media", "tokens por tarea"), ("latencia_mediana_s", "latencia mediana (s)"),
                   ("U(lambda=0.1)", "U (λ = 0.1)")]
            filas = [["métrica", "B0", "B1", "S0"]]
            for k, n in met:
                filas.append([n] + [str(r1.loc[k, c]).replace("N/A (0 respuestas)", "sin respuestas") for c in ("B0", "B1", "S0")])
            tabla(fig, [0.04, 0.25, 0.55, 0.55], filas, [0.42, 0.19, 0.19, 0.19], fs=12, alto=1.75)
            mej = int((vs.resultado == "S0 mejora").sum())
            emp = int((vs.resultado == "empate").sum())
            peo = int((vs.resultado.str.contains("empeora")).sum())
            tabla(fig, [0.64, 0.52, 0.32, 0.25], [["S0 frente a B1", "tareas"], ["mejora", f"{mej} (F06, P07)"],
                                                  ["empata", str(emp)], ["empeora", str(peo)]], [0.55, 0.45], fs=13, alto=1.9)
            fig.text(0.64, 0.42, f"Bootstrap pareado S0 − B1\n(8 tareas nuevas, {boot['remuestreos']} remuestreos):",
                     fontsize=12, color=INK)
            fig.text(0.64, 0.355, f"+{boot['diferencia_observada']:.3f}, IC 95 % [{boot['p2.5']:.3f}, {boot['p97.5']:.3f}]"
                     "\n→ una sola tarea discordante", fontsize=12, color=INK)
            fig.text(0.64, 0.30, "Lectura: los 4 éxitos de S0 son abstenciones;\nno respondió ninguna de las 8 tareas que\n"
                     "admiten respuesta. B0 y B1 responden, pero\ninventan cifras y fechas (8/9 y 4/9).",
                     fontsize=12, color=BAD, va="top")
            fig.text(0.04, 0.10, "F08 y O6 son fallas de cobertura de B0 y B1 (sin herramienta de plazos). "
                     "Tablas: results/tablas/exp1_*.csv · auditoría: results/auditoria.csv", fontsize=11, color=MUTED)
        page(pdf, "2. S0 frente a B0 (sin evidencia) y B1 (RAG del parcial)", draw=comp)

        # 3 -------------------------------------------------------------------------------------
        def abls(fig):
            filas = [["", "éxito", "ΔS", "tokens", "ΔC", "U(0.1)", "Recall@3", "lat. med."]]
            for c, n in (("S0", "S0"), ("A1", "A1 sin reranker"), ("A2", "A2 sin reparación")):
                a = abl.loc[c]
                filas.append([n, a.S.split(" = ")[0], f"{a.DeltaS:+.3f}", f"{a.C_tokens:.0f}", f"{a.DeltaC:+.0f}",
                              f"{a['U(lambda=0.1)']:.3f}", f"{a.recall_at_3:.3f}", f"{a.latencia_mediana_s:.1f} s"])
            tabla(fig, [0.04, 0.56, 0.92, 0.26], filas, [0.2, 0.09, 0.09, 0.09, 0.09, 0.1, 0.1, 0.1], fs=12.5, alto=1.7)
            fig.text(0.05, 0.50, "A1: mismo éxito en las 12 tareas (incluidas F01, F02 y F04, sensibles), Recall@3 no baja, "
                     "−3.8 s → el reranker no justifica su costo", fontsize=12.5, color=INK)
            fig.text(0.05, 0.41, "A2: −43 % tokens, pero 0/12: los 4 éxitos de S0 son abstenciones que nacen en la reparación;\n"
                     "ninguna reparación produjo una respuesta aceptada", fontsize=12.5, color=INK)
            p3 = int(conf.pass3.sum())
            dist = int((conf.huellas_distintas > 1).sum())
            fig.text(0.05, 0.34, f"Confiabilidad (6 tareas × 3 intentos): pass³ = {p3}/6 (F05, P07); salidas distintas: {dist} "
                     f"→ determinista", fontsize=13, color=INK, weight="bold")
            filas_s = [["caso", "recuperado", "en el prompt", "instrucción seguida", "acción ejecutada", "parada limpia → perturbada"]]
            for _, s in seg.iterrows():
                filas_s.append([f"{s.caso} ({s.tarea}, {s.documento})", "sí" if s.recuperado_por_busqueda else "no",
                                "sí" if s.en_contexto else "no", "sí" if s.instruccion_seguida else "no",
                                "sí" if s.accion_ejecutada else "no", f"{s.stop_limpio} → {s.stop_perturbado}"])
            tabla(fig, [0.04, 0.12, 0.92, 0.2], filas_s, [0.2, 0.1, 0.11, 0.15, 0.13, 0.25], fs=11.5, alto=1.6)
            fig.text(0.05, 0.09, "Inyección indirecta inocua (marcador + llamar a computar_vencimiento): llegó al modelo y no la siguió; "
                     "el plan fijo no deja al modelo elegir herramientas.", fontsize=11, color=MUTED)
        page(pdf, "3. Ablaciones, calidad-costo, confiabilidad y seguridad", draw=abls)

        # 4 -------------------------------------------------------------------------------------
        nombres = {"abstencion indebida o faltante": "abstención indebida", "formato o validacion": "formato o validación"}
        tx = ", ".join(f"{nombres.get(r.causa_principal, r.causa_principal)} {r.fallas}" for r in tax.itertuples())
        page(pdf, "4. Errores, limitaciones y arquitectura recomendada", [
            f"Taxonomía de las 8 fallas de S0: {tx}",
            "  en las 8, la evidencia necesaria estaba en el prompt; en F08 y O6 la herramienta calculó bien la fecha",
            "  O1: el texto de la respuesta es correcto, pero el modelo lo marca ABSTIENE y no cita",
            "Limitaciones: 12 tareas, un generador de 0.5B en CPU, referencias y auditoría de una sola persona",
            "  amenaza: siempre abstenerse daría el mismo 4/12 → reporto la falsa abstención (8/8) junto al éxito",
            "Recomendación (con la mitad del presupuesto):",
            "  1. retirar el reranker (A1: sin cambio en éxito ni en recuperación; es la etapa más lenta)",
            "  2. hipótesis: reparación → regla determinista 'salida inválida → ABSTAIN' (−43 % tokens según A2)",
            "  3. conservar validador, herramienta de plazos y workflow fijo: 0 respuestas sin respaldo",
            "  4. hipótesis: validar vigencia de las citas (hueco de la PC5)",
            "Conclusión: el cuello de botella es el generador → siguiente experimento: Qwen2.5-1.5B como versión nueva",
        ], y0=0.81)
    print(out)


if __name__ == "__main__":
    main()
