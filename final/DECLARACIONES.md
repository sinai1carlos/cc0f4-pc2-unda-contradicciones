# Declaraciones - Examen final CC0F4

**Autor:** Carlos Sinai Unda Miguel · **Modalidad:** individual

## Autoría

Declaro que comprendo el código, los resultados y las explicaciones de esta entrega. Usé herramientas de IA como apoyo, pero las decisiones, la interpretación técnica y la defensa del trabajo son responsabilidad mía.

## Herramientas de IA y para qué las usé

Usé Claude (Claude Code) para:

- generar una primera versión del código de `src/` (`sistema.py`, `run_final.py`, `tablas.py` y `demo.py`);
- proponer una primera versión de las 12 tareas, sus referencias y el protocolo (`data/tareas_finales.jsonl`, `data/perturbaciones/inyeccion.json`, `config/protocolo.json`);
- lanzar las ejecuciones en Docker;
- proponer un borrador de la auditoría (`results/auditoria.csv`) y de la taxonomía de errores (`results/taxonomia.csv`);
- redactar borradores del README, el informe y las diapositivas.

## Código y contenido reutilizado

- Del examen parcial (`parcial/src`, commit `6df7bd3`): corpus, recuperador (E5, BM25, RRF y Cross-Encoder), prompts y validación del RAG, herramienta de plazos y métricas. Se importan sin copiarlos.
- De la PC3 (`pc3/src`, commit `92efaaf`): workflow W0, controlador, herramientas, versiones del corpus y evaluador. Se importan sin modificarlos.
- De la PC4 y la PC5: las tareas P02, P07, O1 y O6 con sus resultados esperados, y C_ref y λ.
- Modelos públicos de Hugging Face: Qwen2.5-0.5B-Instruct, multilingual-e5-small y el Cross-Encoder mMiniLM de mMARCO. No los redistribuyo.

## Cómo lo verifiqué

- Comprobé el texto de cada artículo citado en las referencias contra el corpus y calculé a mano las fechas de F08 y O6.
- Ejecuté todo el flujo en modo de validación antes del registro y registré las tareas antes de las corridas reales.
- Regeneré todas las tablas desde las salidas guardadas con `src/tablas.py`, sin consultar modelos, y comprobé que las cifras del README y del informe coinciden con `results/tablas/`.
- Revisé las trazas de las fallas de S0 y las respuestas de B0 y B1 antes de aceptar la auditoría y la taxonomía.

## Qué hice personalmente

- Elegí congelar W0 de la PC3 como S0 y las dos ablaciones (sin reranker y sin reparación).
- Revisé y aprobé las tareas y referencias antes de registrarlas.
- Hice el commit de registro y el registro en Moodle.
- Revisé y acepté la auditoría y la taxonomía.
- Interpreté los resultados y tomé las decisiones de la matriz.
- Prepararé y haré la defensa y la demostración en vivo sin apoyo de IA.
