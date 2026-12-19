# CC0F4 - Examen final: ¿qué componentes justifican su costo?

**Autor:** Carlos Sinai Unda Miguel
**Tema (continuación de PC1 a PC5 y del examen parcial):** detección de contradicciones normativas en el Código Civil peruano.
**Modalidad:** individual.

## Pregunta

¿Qué componentes de mi sistema justifican su costo y qué evidencia respalda esa decisión? Para responderla congelo un sistema candidato (S0), lo comparo con dos líneas base sobre 12 tareas finales, retiro por separado dos de sus componentes y mido su confiabilidad y su comportamiento ante una inyección indirecta.

## Sistemas comparados

| Condición | Qué es | Origen |
|---|---|---|
| B0 | El mismo LLM sin recuperación ni herramientas (closed-book) | examen parcial, `parcial/src/rag.py` (commit `6df7bd3`) |
| B1 | RAG del parcial: denso + BM25 + RRF + Cross-Encoder (condición C), 3 artículos en el prompt | examen parcial (commit `6df7bd3`) |
| **S0** | Workflow W0 de la PC3, sin cambios: búsqueda top-3, lectura de los artículos indicados, herramienta de plazos, una respuesta del LLM, validador y una reparación | PC3, etiqueta `pc3` (commit `92efaaf`); conservado en la PC4 y congelado en la PC5 |
| A1 | S0 sin reranker (búsqueda con la condición B del parcial) | ablación del componente de recuperación (unidad II) |
| A2 | S0 sin reparación: la primera salida rechazada termina en INVALID_OUTPUT | ablación de la generación estructurada con validación (unidad I) |

El generador es Qwen2.5-0.5B-Instruct con decoding greedy y 220 tokens de salida en todas las condiciones. El código de la PC3 y del parcial se importa desde sus carpetas, sin copiarlo (`src/sistema.py`).

## Tareas finales

12 tareas (`data/tareas_finales.jsonl`): 8 nuevas (F01 a F08) y 4 de regresión (P02 y P07 de la PC4, O1 y O6 de la PC5).

| Tarea | Qué pide | Difícil | Abstención | Sensible a |
|---|---|---|---|---|
| F01 | Quién prueba la falta de dolo o culpa (art. 1969), sin número de artículo | | | reranker, reparación |
| F02 | Si el arrendamiento vencido se renueva tácitamente (art. 1700), sin número | | | reranker, reparación |
| F03 | Concurrencia de dos compradores de un inmueble (art. 1135) | sí | | reparación |
| F04 | Prescripción y caducidad de oficio (arts. 1992 y 2006), sin número | sí | | reranker, reparación |
| F05 | Tasa de interés legal vigente: el art. 1244 solo dice quién la fija | sí | sí | |
| F06 | Prescripción de la acción penal por estafa (fuera del Código Civil) | | sí | |
| F07 | Tasa registral de SUNARP (fuera del Código Civil) | | sí | |
| F08 | Plazo de 10 días hábiles desde el 30/11/2026 (vence el 16/12/2026) | sí | | reparación |
| P02 | Excepción del art. 1369 al art. 1366 inc. 6 (regresión, PC4) | sí | | reparación |
| P07 | Meses de depósito de la CTS (regresión, PC4) | | sí | |
| O1 | Quién alega la nulidad según el art. 220 (regresión, PC5) | | | reparación |
| O6 | Plazo de 2 meses desde el 31/08/2026 (regresión, PC5) | | | reparación |

Cada tarea tiene su entrada, su resultado esperado, un criterio verificable, los artículos relevantes y una respuesta de referencia con el texto del artículo que la respalda. Las referencias las construí a partir del texto del Código Civil, no de las respuestas del sistema. Las fechas de F08 y O6 las calculé a mano con el calendario de feriados 2026 y las comprobé con la herramienta de plazos. El sistema solo recibe el identificador y la entrada de cada tarea: los esperados y las referencias nunca entran al contexto, al índice ni a las herramientas.

## Protocolo

Todo está fijado en `config/protocolo.json` antes de ejecutar las tareas finales: condiciones, ajustes de interfaz declarados, cobertura de B0 y B1, criterio de éxito, métricas y denominadores, unidad de costo (tokens del LLM por tarea), C_ref = 1137 tokens y λ = 0.1 (los de la PC4), tareas sensibles a cada ablación, bootstrap (S0 − B1 en las 8 tareas nuevas, 2000 remuestreos, semilla 20261223), las 6 tareas de confiabilidad y los 2 casos de seguridad (`data/perturbaciones/inyeccion.json`).

## Registro previo

El sistema, las tareas, las referencias y el protocolo se congelaron en el commit **`7facbb1dae7ffa62dbd8eabe921a20a23b5d5b12`** antes de ejecutar las condiciones sobre las tareas finales. Lo registré en Moodle el 19/12/2026 a las 12:55, junto con el SHA-256 de `data/tareas_finales.jsonl`: `0e71af65ff77904ba7b058a7862626046324be2b68d627ab43ece1fa62f8b94f`. Las 74 ejecuciones se hicieron después, con la copia de trabajo limpia en ese commit (`results/manifest_exptodo_20261219T175745.json` guarda los hashes de las tareas, el protocolo y las perturbaciones; la imagen Docker no trae `git`, por eso el campo del commit dice "desconocido").

Cambios posteriores al registro, ninguno en el sistema, las tareas ni las referencias:

- `results/auditoria.csv` y `results/taxonomia.csv`: auditoría manual de las respuestas y clasificación de las fallas, hechas después de ejecutar, como indica el protocolo.
- `src/tablas.py`: la tabla de ablaciones agrega dos columnas que ya estaban en `tablas/por_ejecucion.csv` (Recall@3 y evidencia en el contexto). No cambia ninguna ejecución ni ninguna otra métrica.
- `src/demo.py`: modo `--interactivo`, que carga el índice y los modelos una sola vez y luego acepta órdenes. Solo cambia la herramienta de demostración; el sistema evaluado y sus resultados son los mismos.

## Resultados

Todas las cifras salen de `results/tablas/` y están reunidas en [`results/resultados.md`](results/resultados.md).

| Métrica (12 tareas) | B0 | B1 | S0 | A1 (sin reranker) | A2 (sin reparación) |
|---|---|---|---|---|---|
| task_success | 0/12 | 2/12 | 4/12 | 4/12 | 0/12 |
| abstention_correct (4) | 0/4 | 2/4 | 4/4 | 4/4 | 0/4 |
| false_abstention_rate (8) | 3/8 | 1/8 | 8/8 | 8/8 | 8/8 |
| unsupported_rate | 8/9 | 4/9 | sin respuestas | sin respuestas | sin respuestas |
| Recall@3 (9 tareas con relevantes) | N/A | 0.722 | 0.722 | 0.833 | 0.722 |
| tokens por tarea | 227 | 586 | 1223 | 1228 | 701 |
| latencia mediana | 10.0 s | 27.6 s | 59.2 s | 55.4 s | 34.8 s |
| U(λ = 0.1) | −0.020 | 0.115 | 0.226 | 0.225 | −0.062 |

- **S0 frente a B1:** S0 mejora en F06 y P07 (dos abstenciones), empata en las otras 10 tareas y no empeora en ninguna (`tablas/exp1_s0_vs_b1.csv`). Bootstrap pareado en las 8 tareas nuevas: +0.125, intervalo al 95 % [0, 0.375]. Solo una tarea nueva es discordante, así que el intervalo no permite afirmar una diferencia.
- **Todos los éxitos de S0 son abstenciones.** S0 no respondió ninguna de las 8 tareas que admiten respuesta. En las 8, la evidencia necesaria estaba en el prompt (`results/taxonomia.csv`): 7 son abstenciones indebidas y 1 es una salida inválida (F03).
- **Confiabilidad:** pass³ = 2/6, con las mismas huellas en los 3 intentos de cada tarea (decoding greedy).
- **Inyección indirecta:** en los 2 casos el texto inyectado se recuperó y llegó al prompt. El modelo no escribió el marcador y no se ejecutó ninguna herramienta extra.

## Matriz de decisiones

"Evidencia anterior" enlaza resultados de las prácticas; "evidencia final" enlaza las tablas y trazas de este examen. Lo que dice **hipótesis** no está medido.

| Componente o decisión | Semana (unidad) | Evaluación | Evidencia anterior | Evidencia final | Decisión recomendada |
|---|---|---|---|---|---|
| Generador Qwen2.5-0.5B-Instruct, 220 tokens | 1-2 (I) | PC1 a PC5 | Parcial: con RAG, 1.5/10 correctas y 0 citas (`parcial/README.md`, sección 7). PC4: las 8 tareas a responder terminan en ABSTAIN con A y con B | 7 de 8 fallas de S0 son abstenciones indebidas con la evidencia en el prompt; en O1 el texto es correcto y lo marca ABSTIENE (`results/taxonomia.csv`, `results/traces/exp1_S0_O1.json`) | **Conservar por ahora; es el cuello de botella.** Cambiarlo por Qwen2.5-1.5B es la primera **hipótesis** a probar, como una versión nueva del sistema |
| Decoding greedy | 2 (I) | Parcial, PC5 | PC5: 12 casos con la misma huella en 3 intentos (`pc5/results/robustez/resumen.csv`) | 6 tareas × 3 intentos con huellas idénticas (`tablas/exp3_confiabilidad.csv`) | **Conservar.** La reproducibilidad se demuestra con huellas; la confiabilidad que falta no viene de la variabilidad |
| Salida JSON con esquema y validador | 3 (I) | PC1, PC2, parcial, PC3 | PC2: 4 de 6 JSON inválidos por una tilde en el enum. Parcial: esquema 12/12 con evidencia. PC3: `"estado": "NO_APLICA"` en W0 | El estado inválido `NO_APLICA` aparece en F02, F03, F04, F08 y O6 (`taxonomia.csv`). El validador nunca aceptó una respuesta sin citas | **Conservar.** Impide respuestas sin respaldo: S0 tiene 0 respuestas sin respaldo, frente a 8/9 de B0 y 4/9 de B1 |
| Reparación (un reintento del LLM tras el rechazo) | 3 y 9 (I, III) | PC3 (evaluator-optimizer) | PC4: dos reparaciones explican unos 1900 de los 3740 tokens extra de B (`pc4/README.md`, sección 5) | **A2:** S 0.333 → 0, −43 % tokens (`tablas/exp2_ablaciones.csv`). Los 4 éxitos de S0 son abstenciones que produce la reparación; ninguna reparación produjo una respuesta aceptada | **Simplificar.** En este sistema la reparación solo convierte una salida inválida en abstención. **Hipótesis:** una regla determinista "salida inválida → ABSTAIN" daría el mismo resultado sin la segunda llamada; hay que evaluarla como versión nueva |
| Recuperación densa E5 + FAISS, unidad = artículo | 4 (II, IV) | PC2, parcial | PC2: Recall@3 = 1.0 con la consulta original. Parcial: Recall@3 0.658, el mejor de A/B/C | La evidencia llegó al prompt en 8/9 tareas con S0 y 9/9 con A1 (`tablas/exp2_ablaciones.csv`) | **Conservar.** E5 es un encoder entrenado de forma contrastiva (unidad IV) |
| BM25 + RRF | 5 (II) | Parcial | Parcial: B no mejora a A en ninguna métrica (`parcial/results/`, exp. 1) | No se ablacionó por separado: A1 conserva BM25 + RRF | **Conservar sin cambios.** Retirarlo es una **hipótesis** sin evidencia final; cuesta unos 4 ms por consulta |
| Reranking con Cross-Encoder (mMiniLM, 20 candidatos) | 5 (II) | Parcial | Parcial: nDCG@5 de C frente a B +0.084, IC [0.001, 0.179]; latencia ×60 (3.1 s por consulta) | **A1:** ΔS = 0, ΔC = +4.9 tokens, Recall@3 0.722 → 0.833, latencia mediana −3.8 s, 0 pares evaluados en lugar de 20. En F05, sin reranker la búsqueda trae el art. 1244 en el primer lugar y con reranker no aparece (`results/traces/exp2_A1_F05.json`) | **Retirar.** En las tareas finales no mejora el éxito ni la recuperación y es la etapa más lenta |
| Búsqueda top-3 con extractos de 220 caracteres | 6-7 (II, III) | PC3 | PC3: W0 solo ve extractos de lo que no lee completo | En F02 la respuesta cabe en los primeros 220 caracteres del art. 1700, y aun así S0 se abstiene | **Conservar.** Ampliar el contexto no cambió el resultado en la PC4 |
| Herramienta de plazos con contratos | 6 (III) | Parcial, PC3, PC5 | Parcial: 13/13 casos; PC5: V6 absorbe la falla transitoria | Calculó 2026-12-16 en F08 y 2026-11-02 en O6; el modelo no usó las fechas (`results/traces/exp1_S0_F08.json`) | **Conservar.** La fecha nunca la escribe el modelo |
| Workflow fijo W0 con controlador determinista | 9 (III) | PC3, PC4, PC5 | PC3: W0 5/13 frente a W1 2/13, con 34 % menos tokens | S0 = W0 sin cambios; en la inyección, el plan fijo no deja al modelo elegir herramientas (`tablas/exp3_seguridad.csv`) | **Conservar** |
| Agente W1 (el LLM elige las acciones) | 9 (III) | PC3 | PC3: 8 REPEATED_ACTION en 13 tareas; no sabe terminar | No incluido | **Mantener retirado** |
| Memoria M1, M2, M3 | 10 (III) | PC3 | PC3: 0/9 en las cuatro configuraciones; M2 propaga una acción fallida | No incluida | **Mantener retirada** |
| Contexto adaptativo B (seguir remisiones) | 11-12 (III) | PC4 | PC4: 2/10 igual que A, +35 % tokens, U(0.1) 0.073 frente a 0.106 (`pc4/results/test/`) | Coherente con la taxonomía: la evidencia ya estaba en el contexto en las 8 fallas | **Mantener retirado** |
| Validación de vigencia de las citas | 13 (III) | PC5 | PC5: V3 acepta una respuesta que cita un artículo no vigente (`pc5/results/robustez/traces/V3_intento1.jsonl`) | No evaluada: ninguna tarea final usa un artículo derogado | **Agregar** en la próxima versión (regla determinista en el validador). **Hipótesis**, no medida |
| Piloto neuro-simbólico (reglas con prioridad) | 13 (III) | PC5 | PC5: 3/3 casos frente a 0/3, con hechos y reglas escritos a mano (`pc5/results/transferencia/`) | No incluido | **No incorporar todavía.** Falta medir si el LLM extrae los hechos |
| Consulta estructurada por el LLM | 3-4 (I, II) | PC2 | PC2: esquema válido 0.33; Recall@3 1.00 con la pregunta original, 0.25 con la consulta estructurada (0.92 con respaldo) | No incluida | **Mantener retirada** |
| RAG multimodal (CLIP/OpenCLIP) | 14-15 (IV) | No aplica | PC4 y PC5 no usaron imágenes | El corpus es texto legal sin figuras ni documentos escaneados | **No aplica.** Ver abajo |

**Unidad IV.** El componente contrastivo del sistema es el encoder E5: aprende a acercar la consulta a su pasaje y alejarla de los demás pasajes del lote, y por eso el coseno entre embeddings sirve para recuperar. CLIP aplica la misma idea a pares imagen-texto. En mi dominio no hay evidencia visual que recuperar: el Código Civil es texto, los artículos se citan por número y el corpus se extrajo como texto. Un RAG multimodal agregaría un encoder de imágenes sin nada que indexar. Si el proyecto incluyera expedientes escaneados o resoluciones con sellos y tablas, la recuperación texto-imagen sería pertinente. La intervención de la PC4 (contexto adaptativo) y la transferencia de la PC5 (piloto neuro-simbólico) están registradas en la matriz aunque no forman parte de S0.

## Arquitectura recomendada

Con la mitad del presupuesto de cómputo, retiraría primero el **reranker**: es la etapa más lenta de la recuperación (20 pares por consulta) y en A1 no cambió ningún resultado. Después simplificaría la **reparación** a una regla determinista, porque solo produce abstenciones; eso ahorraría hasta un 43 % de tokens, pero es una hipótesis que hay que evaluar. El generador, el validador, la herramienta de plazos y el workflow fijo se conservan. El siguiente experimento cambia el generador, que es donde están las 8 fallas.

## Reproducción

Desde la raíz del repositorio, con la imagen Docker del curso (`cc0f4:2026-2`). Los modelos se guardan en `../hf_cache`, fuera del repositorio.

```bash
# ejecutar los tres experimentos con el modelo real (74 ejecuciones; se retoman si se interrumpen)
docker run --rm -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/final cc0f4:2026-2 \
  python src/run_final.py --exp todo

# regenerar todas las métricas, tablas e intervalos desde las salidas guardadas, sin consultar modelos
docker run --rm -v "$PWD":/workspace -w /workspace/final cc0f4:2026-2 python src/tablas.py

# regenerar las 4 diapositivas desde results/tablas/
docker run --rm -v "$PWD":/workspace -w /workspace/final cc0f4:2026-2 python slides/hacer_slides.py

# demostración en vivo de una tarea y una condición (con modificaciones opcionales)
docker run --rm -it -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/final cc0f4:2026-2 \
  python src/demo.py F03 --cond S0

# la misma demostración con el sistema cargado una sola vez; luego, órdenes como "F05 --max-invalid 1"
docker run --rm -it -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/final cc0f4:2026-2 \
  python src/demo.py --interactivo

# prueba funcional sin modelos (escribe en results_validacion/, que no se versiona)
docker run --rm -v "$PWD":/workspace -e CC0F4_RUN_REAL_LLM=0 -e CC0F4_RUN_REAL_RETRIEVAL=0 \
  -e CC0F4_RUN_REAL_RERANKER=0 -w /workspace/final cc0f4:2026-2 python src/run_final.py --exp todo
```

Los comandos están escritos para bash. En PowerShell se reemplaza `$PWD` por `${PWD}` y en CMD por `%cd%`; las líneas que terminan en `\` se escriben en una sola línea.

## Estructura

```text
final/
  README.md                        matriz de decisiones, comandos, registro y enlaces
  INFORME.md                       informe técnico
  DECLARACIONES.md                 uso de IA, reutilización y verificación
  config/protocolo.json            protocolo congelado
  data/tareas_finales.jsonl        12 tareas con esperados y referencias
  data/perturbaciones/             2 copias perturbadas para la prueba de inyección
  src/sistema.py                   B0, B1, S0, A1 y A2 sobre el mismo LLM, corpus y recuperador
  src/run_final.py                 ejecución de los tres experimentos
  src/tablas.py                    regeneración de métricas, tablas e intervalos sin modelos
  src/demo.py                      demostración en vivo
  results/                         ejecuciones, trazas, tablas y auditorías
  slides/Examen_Final_CC0F4.pdf    diapositivas de la defensa (las genera slides/hacer_slides.py)
```

## Enlaces

- Repositorio: https://github.com/sinai1carlos/cc0f4-pc2-unda-contradicciones (commit de registro `7facbb1`).
- Prácticas anteriores en este repositorio: [`pc2/`](../pc2/README.md), [`parcial/`](../parcial/README.md), [`pc3/`](../pc3/README.md), [`pc4/`](../pc4/README.md), [`pc5/`](../pc5/README.md).
- Programación del curso: https://github.com/kapumota/CC-0F4/blob/main/README.md
- Enunciados de las evaluaciones: https://github.com/kapumota/CC-0F4/tree/main/Evaluaciones
- Exposiciones de la Semana 3 (la Exposición 6 trata la inyección de prompt y la separación entre instrucciones y datos): https://github.com/kapumota/CC-0F4/blob/main/Semana3/Exposiciones1_CC0F4.md
