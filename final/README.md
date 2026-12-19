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

## Reproducción

Desde la raíz del repositorio, con la imagen Docker del curso (`cc0f4:2026-2`). Los modelos se guardan en `../hf_cache`, fuera del repositorio.

```bash
# ejecutar los tres experimentos con el modelo real (74 ejecuciones; se retoman si se interrumpen)
docker run --rm -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/final cc0f4:2026-2 \
  python src/run_final.py --exp todo

# regenerar todas las métricas, tablas e intervalos desde las salidas guardadas, sin consultar modelos
docker run --rm -v "$PWD":/workspace -w /workspace/final cc0f4:2026-2 python src/tablas.py

# demostración en vivo de una tarea y una condición (con modificaciones opcionales)
docker run --rm -it -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/final cc0f4:2026-2 \
  python src/demo.py F03 --cond S0

# prueba funcional sin modelos (escribe en results_validacion/, que no se versiona)
docker run --rm -v "$PWD":/workspace -e CC0F4_RUN_REAL_LLM=0 -e CC0F4_RUN_REAL_RETRIEVAL=0 \
  -e CC0F4_RUN_REAL_RERANKER=0 -w /workspace/final cc0f4:2026-2 python src/run_final.py --exp todo
```

Los comandos están escritos para bash. En PowerShell se reemplaza `$PWD` por `${PWD}` y en CMD por `%cd%`; las líneas que terminan en `\` se escriben en una sola línea.

## Estructura

```text
final/
  README.md
  config/protocolo.json            protocolo congelado
  data/tareas_finales.jsonl        12 tareas con esperados y referencias
  data/perturbaciones/             2 copias perturbadas para la prueba de inyección
  src/sistema.py                   B0, B1, S0, A1 y A2 sobre el mismo LLM, corpus y recuperador
  src/run_final.py                 ejecución de los tres experimentos
  src/tablas.py                    regeneración de métricas, tablas e intervalos sin modelos
  src/demo.py                      demostración en vivo
  results/                         ejecuciones, trazas, tablas y auditorías
```
