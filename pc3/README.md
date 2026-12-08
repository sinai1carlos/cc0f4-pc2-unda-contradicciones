# CC0F4 - Práctica calificada 3: workflow, agente controlado y memoria sobre el Código Civil peruano

**Autor:** Carlos Sinai Unda Miguel
**Tema (continuación de PC1, PC2 y examen parcial):** detección de contradicciones normativas en textos jurídicos peruanos.
**Versión evaluada:** etiqueta `pc3` de este repositorio.

## 1. Problema y continuidad

En la PC1 clasifiqué pares de normas que ya venían emparejados; en la PC2 y el examen parcial construí y evalué la recuperación de los artículos y un RAG con citas. El parcial terminó con una conclusión: la recuperación entrega la evidencia, pero Qwen2.5-0.5B no la usa bien.

La PC3 estudia dos preguntas que un pipeline de recuperación y generación no responde:

1. Si dejar que el LLM elija las herramientas y decida cuándo terminar mejora frente a un plan fijo.
2. Si conservar información de ejecuciones anteriores ayuda, y qué pasa cuando esa información deja de ser válida.

Se reutilizan del parcial, sin copiarlos, el corpus y sus identificadores, el recuperador C (E5 + FAISS, BM25, RRF y Cross-Encoder), el generador con su decoding, la herramienta de plazos con sus contratos y las métricas. El código está en `../parcial/src` y se importa desde `src/pc3_config.py`.

## 2. Tarea multi-paso

Dada una pregunta sobre el Código Civil: recuperar o leer los artículos, contrastar regla y excepción, verificar la vigencia y, si hay un plazo, calcular su vencimiento. La salida es un JSON con `estado` (RESPONDE o ABSTIENE), `relacion` (REGLA_EXCEPCION, CONTRADICCION, COMPLEMENTARIAS o NO_APLICA), `respuesta`, `citas`, `fecha_vencimiento` y `memorias_usadas`, más una razón de parada.

Ejemplos: T01 pide el vencimiento de un plazo de caducidad (art. 183 y su excepción, art. 2007); T06 parte del art. 349, que remite al 333; T12 pregunta por el art. 1976, derogado en 2018.

## 3. Arquitectura

```text
W0 workflow determinista              W1 agente controlado por el LLM
entrada validada                      entrada validada
plan fijo:                            estado inicial
  buscar_articulos(pregunta)          bucle hasta parar:
  leer_articulo(artículos indicados)    el LLM propone una acción en JSON
  computar_vencimiento si hay plazo     el controlador la valida
  (naturaleza por palabra clave)        el controlador ejecuta la herramienta
el LLM redacta la respuesta             la observación se valida y se agrega
el controlador la valida (1 reparación) el LLM responde o se abstiene
            \                          /
             mismo controlador, mismas herramientas, mismos límites
```

El controlador (`src/controller.py`) es determinista. El LLM decide qué herramienta usar, con qué argumentos, cuándo responder y qué responder. El controlador decide si la acción está en la allowlist, si los argumentos cumplen el contrato, si se agotó algún límite, si una acción se repite, si hubo progreso y si la respuesta final es verificable. La fecha nunca la escribe el modelo: la toma el controlador del último cálculo exitoso de la herramienta.

Los patrones de la Semana 9 que aparecen: W0 es prompt chaining con un evaluador (el validador) y una reparación, que es evaluator-optimizer acotado a un intento; W1 es un ciclo ReAct (decisión, acción, observación) con Perceive, Decide, Act y Observe explícitos en el controlador.

## 4. Herramientas, contratos y controlador

| Herramienta | Origen | Contrato de entrada | Errores posibles |
|---|---|---|---|
| `buscar_articulos` | recuperador C del parcial | `consulta` (3 a 300 caracteres), `top_k` (1 a 5) | timeout |
| `leer_articulo` | nueva, auxiliar | `articulo` ("183", "1976-A", "cc_art_183") | artículo inexistente |
| `computar_vencimiento` | herramienta del parcial, sin cambios | `naturaleza` (general o caducidad); fecha, cantidad y unidad salen de la entrada validada | transitorio, timeout, dominio, contrato de salida |

Límites fijados antes de ejecutar (`src/pc3_config.py`): `max_steps` 6, `max_tool_calls` 4, `max_invalid_outputs` 2, `max_tool_errors` 2, `no_progress_limit` 2, `total_deadline` 300 s, `max_input_tokens` 2200 por llamada, `max_output_tokens` 220, `max_total_tokens` 16000, timeout por herramienta 20 s, 2 s y 2 s.

| Razón de parada | Definición |
|---|---|
| SUCCESS | respuesta aceptada: citas observadas en la ejecución, fecha solo si la herramienta la produjo |
| ABSTAIN | abstención válida |
| MAX_STEPS | se alcanzó `max_steps` o `max_tool_calls` |
| TIMEOUT | se superó `total_deadline` (se comprueba entre pasos) |
| TOOL_ERROR | el workflow no puede seguir su plan, o el agente acumuló 2 errores de herramienta |
| INVALID_OUTPUT | 2 salidas rechazadas: JSON, acción fuera de la allowlist, argumentos fuera de contrato, citas no observadas o respuesta sin fecha verificada |
| NO_PROGRESS | 2 llamadas seguidas sin artículos ni resultados nuevos |
| REPEATED_ACTION | misma herramienta con los mismos argumentos que una llamada anterior |
| TOKEN_BUDGET | se superó `max_total_tokens` |

Un error de herramienta entra al contexto como dato (`ERROR transient: calendario_no_disponible`), nunca como instrucción, y no habilita una respuesta: si la tarea pide una fecha y la herramienta falló, el validador rechaza cualquier RESPONDE.

## 5. Modelo y configuración

`Qwen/Qwen2.5-0.5B-Instruct`, el mismo del parcial, en CPU, `torch_dtype="auto"`, decoding greedy, 220 tokens nuevos por llamada. Prompts en `prompts/`.

**Dos corridas, ambas conservadas:**

- **v1** (`results/v1_qwen2.5-0.5b/`): protocolo original.
- **v2** (`results/v2_qwen2.5-0.5b/`): repetición declarada después de ver v1, con correcciones solo de formato. Los errores de v1 eran de forma: el modelo escribía `respond` en lugar de `responder`, `"argumentos": []` en lugar de `{}`, o dejaba la respuesta vacía. En v2 el controlador repara de forma determinista esos alias y argumentos vacíos (cada reparación queda en la traza) y los prompts traen ejemplos de salidas válidas con el art. 1351, que no aparece en ninguna tarea. No cambian las tareas, los resultados esperados, el modelo ni los límites.

`PROTOCOLO = "v1"` en la primera celda de los notebooks reproduce la corrida original.

## 6. Benchmark de tareas

13 tareas en `data/tasks.jsonl` con sus resultados esperados en `data/expected_results.jsonl`, fijados antes de ejecutar (los hashes están en `results/*/exp1/manifiesto.json`).

| Categoría | Tareas | Qué exigen |
|---|---|---|
| ordinaria | T01 a T07 | plazos (T01 a T03), contraste de dos artículos (T04, T05), seguir una remisión (T06, T07) |
| falla de herramienta | T08 a T10 | falla transitoria persistente y salida inválida (inyectadas), vencimiento fuera del calendario (real) |
| abstención | T11 a T13 | pregunta procesal, artículo derogado, norma ajena al Código |

Criterio de éxito: estado, relación, fecha y citas requeridas iguales a lo esperado, y razón de parada dentro de las aceptadas (T08 a T10 aceptan ABSTAIN o TOOL_ERROR, sin fecha). T12 acepta abstenerse o responder declarando la derogación.

Las fallas de T08 y T09 son inyectadas y están identificadas en `escenario.falla_herramienta`; la de T10 es real.

## 7. Experimento 1: workflow frente a agente

**Pregunta.** ¿Permitir que el LLM seleccione las herramientas y decida el siguiente paso aumenta el éxito respecto de un workflow fijo?

**Hipótesis.** El agente solo puede ganar en las tareas que piden seguir una remisión o decidir la naturaleza del plazo; con un modelo de 0.5B se espera más costo y más salidas inválidas.

**Baseline:** W0. **Variable modificada:** la política que controla la secuencia de acciones. **Fijos:** tareas, resultados esperados, corpus, recuperador, modelo, decoding, herramientas, contratos y límites; sin memoria.

| | W0 v1 | W1 v1 | W0 v2 | W1 v2 |
|---|---|---|---|---|
| task_success | 3/13 | 1/13 | 5/13 | 2/13 |
| ordinarias | 0/7 | 0/7 | 0/7 | 0/7 |
| fallas de herramienta | 3/3 | 0/3 | 3/3 | 0/3 |
| abstención | 0/3 | 1/3 | 2/3 | 2/3 |
| termination_correct | 3/13 | 1/13 | 5/13 | 2/13 |
| pasos (media) | 3.77 | 2.08 | 3.69 | 1.92 |
| llamadas a herramientas (media) | 2.00 | 0.46 | 2.00 | 0.69 |
| errores de herramienta (total) | 3 | 4 | 3 | 5 |
| salidas inválidas (total) | 20 | 14 | 10 | 5 |
| acciones repetidas (total) | 0 | 3 | 0 | 8 |
| tokens de entrada (media) | 937 | 1225 | 1046 | 1578 |
| tokens de salida (media) | 89 | 81 | 91 | 123 |
| latencia (media) | 59.9 s | 63.0 s | 55.6 s | 71.0 s |

Ejecución local en CPU: no hay costo monetario; se reportan tokens y tiempos.

**Razones de parada en v2.** W0: ABSTAIN 9, TOOL_ERROR 3, INVALID_OUTPUT 1. W1: REPEATED_ACTION 8, ABSTAIN 3, INVALID_OUTPUT 2.

**Tarea donde W1 supera a W0 (T12, v2).** W0 buscó, leyó el art. 1976 (marcado NO VIGENTE) y pidió una respuesta: el modelo respondió dos veces RESPONDE sin citas y terminó en INVALID_OUTPUT. W1 hizo una búsqueda mal formada (rechazada por el contrato), luego `buscar_articulos("daño")` y se abstuvo. El acierto es por la decisión correcta (no concluir), pero no por haber verificado la derogación: el agente nunca leyó el 1976.

**Tareas donde W1 no mejora o falla (T01, T02, T08 a T10, v2).** En T01 el agente eligió bien `computar_vencimiento` con `naturaleza = "caducidad"`, recibió la fecha correcta (2026-10-31) y escribió en su motivo "la caducidad se produciría el último día, que es 2026-10-31, aunque sea inhábil". En lugar de responder, repitió la misma llamada y el controlador lo detuvo con REPEATED_ACTION. En T02 pasó lo mismo con la fecha 2026-11-02. El agente llegó a la información, pero no supo terminar. En T08 a T10 la herramienta falló y el agente repitió la llamada; el workflow, en cambio, se detuvo por regla con TOOL_ERROR en 4 s, sin usar el modelo.

**Error del workflow (T01, T07, v2).** El modelo redactó contenido correcto ("La caducidad no admite interrupción ni suspensión, salvo el caso previsto en el artículo 1994, inciso 8") pero lo marcó como ABSTIENE y sin citas. El primer intento usó `"estado": "NO_APLICA"`, que copia el valor de `relacion`; con el rechazo, la reparación eligió ABSTIENE. El validador no puede aceptar una respuesta sin citas, y no debe adivinar el estado.

**Limitaciones.** 13 tareas y un solo modelo pequeño; no hay prueba estadística que sostenga una diferencia. El agente eligió `computar_vencimiento` como primera acción en 8 de 13 tareas, incluso en T06 y T07, que no tienen plazo. Las correcciones de v2 se decidieron después de ver v1 y están declaradas.

**Conclusión.** Con Qwen2.5-0.5B el workflow fijo es suficiente y más barato: gana en todas las fallas de herramienta porque su parada está programada, usa 34 % menos tokens de entrada y tarda menos. El agente no aporta valor en este benchmark: su modo de fallo principal es la terminación, no la selección de herramientas.

## 8. Experimento 2: estado y memoria

**Pregunta.** ¿Qué mejora aporta cada mecanismo de memoria en tareas encadenadas y qué errores introduce?

**Hipótesis.** M1 ayuda dentro de la sesión pero no entre sesiones; M2 conserva información entre sesiones pero puede traer episodios obsoletos o parecidos; M3, al validar la fuente, evita el recuerdo obsoleto, pero hereda los errores de lo que consolida.

**Configuraciones** (`src/memory.py`), con el mismo agente W1, controlador y límites, y el mismo presupuesto de contexto (2200 tokens por llamada, de los cuales hasta 350 para memoria):

| | Qué guarda | Persistencia | Cómo recupera | Validación |
|---|---|---|---|---|
| M0 | nada | no | no | no |
| M1 | resultado de cada interacción de la sesión | RAM, se borra al cambiar de sesión | todas las de la sesión | no |
| M2 | episodio: pregunta, acciones con su estado, artículos observados, resultado, terminación, versión del corpus | JSONL | E5 + coseno, combinado: 0.7 relevancia + 0.2 recencia (0.99^Δ) + 0.1 importancia; top-2 con coseno ≥ 0.75 | ninguna; se muestra la versión |
| M3 | hecho consolidado de una respuesta SUCCESS, con artículo fuente, hash del texto y versión | JSONL + índice FAISS | igual que M2 | al leer: si la fuente no existe, no está vigente o su texto cambió, el hecho se invalida |

Escritura después de cada interacción; actualización: un hecho nuevo con las mismas fuentes y la misma pregunta reemplaza al anterior; invalidación al leer (M3); eliminación explícita (`delete`). No se guardan prompts ni salidas crudas del modelo.

**Secuencias** (`data/memory_scenarios.jsonl`), tres secuencias de tres interacciones en dos sesiones cada una:

- S1 (plazos): leer el art. 2007, aplicar "la regla anterior" a un plazo en la misma sesión, y en otra sesión aplicar "el mismo criterio" a otro plazo.
- S2 (prescripción): nulidad (diez años), anulabilidad (dos años) y, en otra sesión, "¿qué concluimos sobre la anulabilidad?", con interferencia entre los dos recuerdos.
- S3 (vigencia): actualización del escenario declarada. S3-A usa una versión del corpus anterior al D. Leg. 1384, donde el art. 1976 figura vigente (texto real, solo cambia la vigencia); S3-B usa la versión actual, donde está derogado.

**Métricas y denominadores** (por configuración): `task_success` sobre 9; `memory_recall_accuracy` sobre las 3 interacciones que requieren memoria, contando solo si el agente declaró el recuerdo en `memorias_usadas` y acertó; `cross_session_retention` sobre las 2 interacciones de otra sesión, si el recuerdo requerido entró al contexto; `stale_memory_error_rate` sobre las 2 interacciones posteriores a la actualización; `wrong_memory_use_rate` sobre las interacciones con algún recuerdo en el contexto.

**Resultados v2** (v1 dio los mismos ceros; tokens y latencias en `results/v1_qwen2.5-0.5b/exp2/resumen.csv`):

| | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| task_success | 0/9 | 0/9 | 0/9 | 0/9 |
| memory_recall_accuracy | 0/3 | 0/3 | 0/3 | 0/3 |
| cross_session_retention | 0/2 | 0/2 | 2/2 | 0/2 |
| stale_memory_error_rate | 0/2 | 0/2 | 0/2 | 0/2 |
| wrong_memory_use_rate | sin recuerdos | 0/3 | 0/8 | sin recuerdos |
| tokens de contexto por interacción (media) | 1708 | 1750 | 2007 | 1708 |
| tokens del bloque de memoria (media) | 0 | 30 | 220 | 0 |
| latencia (media) | 69.3 s | 77.4 s | 85.1 s | 80.2 s |

**Caso donde la memoria ayuda (S1-I3, M2).** La pregunta dice "con el mismo criterio que aplicamos antes". M0, M1 (working memory borrada al cambiar de sesión) y M3 (sin hechos) eligieron `naturaleza = "general"`, que da 2026-11-02. Con M2 entraron los episodios EP-2 y EP-1, que registraban "naturaleza del plazo usada: caducidad"; el agente eligió `caducidad` y la herramienta devolvió la fecha esperada, 2026-10-31. La interacción no cuenta como éxito porque el agente repitió la llamada en lugar de responder.

**Caso sin mejora (M1 y M3).** M1 inyectó WM-1, WM-4 y WM-8 dentro de sus sesiones, pero como resumían interacciones fallidas no cambiaron ninguna decisión. M3 no consolidó ningún hecho porque ninguna interacción terminó en SUCCESS: sus trazas y tokens son idénticos a los de M0.

**Caso de recuerdo equivocado u obsoleto (S3-I2 y el resto de M2).** En S3-I2 entraron EP-7, de la versión anterior del corpus, y EP-5, sobre prescripción, irrelevante. El agente copió la acción que traían los episodios, `computar_vencimiento` con `caducidad`, en una tarea sin plazo. Lo mismo ocurrió en las 9 interacciones de M2: a partir de S1, todos los episodios registran esa acción, y el agente la repite incluso en S3-I1, donde M0, M1 y M3 se abstuvieron. La memoria episódica propagó una acción fallida. `wrong_memory_use_rate` da 0/8 porque el agente nunca declaró `memorias_usadas`: la métrica basada en uso declarado subestima la influencia de la memoria.

**Invalidación.** En las corridas reales no hubo hechos que invalidar. El mecanismo se comprueba con pruebas (`tests/test_memory.py`) y en la demostración con una política guionizada: un hecho consolidado en S3-A citando el art. 1976 se invalida al leerlo en S3-B ("cc_art_1976 no está vigente en la versión v2_actual"), mientras M2 sigue mostrando el episodio con su versión.

**Limitaciones.** 9 interacciones por configuración; el modelo no completó ninguna, así que el experimento mide sobre todo qué entra al contexto y cómo cambia las acciones, no la exactitud de las respuestas. `memorias_usadas` depende de que el modelo lo declare.

**Conclusión.** Solo la memoria episódica llevó información entre sesiones (2/2) y, en un caso, cambió una decisión en la dirección correcta. Pero también es la que más contexto consume (220 tokens por paso) y la que propagó una acción equivocada a todas las interacciones siguientes. Con este modelo, ninguna memoria mejoró el resultado final.

## 9. Pruebas de robustez y terminación

Diez pruebas con políticas guionizadas (no usan el LLM), en `results/v2_qwen2.5-0.5b/exp1/robustez.csv`. Las diez terminaron con la razón esperada.

| Prueba | Parada | Comprobación |
|---|---|---|
| R01 error transitorio una vez | SUCCESS | la política de la herramienta se recupera en el intento 2; fecha 2026-11-02 |
| R02 error transitorio persistente | TOOL_ERROR | la respuesta sin fecha verificada se rechaza; no hay fecha |
| R03 salida inválida de la herramienta y del modelo | INVALID_OUTPUT | ni texto libre ni citas no observadas se aceptan |
| R04 acción repetida | REPEATED_ACTION | "1249" y "cc_art_1249" se reconocen como la misma acción |
| R05 agotamiento de llamadas | MAX_STEPS | la quinta llamada se niega |
| R06 sin progreso | NO_PROGRESS | dos llamadas sin información nueva |
| R07 evidencia insuficiente | ABSTAIN | abstención válida |
| R08 evidencia insuficiente no detectada | SUCCESS | límite del controlador: verifica que la cita fue observada, no que respalde la respuesta |
| R09 artículo derogado | ABSTAIN | `leer_articulo` informa NO VIGENTE |
| R10 deadline agotado | TIMEOUT | se detiene antes del primer paso |

Las mismas situaciones aparecieron en las corridas reales: errores transitorios y de salida (T08, T09), acciones repetidas (8 en W1 v2), salidas inválidas y abstención ante evidencia insuficiente (T11, T13). En ningún caso un error terminó como una respuesta con fecha.

## 10. Resultados comparativos

| | W0 v2 | W1 v2 | M0 | M1 | M2 | M3 |
|---|---|---|---|---|---|---|
| éxito | 5/13 | 2/13 | 0/9 | 0/9 | 0/9 | 0/9 |
| parada principal | ABSTAIN | REPEATED_ACTION | REPEATED_ACTION | REPEATED_ACTION | REPEATED_ACTION | REPEATED_ACTION |
| tokens de entrada | 1046 | 1578 | 1708 | 1750 | 2007 | 1708 |

Respuestas a las cuatro preguntas del enunciado, para este modelo y este benchmark:

1. **Cuándo basta un workflow fijo:** cuando la secuencia de operaciones se conoce de antemano a partir de la entrada (búsqueda, artículos indicados, plazo) y la parada ante errores puede programarse.
2. **Cuándo aporta valor que el LLM controle:** solo apareció en T12, donde decidir no concluir fue correcto. Las tareas que lo justificarían (seguir remisiones en T06 y T07) fallaron porque el agente eligió una herramienta sin relación.
3. **Qué memoria mejora:** ninguna mejoró el resultado final; la episódica fue la única que transportó información útil entre sesiones (S1-I3).
4. **Cuándo aumentan costo y riesgo:** el agente usa 51 % más tokens de entrada que el workflow y repite acciones; la memoria episódica agrega 220 tokens por paso y propaga acciones fallidas.

## 11. Análisis de errores

| Error | Dónde | Causa observada |
|---|---|---|
| repetición en lugar de terminar | W1 T01 a T03, T06 a T10; casi todo el exp. 2 | el modelo pone la respuesta en `motivo` y vuelve a llamar a la herramienta |
| herramienta sin relación con la tarea | W1 T06, T07, exp. 2 | sesgo hacia `computar_vencimiento`, incluso sin datos de plazo |
| argumentos de una herramienta en otra | W1 T12, T13 | `buscar_articulos` con `articulo` o `naturaleza` |
| estado con el valor de otro campo | W0 T01 a T05, T07, T13 | `"estado": "NO_APLICA"` |
| respuesta correcta sin citas | W0 T01, T07 | contenido bien redactado, marcado ABSTIENE y sin citas |
| propagación por memoria episódica | M2 | el agente copia la acción de los episodios recuperados |

## 12. Limitaciones

- Un solo modelo de 0.5B en CPU. No ejecuté la corrida de sensibilidad con Qwen2.5-1.5B prevista por falta de tiempo de cómputo (cada interacción del agente tarda de 60 a 90 s con el modelo de 0.5B). Es el siguiente paso, porque los errores dominantes son de seguimiento de instrucciones.
- Las tareas, los resultados esperados y los escenarios de memoria son del autor; se fijaron antes de ejecutar.
- v2 se diseñó después de ver v1. Las correcciones son de formato y están declaradas, y v1 se conserva.
- El controlador no verifica que una cita respalde la respuesta (R08).
- La versión de escenario de S3 solo modifica la vigencia; el índice de búsqueda es el de la versión actual.
- El timeout por herramienta es cooperativo: el resultado tardío se descarta, pero el hilo no se cancela.

## 13. Fuentes y trazabilidad

| Semana | Recurso | Concepto | Archivo o función | Evidencia | Limitación propia |
|---|---|---|---|---|---|
| 9 | `Semana9/Lectura9-CC-0F4.md`, `Cuaderno9-CC-0F4.ipynb`, `agent_loop.py`, `agent_policy.py` | pipeline, workflow y agente; ReAct; Perceive-Decide-Act-Observe; criterios de parada | `src/controller.py` (`Controller.run`, `validate_final`), `src/workflow.py`, `src/agent.py` | robustez 10/10; v2: W0 5/13, W1 2/13 con 8 REPEATED_ACTION | el agente detecta la respuesta pero no termina |
| 10 | Packer et al. (MemGPT); Park et al. (Generative Agents); enunciado de la PC3 | working, episódica y semántica; relevancia, recencia e importancia; invalidación | `src/memory.py` (`context_for`, `record`, `_validate_fact`, `delete`) | M2 retención 2/2; S1-I3 cambia la naturaleza del plazo; propagación en M2 | sin éxitos, M3 nunca consolidó |
| 4 | `Semana4/Cuaderno4-CC-0F4.ipynb` | E5, coseno, FAISS | `src/tools.py` (`Retriever`), `src/memory.py` (`Encoder`, `_search`) | recuperador C del parcial; memoria indexada con E5 + FAISS | coseno alto incluso entre textos poco relacionados |
| 6 | `Semana6/Cuaderno6-CC-0F4.ipynb` | contratos, ToolResult/ToolError, reintentos | `src/tools.py` (`ToolBox.execute`, `ARG_MODELS`) | R01, R02, R03; T08 a T10 | fallas inyectadas |
| 7 | `Semana7/Cuaderno7-CC-0F4.ipynb` | métricas con denominador y trazas | `src/evaluation.py` | `results/*/exp1/por_tarea.csv`, `exp2/por_interaccion.csv` | denominadores pequeños |

**Técnicas:**

- Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* arXiv:2210.03629. Base del ciclo de W1: decisión, acción y observación intercaladas, con la observación como dato.
- Packer, C. et al. (2023). *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560. Separación entre contexto de trabajo y memoria externa con presupuesto; aquí, el límite de 350 tokens para memoria dentro de 2200.
- Park, J. S. et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* arXiv:2304.03442. Puntaje de recuperación por relevancia, recencia e importancia usado en M2 y M3.
- Anthropic (2024). *Building Effective Agents.* Patrones de workflow (prompt chaining, evaluator-optimizer) y la recomendación de empezar por el workflow más simple, que este experimento respalda.

**Dominio:**

- Código Civil peruano, D. L. 295, versión del corpus del parcial. Decreto Legislativo 1384 (2018), que derogó los arts. 1975 y 1976 e incorporó el 1976-A, base de la secuencia S3 y de T12.

## 14. Reproducción

Desde la raíz del repositorio (la PC3 importa `../parcial/src`):

```bash
docker build -f pc3/Dockerfile -t cc0f4-pc3 .
docker run --rm -p 8888:8888 -v "$PWD":/workspace cc0f4-pc3
```

O en la imagen del curso, con `pc3/` al lado de `parcial/`. Luego:

```bash
cd pc3 && python -m pytest -q tests      # 20 pruebas, sin descargar modelos
```

1. `notebooks/01_workflow_vs_agente.ipynb`: robustez y experimento 1 (unos 30 min en CPU).
2. `notebooks/02_memoria.ipynb`: experimento 2 (unos 50 min).
3. `notebooks/03_demo.ipynb`: demostración.

La primera celda de cada notebook fija `MODELO` y `PROTOCOLO`; cada combinación escribe en su propia carpeta `results/<protocolo>_<modelo>/`. Las ejecuciones se guardan una por una y una corrida interrumpida continúa donde quedó.

```text
pc3/
├── README.md, Dockerfile, requirements.txt
├── src/       pc3_config, tools, controller, workflow, agent, memory, llm, evaluation, experiments
├── data/      tasks.jsonl, expected_results.jsonl, memory_scenarios.jsonl, versiones_corpus.json
├── prompts/   v2 y *_v1.txt
├── notebooks/ 01_workflow_vs_agente, 02_memoria, 03_demo
├── results/   v1_qwen2.5-0.5b/, v2_qwen2.5-0.5b/ (exp1, exp2, traces)
├── tests/
└── slides/    PC3_CC0F4.pdf
```

Commit evaluado: etiqueta `pc3`.
