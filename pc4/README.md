# CC0F4 - Práctica calificada 4: contexto adaptativo para seguir remisiones entre artículos

**Autor:** Carlos Sinai Unda Miguel
**Tema (continuación de PC1, PC2, examen parcial y PC3):** detección de contradicciones normativas en el Código Civil peruano.
**Baseline A:** workflow W0 de la PC3, etiqueta `pc3` (commit `92efaaf`), protocolo v2.
**Commits de esta práctica:** `d1716d0` (tareas, criterios y código de B fijados antes de ejecutar), `f804a3d` (corrección de un criterio de P02 antes de test), `6adb3b3` (dev y elección de la variante), `ef864c9` (test y decisión), `15f7acb` (README y diapositivas).
**Modalidad:** individual.
**Video:** [carpeta de Google Drive](https://drive.google.com/drive/folders/1TOAcT0roOB187xXruEbx0QZopuFi1Etb), archivo `CC0F4_PC4_VIDEO.mp4`. Grabado sobre el commit `34e5e43` (código, notebook y resultados de esta práctica).

## 1. Cuello de botella observado en la PC3

En la PC3, W0 fue la mejor configuración (5/13), pero falló las 7 tareas ordinarias. Una de las causas visibles en las trazas era de contexto: W0 lee solo los artículos que indica la entrada y nunca sigue sus remisiones. En T06 el art. 349 remite al 333, que contiene el plazo de dos años, y W0 respondió "No se proporciona información... consulte el artículo correspondiente". En T07 el art. 2005 remite al 1994, inciso 8, que es la excepción.

En el dominio esto importa: muchas excepciones del Código Civil no están en el artículo que se consulta, sino en el artículo al que remite ("salvo el caso previsto en el artículo 1994, inciso 8", "las previstas en el artículo 333, incisos 1 a 6"). Es la variante de "coordinación de búsqueda de reglas y excepciones" que sugiere el enunciado para este tema, implementada como **contexto adaptativo**.

## 2. Intervención (B) e hipótesis

**Variable que cambia:** la política de contexto de la respuesta final. A usa un contexto fijo (búsqueda + artículos indicados + plazo). B asigna contexto según una señal observable:

1. **Ampliar:** si un artículo leído tiene `remisiones` hacia artículos del corpus que aún no se leyeron, B agrega `leer_articulo` de esos artículos. Solo sigue las remisiones de primer nivel y respeta `max_tool_calls`, dejando dos pasos para la respuesta y su reparación.
2. **Compactar:** en la observación de `buscar_articulos`, los extractos de artículos que ya están completos en el contexto se reemplazan por una marca. Esta parte se eligió en dev.

Si no hay remisiones pendientes, B hace exactamente lo mismo que A; la prueba `test_same_as_a_without_remissions` lo verifica. El código está en `src/adaptive.py` (unas 60 líneas) y hereda de `WorkflowPolicy` de la PC3.

**Constantes:** modelo (Qwen2.5-0.5B-Instruct, CPU, greedy, 220 tokens de salida), prompts de la PC3, herramientas y contratos, validador, límites del controlador (`max_steps` 6, `max_tool_calls` 4, `max_input_tokens` 2200 por llamada, `max_total_tokens` 16000, 300 s), corpus `v2_actual` y criterios de éxito.

**Hipótesis (refutable):** en tareas cuya respuesta depende del artículo remitido, B aumenta el éxito frente a A, con un costo adicional menor que una llamada extra al LLM por tarea. Queda refutada si S(B) ≤ S(A) en test o si el aumento de costo hace U(B) < U(A) con el λ predefinido.

**Qué no se puede atribuir por separado:** B cambia a la vez la longitud del prompt y, como consecuencia, cuántas veces el validador rechaza la respuesta y pide una reparación (una llamada más). En la sección 5 separo ambos costos, pero no atribuyo el efecto a uno solo.

## 3. Diseño experimental

| Partición | Tareas | Uso |
|---|---|---|
| dev | 6 de la PC3: T02, T04, T06, T07, T08, T11 (`data/tasks_dev.jsonl`) | elegir entre `B_rem` (solo ampliar) y `B_rem_comp` (ampliar + compactar) |
| test | 10 nuevas sobre el corpus real: P01 a P10 (`data/tasks_test.jsonl`); difíciles: P02, P05, P06 | una sola ejecución de A y B, después de fijar B |

Las tareas de test cubren: remisión necesaria (P01 51→50, P02 1369→1366 inc. 6, P06 746→333 incisos 1 a 6), remisión con plazo (P05 1429→1428, vence 17/11/2026), remisión que no aporta (P03 1367→1366, P04 45→44 y 659-E), abstención (P07, CTS, fuera del Código Civil), falla de herramienta (P08, calendario lento) y dos controles sin remisiones (P09 plazo de 1365, P10 art. 1405). Los resultados esperados (`data/expected_*.jsonl`) se escribieron antes de ejecutar, y las fechas se verificaron con la herramienta de plazos. Las referencias esperadas nunca entran al contexto del sistema. Las fuentes permitidas son el corpus `v2_actual` mediante `buscar_articulos` y `leer_articulo`, y el calendario 2026 mediante `computar_vencimiento`.

**Éxito por tarea:** el mismo evaluador de la PC3 (`pc3/src/evaluation.py`). Exige una terminación aceptable, el estado correcto, la fecha de la herramienta si hay plazo, las citas requeridas y una frase clave en la respuesta. En P02 añadí, antes de ejecutar test, una lista de frases negadas que invalidan la respuesta (commit `f804a3d`). Una abstención es éxito solo en las tareas donde estaba prevista.

**Costo:** C = tokens del LLM por tarea (entrada + salida). Las llamadas a herramientas y la latencia se reportan aparte. **C_ref = 1137 tokens**, la media de W0 en la corrida v2 de la PC3 (14785 / 13), y **λ = 0.1**. Ambos se fijaron en `config.json` antes de ejecutar. Con λ = 0.1, gastar C_ref tokens equivale a perder 0.1 de éxito. Es una preferencia de diseño, no una constante.

**U = S − λ · C / C_ref**, reportada para λ = 0 y λ = 0.1.

**Regla de selección en dev (declarada antes):** mayor U con λ = 0.1; si hay empate, menor C; si persiste, `B_rem`.

## 4. Resultados en dev

| Config | Éxitos | S | C (tokens) | U(0) | U(0.1) |
|---|---:|---:|---:|---:|---:|
| A | 2/6 | 0.333 | 1087.0 | 0.333 | 0.238 |
| B_rem | 2/6 | 0.333 | 1247.5 | 0.333 | 0.224 |
| B_rem_comp | 2/6 | 0.333 | 1209.5 | 0.333 | 0.227 |

A reprodujo exactamente la PC3: mismos estados y mismos tokens en las 6 tareas (por ejemplo, T02: 1647 tokens). Por la regla declarada, B = `B_rem_comp`. Ya en dev A tenía mayor U, pero test se ejecutó igual porque la comparación A-B es el experimento. En T07, B sí llevó el art. 1994 al contexto, y la respuesta siguió siendo ABSTIENE sin citas (`results/dev/traces/T07_B_rem_comp.jsonl`).

## 5. Resultados en test (10 tareas, una ejecución por configuración)

| Config | Éxitos | S | S difíciles | C (tokens) | Llamadas a herramientas | Latencia media | Salidas inválidas | U(0) | U(0.1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 2/10 | 0.200 | 0/3 | 1072.1 | 2.2 | 38.7 s | 4 | 0.200 | 0.106 |
| B | 2/10 | 0.200 | 0/3 | 1446.1 | 2.9 | 48.8 s | 6 | 0.200 | 0.073 |
| **B − A** | 0 | **0.000** | 0 | **+374.0 (+35 %)** | +0.7 | +10.1 s | +2 | **0.000** | **−0.033** |

B no gana ni pierde ninguna tarea: hay 10 empates. Los dos éxitos de ambas configuraciones son los mismos: P07, una abstención correcta, y P08, que se detiene con TOOL_ERROR sin inventar una fecha. Las 8 tareas que exigían responder terminaron en ABSTAIN con ambas configuraciones. Los resultados por tarea están en `results/test/por_tarea.csv` y `results/test/pareado_A_vs_B_rem_comp.csv`, y las trazas en `results/test/traces/`.

**Descomposición del costo de B.** A hizo 13 llamadas al LLM en test, con 744 tokens de prompt de media. B hizo 15 llamadas, con 885 tokens de media. Con 13 llamadas al tamaño de las de B, el aumento sería de unos 1800 tokens (prompts más largos). El resto, unos 1900, viene de dos reparaciones adicionales: en P03 y P06 la respuesta de B fue rechazada por el validador y A no tuvo ese rechazo. Con 10 tareas no puedo decir si el contexto más largo causa más errores de formato o si es variación entre tareas.

**Dónde está el fallo.** En todas las tareas ordinarias, el modelo produce primero `"estado": "NO_APLICA"` (confunde el campo `estado` con `relacion`) o una respuesta sin citas. Tras el rechazo del validador, se abstiene. Esto pasa con y sin el artículo remitido en el contexto. La recuperación y la lectura ya entregan la evidencia; lo que falla es el último paso. Es la misma conclusión del examen parcial y de la PC3, ahora con una intervención que la aísla.

### Tarea favorable a B

No hubo ninguna tarea en la que B tuviera éxito y A no. La razón está en la sección anterior: el éxito depende del paso final, que B no cambia. La tarea más favorable a B es **P02** (difícil): B leyó el art. 1366 por la remisión y su respuesta cita la excepción correcta ("No rigen las prohibiciones de los incisos 6 y 7 del artículo 1366 cuando se trate ... de la dación en pago"). Aun así marcó ABSTIENE y no dio citas, de modo que no cuenta como éxito, con 286 tokens más que A. En costo, la más favorable es **P09**, una tarea de control sin remisiones: la compactación ahorró 79 tokens (1922 frente a 2001) con el mismo resultado.

### Tarea desfavorable para B

**P06** (difícil, 746→333): B siguió la remisión y leyó el art. 333 completo, hasta el límite de 1400 caracteres. El prompt pasó de 659 a 1055 tokens. La primera respuesta fue `{"estado": "NO_APLICA", ..., "respuesta": ""}` y el validador la rechazó. La reparación dijo "No se encuentra información relevante sobre la causa de desheredar al cónyuge en el artículo 746". Total: 2220 tokens frente a 705 de A (×3.1), 68 s frente a 25 s, y el mismo fallo (`results/test/traces/P06_A.jsonl` y `P06_B_rem_comp.jsonl`). El inciso 8 que pedía la pregunta sí estaba en el contexto de B.

## 6. Decisión

**Conservo A.** Con el mismo éxito en test (2/10), B cuesta un 35 % más de tokens y 10 s más por tarea, y su utilidad es menor para cualquier λ > 0. Con λ = 0 empatan. La hipótesis queda refutada para este generador: tener la evidencia del artículo remitido en el contexto no basta si el modelo no la convierte en una respuesta válida.

B no es incorrecto como mecanismo. Hace lo que promete: sigue todas las remisiones pendientes que caben en el presupuesto y nunca rompe un límite. Lo que muestra este experimento es que, en este sistema, el contexto no es el cuello de botella. El siguiente experimento razonable cambia el paso final, no el contexto. Una opción es una verificación adaptativa que corrija solo el campo `estado` cuando el validador lo rechace. Otra es repetir A frente a B con Qwen2.5-1.5B, que ya es una opción declarada de la PC3. Lo dejo como hipótesis, no lo ejecuté.

**Alcance:** son 10 tareas de test y una ejecución por configuración. El decoding es greedy, así que el sistema es determinista. El tamaño de la prueba no permite conclusiones generales. Que A y B empaten en las 10 tareas no demuestra que B sea inútil en otros tipos de tareas ni con otro generador.

## 7. Relación con las semanas 11 y 12

- [Semana 12](https://github.com/kapumota/CC-0F4/tree/main/Semana12) (optimización y presupuesto de contexto): uso la misma estructura de comparación. Hay una política fija y una adaptativa con una señal observable, la regla y el umbral se eligen solo en dev, se fija un λ antes de ver test y se compara U = S − λ·C/C_ref. La diferencia es que aquí la señal no es un margen de similitud, sino la estructura del corpus (las remisiones). Además, el costo es de tokens reales del LLM y no un número de párrafos. La lectura 12 advierte que ampliar el contexto no arregla un fallo que ocurre después de la recuperación: es lo que pasó.
- [Semana 11](https://github.com/kapumota/CC-0F4/tree/main/Semana11) (multiagente y contratos de coordinación): seguir una remisión es un problema multi-salto, como HotpotQA: el segundo documento solo se conoce después de leer el primero. Mantuve un solo controlador con contratos explícitos, sin supervisor ni trabajadores, para que la única variable fuera el contexto. La lectura 11 también advierte que la coordinación agrega costos (más llamadas, más tokens) que deben medirse; aquí son el +35 %.

## 8. Fuente primaria

Jeong, S., Baek, J., Cho, S., Hwang, S. J. y Park, J. C. (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*. NAACL 2024. https://arxiv.org/abs/2403.14403

Adaptive-RAG decide cuánto recuperar (nada, un paso o varios pasos) según la complejidad estimada de la pregunta, para no pagar recuperación multi-paso cuando no hace falta. B sigue la misma idea con una señal más simple y verificable en este dominio: hacer el segundo salto solo cuando el artículo leído remite a otro. La diferencia con el artículo es que allí el generador sí aprovecha el contexto extra. Mi resultado muestra que esa condición no se cumple con un modelo de 0.5B.

## 9. Estructura y reproducción

```text
pc4/
  README.md                este documento
  config.json              modelo, límites, C_ref, λ, regla de selección, variante elegida y decisión
  data/                    tareas dev/test y resultados esperados (fijados antes de ejecutar)
  src/adaptive.py          política B (hereda de WorkflowPolicy de la PC3)
  src/run_pc4.py           ejecución de A y B, trazas y tabla por tarea
  src/analisis.py          S, C, latencia, U(λ), diferencias B − A y tabla pareada
  tests/test_adaptive.py   pruebas sin modelos (modo de validación de la PC3)
  notebooks/pc4.ipynb      lo fundamental en un notebook: intervención, verificaciones, resultados y decisión
  results/dev, results/test  runs.jsonl, por_tarea.csv, resumen.csv, pareado_*.csv, manifest.json, traces/
  slides/PC4_CC0F4.pdf     4 diapositivas (se generan con slides/hacer_slides.py)
```

La PC4 importa el código de `../pc3/src` y `../parcial/src` sin copiarlo. Para reproducirla, se usa la imagen Docker del curso (`cc0f4:2026-2`) desde la raíz del repositorio:

```bash
# notebook con lo fundamental: en modo validación (por defecto) no usa modelos y corre en menos de un minuto;
# con MODO_REAL = True usa el modelo real y guarda los modelos descargados en ../hf_cache
docker run --rm -p 8888:8888 -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/pc4/notebooks cc0f4:2026-2 \
  jupyter lab --ip=0.0.0.0 --no-browser --allow-root

# pruebas sin descargar modelos (6 pruebas; las 20 de la PC3 se corren igual desde /workspace/pc3)
docker run --rm -v "$PWD":/workspace -w /workspace/pc4 cc0f4:2026-2 python -m pytest -q tests

# corridas reales en CPU (la primera vez descarga unos 1.1 GB de modelos en ../hf_cache, fuera del repositorio)
docker run --rm -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/pc4 cc0f4:2026-2 \
  bash -lc "python src/run_pc4.py --split dev --configs A,B_rem,B_rem_comp && python src/analisis.py --split dev"
docker run --rm -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/pc4 cc0f4:2026-2 \
  bash -lc "python src/run_pc4.py --split test --configs A,B && python src/analisis.py --split test"
```

Los comandos están escritos para bash. En PowerShell se reemplaza `$PWD` por `${PWD}` y en CMD por `%cd%`; las líneas que terminan en `\` se escriben en una sola línea.

Tiempos en mi equipo (CPU, Docker Desktop): unos 8 min para construir el índice y cargar los modelos, unos 15 min para dev y unos 15 min para test. Las corridas se retoman si se interrumpen: se saltan los pares (tarea, configuración) ya guardados. Para regenerar los resultados desde cero, hay que borrar `results/<split>/runs.jsonl`.

## 10. Demostración

Para la defensa uso `notebooks/pc4.ipynb` en modo validación:

- **Ejecución:** sección 3. En P01, B lee el art. 50 porque el art. 51 remite a él; en P10, sin remisiones, B hace lo mismo que A.
- **Origen de una métrica:** sección 1 (C_ref = 1137 es la media de tokens de W0 en la PC3, 14785 / 13) y sección 6 (U = S − λ·C/C_ref con λ = 0.1).
- **Costo de la intervención:** sección 6, +374 tokens (+35 %) y +10 s por tarea, con el mismo éxito.
- **Fallo observado:** sección 7, P06. B tiene en el contexto el inciso que pide la pregunta y aun así responde que no encuentra la información.

## 11. Declaración de autoría y uso de IA

Declaro que comprendo el código, los resultados y las explicaciones entregadas en esta práctica. Utilicé herramientas de IA como apoyo, pero la implementación final, la interpretación técnica y la defensa del trabajo son responsabilidad mía.

Usé IA (Claude) para generar una primera versión de la política B (src/adaptive.py), de los scripts de ejecución y análisis (src/run_pc4.py, src/analisis.py), de las pruebas, del notebook y de la redacción del README y las diapositivas. Revisé el código, ejecuté el notebook, incluidas las verificaciones de la sección 4, y comprobé que las cifras coinciden con los archivos de results/. La elección de seguir trabajando sobre el workflow de la PC3, la definición de las tareas y los resultados esperados, y la decisión final de conservar A son responsabilidad mía.