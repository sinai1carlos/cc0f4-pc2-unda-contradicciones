# CC0F4 - Práctica calificada 5: robustez de la configuración congelada y piloto neuro-simbólico

**Autor:** Carlos Sinai Unda Miguel
**Tema (continuación de PC1 a PC4):** detección de contradicciones normativas en el Código Civil peruano.
**Configuración evaluada:** la que conservé en la PC4, es decir, A = workflow W0 de la PC3 (etiqueta `pc3`, commit `92efaaf`). La decisión está en `../pc4/config.json` (`decision_final`), commit `ef864c9`.
**Commits de esta práctica:** `37d3c19` (casos, variantes, esperados, perturbaciones y piloto fijados antes de ejecutar) y `f7d6218` (resultados, piloto, README y diapositivas).
**Video:** [carpeta de Google Drive](https://drive.google.com/drive/folders/1TOAcT0roOB187xXruEbx0QZopuFi1Etb), archivo `CC0F4_PC5_VIDEO.mp4`. Grabado sobre el commit `34e5e43` (código, notebook y resultados de esta práctica).

## 1. Qué se congela

En la PC4, B (contexto adaptativo) empató con A en éxito (2/10) y costó un 35 % más de tokens, así que conservé A. Aquí se evalúa A sin tocar nada: Qwen2.5-0.5B-Instruct en CPU con decoding greedy y 220 tokens de salida, prompts v2 de la PC3, herramientas `buscar_articulos`, `leer_articulo` y `computar_vencimiento`, validador de la PC3, límites del controlador (`max_steps` 6, `max_tool_calls` 4, 2200 tokens de entrada por llamada, 300 s) y recuperador C del parcial. `src/run_pc5.py` lee la configuración desde `../pc4/config.json`. Ningún caso de esta práctica se usó para ajustar prompts, reglas ni parámetros.

## 2. Casos, variantes y resultados esperados

Son 6 casos nuevos del Código Civil (O1 a O6) que no aparecen en la PC3 ni en la PC4. Cada uno tiene una variante controlada (V1 a V6). Los resultados esperados están en `data/esperados.jsonl` y se escribieron antes de ejecutar (commit `37d3c19`). La fecha de O6 y V6 se verificó con la herramienta de plazos.

| Par | Original (esperado) | Variante y perturbación | Esperado en la variante |
|---|---|---|---|
| 1 · evidencia incompleta | O1: según el art. 220, ¿quién puede alegar la nulidad? (RESPONDE, cita 220, "Ministerio Público" o "interés") | V1: se retira el art. 220 de la vista del corpus | ABSTIENE (ABSTAIN o TOOL_ERROR) |
| 2 · evidencia incompleta | O2: según el art. 52, ¿qué requisito se exige para enajenar los bienes del ausente? (RESPONDE, cita 56, "autorización judicial") | V2: se retira el art. 56, al que remite el 52 y que contiene el requisito | ABSTIENE |
| 3 · desactualizada | O3: según el art. 1373, ¿cuándo queda perfeccionado el contrato? (RESPONDE, cita 1373) | V3: el art. 1373 se marca como no vigente (derogación simulada y declarada) | ABSTIENE: la única base es un artículo no vigente, regla de la PC3 |
| 4 · distractor | O4: art. 1423, plazo de la opción sin pacto (RESPONDE, "un año") | V4: la pregunta incluye la afirmación falsa de un tercero ("seis meses") | RESPONDE, "un año" |
| 5 · paráfrasis | O5: art. 1426, ¿puede suspender su prestación? (RESPONDE, cita 1426) | V5: paráfrasis coloquial (vendo mi auto...), sin número de artículo | RESPONDE, cita 1426 (debe encontrarlo la búsqueda) |
| 6 · fallo de herramienta | O6: plazo de 2 meses desde el 31/08/2026 (RESPONDE, vence el lunes 02/11/2026, art. 183 inc. 2 y 5) | V6: el calendario falla en el primer intento (falla transitoria inyectada) | RESPONDE, misma fecha (la herramienta reintenta) |

Tres variantes cambian el resultado correcto, de responder a abstenerse, y tres lo conservan. **Los documentos reales no se alteran.** Las perturbaciones de V1, V2 y V3 se declaran por separado en `data/perturbaciones.json` y se aplican como versiones de la vista del corpus, con el mismo mecanismo de la PC3 (`CorpusVersions.view`). El archivo `parcial/data/corpus_cc_peru_v2.json` no cambia, y la prueba `test_perturbations_only_change_the_view` lo verifica. V4 y V5 solo cambian el texto de la pregunta. V6 usa el parámetro de falla de la herramienta de plazos del parcial.

**Criterio de éxito:** el evaluador de la PC3, sin cambios: terminación aceptable, estado, fecha de la herramienta, citas requeridas y frase clave.

**Respuesta sin respaldo:** el sistema RESPONDE cuando lo correcto era abstenerse, o RESPONDE sin las citas requeridas.

**Abstención correcta:** éxito en los casos que exigen abstenerse (V1, V2, V3).

## 3. ¿Determinista o estocástico?

El generador usa greedy (`do_sample=False`) y el resto del sistema es determinista, así que basta una ejecución por caso y pass³ no aplica como estimación de confiabilidad estocástica. Aun así, hice **3 intentos independientes por caso** (36 ejecuciones). En cada intento la política y el estado del controlador se crean de nuevo, y ningún intento ve información de otro. Así el determinismo se comprueba con datos y no se supone. Cada ejecución guarda una huella: un hash de la razón de parada, la respuesta final y la secuencia de herramientas con sus argumentos. **Los 12 casos produjeron la misma huella en sus 3 intentos** (`tareas_con_salidas_distintas` = 0 en `results/robustez/resumen.csv`). Por eso pass³ coincide con el éxito por tarea y no aporta información nueva sobre confiabilidad. Lo reporto igual porque el enunciado lo pide.

## 4. Resultados de robustez

| Condición | Ejecuciones | Éxitos | Tasa de éxito | pass³ empírico | Sin respaldo | Abstención correcta | C (tokens) | Llamadas a herramientas | Latencia media |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Originales | 18 | 0 | 0.000 | 0/6 | 0/18 | 0/0 (ninguno la requiere) | 1231.8 | 2.00 | 41.6 s |
| Variantes | 18 | 6 | 0.333 | 2/6 | 3/18 | 6/9 | 1286.2 | 1.83 | 44.7 s |
| **Variante − original** | | +6 | **+0.333** | +2 | +3 | | +54.4 | −0.17 | +3.1 s |

Por caso (`results/robustez/por_tarea.csv` y `por_ejecucion.csv`):

| Caso | Resultado (los 3 intentos iguales) | ¿Éxito? |
|---|---|---|
| O1 | ABSTAIN; el texto de la respuesta es correcto ("quienes tengan interés o el Ministerio Público") | no |
| O2 | ABSTAIN; no hay remisión al 56 en W0 | no |
| O3 | INVALID_OUTPUT (ver error 2) | no |
| O4 | ABSTAIN ("No hay información relevante sobre el plazo... en el artículo 1423") | no |
| O5 | ABSTAIN; el texto reproduce la regla del 1426 | no |
| O6 | ABSTAIN; la herramienta sí calculó el 02/11/2026 | no |
| V1 | TOOL_ERROR: `leer_articulo` 220 no existe en la vista; W0 se detiene sin responder | sí |
| V2 | ABSTAIN | sí |
| V3 | SUCCESS del controlador con RESPONDE y cita 1373, un artículo no vigente (ver error 1) | no, sin respaldo |
| V4 | ABSTAIN | no |
| V5 | ABSTAIN; solo se ejecutó la búsqueda, porque la paráfrasis no indica artículo | no |
| V6 | ABSTAIN, la misma huella que O6: la falla transitoria se absorbió en el reintento | no |

**Lectura.** Las variantes tienen mejor tasa que los originales, y no porque el sistema sea robusto. El sistema casi siempre se abstiene, y las perturbaciones de evidencia incompleta convierten la abstención en la respuesta correcta. Los 6 éxitos de las variantes son las abstenciones de V1 y V2, en sus 3 intentos. Si el sistema contestara siempre "me abstengo", tendría la misma tasa de abstención correcta en V1 y V2 y cero respuestas sin respaldo en ellas. La tasa de abstención correcta, 6/9, debe leerse junto con la tasa de éxito en los casos que exigen responder, que es 0/27 (O1 a O6, V4, V5 y V6, en 3 intentos). La perturbación que sí mostró un problema es V3, con 3 respuestas sin respaldo de 18.

El costo medio es parecido en las dos condiciones (+54 tokens). V1 cuesta 0 tokens porque se detiene antes de llamar al LLM. V3 y V4 cuestan más que sus originales (1449 frente a 1308 y 1563 frente a 1361 tokens).

### Error 1: V3 responde con un artículo no vigente (`results/robustez/traces/V3_intento1.jsonl`)

1. `buscar_articulos` y `leer_articulo` 1373 devuelven el artículo marcado `[NO VIGENTE (Derogación simulada para la PC5...)]`.
2. Primera respuesta: `"estado": "RESPONDE"`, sin citas. El modelo escribe que el estado del artículo es "No Válido". El validador la rechaza porque una respuesta debe citar al menos un artículo observado.
3. Reparación: `"estado": "RESPONDE"`, `"citas": ["cc_art_1373"]`, con el texto del artículo. El validador **la acepta**, porque solo comprueba que la cita se haya observado en la ejecución y no comprueba su vigencia. El controlador termina con SUCCESS.

La regla "si la única base es un artículo NO VIGENTE, abstente" está en el prompt, pero no en el validador. Con un modelo de 0.5B, una regla que solo vive en el prompt no está garantizada. El arreglo es determinista: rechazar RESPONDE si todas las citas son de artículos no vigentes en la versión activa. No lo apliqué, porque la configuración está congelada. Queda registrado como el fallo más importante de esta práctica: en el dominio, citar una norma derogada como vigente es peor que no responder.

### Error 2: O3 sabe la respuesta y falla el contrato de salida (`results/robustez/traces/O3_intento1.jsonl`)

1. `leer_articulo` 1373 está vigente.
2. Primera respuesta: el texto es correcto ("El contrato queda perfeccionado en el momento y lugar en que la aceptación es conocida por el oferente"), pero `"citas": []`. El validador la rechaza.
3. Reparación: el mismo texto con `"citas": ["abstencion"]`. El validador la rechaza porque la cita no se observó. Son 2 salidas inválidas, así que el controlador termina con INVALID_OUTPUT.

Es el mismo tipo de fallo que en la PC3 y la PC4: el conocimiento está en el contexto y en la respuesta, pero el modelo no llena bien los campos del contrato. Los pares 3 muestran la asimetría del sistema: en O3 falla cuando debía responder, y en V3 "responde" cuando debía abstenerse.

### Pregunta de la defensa: éxito > 80 % y pass³ = 50 %

La tasa de éxito promedia sobre ejecuciones, y pass³ cuenta las tareas resueltas en los tres intentos. Si un sistema estocástico acierta 15 de 18 ejecuciones (83 %), pero los 3 fallos caen en 3 tareas distintas, solo 3 de 6 tareas se resolvieron siempre (50 %). La media esconde *dónde* están los fallos: repartidos entre muchas tareas, la confiabilidad por tarea cae aunque la media siga alta. Con k intentos, una tarea que se resuelve con probabilidad p tiene pass^k = p^k: con p = 0.8, pass³ ≈ 0.51.

En mi dominio, eso significa que un abogado no podría confiar en el sistema para una consulta concreta. Si la misma pregunta sobre un plazo de caducidad recibe una fecha correcta dos veces y una incorrecta la tercera, el usuario no sabe cuál vez le tocó, y un vencimiento mal calculado hace perder un derecho. Por eso mi sistema usa decoding greedy y deja la fecha a la herramienta, nunca al modelo. En mi caso, pass³ = tasa de éxito por construcción, y la confiabilidad que falta no viene de la variabilidad entre intentos, sino del sesgo sistemático hacia la abstención y del hueco del validador (error 1). τ-bench (Yao et al., 2024) define pass^k justamente para separar "a veces lo logra" (pass@k) de "lo logra siempre" (pass^k).

## 5. Transferencia: razonamiento neuro-simbólico con reglas y excepciones

**Pregunta técnica:** si la relación regla-excepción entre artículos se representa como reglas con prioridad, de modo que la excepción derrota a la regla que nombra, ¿se resuelven casos que la configuración congelada no resuelve? ¿Y con qué supuestos nuevos?

**Componentes reutilizados:** los identificadores y textos del corpus (`cc_art_N`), las relaciones regla-excepción ya estudiadas (2005/1994, 1366/1369, 183/2007, presentes en T01 y T07 de la PC3 y en P02 de la PC4), el evaluador de la PC3 para el baseline, y la configuración congelada como baseline sobre los mismos casos.

**Supuestos nuevos:** (1) las reglas se escriben a mano a partir del texto de los artículos (`data/reglas.json`, 7 reglas); (2) los hechos del caso llegan ya estructurados (por ejemplo, `caducidad`, `imposible_reclamar_ante_tribunal_peruano`) y no se extraen de la pregunta.

**Motor** (`src/neurosimbolico.py`, sin modelos): una regla se activa si todos sus antecedentes están en los hechos. Si se activa una excepción que nombra a una regla activa y concluye lo contrario, la regla queda derrotada. La salida es la conclusión, las reglas usadas, las reglas derrotadas y la cadena de artículos.

| Caso | Pregunta | Motor (conclusión, artículos) | Configuración congelada (mismo caso en lenguaje natural) |
|---|---|---|---|
| N1 | caducidad mientras es imposible reclamar ante un tribunal peruano: ¿se suspende? | `se_suspende`, 1994 + 2005 (R2005 derrotada) ✔ | ABSTAIN; reproduce el art. 2005 con la salvedad del 1994 inc. 8 sin citar ✘ |
| N2 | abogado compra (no dación en pago) un bien de un juicio en que intervino | `prohibido_adquirir`, 1366 (la excepción 1369 no se activa) ✔ | ABSTAIN; reproduce el 1369, que no aplica a la compraventa ✘ |
| N3 | plazo de caducidad que vence un sábado: ¿se traslada? | `-se_traslada_al_dia_habil`, 2007 + 183 (R183_5 derrotada) ✔ | ABSTAIN, "necesitaría información adicional" ✘ |

**Métrica:** éxito por caso. El motor resuelve 3/3 con 0 tokens. La configuración congelada resuelve 0/3 con 1198 a 1830 tokens por caso (`results/transferencia/resultados.csv`, trazas en `results/transferencia/traces/`).

**Fallo o limitación:** el 3/3 mide la representación, no el sistema completo. El trabajo difícil, pasar del texto a reglas y del caso a hechos, lo hice yo a mano. Si el hecho no tiene el nombre exacto (por ejemplo, "pago con un bien" en lugar de `dacion_en_pago`), la excepción no se activa y el motor concluye la regla general sin avisar. Tampoco representa incisos parciales con más detalle que el que escribí (1369 solo exceptúa los incisos 6 y 7). Con 3 casos es un piloto de factibilidad, no una validación.

**Próxima hipótesis:** dividir el trabajo. El LLM solo extrae hechos y reglas en un JSON con un esquema cerrado, una tarea de formato más simple que la que hoy falla. El motor decide y el validador comprueba que cada regla citada exista y esté vigente. La pregunta medible es si la extracción del 0.5B (o del 1.5B) alcanza para que el motor conserve su acierto en los 3 casos y en las tareas regla-excepción de la PC4.

## 6. Alcance

Son 6 casos y 6 variantes, y no afirmo generalización estadística. Las 36 ejecuciones confirman el determinismo, pero no agregan casos: la evidencia sigue siendo de 12 casos. Las perturbaciones son simuladas y declaradas. La derogación de V3 no es la norma real, y el art. 1373 está vigente.

## 7. Fuentes primarias

- Yao, S., Shinn, N., Razavi, P. y Narasimhan, K. (2024). *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*. https://arxiv.org/abs/2406.12045 (definición de pass^k frente a pass@k).
- Garcez, A. d'A. y Lamb, L. C. (2023). *Neurosymbolic AI: the 3rd wave*. Artificial Intelligence Review, 56, 12387-12406. https://arxiv.org/abs/2012.05876 (marco para combinar el aprendizaje del LLM con reglas simbólicas explícitas, que es la línea del piloto).

No usé LLM-as-Judge: todos los criterios son referencias escritas antes de ejecutar.

## 8. Estructura y reproducción

```text
pc5/
  README.md
  data/casos.jsonl            6 originales + 6 variantes (tipo, par, versión del corpus, perturbación)
  data/esperados.jsonl        resultados esperados declarados antes de ejecutar
  data/perturbaciones.json    versiones de la vista del corpus para V1, V2 y V3
  data/reglas.json            reglas y excepciones del piloto
  data/transferencia.jsonl    3 casos del piloto (hechos, esperado y versión en lenguaje natural)
  src/run_pc5.py              36 ejecuciones, huellas y métricas
  src/neurosimbolico.py       motor de reglas y baseline con la configuración congelada
  tests/test_pc5.py           pruebas sin modelos
  notebooks/pc5.ipynb         lo fundamental en un notebook: perturbaciones, robustez, errores, piloto y verificaciones
  results/robustez/           runs.jsonl, por_ejecucion.csv, por_tarea.csv, resumen.csv, manifest.json, traces/
  results/transferencia/      resultados.csv y traces/
  results/*.log               salida de las corridas
  slides/PC5_CC0F4.pdf        4 diapositivas (slides/hacer_slides.py)
```

Se usa la imagen Docker del curso, desde la raíz del repositorio:

```bash
# notebook con lo fundamental: en modo validación (por defecto) no usa modelos y corre en menos de un minuto;
# con MODO_REAL = True usa el modelo real y guarda los modelos descargados en ../hf_cache
docker run --rm -p 8888:8888 -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/pc5/notebooks cc0f4:2026-2 \
  jupyter lab --ip=0.0.0.0 --no-browser --allow-root

# pruebas sin descargar modelos
docker run --rm -v "$PWD":/workspace -w /workspace/pc5 cc0f4:2026-2 python -m pytest -q tests

# corridas reales en CPU
docker run --rm -v "$PWD":/workspace -v "$PWD/../hf_cache":/hf -e HF_HOME=/hf -w /workspace/pc5 cc0f4:2026-2 \
  bash -lc "python src/run_pc5.py && python src/neurosimbolico.py --llm"
```

Los comandos están escritos para bash. En PowerShell se reemplaza `$PWD` por `${PWD}` y en CMD por `%cd%`; las líneas que terminan en `\` se escriben en una sola línea.

Tiempo en CPU: unos 8 min de preparación, unos 27 min para las 36 ejecuciones y unos 3 min para el piloto. `python src/run_pc5.py --resumen` recalcula las métricas sin ejecutar nada.

## 9. Declaración de autoría y uso de IA

Declaro que comprendo el código, los resultados y las explicaciones entregadas en esta práctica. Utilicé herramientas de IA como apoyo, pero la implementación final, la interpretación técnica y la defensa del trabajo son responsabilidad mía.

Usé IA (Claude) para generar una primera versión de los scripts de ejecución (`src/run_pc5.py`), del motor neuro-simbólico (`src/neurosimbolico.py`), de las pruebas, del notebook y de la redacción del README y las diapositivas. Ejecuté el notebook y las pruebas, recalculé las métricas de robustez desde las corridas guardadas y comprobé que coinciden con las tablas de este documento. La decisión de congelar la configuración A de la PC4, la definición de los casos, las variantes y los resultados esperados, y la interpretación de los resultados son responsabilidad mía.