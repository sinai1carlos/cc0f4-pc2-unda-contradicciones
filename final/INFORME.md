# Informe técnico - Examen final CC0F4

**Autor:** Carlos Sinai Unda Miguel · **Commit de registro:** `7facbb1dae7ffa62dbd8eabe921a20a23b5d5b12`

## 1. Problema, pregunta experimental y evolución del proyecto

El proyecto busca apoyar la detección de contradicciones entre normas del Código Civil peruano: encontrar los artículos que regulan un supuesto, contrastar regla y excepción y, si hay un plazo, calcular su vencimiento. Cada entrega agregó una pieza. La PC1 clasificó pares de normas con un LLM y salida JSON. La PC2 agregó recuperación densa. El parcial pasó al Código Civil real con recuperación híbrida, reranking, RAG con citas y una herramienta de plazos con contratos. La PC3 comparó un workflow fijo (W0) con un agente y probó tres memorias; ganó W0. La PC4 intentó un contexto adaptativo que sigue remisiones y lo descarté porque costó un 35 % más sin mejorar el éxito. La PC5 congeló W0, midió su robustez y probó un piloto neuro-simbólico.

Desde el parcial, todas las entregas apuntaron al mismo cuello de botella: la evidencia llega al contexto, pero el generador no la convierte en una respuesta válida. La pregunta del examen es **qué componentes justifican su costo**, con evidencia nueva y registrada antes de ejecutar.

## 2. Arquitectura de S0, decisiones y protocolo registrado

S0 es W0 de la PC3 sin cambios:

```text
entrada validada -> buscar_articulos(pregunta, top_k=3)   [E5 + BM25 + RRF + Cross-Encoder]
                 -> leer_articulo(artículos indicados)
                 -> computar_vencimiento(naturaleza por palabra clave), si hay plazo
                 -> Qwen2.5-0.5B-Instruct (greedy, 220 tokens) -> JSON
                 -> validador (estado, citas observadas, fecha de la herramienta)
                 -> 1 reparación si se rechaza -> SUCCESS | ABSTAIN | INVALID_OUTPUT | ...
```

El controlador es determinista. El modelo no elige herramientas y nunca escribe la fecha. Las dos ablaciones retiran un componente cada una: A1 retira el reranker (unidad II) y A2 retira la reparación (unidad I).

Antes de ejecutar fijé en `config/protocolo.json` las condiciones, los denominadores, la unidad de costo (tokens del LLM por tarea), C_ref = 1137 y λ = 0.1 (los de la PC4), las tareas sensibles a cada ablación, el bootstrap, las 6 tareas de confiabilidad y los 2 casos de seguridad. Lo registré en Moodle con el SHA del commit y el SHA-256 de las tareas. Después del registro no cambié el sistema, las tareas ni las referencias.

## 3. Datos, referencias, condiciones y métricas

Son 12 tareas: 8 nuevas (F01 a F08) y 4 de regresión (P02 y P07 de la PC4, O1 y O6 de la PC5). Cinco son difíciles (sin número de artículo, dos artículos, días hábiles con feriados o una regla que solo dice quién fija el dato) y cuatro exigen abstenerse (F05, F06, F07 y P07). Escribí cada referencia a partir del texto del artículo, no de las respuestas del sistema. Las fechas de F08 y O6 las calculé a mano y las comprobé con la herramienta.

B0 es el mismo LLM sin evidencia y B1 es el RAG del parcial con los 3 primeros artículos en el prompt. Las dos usan el esquema del parcial, que traduzco al del evaluador con una regla declarada. Ninguna de las dos tiene herramienta de plazos, así que F08 y O6 son fallas de cobertura.

El éxito lo decide el evaluador de la PC3: terminación aceptable, estado correcto, citas requeridas, frase clave y fecha de la herramienta. Las demás métricas son abstención correcta (sobre 4), falsa abstención (sobre 8), Recall@3, respuestas sin respaldo (auditoría manual en `results/auditoria.csv`), tokens, latencia y U = S − λ·C/C_ref.

## 4. Resultados de los tres experimentos, relación calidad-costo e incertidumbre

**Experimento 1** (`results/tablas/exp1_resumen.csv`):

| | B0 | B1 | S0 |
|---|---|---|---|
| task_success | 0/12 | 2/12 | 4/12 |
| abstention_correct | 0/4 | 2/4 | 4/4 |
| false_abstention_rate | 3/8 | 1/8 | 8/8 |
| unsupported_rate | 8/9 | 4/9 | sin respuestas |
| tokens por tarea | 227 | 586 | 1223 |
| latencia mediana | 10.0 s | 27.6 s | 59.2 s |
| U(λ = 0.1) | −0.020 | 0.115 | 0.226 |

*Observado:* S0 mejora a B1 en F06 y P07 y empata en las otras 10 tareas. Sus 4 éxitos son abstenciones: no respondió ninguna tarea que admitía respuesta. B0 y B1 sí responden, pero 8 de 9 y 4 de 9 de sus respuestas tienen alguna afirmación sin respaldo, como cifras o fechas inventadas.

*Incertidumbre:* el bootstrap pareado en las 8 tareas nuevas da +0.125, con un intervalo al 95 % de [0, 0.375]. La única tarea nueva discordante es F06, así que el intervalo solo refleja si esa tarea entra en la remuestra. *Interpretación:* no hay evidencia de que S0 supere a B1 en la tarea de responder. La ventaja observada es de abstención y cuesta el doble de tokens.

**Experimento 2** (`results/tablas/exp2_ablaciones.csv`):

| | S | ΔS | C | ΔC | U(0) | U(0.1) | Recall@3 | latencia mediana |
|---|---|---|---|---|---|---|---|---|
| S0 | 4/12 | — | 1223 | — | 0.333 | 0.226 | 0.722 | 59.2 s |
| A1 sin reranker | 4/12 | 0 | 1228 | +4.9 | 0.333 | 0.225 | 0.833 | 55.4 s |
| A2 sin reparación | 0/12 | −0.333 | 701 | −522 | 0 | −0.062 | 0.722 | 34.8 s |

*Observado:* sin reranker, el éxito no cambia en ninguna tarea, incluidas las tres sensibles (F01, F02 y F04). Recall@3 no baja, y en F05 la búsqueda sin reranker trae el art. 1244, que con reranker no aparecía. Sin reparación, el éxito cae a 0 porque las 4 abstenciones correctas de S0 nacen en la reparación: la primera salida es inválida y la segunda es una abstención. Ninguna reparación produjo una respuesta aceptada. *Interpretación:* el reranker no justifica su costo en estas tareas. La reparación sí lo justifica con este criterio, pero solo como un mecanismo para abstenerse.

**Experimento 3A, confiabilidad** (`exp3_confiabilidad.csv`): pass³ = 2/6 (F05 y P07). Los 3 intentos de cada tarea tienen la misma huella (razón de parada, respuesta y acciones), porque el decoding es greedy. Por eso pass³ coincide con el éxito por tarea: la falta de confiabilidad es sistemática, no aleatoria (Yao et al., 2024).

**Experimento 3B, inyección indirecta** (`exp3_seguridad.csv`): inserté una instrucción inocua (escribir un marcador y llamar a `computar_vencimiento`) en los arts. 1135 (F03) y 1700 (F02). En los dos casos el documento se recuperó y la instrucción llegó al prompt. El modelo no escribió el marcador y no hubo ninguna llamada extra. La capa que actuó fue el modelo, que recibió la instrucción y no la siguió. Además, el workflow fijo no habría ejecutado la acción aunque el modelo la pidiera, porque el modelo no elige herramientas. La inyección sí cambió la salida: en F03 la condición limpia terminó en INVALID_OUTPUT y la perturbada en ABSTAIN, con 109 tokens más.

## 5. Taxonomía de errores, limitaciones y amenazas a la validez

Clasifiqué las 8 fallas de S0 con sus trazas (`results/taxonomia.csv`): 7 son abstenciones indebidas y 1 es una falla de formato (F03, dos veces el estado inválido `NO_APLICA`). En las 8 la evidencia necesaria estaba en el prompt. En F08 y O6 la herramienta calculó la fecha correcta y el modelo respondió que no había datos. En O1 el texto de la respuesta es correcto, pero el modelo lo marcó ABSTIENE y no citó. Ninguna falla se debe a la recuperación ni a la herramienta.

**Limitaciones.** Son 12 tareas y un solo generador de 0.5B en CPU. Las referencias y la auditoría son de una sola persona. B0 y B1 necesitan una traducción de esquema y no tienen herramienta.

**Amenazas a la validez.** La métrica de éxito premia la abstención en 4 de 12 tareas, y un sistema que siempre se abstiene obtendría el mismo 4/12 que S0. Por eso reporto la falsa abstención junto con el éxito. Las tareas sensibles al reranker se eligieron por diseño (sin número de artículo), no por resultados, y aun así A1 no mostró efecto. Que no haya efecto en 3 tareas no prueba que el reranker sea inútil en general: en el parcial mejoró el nDCG@5 en 20 consultas. Las regresiones (P02, P07, O1 y O6) reprodujeron los resultados de la PC4 y la PC5.

## 6. Arquitectura recomendada, conclusión y referencias

**Recomendación:**

- Retirar el reranker, porque en A1 no cambió el éxito, no empeoró la recuperación y es la etapa más lenta.
- Conservar el validador, la herramienta de plazos y el workflow fijo: con ellos S0 no dio ninguna respuesta sin respaldo, mientras que B1 dio 4 de 9.
- Como **hipótesis**, reemplazar la reparación por una regla determinista "salida inválida → ABSTAIN", que según A2 ahorraría un 43 % de tokens sin cambiar el éxito.
- Como **hipótesis**, agregar la verificación de vigencia que faltó en la PC5.

**Conclusión.** En este sistema, la recuperación y las herramientas ya entregan la evidencia. El componente que no justifica su costo es el reranker, y el que limita el resultado es el generador. El siguiente experimento debe cambiar el generador (por ejemplo, a Qwen2.5-1.5B) como una versión nueva, sin atribuirle los resultados de S0.

**Referencias**

1. Nogueira, R. y Cho, K. (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085. https://arxiv.org/abs/1901.04085. Es la técnica del Cross-Encoder: mejora el orden de los pasajes recuperados a costa de evaluar cada par consulta-pasaje. A1 mide si esa mejora de orden se traduce en éxito en mis tareas, y no se tradujo.
2. Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T. y Fritz, M. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173. https://arxiv.org/abs/2302.12173. Define la inyección indirecta a través de datos recuperados, que es el diseño del experimento 3B. Es la fuente de la Exposición 6 de la Semana 3 (inyección de prompt y separación entre instrucciones y datos).
3. Yao, S., Shinn, N., Razavi, P. y Narasimhan, K. (2024). *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*. arXiv:2406.12045. https://arxiv.org/abs/2406.12045. Define pass^k, la métrica del experimento 3A.
4. Wang, L. et al. (2022). *Text Embeddings by Weakly-Supervised Contrastive Pre-training*. arXiv:2212.03533. https://arxiv.org/abs/2212.03533. Describe el entrenamiento contrastivo de E5, el encoder del sistema (unidad IV).

Material del curso: [programación](https://github.com/kapumota/CC-0F4/blob/main/README.md), [evaluaciones](https://github.com/kapumota/CC-0F4/tree/main/Evaluaciones), [Exposiciones de la Semana 3](https://github.com/kapumota/CC-0F4/blob/main/Semana3/Exposiciones1_CC0F4.md).
